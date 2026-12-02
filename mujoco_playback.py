"""Play hand-position clips on the MPL model with one persistent MuJoCo window."""

from __future__ import annotations

import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = REPO_ROOT / "mujoco-app" / "model" / "MPL" / "MPL_demo.xml"

# Hand held horizontally, pointing away from the camera toward the maze:
# fingers along +y (away), palm down, right hand (thumb medial, -x side).
# 180 degrees about the world z axis, as (w, x, y, z).
HAND_QUAT_WXYZ = np.array([0.0, 0.0, 0.0, 1.0])

_MODEL_CACHE: dict = {}

# Starting view: behind the hand looking along +y at the maze. It is a FREE
# camera, so mouse drag orbits, right-drag pans, and scroll zooms.
CAMERA_LOOKAT = (0.07, -0.35, 0.20)
CAMERA_DISTANCE = 0.45
CAMERA_AZIMUTH = 90.0   # looking along +y (away from the viewer, toward the maze)
CAMERA_ELEVATION = -12.0

_STREAM_KEYS = {"actual": 49, "mdn": 50, "baseline": 51}  # GLFW_KEY_1/2/3
_SPEEDS = (0.5, 1.0, 2.0, 4.0)

KEY_HELP = (
    "1 = Actual   2 = MDN prediction   3 = Baseline prediction\n"
    "N / P (or arrow keys) = next / previous movement sample\n"
    "Space = play / pause    R = restart clip    +/- = speed (0.5x-4x)\n"
    "Mouse: left-drag = rotate, right-drag = pan, scroll = zoom. Close the window to finish."
)


def load_model(model_path: Path | str = DEFAULT_MODEL):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if str(model_path) not in _MODEL_CACHE:
        _MODEL_CACHE[str(model_path)] = mujoco.MjModel.from_xml_path(str(model_path))
    model = _MODEL_CACHE[str(model_path)]
    if model.nmocap < 1:
        raise RuntimeError("Model has no mocap body to drive")
    return model, mujoco.MjData(model)


_MOCAP_ID = None


def _rest_origin(model=None) -> np.ndarray:
    """
    The mocap / forearm position as defined in MPL_demo.xml.

    Clips start here and add the integrated velocity, i.e.
    p(t) = origin + gain * cumsum(v) * dt.
    """
    global _MOCAP_ID
    if model is None:
        model, _ = load_model()
    if _MOCAP_ID is None:
        _MOCAP_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mocap")

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data.xpos[_MOCAP_ID].copy()


def set_default_camera(cam) -> None:
    """Point a free MjvCamera at the hand, looking toward the maze."""
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAMERA_LOOKAT
    cam.distance = CAMERA_DISTANCE
    cam.azimuth = CAMERA_AZIMUTH
    cam.elevation = CAMERA_ELEVATION


def _place_hand(model, data, pos) -> None:
    """Put mocap and the free-floating forearm at pos (no first-frame jump)."""
    data.mocap_pos[0] = pos
    data.mocap_quat[0] = HAND_QUAT_WXYZ
    data.qpos[0:3] = pos
    data.qpos[3:7] = HAND_QUAT_WXYZ
    mujoco.mj_forward(model, data)


def _set_frame(model, data, pos, substeps: int) -> None:
    """Drive the mocap body to pos and advance physics to the next frame."""
    data.mocap_pos[0] = pos
    data.mocap_quat[0] = HAND_QUAT_WXYZ
    for _ in range(substeps):
        mujoco.mj_step(model, data)


def _key_to_int(key) -> int | None:
    if isinstance(key, int):
        return key
    if isinstance(key, (bytes, str)):
        text = key.decode() if isinstance(key, bytes) else key
        if len(text) == 1:
            return ord(text)
    return None


class _DemoState:
    """Which sample and stream are playing, where in the clip, and pause/speed."""

    def __init__(self, sample_names, stream_names):
        self.sample_names = list(sample_names)
        self.stream_names = list(stream_names)
        self.sample = 0
        self.stream = self.stream_names[0]
        self.frame = 0
        self.playing = True
        self.speed_index = 1  # 1.0x in _SPEEDS

    def _switch_sample(self, step: int) -> None:
        self.sample = (self.sample + step) % len(self.sample_names)
        self.frame = 0
        print(f"Sample {self.sample + 1}/{len(self.sample_names)}: {self.sample_names[self.sample]}")

    def handle_key(self, key) -> None:
        code = _key_to_int(key)
        if code is None:
            return
        for name, key_code in _STREAM_KEYS.items():
            if code == key_code and name in self.stream_names:
                if name != self.stream:
                    self.stream = name
                    self.frame = 0
                    print(f"Now playing: {_stream_title(name)[0]}")
                return
        if code in (78, 110, 262, 93):    # N / n / Right arrow / ]
            self._switch_sample(+1)
        elif code in (80, 112, 263, 91):  # P / p / Left arrow / [
            self._switch_sample(-1)
        elif code == 32:                  # Space
            self.playing = not self.playing
        elif code in (82, 114):           # R / r
            self.frame = 0
        elif code in (43, 61):            # + / =
            self.speed_index = min(self.speed_index + 1, len(_SPEEDS) - 1)
        elif code == 45:                  # -
            self.speed_index = max(self.speed_index - 1, 0)

    @property
    def speed_factor(self) -> float:
        return _SPEEDS[self.speed_index]


_STREAM_TITLES = {
    "actual": ("ACTUAL", "Real monkey hand movement (integrated from measured velocity)"),
    "mdn": ("PREDICTED - MDN", "Mixture Density Network prediction of the same movement"),
    "baseline": ("PREDICTED - Baseline", "Baseline model prediction of the same movement"),
}


def _stream_title(stream: str) -> tuple[str, str]:
    return _STREAM_TITLES.get(stream, (stream.upper(), "Custom clip"))


def _overlay(viewer, state: _DemoState, n_frames: int, dt_s: float = 0.01) -> None:
    """Show the movement label and controls in the window (MuJoCo >= 3.3 only)."""
    if not hasattr(viewer, "set_texts"):
        return
    title, detail = _stream_title(state.stream)
    sample_line = (
        f"Sample {state.sample + 1}/{len(state.sample_names)}: {state.sample_names[state.sample]}"
    )
    status = (
        f"{'playing' if state.playing else 'PAUSED'}   "
        f"{_SPEEDS[state.speed_index]:g}x   "
        f"{state.frame * dt_s:.1f}s / {n_frames * dt_s:.1f}s"
    )
    try:
        viewer.set_texts(
            [
                (mujoco.mjtFontScale.mjFONTSCALE_250, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 title, ""),
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 sample_line + "\n" + detail + "\n" + status, ""),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 KEY_HELP, ""),
            ]
        )
    except Exception:
        pass


def _as_samples(clips) -> list[dict]:
    """Accept one clip dict (stream -> [N,3]) or a list of them (make_clip_library)."""
    if isinstance(clips, dict):
        clips = [clips]
    samples = []
    for i, clip in enumerate(clips):
        paths = {}
        for s in [k for k in ("actual", "mdn", "baseline") if k in clip] + [
            k for k in clip if k not in ("actual", "mdn", "baseline")
        ]:
            v = clip[s]
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 3:
                paths[s] = np.asarray(v, dtype=np.float64)
        if not paths:
            raise ValueError(f"Sample {i} has no [N, 3] paths")
        samples.append({"name": clip.get("name", f"Sample {i + 1}"), "paths": paths})
    if not samples:
        raise ValueError("No samples to play")
    return samples


def open_demo(
    clips,
    *,
    model_path: Path | str = DEFAULT_MODEL,
    dt_s: float = 0.01,
    speed: float = 1.0,
    start_stream: str = "actual",
    start_sample: int = 0,
) -> None:
    """
    Open ONE MuJoCo window and keep it open until you close it.

    Pick what to watch from inside the window (click it first so it has focus):
      1 = actual, 2 = MDN prediction, 3 = baseline prediction,
      N / P (or arrow keys) = next / previous movement sample,
      Space = play/pause, R = restart, + / - = speed.

    clips is the list from make_clip_library (or one dict from make_clips).
    """
    samples = _as_samples(clips)
    stream_names = [s for s in ("actual", "mdn", "baseline") if s in samples[0]["paths"]]
    stream_names += [s for s in samples[0]["paths"] if s not in stream_names]

    model, data = load_model(model_path)
    state = _DemoState([s["name"] for s in samples], stream_names)
    if start_stream in stream_names:
        state.stream = start_stream
    state.sample = int(np.clip(start_sample, 0, len(samples) - 1))

    def current_clip():
        paths = samples[state.sample]["paths"]
        return paths.get(state.stream, next(iter(paths.values())))

    _place_hand(model, data, current_clip()[0])
    substeps = max(1, int(round(dt_s / model.opt.timestep)))

    print(
        "MuJoCo is open. The window stays up until you close it.\n"
        f"  {len(samples)} movement samples, starting on '{samples[state.sample]['name']}' "
        f"({state.stream}).\n"
        f"  {KEY_HELP.replace(chr(10), chr(10) + '  ')}"
    )

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=state.handle_key,
        show_left_ui=False,   # no settings side bars
        show_right_ui=False,
    ) as viewer:
        set_default_camera(viewer.cam)

        next_frame_at = time.perf_counter()
        last_choice = (state.sample, state.stream)

        while viewer.is_running():
            now = time.perf_counter()
            clip = current_clip()
            n_frames = len(clip)

            choice = (state.sample, state.stream)
            if choice != last_choice:
                last_choice = choice
                state.frame = 0
                _place_hand(model, data, clip[0])
                next_frame_at = now

            if state.playing:
                dt_play = dt_s / max(speed * state.speed_factor, 1e-6)
                # Catch up if a slow frame dropped behind, but never spiral.
                while now >= next_frame_at and viewer.is_running():
                    _set_frame(model, data, clip[state.frame % n_frames], substeps)
                    state.frame = (state.frame + 1) % n_frames
                    next_frame_at += dt_play
                _overlay(viewer, state, n_frames, dt_s)
                viewer.sync()
                time.sleep(max(0.0, min(next_frame_at - time.perf_counter(), 0.02)))
            else:
                _overlay(viewer, state, n_frames, dt_s)
                viewer.sync()
                time.sleep(0.01)

    print("Demo window closed.")


def play_clip(
    xyz: np.ndarray,
    *,
    model_path: Path | str = DEFAULT_MODEL,
    dt_s: float = 0.01,
    speed: float = 1.0,
    label: str = "",
) -> None:
    """Open the demo window looping a single [N, 3] path until you close it."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected [N, 3], got {xyz.shape}")
    name = label if label in _STREAM_KEYS else "actual"
    open_demo({name: xyz}, model_path=model_path, dt_s=dt_s, speed=speed, start_stream=name)


# Backwards-friendly alias.
run_demo = open_demo
