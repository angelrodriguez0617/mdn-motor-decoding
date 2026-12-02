"""Load decoded hand velocities and turn them into short MuJoCo mocap clips."""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
PREDICTION_DIR = REPO_ROOT / "predictions"

STREAMS = ("actual", "mdn", "baseline")

_FILE_KEYS = {
    "actual": "actual_x_y_mps",
    "baseline": "baseline_x_y_mps",
    "mdn": "mdn_weighted_mean_x_y_mps",
}


def list_prediction_tags(prediction_dir: Path = PREDICTION_DIR) -> list[str]:
    tags = set()
    for path in Path(prediction_dir).glob("*.csv"):
        for key in _FILE_KEYS.values():
            if path.stem.startswith(key + "_"):
                tags.add(path.stem[len(key) + 1 :])
            elif path.stem.endswith("_" + key):
                tags.add(path.stem[: -len(key) - 1])
    return sorted(tags)


def _csv_path(stream: str, tag: str, prediction_dir: Path) -> Path:
    key = _FILE_KEYS[stream]
    for name in (f"{key}_{tag}.csv", f"{tag}_{key}.csv"):
        path = Path(prediction_dir) / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No CSV for stream '{stream}' and tag '{tag}' in {prediction_dir}")


def load_velocity_mps(path: Path) -> np.ndarray:
    """Load a headerless [N, 2] CSV of (vx, vy) and return m/s."""
    vel = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if vel.ndim != 2 or vel.shape[1] != 2:
        raise ValueError(f"Expected [N, 2] CSV in {path}, got {vel.shape}")
    # Exports are labelled m/s; if values look like mm/s, convert.
    if np.nanpercentile(np.abs(vel), 99) > 5.0:
        vel = vel / 1000.0
    return vel


def load_velocities(tag: str | None = None, prediction_dir: Path = PREDICTION_DIR) -> dict:
    tags = list_prediction_tags(prediction_dir)
    if not tags:
        raise FileNotFoundError(f"No prediction CSVs found in {prediction_dir}")
    tag = tag or tags[0]
    if tag not in tags:
        raise FileNotFoundError(f"Unknown tag '{tag}'. Available: {tags}")
    vel = {s: load_velocity_mps(_csv_path(s, tag, prediction_dir)) for s in STREAMS}
    n = min(len(v) for v in vel.values())
    return {s: v[:n] for s, v in vel.items()}


def integrated_positions(vel: np.ndarray, dt_s: float) -> np.ndarray:
    """[N, 2] hand displacement: p[t] = sum(v[0..t]) * dt."""
    return np.cumsum(vel, axis=0) * dt_s


def most_active_start(pos: np.ndarray, n_steps: int) -> int:
    """Start index of the window where the hand moves the most (net displacement)."""
    n = len(pos)
    n_steps = min(n_steps, n)
    stride = max(n_steps // 4, 1)
    starts = np.arange(0, n - n_steps + 1, stride)
    path_len = np.array([np.abs(pos[s + n_steps] - pos[s]).sum() for s in starts])
    return int(starts[int(np.argmax(path_len))])


def make_clips(
    tag: str | None = None,
    *,
    start: int | None = None,
    n_steps: int = 800,
    dt_s: float = 0.01,
    max_extent_m: float = 0.15,
    plane: str = "xz",
    origin_xyz: np.ndarray | None = None,
    prediction_dir: Path = PREDICTION_DIR,
) -> dict:
    """
    Per-stream mocap paths [N, 3] = origin + integrated velocity.

    p(t) = origin + gain * sum_{k<=t} v(k) * dt,   computed per stream.

    All clips start at origin_xyz and share the same gain, where gain makes the
    actual hand travel max_extent_m in the window. A prediction that is slower,
    faster, or pointed the wrong way finishes in a different place, and that gap
    is real decoding error.
    """
    vel = load_velocities(tag, prediction_dir)
    pos = {s: integrated_positions(v, dt_s) for s, v in vel.items()}

    n_total = len(pos["actual"])
    n_steps = min(n_steps, n_total)
    if start is None:
        start = most_active_start(pos["actual"], n_steps)
    start = int(np.clip(start, 0, n_total - n_steps))

    origin = np.asarray(origin_xyz, dtype=np.float64) if origin_xyz is not None else None
    if origin is None:
        from mujoco_playback import _rest_origin

        origin = _rest_origin()

    rel = {s: pos[s][start : start + n_steps] - pos[s][start] for s in STREAMS}
    peak = float(np.abs(rel["actual"]).max())
    gain = 1.0 if peak < 1e-9 else max_extent_m / peak

    clips = {}
    for s, p in rel.items():
        xyz = np.tile(origin, (n_steps, 1))
        a, b = (0, 2) if plane == "xz" else (0, 1)
        xyz[:, a] += p[:, 0] * gain
        xyz[:, b] += p[:, 1] * gain
        clips[s] = xyz
    clips["start"] = start
    clips["gain"] = gain
    clips["origin"] = origin
    return clips


_DIRECTIONS = (
    # name, unit direction in (vx, vy) data space (vy>0 is up on the maze plane)
    ("Right", (1.0, 0.0)),
    ("Left", (-1.0, 0.0)),
    ("Up", (0.0, 1.0)),
    ("Down", (0.0, -1.0)),
    ("Up-right", (0.7071, 0.7071)),
    ("Down-left", (-0.7071, -0.7071)),
)


def _build_sample(pos, start, n_steps, origin, max_extent_m, plane):
    """One movement sample: three [N, 3] paths that share a start, gain and centre."""
    rel = {s: pos[s][start : start + n_steps] - pos[s][start] for s in STREAMS}
    lo, hi = rel["actual"].min(axis=0), rel["actual"].max(axis=0)
    span = float((hi - lo).max())
    gain = 1.0 if span < 1e-9 else max_extent_m / span
    centre = 0.5 * (lo + hi)  # keep the whole path around the rest position

    a, b = (0, 2) if plane == "xz" else (0, 1)
    sample = {}
    for s in STREAMS:
        xyz = np.tile(origin, (n_steps, 1))
        xyz[:, a] += (rel[s][:, 0] - centre[0]) * gain
        xyz[:, b] += (rel[s][:, 1] - centre[1]) * gain
        sample[s] = xyz
    sample["start"] = int(start)
    sample["gain"] = gain
    sample["origin"] = origin
    return sample


def make_clip_library(
    tag: str | None = None,
    *,
    per_direction: int = 2,
    n_steps: int = 500,
    dt_s: float = 0.01,
    max_extent_m: float = 0.15,
    plane: str = "xz",
    origin_xyz: np.ndarray | None = None,
    prediction_dir: Path = PREDICTION_DIR,
) -> list[dict]:
    """
    A list of different movement samples to pick from inside the MuJoCo window.

    Each sample is a different stretch of the recording, picked by what the ACTUAL
    hand did in it: the strongest reaches to the right, left, up, down and diagonals
    (per_direction of each), plus the busiest windows. Every sample has the three
    paths actual / mdn / baseline plus 'name', 'start', 'gain', and 'origin'.

    Paths are p(t) = centre + gain * cumsum(v) * dt, so the whole movement stays
    around the hand's rest position and is at most max_extent_m across.
    """
    vel = load_velocities(tag, prediction_dir)
    pos = {s: integrated_positions(v, dt_s) for s, v in vel.items()}
    actual = pos["actual"]
    n_total = len(actual)
    n_steps = min(n_steps, n_total - 1)

    if origin_xyz is not None:
        origin = np.asarray(origin_xyz, dtype=np.float64)
    else:
        from mujoco_playback import _rest_origin

        origin = _rest_origin()

    stride = max(n_steps // 10, 1)
    starts = np.arange(0, n_total - n_steps, stride)
    disp = actual[starts + n_steps] - actual[starts]            # net displacement
    path_len = np.array([np.abs(np.diff(actual[s : s + n_steps], axis=0)).sum() for s in starts])
    disp_mag = np.linalg.norm(disp, axis=1)

    chosen: list[int] = []

    def pick(score, how_many):
        found = 0
        for i in np.argsort(-score):
            if score[i] <= 0 or found >= how_many:
                break
            if all(abs(int(starts[i]) - c) >= n_steps for c in chosen):
                chosen.append(int(starts[i]))
                found += 1
                yield int(starts[i]), found

    samples: list[dict] = []
    for dir_name, d in _DIRECTIONS:
        d = np.asarray(d)
        along = disp @ d
        off = np.abs(disp @ np.array([-d[1], d[0]]))
        score = along - 0.5 * off  # reward moving that way, penalise sideways drift
        for start, k in pick(score, per_direction):
            sample = _build_sample(pos, start, n_steps, origin, max_extent_m, plane)
            sample["name"] = f"{dir_name} reach #{k}"
            samples.append(sample)

    # Busiest windows: lots of movement along curvy paths.
    curviness = path_len * (1.0 - disp_mag / np.maximum(path_len, 1e-9))
    for start, k in pick(curviness, per_direction):
        sample = _build_sample(pos, start, n_steps, origin, max_extent_m, plane)
        sample["name"] = f"Wandering path #{k}"
        samples.append(sample)

    if not samples:
        raise RuntimeError("Could not find any movement samples in the recording")
    return samples


def print_library(samples: list[dict]) -> None:
    print(f"{len(samples)} movement samples (press N / P in the window to switch):")
    for i, s in enumerate(samples, 1):
        end = {k: s[k][-1] - s[k][0] for k in STREAMS}
        drift = float(np.linalg.norm(end["mdn"] - end["actual"]))
        print(f"  {i:2d}. {s['name']:20s} recording sample {s['start']:6d}   MDN end error {drift*100:.1f} cm")


def print_motion_summary(clips: dict, n_show: int = 8) -> None:
    """Print actual per-stream endpoints and drift, to output before the viewer opens."""
    origin = clips["origin"]
    print(f"Window starts at sample {clips['start']} (gain {clips['gain']:.3f} m per m travelled)")
    print(f"All clips start at (x, y, z) = {origin} (the hand's rest position in the model)\n")
    print("Sample hand positions every few seconds (metres):")
    last = {s: clips[s][-1] for s in STREAMS}
    for i in range(0, len(clips["actual"]), max(1, (len(clips["actual"]) - 1) // (n_show - 1))):
        row = "  ".join(f"{s}: {clips[s][i][0]:+.3f},{clips[s][i][2]:+.3f}" for s in STREAMS)
        print(f"  frame {i:4d}  x,z -> {row}")
    print("\nEndpoints (x, z) and drift from actual:")
    for s in STREAMS:
        drift = float(np.linalg.norm(last[s] - last["actual"]))
        print(f"  {s:9s} -> {last[s][0]:+.3f}, {last[s][2]:+.3f}   drift {drift:.3f} m")
