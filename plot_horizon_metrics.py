import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt



DATA_DIR = Path(__file__).resolve().parent + "/results/horizon_size_comparison"
PLOT_DIR = DATA_DIR / "plots"

REQUIRED_METRICS = (
    "baseline_rmse",
    "mdn_rmse_from_mean",
    "baseline_mae",
    "mdn_mae_from_mean",
    "baseline_r2",
    "mdn_r2_from_mean",
    "mdn_nll",
)


def load_results() -> Tuple[List[int], Dict[str, List[float]]]:
    files = sorted(DATA_DIR.glob("*.json"))
    if not files:
        raise FileNotFoundError("No JSON result files found in {}".format(DATA_DIR))

    results = {metric: [] for metric in REQUIRED_METRICS}
    by_horizon = []

    for path in files:
        with path.open(encoding="utf-8") as result_file:
            data = json.load(result_file)

        try:
            horizon_ms = int(data["config"]["horizon_size_ms"])
            metrics = data["metrics"]
            values = {name: float(metrics[name]) for name in REQUIRED_METRICS}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid result data in {}".format(path)) from error

        by_horizon.append((horizon_ms, path.name, values))

    by_horizon.sort(key=lambda result: result[0])
    horizons = [result[0] for result in by_horizon]
    if len(horizons) != len(set(horizons)):
        raise ValueError("Multiple JSON files contain the same prediction horizon")

    for _, _, metrics in by_horizon:
        for name in REQUIRED_METRICS:
            results[name].append(metrics[name])

    return horizons, results


def save_comparison_plot(
    horizons: List[int],
    results: Dict[str, List[float]],
    baseline_key: str,
    mdn_key: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        horizons,
        results[baseline_key],
        marker="o",
        label="Baseline",
    )
    axis.plot(
        horizons,
        results[mdn_key],
        marker="o",
        label="MDN",
    )
    axis.set_title(title)
    axis.set_xlabel("Prediction horizon (ms)")
    axis.set_ylabel(y_label)
    axis.set_xticks(horizons)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def save_nll_plot(
    horizons: List[int],
    results: Dict[str, List[float]],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(horizons, results["mdn_nll"], marker="o", label="MDN NLL")
    axis.set_title("MDN Negative Log-Likelihood vs. Prediction Horizon")
    axis.set_xlabel("Prediction horizon (ms)")
    axis.set_ylabel("Negative log-likelihood")
    axis.set_xticks(horizons)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main() -> None:
    horizons, results = load_results()
    PLOT_DIR.mkdir(exist_ok=True)

    plots = (
        ("baseline_rmse", "mdn_rmse_from_mean", "RMSE", "RMSE", "rmse_vs_horizon.png"),
        ("baseline_mae", "mdn_mae_from_mean", "MAE", "MAE", "mae_vs_horizon.png"),
        ("baseline_r2", "mdn_r2_from_mean", "R²", "R²", "r2_vs_horizon.png"),
    )
    for baseline_key, mdn_key, title, y_label, filename in plots:
        save_comparison_plot(
            horizons,
            results,
            baseline_key,
            mdn_key,
            "{} vs. Prediction Horizon".format(title),
            y_label,
            PLOT_DIR / filename,
        )

    save_nll_plot(horizons, results, PLOT_DIR / "mdn_nll_vs_horizon.png")
    print("Saved four plots to {}".format(PLOT_DIR))


if __name__ == "__main__":
    main()
