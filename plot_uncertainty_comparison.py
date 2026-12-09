import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS_DIR = Path(__file__).resolve().parent / "results" / "uncertainty_comparison"
PLOT_DIR = Path(__file__).resolve().parent / "plots"

DECODERS = {
    "single_gaussian": "Single Gaussian",
    "mdn": "Mixture Density Network",
}
DECODER_COLORS = {
    "single_gaussian": "C0",
    "mdn": "C1",
}
DIMENSION_STYLES = {
    "vx": ("-", "o"),
    "vy": ("--", "s"),
}

COVERAGE_METRICS = {
    "vx": "mdn_90pct_interval_coverage_vx",
    "vy": "mdn_90pct_interval_coverage_vy",
}
WIDTH_METRICS = {
    "vx": "mdn_mean_90pct_interval_width_vx",
    "vy": "mdn_mean_90pct_interval_width_vy",
}

DecoderResults = Dict[str, Dict[int, Dict[str, float]]]


def load_decoder_results(decoder_dir: str) -> Dict[int, Dict[str, float]]:
    result_dir = RESULTS_DIR / decoder_dir
    files = sorted(result_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError("No JSON result files found in {}".format(result_dir))

    metrics_by_horizon = {}
    required_metrics = tuple(COVERAGE_METRICS.values()) + tuple(WIDTH_METRICS.values())

    for path in files:
        with path.open(encoding="utf-8") as result_file:
            data = json.load(result_file)

        try:
            horizon_ms = int(data["config"]["horizon_size_ms"])
            metrics = data["metrics"]
            values = {name: float(metrics[name]) for name in required_metrics}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid uncertainty result data in {}".format(path)) from error

        if horizon_ms in metrics_by_horizon:
            raise ValueError(
                "Multiple {} JSON files contain horizon {} ms".format(
                    decoder_dir, horizon_ms
                )
            )
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Non-finite uncertainty metric in {}".format(path))
        if any(not 0.0 <= values[name] <= 1.0 for name in COVERAGE_METRICS.values()):
            raise ValueError("Interval coverage must be between 0 and 1 in {}".format(path))
        if any(values[name] < 0.0 for name in WIDTH_METRICS.values()):
            raise ValueError("Interval widths cannot be negative in {}".format(path))

        metrics_by_horizon[horizon_ms] = values

    return metrics_by_horizon


def load_results() -> Tuple[List[int], DecoderResults]:
    results = {
        decoder: load_decoder_results(decoder)
        for decoder in DECODERS
    }

    horizon_sets = {
        decoder: set(metrics_by_horizon)
        for decoder, metrics_by_horizon in results.items()
    }
    expected_horizons = horizon_sets["single_gaussian"]
    if any(horizons != expected_horizons for horizons in horizon_sets.values()):
        raise ValueError(
            "Single Gaussian and MDN result files must have matching horizons; found {}".format(
                {decoder: sorted(horizons) for decoder, horizons in horizon_sets.items()}
            )
        )

    return sorted(expected_horizons), results


def save_metric_plot(
    horizons: List[int],
    results: DecoderResults,
    metric_names: Dict[str, str],
    title: str,
    y_label: str,
    output_path: Path,
    is_coverage: bool = False,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))

    for dimension, metric_name in metric_names.items():
        line_style, marker = DIMENSION_STYLES[dimension]
        for decoder, label in DECODERS.items():
            values = [
                results[decoder][horizon][metric_name]
                for horizon in horizons
            ]
            axis.plot(
                horizons,
                values,
                color=DECODER_COLORS[decoder],
                linestyle=line_style,
                marker=marker,
                label="{} ({})".format(label, dimension),
            )

    axis.set_xlabel("Prediction horizon (ms)", fontsize=15)
    axis.set_ylabel(y_label, fontsize=15)
    axis.set_xticks(horizons)
    axis.tick_params(axis="both", labelsize=14)
    if is_coverage:
        axis.axhline(
            y=0.9,
            color="black",
            linestyle="-",
            linewidth=1.8,
            label="Ideal (90%)",
            zorder=1,
        )
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.grid(True, alpha=0.3)

    handles, labels = axis.get_legend_handles_labels()
    figure.suptitle(title, fontsize=18)
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3 if is_coverage else 2,
        fontsize=13,
        bbox_to_anchor=(0.5, 0.02),
    )
    figure.tight_layout(rect=(0, 0.17, 1, 0.91))
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main() -> None:
    horizons, results = load_results()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    save_metric_plot(
        horizons,
        results,
        COVERAGE_METRICS,
        "90% Prediction Interval Coverage vs. Horizon",
        "Coverage",
        PLOT_DIR / "interval_coverage_vs_horizon.png",
        is_coverage=True,
    )
    save_metric_plot(
        horizons,
        results,
        WIDTH_METRICS,
        "Mean 90% Prediction Interval Width vs. Horizon",
        "Mean interval width",
        PLOT_DIR / "interval_width_vs_horizon.png",
    )
    print("Saved coverage and interval-width plots to {}".format(PLOT_DIR))


if __name__ == "__main__":
    main()
