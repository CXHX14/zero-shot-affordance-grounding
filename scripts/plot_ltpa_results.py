"""Plot the saved Spatial Top-1 and LTPA benchmark summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("KLD", "SIM", "NSS")


def _agd20k_results() -> dict[str, dict[str, float]]:
    path = ROOT / "results" / "token_selection_summary.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {row["method"]: row for row in csv.DictReader(stream)}
    return {
        "Spatial Top-1": {metric: float(rows["TokAG Top-1"][metric]) for metric in METRICS},
        "LTPA": {metric: float(rows["Adjacent-2"][metric]) for metric in METRICS},
    }


def _hico_results() -> dict[str, dict[str, float]]:
    path = ROOT / "results" / "hico_iif" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "Spatial Top-1": payload["methods"]["spatial_top1"],
        "LTPA": payload["methods"]["adjacent2"],
    }


def main() -> None:
    datasets = {
        "AGD20K Unseen": _agd20k_results(),
        "HICO-IIF": _hico_results(),
    }
    colors = {"Spatial Top-1": "#8da0cb", "LTPA": "#66c2a5"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))

    for row_index, (dataset, methods) in enumerate(datasets.items()):
        for column_index, metric in enumerate(METRICS):
            axis = axes[row_index, column_index]
            labels = list(methods)
            values = [methods[label][metric] for label in labels]
            bars = axis.bar(labels, values, color=[colors[label] for label in labels], width=0.62)
            axis.set_title(f"{dataset} · {metric}")
            axis.grid(axis="y", alpha=0.22)
            axis.set_axisbelow(True)
            axis.tick_params(axis="x", labelrotation=8)
            lower = min(values) * 0.94
            upper = max(values) * 1.035
            axis.set_ylim(lower, upper)
            for bar, value in zip(bars, values):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    fig.suptitle("Spatial Top-1 vs. Local Token-Pair Aggregation", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_dir = ROOT / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "ltpa_comparison.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / "ltpa_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
