"""Post-run quantitative, token, and cache diagnostics for TokAG."""

from __future__ import annotations

import csv
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .cache import load_record
METRICS = ("KLD", "SIM", "NSS")
PAPER_TABLE6 = {
    "average_tokens": {"KLD": 1.111, "SIM": 0.435, "NSS": 1.457},
    "first_token": {"KLD": 1.078, "SIM": 0.444, "NSS": 1.493},
    "top5_tokens": {"KLD": 1.084, "SIM": 0.444, "NSS": 1.482},
    "spatial_top1": {"KLD": 1.060, "SIM": 0.455, "NSS": 1.514},
}
PAPER_STRATEGIES = tuple(PAPER_TABLE6)


def _plot_figures(
    rows: list[dict[str, str]], aggregate: dict[str, float], token_rows: list[dict[str, Any]], output_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    labels = ["Average", "First", "Top-5", "Spatial Top-1"]
    colors = ["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for axis, metric in zip(axes, METRICS):
        actual = [aggregate[f"{method}_{metric}"] for method in PAPER_STRATEGIES]
        paper = [PAPER_TABLE6[method][metric] for method in PAPER_STRATEGIES]
        x = np.arange(len(labels))
        axis.bar(x - 0.19, actual, 0.38, label="Project", color=colors)
        axis.bar(x + 0.19, paper, 0.38, label="Paper", color="none", edgecolor="#333333", hatch="//")
        axis.set_title(metric)
        axis.set_xticks(x, labels, rotation=24, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("AGD20K Unseen: project results vs. paper Table 6")
    fig.tight_layout()
    fig.savefig(figure_dir / "method_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(figure_dir / "method_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    values = [[float(row[f"{method}_NSS"]) for row in rows] for method in PAPER_STRATEGIES]
    parts = axis.violinplot(values, showmeans=True, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.75)
    axis.set_xticks(np.arange(1, len(labels) + 1), labels)
    axis.set_ylabel("NSS (higher is better)")
    axis.set_title("Per-image NSS distribution")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "nss_distribution.png", dpi=220, bbox_inches="tight")
    fig.savefig(figure_dir / "nss_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    top_tokens = token_rows[:15]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.barh(
        [row["token"] for row in reversed(top_tokens)],
        [row["count"] for row in reversed(top_tokens)],
        color="#66c2a5",
    )
    axis.set_xlabel("Selected images")
    axis.set_title("Most frequent Spatial-Aware Top-1 tokens")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "token_frequency.png", dpi=220, bbox_inches="tight")
    fig.savefig(figure_dir / "token_frequency.pdf", bbox_inches="tight")
    plt.close(fig)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _means(rows: list[dict[str, str]]) -> dict[str, float]:
    return {
        f"{method}_{metric}": float(
            np.mean([float(row[f"{method}_{metric}"]) for row in rows])
        )
        for method in PAPER_STRATEGIES
        for metric in METRICS
    }


def _group_rows(rows: list[dict[str, str]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return [
        {"group": name, "count": len(group), **_means(group)}
        for name, group in sorted(groups.items())
    ]


def _win_rates(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    rates: dict[str, dict[str, float]] = {}
    for method in PAPER_STRATEGIES:
        rates[method] = {}
        for metric in METRICS:
            values = [float(row[f"{method}_{metric}"]) for row in rows]
            winners = []
            for row, value in zip(rows, values):
                competitors = [float(row[f"{other}_{metric}"]) for other in PAPER_STRATEGIES]
                best = min(competitors) if metric == "KLD" else max(competitors)
                winners.append(np.isclose(value, best))
            rates[method][metric] = float(np.mean(winners))
    return rates


def _normalize_token(text: str) -> str:
    stripped = text.strip()
    return stripped if stripped else "<whitespace>"


def _cache_diagnostics(rows: list[dict[str, str]], cache_dir: Path | None) -> dict[str, Any]:
    if cache_dir is None or not cache_dir.is_dir():
        return {"available": False}
    empty_ids: list[str] = []
    for row in rows:
        path = cache_dir / (row["sample_id"].replace("/", "__") + ".npz")
        record = load_record(path)
        if not np.any(record.object_mask):
            empty_ids.append(row["sample_id"])
    subset = [row for row in rows if row["sample_id"] in set(empty_ids)]
    return {
        "available": True,
        "cache_count": len(rows),
        "empty_object_mask_count": len(empty_ids),
        "empty_object_mask_rate": len(empty_ids) / len(rows),
        "empty_object_mask_sample_ids": empty_ids,
        "empty_object_mask_metrics": _means(subset) if subset else {},
    }


def analyze_metrics(
    metrics_path: str | Path,
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create deterministic tables and diagnostics from a completed metrics CSV."""

    metrics_path = Path(metrics_path)
    output_dir = Path(output_dir)
    with metrics_path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("status") == "valid"]
    if not rows:
        raise ValueError("metrics CSV contains no valid rows")

    aggregate = _means(rows)
    metric_fields = [f"{method}_{metric}" for method in PAPER_STRATEGIES for metric in METRICS]
    group_fields = ["group", "count", *metric_fields]
    _write_csv(output_dir / "action_metrics.csv", _group_rows(rows, "action"), group_fields)
    _write_csv(output_dir / "object_metrics.csv", _group_rows(rows, "object"), group_fields)

    token_counts = Counter(_normalize_token(row["selected_token_text"]) for row in rows)
    token_rows = [
        {"token": token, "count": count, "rate": count / len(rows)}
        for token, count in sorted(token_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    _write_csv(output_dir / "token_frequencies.csv", token_rows, ["token", "count", "rate"])
    _plot_figures(rows, aggregate, token_rows, output_dir)

    comparison = []
    for method in PAPER_STRATEGIES:
        for metric in METRICS:
            actual = aggregate[f"{method}_{metric}"]
            reference = PAPER_TABLE6[method][metric]
            comparison.append(
                {"method": method, "metric": metric, "project_result": actual,
                 "paper_reference": reference, "signed_delta": actual - reference,
                 "absolute_delta": abs(actual - reference)}
            )
    _write_csv(
        output_dir / "benchmark_comparison.csv", comparison,
        ["method", "metric", "project_result", "paper_reference", "signed_delta", "absolute_delta"],
    )

    spatial_rank = sorted(rows, key=lambda row: float(row["spatial_top1_NSS"]), reverse=True)
    cases = []
    for label, selected in (("best", spatial_rank[:10]), ("worst", spatial_rank[-10:])):
        for rank, row in enumerate(selected, 1):
            cases.append({"case": label, "rank": rank, "sample_id": row["sample_id"],
                          **{f"spatial_top1_{metric}": row[f"spatial_top1_{metric}"] for metric in METRICS}})
    _write_csv(output_dir / "ranked_cases.csv", cases,
               ["case", "rank", "sample_id", "spatial_top1_KLD", "spatial_top1_SIM", "spatial_top1_NSS"])

    summary = {
        "counts": {"valid": len(rows)},
        "aggregate": aggregate,
        "win_rates": _win_rates(rows),
        "selected_token_index": {
            "mean": float(np.mean([int(row["selected_token_index"]) for row in rows])),
            "median": float(np.median([int(row["selected_token_index"]) for row in rows])),
        },
        "cache_diagnostics": _cache_diagnostics(rows, Path(cache_dir) if cache_dir else None),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
