"""Strict paired reliability statistics for TokAG Top-1 versus LTPA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


METRICS = ("KLD", "SIM", "NSS")


def validate_paired_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Validate a combined per-sample table without silently dropping rows."""

    if not rows:
        raise ValueError("paired metrics contain no samples")
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    required = tuple(
        f"{prefix}_{metric}"
        for prefix in ("spatial_top1", "adjacent2")
        for metric in METRICS
    )
    for position, source in enumerate(rows):
        row = dict(source)
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            raise ValueError(f"row {position} has no sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        if row.get("status") != "valid":
            raise ValueError(f"sample {sample_id} is not valid")
        for key in required:
            if key not in row:
                raise ValueError(f"sample {sample_id} is missing metric {key}")
            try:
                value = float(row[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"sample {sample_id} metric {key} is not numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"sample {sample_id} metric {key} must be finite")
            row[key] = value
        validated.append(row)
    return tuple(validated)


def _bootstrap_means(
    deltas: np.ndarray, iterations: int, seed: int, batch_size: int = 1000
) -> np.ndarray:
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    rng = np.random.default_rng(seed)
    sample_count, metric_count = deltas.shape
    means = np.empty((iterations, metric_count), dtype=np.float64)
    for start in range(0, iterations, batch_size):
        stop = min(start + batch_size, iterations)
        indices = rng.integers(0, sample_count, size=(stop - start, sample_count))
        means[start:stop] = deltas[indices].mean(axis=1)
    return means


def analyze_paired_rows(
    rows: Sequence[Mapping[str, Any]], iterations: int = 50_000, seed: int = 42
) -> dict[str, Any]:
    """Return paired bootstrap, sign, Wilcoxon, and Cohen's dz summaries."""

    paired = validate_paired_rows(rows)
    top1 = np.asarray(
        [[row[f"spatial_top1_{metric}"] for metric in METRICS] for row in paired],
        dtype=np.float64,
    )
    ltpa = np.asarray(
        [[row[f"adjacent2_{metric}"] for metric in METRICS] for row in paired],
        dtype=np.float64,
    )
    deltas = ltpa - top1
    bootstrap = _bootstrap_means(deltas, iterations=iterations, seed=seed)
    result: dict[str, Any] = {
        "num_samples": len(paired),
        "bootstrap_iterations": iterations,
        "seed": seed,
        "metrics": {},
    }
    for index, metric in enumerate(METRICS):
        metric_delta = deltas[:, index]
        ties = np.isclose(metric_delta, 0.0, rtol=0.0, atol=1e-12)
        improvements = metric_delta < 0 if metric == "KLD" else metric_delta > 0
        regressions = metric_delta > 0 if metric == "KLD" else metric_delta < 0
        wins = int(np.count_nonzero(improvements & ~ties))
        losses = int(np.count_nonzero(regressions & ~ties))
        tie_count = int(np.count_nonzero(ties))
        non_ties = wins + losses
        sign_p = float(binomtest(wins, non_ties, p=0.5).pvalue) if non_ties else 1.0
        if np.all(ties):
            wilcoxon_stat, wilcoxon_p = 0.0, 1.0
        else:
            wilcoxon_result = wilcoxon(metric_delta, zero_method="wilcox", alternative="two-sided")
            wilcoxon_stat = float(wilcoxon_result.statistic)
            wilcoxon_p = float(wilcoxon_result.pvalue)
        delta_std = float(metric_delta.std(ddof=1))
        if delta_std == 0:
            raise ValueError(f"{metric} paired deltas have zero sample standard deviation")
        boot_metric = bootstrap[:, index]
        result["metrics"][metric] = {
            "top1_mean": float(top1[:, index].mean()),
            "ltpa_mean": float(ltpa[:, index].mean()),
            "observed_delta": float(metric_delta.mean()),
            "bootstrap_mean": float(boot_metric.mean()),
            "ci_low": float(np.percentile(boot_metric, 2.5)),
            "ci_high": float(np.percentile(boot_metric, 97.5)),
            "wins": wins,
            "losses": losses,
            "ties": tie_count,
            "sign_test_p": sign_p,
            "wilcoxon_stat": wilcoxon_stat,
            "wilcoxon_p": wilcoxon_p,
            "cohen_dz": float(metric_delta.mean() / delta_std),
        }
    return result
