"""GT-based Oracle Token and LTPA Token Rescue diagnostics."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .cache import AttentionRecord
from .configuration import ExperimentConfig
from .heatmaps import calculate_metrics, postprocess_heatmap, select_token_map


def _token_text(record: AttentionRecord, indices: Sequence[int]) -> str:
    return "".join(record.token_texts[index] for index in indices).strip()


def _processed_metrics(
    token_map: np.ndarray,
    refinement: np.ndarray,
    gt: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, float]:
    heatmap = postprocess_heatmap(
        token_map,
        refinement_map=refinement,
        output_size=(int(gt.shape[1]), int(gt.shape[0])),
        power=config.postprocess_power,
        blur_ratio=config.gaussian_blur_ratio,
    )
    return calculate_metrics(heatmap, gt)


def evaluate_token_rescue_record(
    record: AttentionRecord, gt_map: np.ndarray, config: ExperimentConfig
) -> dict[str, Any]:
    """Exhaustively compare Top-1/LTPA with GT-selected single/pair oracles."""

    record.validate()
    config.validate()
    gt = np.asarray(gt_map, dtype=np.float32)
    if gt.ndim != 2 or not np.isfinite(gt).all() or np.any(gt < 0):
        raise ValueError("ground truth must be a finite nonnegative 2D map")
    zero_ground_truth = float(gt.max()) <= 0
    if config.refinement_mode == "clipseg_probability_official":
        refinement = record.object_probability
    elif config.refinement_mode == "clipseg_binary_paper":
        refinement = record.object_mask
    else:
        raise ValueError(f"unknown refinement mode: {config.refinement_mode}")

    single_metrics = [
        _processed_metrics(token_map, refinement, gt, config)
        for token_map in record.token_maps
    ]
    pair_metrics = [
        _processed_metrics(
            record.token_maps[start : start + 2].mean(
                axis=0, dtype=np.float64
            ).astype(np.float32),
            refinement,
            gt,
            config,
        )
        for start in range(record.token_maps.shape[0] - 1)
    ]
    if not pair_metrics:
        raise ValueError("LTPA diagnostics require at least two output tokens")

    top1 = select_token_map(record.token_maps, record.token_scores, "spatial_top1")
    ltpa = select_token_map(record.token_maps, record.token_scores, "adjacent2")
    top1_index = top1.indices[0]
    oracle_single_index = int(
        np.argmax([metrics["NSS"] for metrics in single_metrics])
    )
    oracle_pair_start = int(np.argmax([metrics["NSS"] for metrics in pair_metrics]))
    oracle_pair_indices = (oracle_pair_start, oracle_pair_start + 1)
    top1_metrics = single_metrics[top1_index]
    oracle_single_metrics = single_metrics[oracle_single_index]
    ltpa_metrics = pair_metrics[ltpa.indices[0]]
    oracle_pair_metrics = pair_metrics[oracle_pair_start]

    ltpa_contains_top1 = top1_index in ltpa.indices
    neighbor_index = None
    neighbor_metrics = None
    if ltpa_contains_top1:
        neighbor_index = next(index for index in ltpa.indices if index != top1_index)
        neighbor_metrics = single_metrics[neighbor_index]
    oracle_hit = top1_index == oracle_single_index
    oracle_included = oracle_single_index in ltpa.indices
    tolerance = 1e-12
    successful_rescue = (
        not oracle_hit
        and oracle_included
        and ltpa_metrics["NSS"] > top1_metrics["NSS"] + tolerance
    )

    row: dict[str, Any] = {
        "sample_id": record.sample_id,
        "zero_ground_truth": zero_ground_truth,
        "generated_sentence": record.generated_sentence,
        "top1_index": top1_index,
        "top1_token": _token_text(record, (top1_index,)),
        "oracle_single_index": oracle_single_index,
        "oracle_single_token": _token_text(record, (oracle_single_index,)),
        "ltpa_indices": ltpa.indices,
        "ltpa_tokens": _token_text(record, ltpa.indices),
        "oracle_pair_indices": oracle_pair_indices,
        "oracle_pair_tokens": _token_text(record, oracle_pair_indices),
        "oracle_hit": oracle_hit,
        "misselection": not oracle_hit,
        "oracle_included": oracle_included,
        "ltpa_contains_top1": ltpa_contains_top1,
        "neighbor_index": neighbor_index,
        "neighbor_token": (
            _token_text(record, (neighbor_index,)) if neighbor_index is not None else ""
        ),
        "neighbor_better_than_top1": (
            bool(neighbor_metrics["NSS"] > top1_metrics["NSS"] + tolerance)
            if neighbor_metrics is not None
            else False
        ),
        "neighbor_is_oracle": neighbor_index == oracle_single_index,
        "successful_rescue": successful_rescue,
    }
    for metric in ("KLD", "SIM", "NSS"):
        row[f"top1_{metric}"] = float(top1_metrics[metric])
        row[f"oracle_single_{metric}"] = float(oracle_single_metrics[metric])
        row[f"ltpa_{metric}"] = float(ltpa_metrics[metric])
        row[f"oracle_pair_{metric}"] = float(oracle_pair_metrics[metric])
        row[f"neighbor_{metric}"] = (
            float(neighbor_metrics[metric]) if neighbor_metrics is not None else None
        )
        row[f"delta_{metric}"] = float(ltpa_metrics[metric] - top1_metrics[metric])
    row["NSS_regret"] = float(oracle_single_metrics["NSS"] - top1_metrics["NSS"])
    row["SIM_regret"] = float(oracle_single_metrics["SIM"] - top1_metrics["SIM"])
    row["KLD_regret"] = float(top1_metrics["KLD"] - oracle_single_metrics["KLD"])
    return row


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _correlation(x: np.ndarray, y: np.ndarray, kind: str) -> float | None:
    if x.size < 2 or float(x.std()) == 0 or float(y.std()) == 0:
        return None
    result = pearsonr(x, y) if kind == "pearson" else spearmanr(x, y)
    value = float(result.statistic)
    return value if math.isfinite(value) else None


def summarize_token_rescue(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize explicit rescue denominators while retaining every case."""

    if not rows:
        raise ValueError("cannot summarize empty token rescue rows")
    misses = [row for row in rows if not bool(row["oracle_hit"])]
    included_misses = [row for row in misses if bool(row["oracle_included"])]
    rescues = [row for row in misses if bool(row["successful_rescue"])]
    contains_top1 = [row for row in rows if bool(row["ltpa_contains_top1"])]
    better = [row for row in contains_top1 if bool(row["neighbor_better_than_top1"])]
    miss_contains = [row for row in misses if bool(row["ltpa_contains_top1"])]
    miss_better = [
        row for row in miss_contains if bool(row["neighbor_better_than_top1"])
    ]
    regrets = np.asarray([float(row["NSS_regret"]) for row in rows], dtype=np.float64)
    gains = np.asarray([float(row["delta_NSS"]) for row in rows], dtype=np.float64)
    summary: dict[str, Any] = {
        "num_samples": len(rows),
        "num_zero_ground_truths": sum(
            bool(row.get("zero_ground_truth", False)) for row in rows
        ),
        "num_oracle_hits": len(rows) - len(misses),
        "num_misselection_cases": len(misses),
        "oracle_hit_rate": _rate(len(rows) - len(misses), len(rows)),
        "oracle_miss_rate": _rate(len(misses), len(rows)),
        "num_oracle_included_all": sum(bool(row["oracle_included"]) for row in rows),
        "oracle_inclusion_rate_all": _rate(
            sum(bool(row["oracle_included"]) for row in rows), len(rows)
        ),
        "num_oracle_included_on_misselection": len(included_misses),
        "oracle_inclusion_rate_on_misselection": _rate(
            len(included_misses), len(misses)
        ),
        "num_ltpa_contains_top1": len(contains_top1),
        "ltpa_contains_top1_rate": _rate(len(contains_top1), len(rows)),
        "num_better_token_inclusions": len(better),
        "better_token_inclusion_rate": _rate(len(better), len(contains_top1)),
        "num_better_token_inclusions_on_misselection": len(miss_better),
        "better_token_inclusion_rate_on_misselection": _rate(
            len(miss_better), len(miss_contains)
        ),
        "num_successful_rescues": len(rescues),
        "num_failed_rescues": len(misses) - len(rescues),
        "token_rescue_rate": _rate(len(rescues), len(misses)),
        "conditional_rescue_rate": _rate(len(rescues), len(included_misses)),
        "mean_NSS_regret": float(regrets.mean()),
        "regret_gain_pearson": _correlation(regrets, gains, "pearson"),
        "regret_gain_spearman": _correlation(regrets, gains, "spearman"),
    }
    for prefix in ("top1", "oracle_single", "ltpa", "oracle_pair"):
        summary[f"mean_{prefix}_NSS"] = float(
            np.mean([float(row[f"{prefix}_NSS"]) for row in rows])
        )
    summary["single_selection_gap"] = (
        summary["mean_oracle_single_NSS"] - summary["mean_top1_NSS"]
    )
    summary["pair_selection_gap"] = (
        summary["mean_oracle_pair_NSS"] - summary["mean_ltpa_NSS"]
    )
    summary["representation_gain"] = (
        summary["mean_oracle_pair_NSS"] - summary["mean_oracle_single_NSS"]
    )
    return summary


def _subset_summary(name: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    misses = [row for row in rows if not bool(row["oracle_hit"])]
    included = [row for row in misses if bool(row["oracle_included"])]
    rescued = [row for row in misses if bool(row["successful_rescue"])]
    contains = [row for row in rows if bool(row["ltpa_contains_top1"])]
    better = [row for row in contains if bool(row["neighbor_better_than_top1"])]
    top1_mean = float(np.mean([float(row["top1_NSS"]) for row in rows]))
    ltpa_mean = float(np.mean([float(row["ltpa_NSS"]) for row in rows]))
    return {
        "subset": name,
        "N": len(rows),
        "tokag_NSS": top1_mean,
        "ltpa_NSS": ltpa_mean,
        "delta_NSS": ltpa_mean - top1_mean,
        "oracle_inclusion_rate": _rate(len(included), len(misses)),
        "better_token_inclusion_rate": _rate(len(better), len(contains)),
        "token_rescue_rate": _rate(len(rescued), len(misses)),
    }


def high_regret_summaries(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize all, top-50, top-20%, and top-10% NSS-regret subsets."""

    if not rows:
        raise ValueError("cannot analyze empty high-regret rows")
    ranked = sorted(rows, key=lambda row: float(row["NSS_regret"]), reverse=True)
    count = len(ranked)
    selections = (
        ("all", count),
        ("top_50", min(50, count)),
        ("top_20_percent", max(1, math.ceil(count * 0.20))),
        ("top_10_percent", max(1, math.ceil(count * 0.10))),
    )
    return [_subset_summary(name, ranked[:size]) for name, size in selections]
