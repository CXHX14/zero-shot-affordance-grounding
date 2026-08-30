"""Fair evaluation for cache-only exploratory token selectors."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .cache import AttentionRecord
from .configuration import ExperimentConfig
from .experimental_selectors import experimental_selections
from .heatmaps import Selection, calculate_metrics, postprocess_heatmap


@dataclass(frozen=True)
class ExperimentalResult:
    selection: Selection
    heatmap: np.ndarray
    metrics: dict[str, float]
    runtime_seconds: float


def evaluate_experimental_record(
    record: AttentionRecord,
    gt_map: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, ExperimentalResult]:
    """Evaluate all exploratory selectors with the official shared processing."""

    record.validate()
    config.validate()
    gt = np.asarray(gt_map, dtype=np.float32)
    if gt.ndim != 2:
        raise ValueError("ground truth must be a 2D map")
    if config.refinement_mode == "clipseg_probability_official":
        refinement = record.object_probability
    elif config.refinement_mode == "clipseg_binary_paper":
        refinement = record.object_mask
    else:
        raise ValueError(f"unknown refinement mode: {config.refinement_mode}")
    selections = experimental_selections(
        record.token_maps, record.token_scores, record.token_texts
    )
    results: dict[str, ExperimentalResult] = {}
    for name, selection in selections.items():
        started = time.perf_counter()
        heatmap = postprocess_heatmap(
            selection.map,
            refinement_map=refinement,
            output_size=(int(gt.shape[1]), int(gt.shape[0])),
            power=config.postprocess_power,
            blur_ratio=config.gaussian_blur_ratio,
        )
        metrics = calculate_metrics(heatmap, gt)
        results[name] = ExperimentalResult(
            selection=selection,
            heatmap=heatmap,
            metrics=metrics,
            runtime_seconds=time.perf_counter() - started,
        )
    return results
