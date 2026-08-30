"""Pure token-selection, heatmap post-processing, and metric functions."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Selection:
    """A token-selection result derived from precomputed token maps."""

    map: np.ndarray
    indices: tuple[int, ...]
    scores: tuple[float, ...]


def _as_finite_array(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def score_tokens(token_maps: np.ndarray, object_mask: np.ndarray) -> np.ndarray:
    """Sum each output token's attention activation inside the object mask."""

    maps = _as_finite_array(token_maps, "token_maps")
    mask = _as_finite_array(object_mask, "object_mask")
    if maps.ndim != 3:
        raise ValueError("token_maps shape must be [tokens, height, width]")
    if maps.shape[0] == 0:
        raise ValueError("token_maps contains no output tokens")
    if mask.ndim != 2 or maps.shape[1:] != mask.shape:
        raise ValueError(
            f"object_mask shape {mask.shape} does not match token map shape {maps.shape[1:]}"
        )
    return np.sum(maps * mask[None, :, :], axis=(1, 2), dtype=np.float64).astype(
        np.float32
    )


def select_token_map(
    token_maps: np.ndarray,
    scores: np.ndarray,
    strategy: str,
    top_k: int = 5,
) -> Selection:
    """Select or aggregate output-token maps while preserving stable score ties."""

    maps = _as_finite_array(token_maps, "token_maps")
    token_scores = _as_finite_array(scores, "scores")
    if maps.ndim != 3 or maps.shape[0] == 0:
        raise ValueError("token_maps shape must contain output tokens as [N, H, W]")
    if token_scores.ndim != 1 or token_scores.shape[0] != maps.shape[0]:
        raise ValueError("scores shape must contain exactly one value per token map")

    if strategy == "first_token":
        indices = (0,)
    elif strategy == "average_tokens":
        indices = tuple(range(maps.shape[0]))
    elif strategy == "spatial_top1":
        indices = (int(np.argmax(token_scores)),)
    elif strategy == "top5_tokens":
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        ranking = np.argsort(-token_scores, kind="stable")
        indices = tuple(int(index) for index in ranking[: min(top_k, maps.shape[0])])
    elif strategy in {"adjacent2", "adjacent3"}:
        span_length = 2 if strategy == "adjacent2" else 3
        if maps.shape[0] < span_length:
            raise ValueError(
                f"{strategy} requires at least {span_length} output tokens"
            )
        candidate_scores = np.convolve(
            token_scores,
            np.full(span_length, 1.0 / span_length, dtype=np.float32),
            mode="valid",
        )
        start = int(np.argmax(candidate_scores))
        indices = tuple(range(start, start + span_length))
    else:
        raise ValueError(f"unknown token selection strategy: {strategy}")

    selected_map = maps[np.asarray(indices)].mean(axis=0, dtype=np.float64).astype(
        np.float32
    )
    selected_scores = tuple(float(token_scores[index]) for index in indices)
    return Selection(map=selected_map, indices=indices, scores=selected_scores)


def gaussian_parameters(
    width: int, height: int, blur_ratio: float = 0.05
) -> tuple[float, int]:
    """Return Supplement A.2's adaptive Gaussian sigma and odd kernel size."""

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if blur_ratio < 0:
        raise ValueError("blur_ratio must be non-negative")
    sigma = min(width, height) * blur_ratio
    kernel = 2 * math.floor(3 * sigma) + 1
    return float(sigma), int(kernel)


def _min_max_normalize(array: np.ndarray, name: str) -> np.ndarray:
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum - minimum <= 0:
        raise ValueError(f"{name} is constant and cannot be min-max normalized")
    return ((array - minimum) / (maximum - minimum)).astype(np.float32)


def postprocess_heatmap(
    heatmap: np.ndarray,
    refinement_map: np.ndarray | None,
    output_size: tuple[int, int],
    power: float = 0.75,
    blur_ratio: float = 0.05,
) -> np.ndarray:
    """Apply object refinement and the paper's scale/blur/normalization steps.

    ``output_size`` follows OpenCV convention: ``(width, height)``.
    """

    array = _as_finite_array(heatmap, "heatmap")
    if array.ndim != 2:
        raise ValueError("heatmap shape must be [height, width]")
    if np.any(array < 0):
        raise ValueError("heatmap must be non-negative")
    maximum = float(array.max())
    if maximum <= 0:
        raise ValueError("all-zero heatmap")
    if power <= 0:
        raise ValueError("power must be positive")

    processed = array / maximum
    if refinement_map is not None:
        refinement = _as_finite_array(refinement_map, "refinement_map")
        if refinement.shape != array.shape:
            raise ValueError("refinement_map shape must match heatmap shape")
        if np.any(refinement < 0):
            raise ValueError("refinement_map must be non-negative")
        processed = processed * refinement
        if float(processed.max()) <= 0:
            raise ValueError("refinement produced an all-zero heatmap")

    processed = np.power(processed, power).astype(np.float32)
    width, height = output_size
    if width <= 0 or height <= 0:
        raise ValueError("output_size must contain positive width and height")
    resized = cv2.resize(processed, (width, height), interpolation=cv2.INTER_LINEAR)
    sigma, kernel = gaussian_parameters(width, height, blur_ratio)
    if sigma > 0:
        resized = cv2.GaussianBlur(resized, (kernel, kernel), sigma)
    return _min_max_normalize(resized, "post-processed heatmap")


def calculate_metrics(pred_heatmap: np.ndarray, gt_map: np.ndarray) -> dict[str, float]:
    """Calculate the official repository's KLD, SIM, and NSS definitions."""

    pred = _as_finite_array(pred_heatmap, "prediction")
    gt = _as_finite_array(gt_map, "ground truth")
    if pred.shape != gt.shape:
        raise ValueError(f"prediction shape {pred.shape} does not match GT shape {gt.shape}")
    if pred.size < 2:
        raise ValueError("metrics require at least two spatial values")
    if np.any(pred < 0) or np.any(gt < 0):
        raise ValueError("prediction and ground truth must be non-negative")

    pred = pred.reshape(-1).astype(np.float64)
    gt = gt.reshape(-1).astype(np.float64)
    eps = 1e-10
    if float(pred.sum()) < eps:
        raise ValueError("all-zero prediction")
    if float(gt.sum()) < eps:
        return {"KLD": 0.0, "SIM": 0.0, "NSS": 0.0}

    pred_norm = pred / pred.sum()
    gt_norm = gt / gt.sum()
    kld = float(
        np.sum(
            np.clip(gt_norm, eps, None)
            * (
                np.log(np.clip(gt_norm, eps, None))
                - np.log(np.clip(pred_norm, eps, None))
            )
        )
    )
    sim = float(np.minimum(pred_norm, gt_norm).sum())

    pred_nss = pred / pred.max()
    gt_nss = (gt - gt.min()) / (gt.max() - gt.min() + eps)
    fixation_map = gt_nss >= 0.1
    standard_deviation = max(float(pred_nss.std(ddof=1)), eps)
    standardized = (pred_nss - pred_nss.mean()) / standard_deviation
    nss = float(standardized[fixation_map].mean())

    metrics = {"KLD": kld, "SIM": sim, "NSS": nss}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("metrics are not finite")
    return metrics
