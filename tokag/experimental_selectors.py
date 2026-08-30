"""Small cache-only selector variants for exploratory follow-up experiments."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .heatmaps import Selection, select_token_map
from .phrases import select_pats


def _normalized_weights(weights: Sequence[float]) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float32)
    if array.ndim != 1 or array.size < 2:
        raise ValueError("weights must describe a span of at least 2 tokens")
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError("weights must be finite and non-negative")
    if not np.isclose(float(array.sum()), 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("weights must sum to 1")
    return array


def select_weighted_adjacent(
    token_maps: np.ndarray,
    scores: np.ndarray,
    weights: Sequence[float],
) -> Selection:
    """Select the highest-scoring fixed weighted contiguous window."""

    select_token_map(token_maps, scores, "spatial_top1")
    maps = np.asarray(token_maps, dtype=np.float32)
    token_scores = np.asarray(scores, dtype=np.float32)
    span_weights = _normalized_weights(weights)
    span_length = int(span_weights.size)
    if maps.shape[0] < span_length:
        raise ValueError(f"weighted span requires at least {span_length} output tokens")
    candidate_scores = np.asarray(
        [
            np.dot(token_scores[start : start + span_length], span_weights)
            for start in range(maps.shape[0] - span_length + 1)
        ],
        dtype=np.float32,
    )
    start = int(np.argmax(candidate_scores))
    indices = tuple(range(start, start + span_length))
    selected_map = np.tensordot(
        span_weights, maps[np.asarray(indices)], axes=(0, 0)
    ).astype(np.float32)
    return Selection(
        map=selected_map,
        indices=indices,
        scores=tuple(float(token_scores[index]) for index in indices),
    )


def select_top1_neighbor(
    token_maps: np.ndarray,
    scores: np.ndarray,
    top1_weight: float,
) -> Selection:
    """Blend TokAG Top-1 with its stronger immediate neighbor."""

    if not 0 <= top1_weight <= 1:
        raise ValueError("top1_weight must be in [0, 1]")
    top1 = select_token_map(token_maps, scores, "spatial_top1")
    maps = np.asarray(token_maps, dtype=np.float32)
    token_scores = np.asarray(scores, dtype=np.float32)
    top1_index = top1.indices[0]
    neighbors = [
        index
        for index in (top1_index - 1, top1_index + 1)
        if 0 <= index < maps.shape[0]
    ]
    if not neighbors:
        return top1
    neighbor = max(neighbors, key=lambda index: float(token_scores[index]))
    selected_map = (
        top1_weight * maps[top1_index] + (1.0 - top1_weight) * maps[neighbor]
    ).astype(np.float32)
    indices = tuple(sorted((top1_index, neighbor)))
    return Selection(
        map=selected_map,
        indices=indices,
        scores=tuple(float(token_scores[index]) for index in indices),
    )


def select_adjacent2_top1_aware(
    token_maps: np.ndarray,
    scores: np.ndarray,
    top1_weight: float,
) -> Selection:
    """Reweight Top-1 inside the Adjacent-2 mean-selected pair when present."""

    if not 0.5 <= top1_weight <= 1:
        raise ValueError("top1_weight must be in [0.5, 1]")
    adjacent2 = select_token_map(token_maps, scores, "adjacent2")
    top1 = select_token_map(token_maps, scores, "spatial_top1")
    top1_index = top1.indices[0]
    if top1_index not in adjacent2.indices:
        return adjacent2
    neighbor = next(index for index in adjacent2.indices if index != top1_index)
    maps = np.asarray(token_maps, dtype=np.float32)
    selected_map = (
        top1_weight * maps[top1_index] + (1.0 - top1_weight) * maps[neighbor]
    ).astype(np.float32)
    token_scores = np.asarray(scores, dtype=np.float32)
    return Selection(
        map=selected_map,
        indices=adjacent2.indices,
        scores=tuple(float(token_scores[index]) for index in adjacent2.indices),
    )


def select_adjacent2_pats_blend(
    token_maps: np.ndarray,
    scores: np.ndarray,
    token_texts: Sequence[str],
    adjacent2_weight: float,
) -> Selection:
    """Blend the independently selected Adjacent-2 and PATS heatmaps."""

    if not 0 <= adjacent2_weight <= 1:
        raise ValueError("adjacent2_weight must be in [0, 1]")
    adjacent2 = select_token_map(token_maps, scores, "adjacent2")
    pats = select_pats(token_maps, scores, token_texts).selection
    selected_map = (
        adjacent2_weight * adjacent2.map + (1.0 - adjacent2_weight) * pats.map
    ).astype(np.float32)
    indices = tuple(dict.fromkeys((*adjacent2.indices, *pats.indices)))
    token_scores = np.asarray(scores, dtype=np.float32)
    return Selection(
        map=selected_map,
        indices=indices,
        scores=tuple(float(token_scores[index]) for index in indices),
    )


def experimental_selections(
    token_maps: np.ndarray,
    scores: np.ndarray,
    token_texts: Sequence[str],
) -> dict[str, Selection]:
    """Return the deliberately small cache-only exploratory selector sweep."""

    selections = {
        "adj2_w51_49": select_weighted_adjacent(token_maps, scores, (0.51, 0.49)),
        "adj2_w52_48": select_weighted_adjacent(token_maps, scores, (0.52, 0.48)),
        "adj2_w53_47": select_weighted_adjacent(token_maps, scores, (0.53, 0.47)),
        "adj2_w54_46": select_weighted_adjacent(token_maps, scores, (0.54, 0.46)),
        "adj2_w40_60": select_weighted_adjacent(token_maps, scores, (0.40, 0.60)),
        "adj2_w45_55": select_weighted_adjacent(token_maps, scores, (0.45, 0.55)),
        "adj2_w55_45": select_weighted_adjacent(token_maps, scores, (0.55, 0.45)),
        "adj2_w60_40": select_weighted_adjacent(token_maps, scores, (0.60, 0.40)),
        "top1_neighbor_w55": select_top1_neighbor(token_maps, scores, 0.55),
        "top1_neighbor_w65": select_top1_neighbor(token_maps, scores, 0.65),
        "top1_neighbor_w75": select_top1_neighbor(token_maps, scores, 0.75),
        "adj2_top1_w51": select_adjacent2_top1_aware(token_maps, scores, 0.51),
        "adj2_top1_w52": select_adjacent2_top1_aware(token_maps, scores, 0.52),
        "adj2_top1_w53": select_adjacent2_top1_aware(token_maps, scores, 0.53),
        "adj2_top1_w54": select_adjacent2_top1_aware(token_maps, scores, 0.54),
        "adj2_top1_w55": select_adjacent2_top1_aware(token_maps, scores, 0.55),
        "adj2_pats_blend_w25": select_adjacent2_pats_blend(
            token_maps, scores, token_texts, 0.25
        ),
        "adj2_pats_blend_w50": select_adjacent2_pats_blend(
            token_maps, scores, token_texts, 0.50
        ),
        "adj2_pats_blend_w75": select_adjacent2_pats_blend(
            token_maps, scores, token_texts, 0.75
        ),
    }
    token_count = int(np.asarray(token_maps).shape[0])
    if token_count >= 4:
        selections["adjacent4"] = select_weighted_adjacent(
            token_maps, scores, (0.25,) * 4
        )
    if token_count >= 5:
        selections["adjacent5"] = select_weighted_adjacent(
            token_maps, scores, (0.20,) * 5
        )
    return selections
