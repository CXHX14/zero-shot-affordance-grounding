import math

import numpy as np
import pytest

from tokag.heatmaps import (
    calculate_metrics,
    gaussian_parameters,
    postprocess_heatmap,
    score_tokens,
    select_token_map,
)


def test_adjacent_strategies_select_best_contiguous_mean_map():
    token_maps = np.array([0.0, 4.0, 10.0, 100.0], dtype=np.float32).reshape(4, 1, 1)
    scores = np.array([1.0, 10.0, 8.0, 2.0], dtype=np.float32)

    adjacent2 = select_token_map(token_maps, scores, "adjacent2")
    adjacent3 = select_token_map(token_maps, scores, "adjacent3")

    assert adjacent2.indices == (1, 2)
    np.testing.assert_allclose(adjacent2.map, np.array([[7.0]], dtype=np.float32))
    assert adjacent3.indices == (1, 2, 3)
    np.testing.assert_allclose(adjacent3.map, np.array([[38.0]], dtype=np.float32))
    assert adjacent2.map.shape == token_maps[0].shape
    assert adjacent3.map.shape == token_maps[0].shape


def test_adjacent_strategy_rejects_records_shorter_than_span():
    with pytest.raises(ValueError, match="at least 3"):
        select_token_map(
            np.ones((2, 1, 1), dtype=np.float32),
            np.ones(2, dtype=np.float32),
            "adjacent3",
        )


def test_score_tokens_sums_only_attention_inside_object_mask():
    token_maps = np.array(
        [
            [[1.0, 0.0], [9.0, 0.0]],
            [[0.0, 2.0], [0.0, 8.0]],
            [[0.0, 0.0], [3.0, 0.0]],
        ],
        dtype=np.float32,
    )
    object_mask = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)

    scores = score_tokens(token_maps, object_mask)

    np.testing.assert_allclose(scores, np.array([1.0, 2.0, 0.0]))


def test_selection_strategies_change_only_the_selected_token_maps():
    token_maps = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 2.0], [0.0, 0.0]],
            [[0.0, 0.0], [3.0, 0.0]],
        ],
        dtype=np.float32,
    )
    scores = np.array([1.0, 2.0, 0.0], dtype=np.float32)

    first = select_token_map(token_maps, scores, "first_token")
    average = select_token_map(token_maps, scores, "average_tokens")
    top1 = select_token_map(token_maps, scores, "spatial_top1")
    top5 = select_token_map(token_maps, scores, "top5_tokens", top_k=5)

    assert first.indices == (0,)
    np.testing.assert_array_equal(first.map, token_maps[0])
    assert average.indices == (0, 1, 2)
    np.testing.assert_allclose(average.map, token_maps.mean(axis=0))
    assert top1.indices == (1,)
    np.testing.assert_array_equal(top1.map, token_maps[1])
    assert top5.indices == (1, 0, 2)
    np.testing.assert_allclose(top5.map, token_maps.mean(axis=0))


def test_top5_uses_five_highest_scores_and_averages_their_maps():
    token_maps = np.arange(6, dtype=np.float32).reshape(6, 1, 1)
    scores = np.arange(6, dtype=np.float32)

    selection = select_token_map(token_maps, scores, "top5_tokens")

    assert selection.indices == (5, 4, 3, 2, 1)
    np.testing.assert_allclose(selection.map, np.array([[3.0]], dtype=np.float32))


def test_top1_tie_breaking_keeps_the_earliest_output_token():
    token_maps = np.arange(3, dtype=np.float32).reshape(3, 1, 1)
    scores = np.array([2.0, 2.0, 1.0], dtype=np.float32)

    selection = select_token_map(token_maps, scores, "spatial_top1")

    assert selection.indices == (0,)


@pytest.mark.parametrize(
    ("width", "height", "expected_sigma", "expected_kernel"),
    [(1000, 500, 25.0, 151), (320, 480, 16.0, 97)],
)
def test_gaussian_parameters_follow_supplement_formula(
    width, height, expected_sigma, expected_kernel
):
    sigma, kernel = gaussian_parameters(width, height, blur_ratio=0.05)

    assert sigma == expected_sigma
    assert kernel == expected_kernel


def test_postprocess_applies_probability_refinement_and_fractional_power():
    heatmap = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    refinement = np.ones((2, 2), dtype=np.float32)

    result = postprocess_heatmap(
        heatmap,
        refinement_map=refinement,
        output_size=(2, 2),
        power=0.75,
        blur_ratio=0.0,
    )

    expected = np.array(
        [[0.0, 0.25**0.75], [0.5**0.75, 1.0]], dtype=np.float32
    )
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
    assert float(result.min()) == 0.0
    assert float(result.max()) == 1.0


def test_metrics_match_hand_checked_identical_maps():
    pred = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    gt = pred.copy()

    metrics = calculate_metrics(pred, gt)

    assert metrics["KLD"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["SIM"] == pytest.approx(1.0, abs=1e-7)
    assert metrics["NSS"] == pytest.approx(math.sqrt(3.0) / 2.0, rel=1e-6)
    assert all(math.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize(
    ("token_maps", "object_mask", "message"),
    [
        (np.zeros((0, 2, 2), dtype=np.float32), np.ones((2, 2)), "no output tokens"),
        (np.zeros((1, 2, 2), dtype=np.float32), np.ones((3, 3)), "shape"),
        (np.full((1, 2, 2), np.nan), np.ones((2, 2)), "finite"),
    ],
)
def test_score_tokens_rejects_invalid_inputs(token_maps, object_mask, message):
    with pytest.raises(ValueError, match=message):
        score_tokens(token_maps, object_mask)


def test_score_tokens_preserves_official_all_zero_tie_for_empty_mask():
    scores = score_tokens(np.ones((3, 2, 2)), np.zeros((2, 2)))

    np.testing.assert_array_equal(scores, np.zeros(3, dtype=np.float32))


def test_metrics_reject_all_zero_predictions_instead_of_reporting_best_kld():
    with pytest.raises(ValueError, match="all-zero prediction"):
        calculate_metrics(np.zeros((2, 2)), np.ones((2, 2)))


def test_metrics_preserve_official_all_zero_ground_truth_semantics():
    metrics = calculate_metrics(
        np.asarray([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
    )

    assert metrics == {"KLD": 0.0, "SIM": 0.0, "NSS": 0.0}
