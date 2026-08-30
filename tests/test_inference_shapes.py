import numpy as np
import pytest
import torch

from tokag.inference import (
    AttentionExtractionError,
    aggregate_output_token_attention,
    find_visual_token_range,
    format_user_prompt,
)


def test_visual_token_range_excludes_start_and_end_markers():
    token_ids = [7, 99, 11, 12, 13, 14, 100, 8, 21, 22]

    start, end = find_visual_token_range(token_ids, 99, 100)

    assert (start, end) == (2, 6)
    assert token_ids[start:end] == [11, 12, 13, 14]


@pytest.mark.parametrize(
    "token_ids",
    [
        [7, 11, 12, 100],
        [7, 99, 11, 12],
        [99, 11, 99, 12, 100],
        [99, 11, 100, 12, 100],
    ],
)
def test_visual_token_range_rejects_missing_or_ambiguous_markers(token_ids):
    with pytest.raises(AttentionExtractionError, match="vision markers"):
        find_visual_token_range(token_ids, 99, 100)


def test_attention_aggregation_sums_every_layer_and_head_for_output_tokens():
    token_ids = [7, 99, 11, 12, 13, 14, 100, 8, 21, 22]
    layer_1 = torch.zeros((1, 2, 10, 10), dtype=torch.float32)
    layer_2 = torch.zeros((1, 2, 10, 10), dtype=torch.float32)
    layer_1[0, 0, 8, 2:6] = torch.tensor([1, 2, 3, 4])
    layer_1[0, 1, 8, 2:6] = torch.tensor([10, 20, 30, 40])
    layer_2[0, 0, 8, 2:6] = torch.tensor([100, 200, 300, 400])
    layer_1[0, :, 9, 2:6] = 1
    layer_2[0, :, 9, 2:6] = 1

    maps = aggregate_output_token_attention(
        attentions=(layer_1, layer_2),
        token_ids=token_ids,
        input_length=8,
        vision_start_id=99,
        vision_end_id=100,
        image_grid_thw=(1, 4, 4),
        spatial_merge_size=2,
    )
    assert maps.shape == (2, 2, 2)
    np.testing.assert_array_equal(
        maps[0], np.array([[111, 222], [333, 444]], dtype=np.float32)
    )
    np.testing.assert_array_equal(maps[1], np.full((2, 2), 4, dtype=np.float32))


def test_attention_aggregation_rejects_grid_visual_token_mismatch():
    token_ids = [99, 11, 12, 13, 14, 100, 21]
    attention = torch.zeros((1, 1, 7, 7), dtype=torch.float32)

    with pytest.raises(AttentionExtractionError, match="visual token count"):
        aggregate_output_token_attention(
            attentions=(attention,),
            token_ids=token_ids,
            input_length=6,
            vision_start_id=99,
            vision_end_id=100,
            image_grid_thw=(1, 6, 4),
            spatial_merge_size=2,
        )


def test_attention_aggregation_rejects_runs_without_output_tokens():
    token_ids = [99, 11, 12, 13, 14, 100]
    attention = torch.zeros((1, 1, 6, 6), dtype=torch.float32)

    with pytest.raises(AttentionExtractionError, match="no generated output tokens"):
        aggregate_output_token_attention(
            attentions=(attention,),
            token_ids=token_ids,
            input_length=6,
            vision_start_id=99,
            vision_end_id=100,
            image_grid_thw=(1, 4, 4),
            spatial_merge_size=2,
        )


def test_user_prompt_matches_upstream_and_only_humanizes_object_underscores():
    prompt = format_user_prompt(action="sit_on", object_name="dining_chair")

    assert prompt == (
        "When people perform sit_on with dining chair, which part of the dining "
        "chair is used for 'sit_on'? answer in one sentence."
    )
