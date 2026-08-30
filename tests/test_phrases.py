import numpy as np


def test_phrase_candidates_map_character_spans_back_to_contiguous_qwen_tokens():
    from tokag.phrases import extract_phrase_candidates

    candidates = extract_phrase_candidates(
        ("The", " sharp", " blade", " of", " the", " knife", " is", " used", ".", "<|im_end|>")
    )

    assert [(candidate.text, candidate.indices) for candidate in candidates] == [
        ("The sharp blade", (0, 1, 2)),
        ("the knife", (4, 5)),
    ]


def test_pats_selects_highest_scoring_phrase_and_means_its_maps():
    from tokag.phrases import select_pats

    token_maps = np.array([0.0, 2.0, 50.0, 8.0, 12.0, 1.0], dtype=np.float32).reshape(
        6, 1, 1
    )
    scores = np.array([2.0, 4.0, 100.0, 8.0, 12.0, 1.0], dtype=np.float32)
    token_texts = ("The", " blade", " of", " the", " knife", ".")

    result = select_pats(token_maps, scores, token_texts)

    assert result.phrase == "the knife"
    assert result.selection.indices == (3, 4)
    np.testing.assert_allclose(result.selection.map, np.array([[10.0]], dtype=np.float32))
    assert result.fallback is False


def test_pats_falls_back_to_tokag_top1_when_no_phrase_is_found():
    from tokag.phrases import select_pats

    token_maps = np.array([1.0, 9.0], dtype=np.float32).reshape(2, 1, 1)
    scores = np.array([5.0, 1.0], dtype=np.float32)

    result = select_pats(token_maps, scores, ("Handle", "."))

    assert result.phrase == "Handle"
    assert result.selection.indices == (0,)
    np.testing.assert_array_equal(result.selection.map, token_maps[0])
    assert result.fallback is True
