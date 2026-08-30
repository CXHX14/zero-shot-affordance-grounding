import numpy as np


def test_weighted_adjacent_uses_same_weights_for_window_score_and_map():
    from tokag.experimental_selectors import select_weighted_adjacent

    maps = np.array([0.0, 4.0, 10.0], dtype=np.float32).reshape(3, 1, 1)
    scores = np.array([10.0, 0.0, 8.0], dtype=np.float32)

    selection = select_weighted_adjacent(maps, scores, (0.25, 0.75))

    assert selection.indices == (1, 2)
    np.testing.assert_allclose(selection.map, np.array([[8.5]], dtype=np.float32))


def test_top1_neighbor_anchors_global_top1_and_uses_better_adjacent_token():
    from tokag.experimental_selectors import select_top1_neighbor

    maps = np.array([1.0, 5.0, 9.0, 20.0], dtype=np.float32).reshape(4, 1, 1)
    scores = np.array([1.0, 10.0, 8.0, 9.0], dtype=np.float32)

    selection = select_top1_neighbor(maps, scores, top1_weight=0.75)

    assert selection.indices == (1, 2)
    np.testing.assert_allclose(selection.map, np.array([[6.0]], dtype=np.float32))


def test_adjacent2_top1_aware_weights_top1_only_inside_selected_pair():
    from tokag.experimental_selectors import select_adjacent2_top1_aware

    maps = np.array([1.0, 5.0, 9.0], dtype=np.float32).reshape(3, 1, 1)
    scores = np.array([1.0, 8.0, 10.0], dtype=np.float32)

    selection = select_adjacent2_top1_aware(maps, scores, top1_weight=0.75)

    assert selection.indices == (1, 2)
    np.testing.assert_allclose(selection.map, np.array([[8.0]], dtype=np.float32))


def test_adjacent2_top1_aware_keeps_mean_when_global_top1_is_outside_pair():
    from tokag.experimental_selectors import select_adjacent2_top1_aware

    maps = np.array([100.0, 0.0, 4.0, 8.0], dtype=np.float32).reshape(4, 1, 1)
    scores = np.array([10.0, 0.0, 6.0, 6.0], dtype=np.float32)

    selection = select_adjacent2_top1_aware(maps, scores, top1_weight=0.75)

    assert selection.indices == (2, 3)
    np.testing.assert_allclose(selection.map, np.array([[6.0]], dtype=np.float32))


def test_adjacent2_pats_blend_combines_independently_selected_maps():
    from tokag.experimental_selectors import select_adjacent2_pats_blend

    maps = np.array([0.0, 4.0, 50.0, 8.0, 12.0, 1.0], dtype=np.float32).reshape(
        6, 1, 1
    )
    scores = np.array([2.0, 4.0, 100.0, 8.0, 12.0, 1.0], dtype=np.float32)

    selection = select_adjacent2_pats_blend(
        maps,
        scores,
        ("The", " blade", " of", " the", " knife", "."),
        adjacent2_weight=0.5,
    )

    # Adjacent-2 selects (2,3) -> 29; PATS selects (3,4) -> 10.
    np.testing.assert_allclose(selection.map, np.array([[19.5]], dtype=np.float32))
    assert selection.indices == (2, 3, 4)


def test_experimental_sweep_is_small_and_all_maps_keep_spatial_shape():
    from tokag.experimental_selectors import experimental_selections

    maps = np.arange(8 * 2 * 3, dtype=np.float32).reshape(8, 2, 3)
    scores = np.arange(8, dtype=np.float32)
    token_texts = ("The", " sharp", " blade", " of", " the", " tool", " is", ".")

    selections = experimental_selections(maps, scores, token_texts)

    assert set(selections) == {
        "adj2_w51_49", "adj2_w52_48", "adj2_w53_47", "adj2_w54_46",
        "adj2_w40_60", "adj2_w45_55", "adj2_w55_45", "adj2_w60_40",
        "top1_neighbor_w55", "top1_neighbor_w65", "top1_neighbor_w75",
        "adj2_top1_w51", "adj2_top1_w52", "adj2_top1_w53", "adj2_top1_w54",
        "adj2_top1_w55",
        "adj2_pats_blend_w25", "adj2_pats_blend_w50", "adj2_pats_blend_w75",
        "adjacent4", "adjacent5",
    }
    assert all(selection.map.shape == (2, 3) for selection in selections.values())


def test_experimental_sweep_omits_only_windows_longer_than_short_generation():
    from tokag.experimental_selectors import experimental_selections

    maps = np.arange(3, dtype=np.float32).reshape(3, 1, 1)
    selections = experimental_selections(
        maps, np.arange(3, dtype=np.float32), ("Handle", " only", ".")
    )

    assert "adjacent4" not in selections
    assert "adjacent5" not in selections
    assert len(selections) == 19
