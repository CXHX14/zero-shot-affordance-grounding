import os

import numpy as np
import pytest

from tokag.cache import (
    AttentionRecord,
    CacheValidationError,
    load_record,
    record_is_reusable,
    save_record_atomic,
)


def _record(fingerprint: str = "a" * 64) -> AttentionRecord:
    token_maps = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 2.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    return AttentionRecord(
        sample_id="cut_with/knife/knife_001.jpg",
        fingerprint=fingerprint,
        token_maps=token_maps,
        object_probability=np.array([[0.9, 0.8], [0.1, 0.0]], dtype=np.float32),
        object_mask=np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32),
        token_ids=np.array([101, 102], dtype=np.int64),
        token_texts=("blade", "."),
        token_scores=np.array([1.0, 2.0], dtype=np.float32),
        generated_sentence="The blade is used for cutting.",
        metadata={"grid": [2, 2], "inference_seconds": 1.25},
    )


def test_cache_round_trip_preserves_arrays_and_interpretability_metadata(tmp_path):
    path = tmp_path / "cache" / "sample.npz"
    original = _record()

    save_record_atomic(original, path)
    restored = load_record(path, expected_fingerprint=original.fingerprint)

    assert restored.sample_id == original.sample_id
    assert restored.fingerprint == original.fingerprint
    assert restored.token_texts == ("blade", ".")
    assert restored.generated_sentence == original.generated_sentence
    assert restored.metadata == original.metadata
    np.testing.assert_array_equal(restored.token_maps, original.token_maps)
    np.testing.assert_array_equal(restored.object_probability, original.object_probability)
    np.testing.assert_array_equal(restored.object_mask, original.object_mask)
    np.testing.assert_array_equal(restored.token_ids, original.token_ids)
    np.testing.assert_array_equal(restored.token_scores, original.token_scores)


def test_cache_save_uses_atomic_replace_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "sample.npz"
    real_replace = os.replace
    replace_observations = []

    def observe_replace(source, destination):
        source_path = type(path)(source)
        destination_path = type(path)(destination)
        replace_observations.append((source_path, destination_path))
        assert source_path.exists()
        assert not destination_path.exists()
        real_replace(source_path, destination_path)

    monkeypatch.setattr("tokag.cache.os.replace", observe_replace)

    save_record_atomic(_record(), path)

    assert path.is_file()
    assert len(replace_observations) == 1
    assert replace_observations[0][1] == path
    assert list(tmp_path.glob("*.tmp")) == []


def test_cache_rejects_fingerprint_mismatch(tmp_path):
    path = tmp_path / "sample.npz"
    save_record_atomic(_record(fingerprint="a" * 64), path)

    with pytest.raises(CacheValidationError, match="fingerprint mismatch"):
        load_record(path, expected_fingerprint="b" * 64)
    assert record_is_reusable(path, "b" * 64) is False


def test_cache_rejects_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.npz"
    path.write_bytes(b"not a valid npz")

    with pytest.raises(CacheValidationError, match="cannot load cache"):
        load_record(path, expected_fingerprint="a" * 64)
    assert record_is_reusable(path, "a" * 64) is False


def test_attention_record_rejects_scores_that_do_not_match_maps_and_mask():
    record = _record()
    record.token_scores[0] = 999.0

    with pytest.raises(CacheValidationError, match="token_scores"):
        record.validate()


def test_attention_record_accepts_empty_object_mask_with_zero_scores():
    record = _record()
    record.object_mask[:] = 0
    record.token_scores[:] = 0

    record.validate()
