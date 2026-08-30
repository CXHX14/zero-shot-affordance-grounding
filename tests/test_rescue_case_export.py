import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from tokag.cache import AttentionRecord
from tokag.configuration import ExperimentConfig

spec = importlib.util.spec_from_file_location(
    "export_rescue_cases", Path(__file__).resolve().parents[1] / "scripts/export_rescue_cases.py"
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def fixture():
    record = AttentionRecord(
        sample_id="hold/cup/example.jpg", fingerprint="a" * 64,
        token_maps=np.array([[[1, 4], [0, 0]], [[1, 0], [0, 0]], [[0, 0], [0, 1]]], dtype=np.float32),
        object_probability=np.ones((2, 2), dtype=np.float32),
        object_mask=np.ones((2, 2), dtype=np.float32),
        token_ids=np.array([1, 2, 3]), token_texts=("The", "rim", "."),
        token_scores=np.array([5, 1, 1], dtype=np.float32),
        generated_sentence="The rim.", metadata={},
    )
    config = ExperimentConfig(dataset_root="unused", diagnostic=True, postprocess_power=1.0, gaussian_blur_ratio=0.0)
    row = {
        "top1_index": "0", "oracle_single_index": "1", "ltpa_indices": "[0, 1]",
        "top1_KLD": math.log(5), "top1_SIM": 0.2, "top1_NSS": -math.sqrt(3 / 172),
        "oracle_single_KLD": 0, "oracle_single_SIM": 1, "oracle_single_NSS": 1.5,
        "ltpa_KLD": math.log(3), "ltpa_SIM": 1 / 3, "ltpa_NSS": math.sqrt(3 / 44),
    }
    return record, np.array([[1, 0], [0, 0]], dtype=np.float32), config, row


def test_case_maps_match_hand_checked_heatmaps_and_metrics():
    maps = exporter.case_maps(*fixture())
    np.testing.assert_array_equal(maps["top1"], [[0.25, 1], [0, 0]])
    np.testing.assert_array_equal(maps["oracle_single"], [[1, 0], [0, 0]])
    np.testing.assert_array_equal(maps["ltpa"], [[0.5, 1], [0, 0]])


def test_case_export_rejects_wrong_saved_metric():
    record, gt, config, row = fixture()
    row["ltpa_NSS"] = 999
    with pytest.raises(ValueError, match="ltpa NSS"):
        exporter.case_maps(record, gt, config, row)
