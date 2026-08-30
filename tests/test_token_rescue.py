import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tokag.cache import AttentionRecord
from tokag.configuration import ExperimentConfig
from tokag.heatmaps import score_tokens
from tokag.token_rescue import (
    evaluate_token_rescue_record,
    high_regret_summaries,
    summarize_token_rescue,
)


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_token_rescue.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("analyze_token_rescue", SCRIPT_PATH)
SCRIPT = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(SCRIPT)


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_root="unused",
        diagnostic=True,
        gaussian_blur_ratio=0.0,
    )


def _record() -> AttentionRecord:
    maps = np.asarray(
        [
            [[1.0, 4.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
        ],
        dtype=np.float32,
    )
    mask = np.ones((2, 2), dtype=np.float32)
    return AttentionRecord(
        sample_id="hold/cup/cup_001.jpg",
        fingerprint="a" * 64,
        token_maps=maps,
        object_probability=np.ones((2, 2), dtype=np.float32),
        object_mask=mask,
        token_ids=np.asarray([10, 11, 12]),
        token_texts=("same", "same", "other"),
        token_scores=score_tokens(maps, mask),
        generated_sentence="same same other",
        metadata={},
    )


def test_oracle_uses_gt_nss_and_rescue_compares_token_indices():
    gt = np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)

    row = evaluate_token_rescue_record(_record(), gt, _config())

    assert row["top1_index"] == 0
    assert row["oracle_single_index"] == 1
    assert row["top1_token"] == row["oracle_single_token"] == "same"
    assert row["oracle_hit"] is False
    assert row["ltpa_indices"] == (0, 1)
    assert row["oracle_included"] is True
    assert row["neighbor_index"] == 1
    assert row["neighbor_better_than_top1"] is True
    assert row["neighbor_is_oracle"] is True
    assert row["ltpa_NSS"] > row["top1_NSS"]
    assert row["successful_rescue"] is True
    assert row["oracle_pair_NSS"] >= row["ltpa_NSS"]


def test_rescue_summary_keeps_failed_cases_and_uses_explicit_denominators():
    rescued = {
        **evaluate_token_rescue_record(
            _record(), np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32), _config()
        ),
        "sample_id": "rescued",
    }
    failed = {
        **rescued,
        "sample_id": "failed",
        "oracle_included": False,
        "successful_rescue": False,
        "neighbor_better_than_top1": False,
        "neighbor_is_oracle": False,
        "ltpa_NSS": rescued["top1_NSS"] - 0.1,
        "delta_NSS": -0.1,
    }

    summary = summarize_token_rescue([rescued, failed])

    assert summary["num_samples"] == 2
    assert summary["num_misselection_cases"] == 2
    assert summary["num_oracle_included_on_misselection"] == 1
    assert summary["num_successful_rescues"] == 1
    assert summary["token_rescue_rate"] == pytest.approx(0.5)
    assert summary["conditional_rescue_rate"] == pytest.approx(1.0)
    assert summary["num_failed_rescues"] == 1


def test_high_regret_subsets_are_ranked_without_dropping_rows():
    rows = []
    for index in range(10):
        rows.append(
            {
                "sample_id": str(index),
                "top1_NSS": 1.0,
                "ltpa_NSS": 1.0 + index / 10,
                "oracle_single_NSS": 1.0 + index,
                "oracle_pair_NSS": 1.5 + index,
                "NSS_regret": float(index),
                "delta_NSS": index / 10,
                "oracle_hit": index == 0,
                "oracle_included": index >= 5,
                "successful_rescue": index >= 5,
                "ltpa_contains_top1": True,
                "neighbor_better_than_top1": index >= 5,
            }
        )

    summaries = high_regret_summaries(rows)

    assert [row["subset"] for row in summaries] == [
        "all",
        "top_50",
        "top_20_percent",
        "top_10_percent",
    ]
    assert [row["N"] for row in summaries] == [10, 10, 2, 1]
    assert summaries[-1]["tokag_NSS"] == pytest.approx(1.0)
    assert summaries[-1]["ltpa_NSS"] == pytest.approx(1.9)


def test_token_rescue_cli_accepts_runtime_dataset_root_override(tmp_path):
    args = SCRIPT.build_parser().parse_args(
        [
            "--config",
            "config.json",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--cache-dir",
            "cache",
            "--output-dir",
            "output",
        ]
    )

    assert args.dataset_root == tmp_path / "dataset"


def test_token_rescue_accepts_and_reports_official_all_zero_gt():
    row = evaluate_token_rescue_record(
        _record(), np.zeros((2, 2), dtype=np.float32), _config()
    )

    assert row["zero_ground_truth"] is True
    for prefix in ("top1", "ltpa", "oracle_single", "oracle_pair"):
        assert row[f"{prefix}_KLD"] == 0.0
        assert row[f"{prefix}_SIM"] == 0.0
        assert row[f"{prefix}_NSS"] == 0.0
    assert summarize_token_rescue([row])["num_zero_ground_truths"] == 1


def test_token_rescue_image_loader_accepts_finite_all_zero_gt(tmp_path):
    path = tmp_path / "zero.png"
    from PIL import Image

    Image.fromarray(np.zeros((3, 4), dtype=np.uint8)).save(path)

    np.testing.assert_array_equal(
        SCRIPT._load_gt(path), np.zeros((3, 4), dtype=np.float32)
    )
