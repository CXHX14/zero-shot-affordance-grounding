import json
import os
import subprocess

import numpy as np
import pytest
from PIL import Image

from tokag.cache import AttentionRecord, save_record_atomic
from tokag.configuration import ExperimentConfig, config_fingerprint
from tokag.evaluation import (
    EvaluationError,
    _fieldnames,
    _load_ground_truth,
    _result_row,
    evaluate_record,
    summarize_results,
    run_experiment,
    write_json_atomic,
    write_metrics_csv_atomic,
)
from tokag.heatmaps import postprocess_heatmap, select_token_map
from tokag.phrases import select_pats


def _record() -> AttentionRecord:
    maps = np.array(
        [
            [[0.5, 0.2], [0.1, 0.0]],
            [[0.0, 1.0], [0.4, 0.1]],
            [[0.1, 0.2], [1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    scores = (maps * mask[None]).sum(axis=(1, 2))
    return AttentionRecord(
        sample_id="cut_with/knife/knife_001.jpg",
        fingerprint="a" * 64,
        token_maps=maps,
        object_probability=np.array([[0.9, 0.7], [0.1, 0.0]], dtype=np.float32),
        object_mask=mask,
        token_ids=np.array([11, 12, 13], dtype=np.int64),
        token_texts=("The", " blade", "."),
        token_scores=scores.astype(np.float32),
        generated_sentence="The blade.",
        metadata={"inference_seconds": 2.0, "peak_vram_bytes": 1024},
    )


def _config(tmp_path) -> ExperimentConfig:
    return ExperimentConfig(
        dataset_root=str(tmp_path / "AGD20K"), output_dir=str(tmp_path / "results")
    )


def test_evaluation_changes_only_token_selection_and_shares_postprocessing(tmp_path):
    record = _record()
    gt = np.array(
        [[0.0, 1.0, 1.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    results = evaluate_record(record, gt, _config(tmp_path))

    assert [result.method for result in results] == [
        "average_tokens",
        "first_token",
        "top5_tokens",
        "spatial_top1",
        "adjacent2",
        "adjacent3",
        "pats",
    ]
    for result in results:
        if result.method == "pats":
            selection = select_pats(
                record.token_maps, record.token_scores, record.token_texts
            ).selection
        else:
            selection = select_token_map(
                record.token_maps, record.token_scores, result.method, top_k=5
            )
        expected = postprocess_heatmap(
            selection.map,
            refinement_map=record.object_probability,
            output_size=(3, 3),
            power=0.75,
            blur_ratio=0.05,
        )
        np.testing.assert_allclose(result.heatmap, expected)
        assert set(result.metrics) == {"KLD", "SIM", "NSS"}
    top1 = next(result for result in results if result.method == "spatial_top1")
    assert top1.selection.indices == (1,)
    pats = next(result for result in results if result.method == "pats")
    assert pats.label == "The blade"
    assert pats.fallback is False


def test_hico_formal_evaluation_emits_only_top1_and_ltpa(tmp_path):
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "HICO-IIF"),
        dataset_split="hico-iif",
        evaluation_methods=("spatial_top1", "adjacent2"),
    )
    gt = np.array(
        [[0.0, 1.0, 1.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    results = evaluate_record(_record(), gt, config)

    assert [result.method for result in results] == ["spatial_top1", "adjacent2"]


def test_evaluation_rejects_invalid_refinement_instead_of_emitting_zero_metrics(tmp_path):
    record = _record()
    record.object_probability[:] = 0
    gt = np.ones((3, 3), dtype=np.float32)

    with pytest.raises(EvaluationError, match="all-zero"):
        evaluate_record(record, gt, _config(tmp_path))


def test_summary_uses_only_valid_rows_and_reports_paper_differences(tmp_path):
    rows = [
        {
            "status": "valid",
            "average_tokens_KLD": 2.0,
            "average_tokens_SIM": 0.2,
            "average_tokens_NSS": 1.0,
            "spatial_top1_KLD": 1.2,
            "spatial_top1_SIM": 0.4,
            "spatial_top1_NSS": 1.5,
            "inference_seconds": 2.0,
            "peak_vram_bytes": 100,
        },
        {
            "status": "valid",
            "average_tokens_KLD": 4.0,
            "average_tokens_SIM": 0.4,
            "average_tokens_NSS": 2.0,
            "spatial_top1_KLD": 1.0,
            "spatial_top1_SIM": 0.5,
            "spatial_top1_NSS": 1.7,
            "inference_seconds": 3.0,
            "peak_vram_bytes": 120,
        },
    ]

    summary = summarize_results(
        rows, failure_count=1, config=_config(tmp_path), wall_seconds=9.0
    )

    assert summary["counts"] == {
        "total": 3,
        "valid": 2,
        "failed": 1,
        "zero_ground_truths": 0,
    }
    assert summary["methods"]["average_tokens"]["KLD"] == pytest.approx(3.0)
    assert summary["methods"]["spatial_top1"]["NSS"] == pytest.approx(1.6)
    assert summary["runtime"]["inference_seconds_total"] == pytest.approx(5.0)
    assert summary["runtime"]["seconds_per_image"] == pytest.approx(2.5)
    assert summary["runtime"]["fps"] == pytest.approx(0.4)
    assert summary["runtime"]["peak_vram_bytes"] == 120
    assert summary["paper_reference"]["KLD"] == pytest.approx(1.060)
    assert summary["paper_difference"]["absolute"]["KLD"] == pytest.approx(0.04)


def test_hico_summary_uses_table3_reference_and_reports_zero_gt_count(tmp_path):
    config = ExperimentConfig(
        dataset_root=str(tmp_path / "HICO-IIF"),
        dataset_split="hico-iif",
        evaluation_methods=("spatial_top1", "adjacent2"),
    )
    rows = [
        {
            "status": "valid",
            "zero_ground_truth": True,
            "spatial_top1_KLD": 0.0,
            "spatial_top1_SIM": 0.0,
            "spatial_top1_NSS": 0.0,
            "adjacent2_KLD": 0.0,
            "adjacent2_SIM": 0.0,
            "adjacent2_NSS": 0.0,
        }
    ]

    summary = summarize_results(rows, failure_count=0, config=config, wall_seconds=1.0)

    assert summary["counts"] == {
        "total": 1,
        "valid": 1,
        "failed": 0,
        "zero_ground_truths": 1,
    }
    assert summary["paper_reference"] == {
        "KLD": pytest.approx(1.056),
        "SIM": pytest.approx(0.459),
        "NSS": pytest.approx(1.600),
    }
    assert summary["paper_difference"]["absolute"]["NSS"] == pytest.approx(1.600)


def test_ground_truth_loader_accepts_finite_all_zero_official_gt(tmp_path):
    path = tmp_path / "zero.png"
    Image.fromarray(np.zeros((3, 4), dtype=np.uint8)).save(path)

    loaded = _load_ground_truth(path)

    np.testing.assert_array_equal(loaded, np.zeros((3, 4), dtype=np.float32))


def test_result_row_persists_zero_ground_truth_diagnostic(tmp_path):
    record = _record()
    gt = np.asarray(
        [[0.0, 1.0, 1.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    results = evaluate_record(record, gt, _config(tmp_path))
    sample = type(
        "SampleFixture",
        (),
        {
            "sample_id": record.sample_id,
            "action": "cut_with",
            "object_name": "knife",
            "filename": "knife_001.jpg",
        },
    )()

    row = _result_row(sample, record, results, zero_ground_truth=True)

    assert row["zero_ground_truth"] is True
    assert "zero_ground_truth" in _fieldnames(_config(tmp_path).evaluation_methods)


def test_machine_readable_outputs_are_atomically_replaced(tmp_path, monkeypatch):
    real_replace = os.replace
    destinations = []

    def observe_replace(source, destination):
        destinations.append(type(tmp_path)(destination))
        real_replace(source, destination)

    monkeypatch.setattr("tokag.evaluation.os.replace", observe_replace)
    json_path = tmp_path / "summary.json"
    csv_path = tmp_path / "metrics.csv"

    write_json_atomic(json_path, {"valid": 1})
    write_metrics_csv_atomic(
        csv_path,
        [{"sample_id": "a", "status": "valid"}],
        fieldnames=("sample_id", "status"),
    )

    assert json.loads(json_path.read_text(encoding="utf-8")) == {"valid": 1}
    assert csv_path.read_text(encoding="utf-8").splitlines() == [
        "sample_id,status",
        "a,valid",
    ]
    assert destinations == [json_path, csv_path]
    assert list(tmp_path.glob("*.tmp")) == []


def test_evaluate_only_runner_reuses_cache_and_writes_complete_run_artifacts(tmp_path):
    config = _config(tmp_path)
    image_path = (
        tmp_path
        / "AGD20K"
        / "Unseen"
        / "testset"
        / "egocentric"
        / "cut_with"
        / "knife"
        / "knife_001.jpg"
    )
    gt_path = (
        tmp_path
        / "AGD20K"
        / "Unseen"
        / "testset"
        / "GT"
        / "cut_with"
        / "knife"
        / "knife_001.png"
    )
    image_path.parent.mkdir(parents=True)
    gt_path.parent.mkdir(parents=True)
    Image.fromarray(np.full((3, 3, 3), 127, dtype=np.uint8)).save(image_path)
    Image.fromarray(
        np.array([[0, 255, 255], [0, 128, 128], [0, 0, 0]], dtype=np.uint8)
    ).save(gt_path)
    evaluator_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    cache_provenance_commit = "b" * 40
    record = _record()
    record.fingerprint = config_fingerprint(config, cache_provenance_commit)
    cache_path = (
        tmp_path
        / "results"
        / "cache"
        / "cut_with__knife__knife_001.jpg.npz"
    )
    save_record_atomic(record, cache_path)

    summary = run_experiment(
        config,
        evaluate_only=True,
        cache_provenance_commit=cache_provenance_commit,
    )

    assert summary["counts"] == {
        "total": 1,
        "valid": 1,
        "failed": 0,
        "zero_ground_truths": 0,
    }
    assert summary["git_commit"] == evaluator_commit
    assert summary["cache_provenance_commit"] == cache_provenance_commit
    assert (tmp_path / "results" / "config.json").is_file()
    assert (tmp_path / "results" / "metrics.csv").is_file()
    assert (tmp_path / "results" / "summary.json").is_file()
    assert (tmp_path / "results" / "failures.jsonl").is_file()
    run_log = tmp_path / "results" / "run.log"
    assert run_log.is_file()
    assert "cut_with/knife/knife_001.jpg" in run_log.read_text(encoding="utf-8")


def test_cache_provenance_override_cannot_label_new_inference_as_old_code(tmp_path):
    with pytest.raises(ValueError, match="evaluate.only"):
        run_experiment(_config(tmp_path), resume=True, cache_provenance_commit="b" * 40)
    assert not (tmp_path / "results").exists()
