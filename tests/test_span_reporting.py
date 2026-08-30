import csv
import json

import numpy as np
import pytest

from tokag.cache import AttentionRecord, save_record_atomic


def _record():
    maps = np.arange(6, dtype=np.float32).reshape(6, 1, 1)
    return AttentionRecord(
        sample_id="cut_with/knife/knife_001.jpg",
        fingerprint="a" * 64,
        token_maps=maps,
        object_probability=np.ones((1, 1), dtype=np.float32),
        object_mask=np.ones((1, 1), dtype=np.float32),
        token_ids=np.arange(6, dtype=np.int64),
        token_texts=("The", " blade", " of", " the", " knife", "."),
        token_scores=np.arange(6, dtype=np.float32),
        generated_sentence="The blade of the knife.",
        metadata={"action": "cut_with", "object": "knife"},
    )


def test_build_comparison_rows_preserves_text_spans_and_nss_deltas():
    from tokag.span_reporting import build_comparison_rows

    metrics = {
        "sample_id": "cut_with/knife/knife_001.jpg",
        "action": "cut_with",
        "object": "knife",
        "generated_sentence": "The blade of the knife.",
        "spatial_top1_indices": json.dumps([4]),
        "adjacent2_indices": json.dumps([3, 4]),
        "adjacent3_indices": json.dumps([2, 3, 4]),
        "pats_indices": json.dumps([3, 4]),
        "spatial_top1_NSS": "1.0",
        "adjacent2_NSS": "1.2",
        "adjacent3_NSS": "0.8",
        "pats_NSS": "1.3",
    }

    span_row, pats_row = build_comparison_rows(metrics, _record())

    assert span_row["top1_token"] == "knife"
    assert span_row["adj2_span"] == "the knife"
    assert span_row["adj3_span"] == "of the knife"
    assert span_row["delta_nss_adj2"] == pytest.approx(0.2)
    assert span_row["delta_nss_adj3"] == pytest.approx(-0.2)
    assert pats_row["pats_phrase"] == "the knife"
    assert pats_row["delta_nss"] == pytest.approx(0.3)
    assert pats_row["switch_status"] == "changed_improved"


def test_summarize_deltas_counts_signs_and_reports_mean_and_median():
    from tokag.span_reporting import summarize_deltas

    summary = summarize_deltas(
        [{"delta": 0.4}, {"delta": -0.2}, {"delta": 0.0}], "delta"
    )

    assert summary["improved"] == 1
    assert summary["degraded"] == 1
    assert summary["equivalent"] == 1
    assert summary["mean"] == pytest.approx(0.2 / 3.0)
    assert summary["median"] == 0.0


def test_generate_reports_writes_required_machine_readable_deliverables(tmp_path):
    from tokag.span_reporting import generate_reports

    record = _record()
    cache_dir = tmp_path / "cache"
    save_record_atomic(record, cache_dir / "cut_with__knife__knife_001.jpg.npz")
    metrics = {
        "sample_id": record.sample_id,
        "action": "cut_with",
        "object": "knife",
        "generated_sentence": record.generated_sentence,
        "spatial_top1_indices": "[4]",
        "adjacent2_indices": "[3, 4]",
        "adjacent3_indices": "[2, 3, 4]",
        "pats_indices": "[3, 4]",
        "spatial_top1_NSS": "1.0",
        "adjacent2_NSS": "1.2",
        "adjacent3_NSS": "0.8",
        "pats_NSS": "1.3",
    }
    metrics_path = tmp_path / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    methods = {
        name: {"KLD": 1.0, "SIM": 0.5, "NSS": 1.0}
        for name in (
            "average_tokens", "top5_tokens", "spatial_top1", "adjacent2",
            "adjacent3", "pats",
        )
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "counts": {"valid": 1},
                "methods": methods,
                "runtime": {"wall_seconds": 12.5},
            }
        ),
        encoding="utf-8",
    )

    generated = generate_reports(metrics_path, summary_path, cache_dir, tmp_path / "out")

    assert generated["span"]["adjacent2"]["improved"] == 1
    assert generated["pats"]["changed_improved"] == 1
    assert (tmp_path / "out" / "token_selection_summary.csv").is_file()
    assert (tmp_path / "out" / "token_span_comparison.csv").is_file()
    assert (tmp_path / "out" / "pats_switch_cases.csv").is_file()
    assert "Top 5 PATS" in (tmp_path / "out" / "representative_cases.txt").read_text(
        encoding="utf-8"
    )
