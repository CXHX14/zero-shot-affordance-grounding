"""Per-sample reporting helpers for local-span and PATS experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cache import AttentionRecord, load_record
from .phrases import select_pats


def _indices(row: dict[str, Any], method: str) -> tuple[int, ...]:
    value = json.loads(str(row[f"{method}_indices"]))
    return tuple(int(index) for index in value)


def _token_text(record: AttentionRecord, indices: Sequence[int]) -> str:
    return "".join(record.token_texts[index] for index in indices).strip()


def build_comparison_rows(
    row: dict[str, Any], record: AttentionRecord
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the required Local Span and PATS switch rows for one sample."""

    top1_indices = _indices(row, "spatial_top1")
    adjacent2_indices = _indices(row, "adjacent2")
    adjacent3_indices = _indices(row, "adjacent3")
    pats_indices = _indices(row, "pats")
    top1_nss = float(row["spatial_top1_NSS"])
    adjacent2_nss = float(row["adjacent2_NSS"])
    adjacent3_nss = float(row["adjacent3_NSS"])
    pats_nss = float(row["pats_NSS"])
    span_row = {
        "image_id": row["sample_id"],
        "object": row["object"],
        "action": row["action"],
        "generated_text": row["generated_sentence"],
        "top1_token": _token_text(record, top1_indices),
        "top1_nss": top1_nss,
        "adj2_span": _token_text(record, adjacent2_indices),
        "adj2_nss": adjacent2_nss,
        "delta_nss_adj2": adjacent2_nss - top1_nss,
        "adj3_span": _token_text(record, adjacent3_indices),
        "adj3_nss": adjacent3_nss,
        "delta_nss_adj3": adjacent3_nss - top1_nss,
    }

    pats = select_pats(record.token_maps, record.token_scores, record.token_texts)
    if pats.selection.indices != pats_indices:
        raise ValueError(f"PATS indices disagree for {record.sample_id}")
    delta = pats_nss - top1_nss
    if pats_indices == top1_indices or abs(delta) <= 1e-12:
        switch_status = "unchanged_equivalent"
    elif delta > 0:
        switch_status = "changed_improved"
    else:
        switch_status = "changed_degraded"
    pats_row = {
        "image_id": row["sample_id"],
        "object": row["object"],
        "action": row["action"],
        "generated_text": row["generated_sentence"],
        "tokag_token": _token_text(record, top1_indices),
        "pats_phrase": pats.phrase,
        "tokag_nss": top1_nss,
        "pats_nss": pats_nss,
        "delta_nss": delta,
        "switch_status": switch_status,
        "fallback": pats.fallback,
    }
    return span_row, pats_row


def summarize_deltas(
    rows: Sequence[dict[str, Any]], delta_key: str
) -> dict[str, float | int]:
    values = np.asarray([float(row[delta_key]) for row in rows], dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot summarize an empty comparison")
    tolerance = 1e-12
    return {
        "improved": int(np.sum(values > tolerance)),
        "degraded": int(np.sum(values < -tolerance)),
        "equivalent": int(np.sum(np.abs(values) <= tolerance)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
    }


_REPORT_METHODS = (
    ("average_tokens", "Average"),
    ("top5_tokens", "Top-5"),
    ("spatial_top1", "TokAG Top-1"),
    ("adjacent2", "Adjacent-2"),
    ("adjacent3", "Adjacent-3"),
    ("pats", "PATS"),
)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cache_path(cache_dir: Path, sample_id: str) -> Path:
    safe_name = sample_id.replace("/", "__").replace("\\", "__")
    return cache_dir / f"{safe_name}.npz"


def _representative_lines(
    pats_rows: Sequence[dict[str, Any]], span_stats: dict[str, Any], pats_stats: dict[str, Any]
) -> list[str]:
    lines = [
        "Token Span Comparison",
        json.dumps(span_stats, ensure_ascii=False, sort_keys=True),
        "",
        "PATS Switch Analysis",
        json.dumps(pats_stats, ensure_ascii=False, sort_keys=True),
        "",
    ]
    ranked = sorted(pats_rows, key=lambda row: float(row["delta_nss"]), reverse=True)
    for title, cases in (("Top 5 PATS ΔNSS", ranked[:5]), ("Bottom 5 PATS ΔNSS", ranked[-5:])):
        lines.append(title)
        for rank, row in enumerate(cases, start=1):
            lines.extend(
                [
                    f"[{rank}] {row['image_id']}",
                    f"generated: {row['generated_text']}",
                    f"TokAG token: {row['tokag_token']}",
                    f"PATS phrase: {row['pats_phrase']}",
                    f"TokAG NSS: {float(row['tokag_nss']):.6f}",
                    f"PATS NSS: {float(row['pats_nss']):.6f}",
                    f"ΔNSS: {float(row['delta_nss']):+.6f}",
                    "",
                ]
            )
    return lines


def generate_reports(
    metrics_path: str | Path,
    summary_path: str | Path,
    cache_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Generate all requested Fast Track CSV/text deliverables from one evaluation."""

    with Path(metrics_path).open("r", encoding="utf-8", newline="") as stream:
        metric_rows = list(csv.DictReader(stream))
    with Path(summary_path).open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    valid_rows = [row for row in metric_rows if row.get("status", "valid") == "valid"]
    if len(valid_rows) != int(summary["counts"]["valid"]):
        raise ValueError("metrics row count does not match summary valid count")

    cache_root = Path(cache_dir)
    span_rows: list[dict[str, Any]] = []
    pats_rows: list[dict[str, Any]] = []
    for metric_row in valid_rows:
        record = load_record(_cache_path(cache_root, metric_row["sample_id"]))
        span_row, pats_row = build_comparison_rows(metric_row, record)
        span_rows.append(span_row)
        pats_rows.append(pats_row)

    wall_seconds = float(summary["runtime"]["wall_seconds"])
    summary_rows = []
    for key, label in _REPORT_METHODS:
        if key not in summary["methods"]:
            continue
        metrics = summary["methods"][key]
        summary_rows.append(
            {
                "method": label,
                "KLD": float(metrics["KLD"]),
                "SIM": float(metrics["SIM"]),
                "NSS": float(metrics["NSS"]),
                "num_samples": len(valid_rows),
                "runtime": wall_seconds,
            }
        )

    destination = Path(output_dir)
    _write_csv(destination / "token_selection_summary.csv", summary_rows)
    _write_csv(destination / "token_span_comparison.csv", span_rows)
    _write_csv(destination / "pats_switch_cases.csv", pats_rows)

    span_stats = {
        "adjacent2": summarize_deltas(span_rows, "delta_nss_adj2"),
        "adjacent3": summarize_deltas(span_rows, "delta_nss_adj3"),
    }
    pats_delta = summarize_deltas(pats_rows, "delta_nss")
    pats_stats = {
        **pats_delta,
        "changed_improved": sum(row["switch_status"] == "changed_improved" for row in pats_rows),
        "changed_degraded": sum(row["switch_status"] == "changed_degraded" for row in pats_rows),
        "unchanged_equivalent": sum(row["switch_status"] == "unchanged_equivalent" for row in pats_rows),
        "fallback_count": sum(bool(row["fallback"]) for row in pats_rows),
        "fallback_ratio": sum(bool(row["fallback"]) for row in pats_rows) / len(pats_rows),
    }
    representative = "\n".join(
        _representative_lines(pats_rows, span_stats, pats_stats)
    ).rstrip() + "\n"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "representative_cases.txt").write_text(
        representative, encoding="utf-8"
    )
    return {"span": span_stats, "pats": pats_stats}
