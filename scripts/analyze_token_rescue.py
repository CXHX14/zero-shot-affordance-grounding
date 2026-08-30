"""Run cache-only Oracle Token and LTPA Token Rescue diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tokag.cache import load_record
from tokag.configuration import load_config
from tokag.dataset import scan_dataset
from tokag.token_rescue import (
    evaluate_token_rescue_record,
    high_regret_summaries,
    summarize_token_rescue,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _cache_path(cache_dir: Path, sample_id: str) -> Path:
    return cache_dir / f"{sample_id.replace('/', '__').replace(chr(92), '__')}.npz"


def _load_gt(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gt = np.asarray(image.convert("L"), dtype=np.float32)
    if not np.isfinite(gt).all():
        raise ValueError(f"invalid ground truth: {path}")
    maximum = float(gt.max())
    if maximum > 0:
        gt = gt / maximum
    return gt.astype(np.float32)


def _csv_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return json.dumps(value)
    if value is None:
        return ""
    return value


def _write_rows(
    path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(
        args.config,
        overrides={
            "dataset_root": str(args.dataset_root) if args.dataset_root else None
        },
    )
    samples = scan_dataset(
        config.dataset_root, config.dataset_split, config.excluded_sample_ids
    )
    expected_cache_paths = {_cache_path(args.cache_dir, sample.sample_id) for sample in samples}
    missing = sorted(path for path in expected_cache_paths if not path.is_file())
    if missing:
        raise ValueError(f"{len(missing)} required cache file(s) are missing; first={missing[0]}")
    actual_cache_paths = set(args.cache_dir.glob("*.npz"))
    extras = sorted(actual_cache_paths - expected_cache_paths)
    if extras:
        raise ValueError(f"{len(extras)} unexpected cache file(s); first={extras[0]}")

    rows: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    for sample in samples:
        record = load_record(_cache_path(args.cache_dir, sample.sample_id))
        if record.sample_id != sample.sample_id:
            raise ValueError(
                f"cache sample mismatch: expected {sample.sample_id}, got {record.sample_id}"
            )
        fingerprints.add(record.fingerprint)
        row = evaluate_token_rescue_record(record, _load_gt(sample.gt_path), config)
        row.update(
            {
                "action": sample.action,
                "object": sample.object_name,
                "filename": sample.filename,
            }
        )
        rows.append(row)
    if len(fingerprints) != 1:
        raise ValueError(f"cache records use {len(fingerprints)} different fingerprints")

    summary = summarize_token_rescue(rows)
    summary.update(
        {
            "dataset_split": config.dataset_split,
            "cache_fingerprint": next(iter(fingerprints)),
            "error_subset_source": "oracle-defined high-regret top 50",
        }
    )
    high_regret = high_regret_summaries(rows)
    output = args.output_dir

    identity = (
        "sample_id", "action", "object", "filename", "zero_ground_truth",
        "generated_sentence",
    )
    _write_rows(
        output / "oracle_single.csv",
        rows,
        (*identity, "top1_index", "top1_token", "oracle_single_index", "oracle_single_token",
         "top1_KLD", "top1_SIM", "top1_NSS", "oracle_single_KLD", "oracle_single_SIM",
         "oracle_single_NSS", "oracle_hit"),
    )
    _write_rows(
        output / "selection_regret.csv",
        rows,
        (*identity, "top1_index", "oracle_single_index", "KLD_regret", "SIM_regret", "NSS_regret"),
    )
    _write_rows(
        output / "oracle_inclusion.csv",
        rows,
        (*identity, "top1_index", "oracle_single_index", "ltpa_indices", "oracle_hit",
         "oracle_included", "ltpa_contains_top1"),
    )
    contains_top1 = [row for row in rows if row["ltpa_contains_top1"]]
    _write_rows(
        output / "better_token_inclusion.csv",
        contains_top1,
        (*identity, "top1_index", "top1_token", "neighbor_index", "neighbor_token",
         "oracle_single_index", "oracle_single_token", "top1_NSS", "neighbor_NSS",
         "oracle_single_NSS", "neighbor_better_than_top1", "neighbor_is_oracle"),
    )
    misselections = [row for row in rows if row["misselection"]]
    _write_rows(
        output / "token_rescue.csv",
        misselections,
        (*identity, "top1_index", "oracle_single_index", "ltpa_indices", "top1_NSS",
         "oracle_single_NSS", "ltpa_NSS", "NSS_regret", "delta_NSS", "oracle_included",
         "successful_rescue"),
    )
    _write_rows(
        output / "oracle_pair.csv",
        rows,
        (*identity, "oracle_pair_indices", "oracle_pair_tokens", "top1_NSS",
         "oracle_single_NSS", "ltpa_NSS", "oracle_pair_NSS"),
    )
    _write_rows(
        output / "high_regret_analysis.csv",
        high_regret,
        tuple(high_regret[0]),
    )
    ranked = sorted(rows, key=lambda row: float(row["NSS_regret"]), reverse=True)
    _write_rows(output / "error_cases.csv", ranked[: min(50, len(ranked))], tuple(rows[0]))
    successful = sorted(
        (row for row in misselections if row["successful_rescue"]),
        key=lambda row: float(row["delta_NSS"]),
        reverse=True,
    )
    failed = sorted(
        (row for row in misselections if not row["successful_rescue"]),
        key=lambda row: float(row["NSS_regret"]),
        reverse=True,
    )
    _write_rows(output / "successful_rescues.csv", successful, tuple(rows[0]))
    _write_rows(output / "failed_rescues.csv", failed, tuple(rows[0]))
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
