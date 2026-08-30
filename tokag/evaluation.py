"""Fair token-selection evaluation and machine-readable result aggregation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image
import torch

from .cache import AttentionRecord, load_record, record_is_reusable, save_record_atomic
from .configuration import (
    ExperimentConfig,
    SUPPORTED_EVALUATION_METHODS,
    config_fingerprint,
)
from .dataset import Sample, scan_dataset
from .heatmaps import (
    Selection,
    calculate_metrics,
    postprocess_heatmap,
    select_token_map,
)
from .logging_utils import append_run_log
from .phrases import select_pats


TOKEN_STRATEGIES = SUPPORTED_EVALUATION_METHODS
PAPER_REFERENCE = {"KLD": 1.060, "SIM": 0.455, "NSS": 1.514}
HICO_IIF_PAPER_REFERENCE = {"KLD": 1.056, "SIM": 0.459, "NSS": 1.600}


class EvaluationError(RuntimeError):
    """Raised when a sample cannot produce valid comparable metrics."""


@dataclass(frozen=True)
class MethodResult:
    method: str
    selection: Selection
    heatmap: np.ndarray
    metrics: dict[str, float]
    label: str | None = None
    fallback: bool = False


def evaluate_record(
    record: AttentionRecord, gt_map: np.ndarray, config: ExperimentConfig
) -> list[MethodResult]:
    """Evaluate every strategy with identical refinement and post-processing."""

    config.validate()
    try:
        record.validate()
    except ValueError as exc:
        raise EvaluationError(f"invalid attention record {record.sample_id}: {exc}") from exc
    gt = np.asarray(gt_map, dtype=np.float32)
    if gt.ndim != 2:
        raise EvaluationError("ground truth must be a 2D map")
    output_size = (int(gt.shape[1]), int(gt.shape[0]))
    if config.refinement_mode == "clipseg_probability_official":
        refinement = record.object_probability
    elif config.refinement_mode == "clipseg_binary_paper":
        refinement = record.object_mask
    else:
        raise EvaluationError(f"unknown refinement mode: {config.refinement_mode}")

    results: list[MethodResult] = []
    for method in config.evaluation_methods:
        try:
            label = None
            fallback = False
            if method == "pats":
                phrase_selection = select_pats(
                    record.token_maps, record.token_scores, record.token_texts
                )
                selection = phrase_selection.selection
                label = phrase_selection.phrase
                fallback = phrase_selection.fallback
            else:
                selection = select_token_map(
                    record.token_maps, record.token_scores, method, top_k=5
                )
            heatmap = postprocess_heatmap(
                selection.map,
                refinement_map=refinement,
                output_size=output_size,
                power=config.postprocess_power,
                blur_ratio=config.gaussian_blur_ratio,
            )
            metrics = calculate_metrics(heatmap, gt)
        except ValueError as exc:
            raise EvaluationError(f"{record.sample_id} [{method}]: {exc}") from exc
        results.append(
            MethodResult(
                method=method,
                selection=selection,
                heatmap=heatmap,
                metrics=metrics,
                label=label,
                fallback=fallback,
            )
        )
    return results


def summarize_results(
    rows: Sequence[dict[str, Any]],
    failure_count: int,
    config: ExperimentConfig,
    wall_seconds: float,
) -> dict[str, Any]:
    """Aggregate only explicitly valid rows and label paper values as references."""

    valid_rows = [row for row in rows if row.get("status") == "valid"]
    methods: dict[str, dict[str, float]] = {}
    for method in config.evaluation_methods:
        metric_values: dict[str, float] = {}
        for metric in ("KLD", "SIM", "NSS"):
            key = f"{method}_{metric}"
            values = [float(row[key]) for row in valid_rows if key in row]
            if values:
                metric_values[metric] = float(np.mean(values))
        if metric_values:
            methods[method] = metric_values

    inference_seconds = float(
        sum(float(row.get("inference_seconds", 0.0)) for row in valid_rows)
    )
    valid_count = len(valid_rows)
    seconds_per_image = inference_seconds / valid_count if valid_count else None
    fps = valid_count / inference_seconds if inference_seconds > 0 else None
    peak_vram = max(
        (int(row.get("peak_vram_bytes", 0)) for row in valid_rows), default=0
    )

    paper_reference = (
        HICO_IIF_PAPER_REFERENCE
        if config.dataset_split == "hico-iif"
        else PAPER_REFERENCE
    )
    top1 = methods.get("spatial_top1", {})
    absolute = {
        metric: abs(float(top1[metric]) - reference)
        for metric, reference in paper_reference.items()
        if metric in top1
    }
    relative = {
        metric: difference / paper_reference[metric]
        for metric, difference in absolute.items()
    }
    return {
        "counts": {
            "total": valid_count + int(failure_count),
            "valid": valid_count,
            "failed": int(failure_count),
            "zero_ground_truths": sum(
                bool(row.get("zero_ground_truth", False)) for row in valid_rows
            ),
        },
        "methods": methods,
        "paper_reference": dict(paper_reference),
        "paper_difference": {"absolute": absolute, "relative": relative},
        "runtime": {
            "wall_seconds": float(wall_seconds),
            "inference_seconds_total": inference_seconds,
            "seconds_per_image": seconds_per_image,
            "fps": fps,
            "peak_vram_bytes": peak_vram,
        },
        "formal_protocol": not config.diagnostic,
    }


def _atomic_text_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    temporary = _atomic_text_path(destination)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_metrics_csv_atomic(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    destination = Path(path)
    temporary = _atomic_text_path(destination)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def environment_snapshot() -> dict[str, Any]:
    packages = {}
    for name in ("torch", "torchvision", "transformers", "accelerate", "qwen-vl-utils"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cuda_available = torch.cuda.is_available()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _load_ground_truth(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gt = np.asarray(image.convert("L"), dtype=np.float32)
    if not np.isfinite(gt).all():
        raise EvaluationError(f"invalid ground truth: {path}")
    maximum = float(gt.max())
    if maximum > 0:
        gt = gt / maximum
    return gt.astype(np.float32)


def _cache_path(cache_dir: Path, sample: Sample) -> Path:
    safe_name = sample.sample_id.replace("/", "__").replace("\\", "__")
    return cache_dir / f"{safe_name}.npz"


def _result_row(
    sample: Sample,
    record: AttentionRecord,
    results: Sequence[MethodResult],
    zero_ground_truth: bool = False,
) -> dict[str, Any]:
    top1 = next(result for result in results if result.method == "spatial_top1")
    selected_index = top1.selection.indices[0]
    row: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "action": sample.action,
        "object": sample.object_name,
        "filename": sample.filename,
        "status": "valid",
        "error": "",
        "zero_ground_truth": bool(zero_ground_truth),
        "generated_sentence": record.generated_sentence,
        "selected_token_index": selected_index,
        "selected_token_id": int(record.token_ids[selected_index]),
        "selected_token_text": record.token_texts[selected_index],
        "selected_token_score": float(record.token_scores[selected_index]),
        "inference_seconds": float(record.metadata.get("inference_seconds", 0.0)),
        "peak_vram_bytes": int(record.metadata.get("peak_vram_bytes", 0)),
    }
    for result in results:
        row[f"{result.method}_indices"] = json.dumps(result.selection.indices)
        for metric, value in result.metrics.items():
            row[f"{result.method}_{metric}"] = float(value)
    return row


def _fieldnames(methods: Sequence[str] = TOKEN_STRATEGIES) -> tuple[str, ...]:
    fields = [
        "sample_id", "action", "object", "filename", "status", "error",
        "zero_ground_truth",
        "generated_sentence", "selected_token_index", "selected_token_id",
        "selected_token_text", "selected_token_score", "inference_seconds",
        "peak_vram_bytes",
    ]
    for method in methods:
        fields.append(f"{method}_indices")
        fields.extend(f"{method}_{metric}" for metric in ("KLD", "SIM", "NSS"))
    return tuple(fields)


def _write_failures(path: Path, failures: Sequence[dict[str, Any]]) -> None:
    temporary = _atomic_text_path(path)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for failure in failures:
                stream.write(json.dumps(failure, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_experiment(
    config: ExperimentConfig,
    limit: int | None = None,
    resume: bool = False,
    cache_only: bool = False,
    evaluate_only: bool = False,
    cache_provenance_commit: str | None = None,
) -> dict[str, Any]:
    """Run or resume the cache-to-evaluation pipeline sample by sample."""

    config.validate()
    if cache_only and evaluate_only:
        raise ValueError("cache_only and evaluate_only are mutually exclusive")
    if cache_provenance_commit is not None and not evaluate_only:
        raise ValueError("cache_provenance_commit requires evaluate-only mode")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    output_dir = Path(config.output_dir)
    cache_dir = output_dir / "cache"
    run_log = output_dir / "run.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluator_commit = _git_commit()
    cache_commit = cache_provenance_commit or evaluator_commit
    fingerprint = config_fingerprint(config, cache_commit)
    write_json_atomic(
        output_dir / "config.json",
        {
            "effective_config": config.to_dict(),
            "git_commit": evaluator_commit,
            "cache_provenance_commit": cache_commit,
            "fingerprint": fingerprint,
            "environment": environment_snapshot(),
        },
    )
    samples = scan_dataset(
        config.dataset_root, config.dataset_split, config.excluded_sample_ids
    )
    if limit is not None:
        samples = samples[:limit]
    append_run_log(
        run_log,
        f"run_start samples={len(samples)} resume={resume} cache_only={cache_only} "
        f"evaluate_only={evaluate_only} fingerprint={fingerprint} "
        f"cache_provenance_commit={cache_commit}",
    )

    bundle = None
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()
    for sample in samples:
        try:
            cache_path = _cache_path(cache_dir, sample)
            reuse = (resume or evaluate_only) and record_is_reusable(cache_path, fingerprint)
            if reuse:
                record = load_record(cache_path, expected_fingerprint=fingerprint)
                append_run_log(run_log, f"cache_reused sample_id={sample.sample_id}")
            else:
                if evaluate_only:
                    raise EvaluationError(f"valid cache is missing: {cache_path}")
                if bundle is None:
                    from .models import load_models
                    bundle = load_models(config)
                from .inference import infer_attention_record
                record = infer_attention_record(sample, bundle, config, fingerprint)
                save_record_atomic(record, cache_path)
                append_run_log(run_log, f"cache_created sample_id={sample.sample_id}")
            if not cache_only:
                gt_map = _load_ground_truth(sample.gt_path)
                zero_ground_truth = float(gt_map.max()) <= 0
                results = evaluate_record(record, gt_map, config)
                rows.append(
                    _result_row(
                        sample,
                        record,
                        results,
                        zero_ground_truth=zero_ground_truth,
                    )
                )
                append_run_log(run_log, f"evaluated sample_id={sample.sample_id}")
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample.sample_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            append_run_log(
                run_log,
                f"failed sample_id={sample.sample_id} error_type={type(exc).__name__} "
                f"message={exc}",
            )
        if rows:
            write_metrics_csv_atomic(
                output_dir / "metrics.csv", rows, _fieldnames(config.evaluation_methods)
            )
        _write_failures(output_dir / "failures.jsonl", failures)

    summary = summarize_results(
        rows, len(failures), config, time.perf_counter() - started
    )
    summary.update(
        {
            "fingerprint": fingerprint,
            "git_commit": evaluator_commit,
            "cache_provenance_commit": cache_commit,
            "dataset_samples_discovered": len(samples),
            "cache_only": cache_only,
            "evaluate_only": evaluate_only,
        }
    )
    write_json_atomic(output_dir / "summary.json", summary)
    append_run_log(
        run_log,
        f"run_complete valid={summary['counts']['valid']} failed={summary['counts']['failed']}",
    )
    return summary
