"""Run a small exploratory selector sweep from the existing 540-sample cache."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from tokag.cache import load_record
from tokag.configuration import ExperimentConfig
from tokag.dataset import scan_agd20k_unseen
from tokag.experimental_evaluation import evaluate_experimental_record


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ground_truth(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gt = np.asarray(image.convert("L"), dtype=np.float32)
    return (gt / float(gt.max())).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", default="results/main")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    main_dir = Path(args.main_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (main_dir / "config.json").open("r", encoding="utf-8") as stream:
        config = ExperimentConfig.from_dict(json.load(stream)["effective_config"])
    samples = scan_agd20k_unseen(config.dataset_root)
    baseline_rows = {row["sample_id"]: row for row in _read_csv(main_dir / "metrics.csv")}

    per_sample: list[dict[str, object]] = []
    method_metrics: dict[str, dict[str, list[float]]] = {}
    method_runtime: dict[str, float] = {}
    started = time.perf_counter()
    for sample in samples:
        cache_name = sample.sample_id.replace("/", "__").replace("\\", "__") + ".npz"
        record = load_record(main_dir / "cache" / cache_name)
        results = evaluate_experimental_record(record, _ground_truth(sample.gt_path), config)
        baseline_nss = float(baseline_rows[sample.sample_id]["adjacent2_NSS"])
        for method, result in results.items():
            method_metrics.setdefault(
                method, {"KLD": [], "SIM": [], "NSS": [], "delta_nss": []}
            )
            for metric, value in result.metrics.items():
                method_metrics[method][metric].append(float(value))
            delta_nss = float(result.metrics["NSS"]) - baseline_nss
            method_metrics[method]["delta_nss"].append(delta_nss)
            method_runtime[method] = method_runtime.get(method, 0.0) + result.runtime_seconds
            per_sample.append(
                {
                    "sample_id": sample.sample_id,
                    "action": sample.action,
                    "object": sample.object_name,
                    "method": method,
                    "indices": json.dumps(result.selection.indices),
                    "KLD": result.metrics["KLD"],
                    "SIM": result.metrics["SIM"],
                    "NSS": result.metrics["NSS"],
                    "adjacent2_NSS": baseline_nss,
                    "delta_nss_vs_adjacent2": delta_nss,
                }
            )

    summary_rows: list[dict[str, object]] = []
    for method, metrics in method_metrics.items():
        deltas = np.asarray(metrics["delta_nss"], dtype=np.float64)
        summary_rows.append(
            {
                "method": method,
                "KLD": float(np.mean(metrics["KLD"])),
                "SIM": float(np.mean(metrics["SIM"])),
                "NSS": float(np.mean(metrics["NSS"])),
                "delta_NSS_vs_adjacent2": float(np.mean(deltas)),
                "improved_vs_adjacent2": int(np.sum(deltas > 1e-12)),
                "degraded_vs_adjacent2": int(np.sum(deltas < -1e-12)),
                "num_samples": len(deltas),
                "runtime": method_runtime[method],
            }
        )
    summary_rows.sort(key=lambda row: float(row["NSS"]), reverse=True)
    _write_csv(output_dir / "experimental_selector_sweep.csv", summary_rows)
    _write_csv(output_dir / "experimental_selector_metrics.csv", per_sample)
    print(
        json.dumps(
            {
                "wall_seconds": time.perf_counter() - started,
                "best": summary_rows[0],
                "methods": len(summary_rows),
                "samples": len(samples),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
