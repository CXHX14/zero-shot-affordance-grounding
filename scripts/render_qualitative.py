#!/usr/bin/env python
"""Render qualitative TokAG comparisons from cached records and AGD20K images."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from tokag.cache import load_record
from tokag.configuration import ExperimentConfig
from tokag.dataset import scan_agd20k_unseen
from tokag.evaluation import TOKEN_STRATEGIES, evaluate_record


METHOD_LABELS = {
    "average_tokens": "Average",
    "first_token": "First",
    "top5_tokens": "Top-5",
    "spatial_top1": "Spatial Top-1",
}


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row["status"] == "valid"]


def _gt(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32)
    return array / float(array.max())


def _overlay(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    normalized = heatmap / max(float(heatmap.max()), 1e-8)
    colored = plt.get_cmap("jet")(normalized)[..., :3]
    return np.clip(image.astype(np.float32) / 255.0 * 0.55 + colored * 0.45, 0, 1)


def render_grid(
    selected_rows: list[dict[str, str]], samples: dict[str, object], config: ExperimentConfig,
    cache_dir: Path, output: Path, title: str,
) -> None:
    columns = ["Image", "Ground truth", *[METHOD_LABELS[name] for name in TOKEN_STRATEGIES]]
    fig, axes = plt.subplots(len(selected_rows), len(columns), figsize=(15, 3.05 * len(selected_rows)))
    axes = np.atleast_2d(axes)
    for row_index, row in enumerate(selected_rows):
        sample = samples[row["sample_id"]]
        with Image.open(sample.image_path) as opened:
            image = np.asarray(opened.convert("RGB"))
        ground_truth = _gt(sample.gt_path)
        cache_path = cache_dir / (row["sample_id"].replace("/", "__") + ".npz")
        record = load_record(cache_path)
        results = evaluate_record(record, ground_truth, config)
        panels = [image, ground_truth, *[_overlay(image, result.heatmap) for result in results]]
        for column, (axis, panel) in enumerate(zip(axes[row_index], panels)):
            axis.imshow(panel, cmap="magma" if column == 1 else None)
            axis.axis("off")
            if row_index == 0:
                axis.set_title(columns[column])
        token = row["selected_token_text"].strip() or "<whitespace>"
        axes[row_index, 0].set_ylabel(
            f"{row['sample_id']}\nTop-1 token: {token}\nNSS={float(row['spatial_top1_NSS']):.3f}",
            fontsize=8,
        )
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    with (args.results_dir / "config.json").open(encoding="utf-8") as stream:
        payload = json.load(stream)["effective_config"]
    payload.update(dataset_root=str(args.dataset_root), output_dir=str(args.results_dir))
    config = ExperimentConfig.from_dict(payload)
    rows = _load_rows(args.results_dir / "metrics.csv")
    samples = {sample.sample_id: sample for sample in scan_agd20k_unseen(args.dataset_root)}
    ranked = sorted(rows, key=lambda row: float(row["spatial_top1_NSS"]), reverse=True)
    representative = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    render_grid(
        representative, samples, config, args.results_dir / "cache",
        args.results_dir / "analysis" / "figures" / "qualitative_representative.png",
        "Representative results: best, median, and worst by Spatial Top-1 NSS",
    )
    render_grid(
        ranked[-6:], samples, config, args.results_dir / "cache",
        args.results_dir / "analysis" / "figures" / "failure_cases.png",
        "Lowest Spatial Top-1 NSS cases (diagnostic failures, not runtime errors)",
    )


if __name__ == "__main__":
    main()
