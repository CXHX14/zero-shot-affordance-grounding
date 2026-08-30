"""Export saved top rescue/failure cases without invoking any LVLM."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokag.cache import load_record
from tokag.configuration import load_config
from tokag.dataset import scan_dataset
from tokag.evaluation import _load_ground_truth
from tokag.heatmaps import calculate_metrics, postprocess_heatmap, select_token_map


def case_maps(record, gt, config, row):
    """Reconstruct saved selections and reject a mismatch with recorded NSS."""
    top1 = select_token_map(record.token_maps, record.token_scores, "spatial_top1")
    ltpa = select_token_map(record.token_maps, record.token_scores, "adjacent2")
    if top1.indices[0] != int(row["top1_index"]):
        raise ValueError("Top-1 index differs from saved case")
    if list(ltpa.indices) != json.loads(row["ltpa_indices"]):
        raise ValueError("LTPA indices differ from saved case")
    raw = {
        "top1": top1.map,
        "oracle_single": record.token_maps[int(row["oracle_single_index"])],
        "ltpa": ltpa.map,
    }
    refinement = (
        record.object_probability
        if config.refinement_mode == "clipseg_probability_official"
        else record.object_mask
    )
    result = {"gt": gt}
    for name, token_map in raw.items():
        heatmap = postprocess_heatmap(
            token_map, refinement_map=refinement,
            output_size=(gt.shape[1], gt.shape[0]),
            power=config.postprocess_power, blur_ratio=config.gaussian_blur_ratio,
        )
        actual = calculate_metrics(heatmap, gt)
        for metric in ("KLD", "SIM", "NSS"):
            if not np.isclose(actual[metric], float(row[f"{name}_{metric}"]), atol=1e-6, rtol=1e-6):
                raise ValueError(f"{name} {metric} differs from saved case")
        result[name] = heatmap
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--rescue-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config, overrides={"dataset_root": args.dataset_root})
    samples = {s.sample_id: s for s in scan_dataset(config.dataset_root, config.dataset_split, config.excluded_sample_ids)}
    fingerprint = json.loads((args.rescue_dir / "summary.json").read_text())["cache_fingerprint"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = args.rescue_dir / "representative_cases"
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for category, filename in (("successful", "successful_rescues.csv"), ("failed", "failed_rescues.csv")):
        with (args.rescue_dir / filename).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        key = "delta_NSS" if category == "successful" else "NSS_regret"
        rows = sorted(rows, key=lambda r: (-float(r[key]), r["sample_id"]))[:10]
        for rank, row in enumerate(rows, 1):
            sample = samples[row["sample_id"]]
            record = load_record(args.cache_dir / (sample.sample_id.replace("/", "__") + ".npz"), expected_fingerprint=fingerprint)
            gt = _load_ground_truth(sample.gt_path)
            maps = case_maps(record, gt, config, row)
            case_dir = output / f"{category}_{rank:02d}"
            case_dir.mkdir(exist_ok=True)
            with Image.open(sample.image_path) as image:
                rgb = image.convert("RGB")
                rgb.save(case_dir / "image.png")
            np.savez_compressed(case_dir / "heatmaps.npz", **maps)
            for name, heatmap in maps.items():
                Image.fromarray(np.rint(np.clip(heatmap, 0, 1) * 255).astype(np.uint8)).save(case_dir / f"{name}.png")
            (case_dir / "case.json").write_text(json.dumps({**row, "category": category, "rank": rank, "cache_fingerprint": fingerprint}, ensure_ascii=False, indent=2), encoding="utf-8")
            fig, axes = plt.subplots(1, 5, figsize=(16, 4.5))
            axes[0].imshow(rgb)
            axes[0].set_title("Input")
            for axis, name in zip(axes[1:], ("gt", "top1", "oracle_single", "ltpa")):
                axis.imshow(rgb.resize((gt.shape[1], gt.shape[0])))
                axis.imshow(maps[name], cmap="inferno", alpha=0.60, vmin=0, vmax=1)
                title = "Ground truth" if name == "gt" else f"{name}\nNSS={float(row[name + '_NSS']):.4f}"
                axis.set_title(title)
            for axis in axes:
                axis.set_axis_off()
            caption = f"{sample.sample_id} | {category} | delta NSS={float(row['delta_NSS']):+.4f}"
            sentence = textwrap.fill(row["generated_sentence"], width=135)
            tokens = f"Top-1: {row['top1_token']!r} | Oracle (GT diagnostic): {row['oracle_single_token']!r} | LTPA: {row['ltpa_tokens']!r}"
            fig.suptitle(caption, fontsize=11)
            fig.text(0.5, 0.08, sentence + "\n" + tokens, ha="center", va="center", fontsize=9)
            fig.tight_layout(rect=(0, 0.19, 1, 0.95))
            fig.savefig(case_dir / "comparison.png", dpi=130)
            plt.close(fig)
            manifest.append({"category": category, "rank": rank, "sample_id": sample.sample_id, "delta_NSS": float(row["delta_NSS"]), "directory": case_dir.name})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"exported {len(manifest)} verified cases to {output}", flush=True)


if __name__ == "__main__":
    main()
