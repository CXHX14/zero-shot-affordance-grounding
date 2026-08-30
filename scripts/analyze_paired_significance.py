"""Write paired AGD20K/HICO-IIF Top-1 versus LTPA statistics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tokag.paired_statistics import METRICS, analyze_paired_rows, validate_paired_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="agd20k_unseen")
    parser.add_argument("--iterations", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with args.metrics_csv.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    paired = validate_paired_rows(rows)
    result = analyze_paired_rows(paired, iterations=args.iterations, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.output_dir / f"{args.prefix}_significance.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ("metric", *next(iter(result["metrics"].values())).keys())
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for metric in METRICS:
            writer.writerow({"metric": metric, **result["metrics"][metric]})

    delta_path = args.output_dir / f"{args.prefix}_per_sample_delta.csv"
    with delta_path.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ("sample_id", *(f"delta_{metric}" for metric in METRICS))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in paired:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    **{
                        f"delta_{metric}": (
                            row[f"adjacent2_{metric}"] - row[f"spatial_top1_{metric}"]
                        )
                        for metric in METRICS
                    },
                }
            )

    bootstrap_path = args.output_dir / f"{args.prefix}_bootstrap.json"
    bootstrap_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
