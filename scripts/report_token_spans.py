"""Generate Fast Track token-selection reports from cached full-run metrics."""

from __future__ import annotations

import argparse
import json

from tokag.span_reporting import generate_reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/main/metrics.csv")
    parser.add_argument("--summary", default="results/main/summary.json")
    parser.add_argument("--cache-dir", default="results/main/cache")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    result = generate_reports(
        args.metrics, args.summary, args.cache_dir, args.output_dir
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
