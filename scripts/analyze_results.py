#!/usr/bin/env python
"""Generate post-run TokAG quantitative and token analysis artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokag.analysis import analyze_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/main"))
    args = parser.parse_args()
    output = args.results_dir / "analysis"
    summary = analyze_metrics(args.results_dir / "metrics.csv", output, args.results_dir / "cache")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
