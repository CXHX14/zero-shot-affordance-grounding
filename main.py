"""Command-line entry point for zero-shot affordance grounding."""

from __future__ import annotations

import argparse

from tokag.configuration import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-shot affordance grounding on a supported benchmark"
    )
    parser.add_argument(
        "--config",
        default="configs/tokag_qwen3vl2b_unseen.json",
        help="Path to the experiment JSON configuration",
    )
    parser.add_argument("--dataset-root", help="Override dataset root")
    parser.add_argument("--output-dir", help="Override run output directory")
    parser.add_argument("--limit", type=int, help="Process only the first N samples")
    parser.add_argument("--resume", action="store_true", help="Reuse valid caches")
    parser.add_argument(
        "--cache-provenance-commit",
        help="Source commit used to validate an existing inference cache",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cache-only", action="store_true", help="Generate caches without metrics"
    )
    mode.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate existing caches without loading Qwen",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(
        args.config,
        overrides={"dataset_root": args.dataset_root, "output_dir": args.output_dir},
    )
    from tokag.evaluation import run_experiment

    summary = run_experiment(
        config,
        limit=args.limit,
        resume=args.resume,
        cache_only=args.cache_only,
        evaluate_only=args.evaluate_only,
        cache_provenance_commit=args.cache_provenance_commit,
    )
    counts = summary["counts"]
    print(
        f"TokAG run complete: {counts['valid']} valid, {counts['failed']} failed; "
        f"summary={config.output_dir}/summary.json"
    )


if __name__ == "__main__":
    main()
