#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
source "${repo_root}/scripts/resolve_conda.sh"

: "${TOKAG_AGD20K_PATH:?Set TOKAG_AGD20K_PATH to the real AGD20K root}"
smoke_limit="${SMOKE_LIMIT:-1}"

"${conda_executable}" run -n affordance-grounding python main.py \
  --config configs/tokag_qwen3vl2b_unseen.json \
  --dataset-root "${TOKAG_AGD20K_PATH}" \
  --output-dir results/smoke \
  --limit "${smoke_limit}" \
  --resume

"${conda_executable}" run -n affordance-grounding python - <<'PY'
import json
from pathlib import Path

root = Path("results/smoke")
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
if summary["counts"]["valid"] < 1 or summary["counts"]["failed"]:
    raise SystemExit(f"smoke test is not valid: {summary['counts']}")
for name in ("config.json", "metrics.csv", "summary.json", "failures.jsonl", "run.log"):
    if not (root / name).is_file():
        raise SystemExit(f"missing smoke artifact: {name}")
print("smoke artifact validation: ok")
PY
