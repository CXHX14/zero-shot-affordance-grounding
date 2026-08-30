#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
source "${repo_root}/scripts/resolve_conda.sh"
: "${TOKAG_HICO_PATH:?Set TOKAG_HICO_PATH to the official HICO-IIF root}"

# One inference/evaluation pass writes a shared cache and only the two frozen
# formal methods configured for HICO-IIF: TokAG Top-1 and equal-weight LTPA.
"${conda_executable}" run -n affordance-grounding python main.py \
  --config configs/tokag_qwen3vl2b_hico_iif.json \
  --dataset-root "${TOKAG_HICO_PATH}" \
  --output-dir results/hico_iif \
  --resume

"${conda_executable}" run -n affordance-grounding python scripts/analyze_paired_significance.py \
  --metrics-csv results/hico_iif/metrics.csv \
  --output-dir results/hico_iif \
  --prefix hico_iif \
  --iterations 50000 \
  --seed 42

"${conda_executable}" run -n affordance-grounding python scripts/analyze_token_rescue.py \
  --config configs/tokag_qwen3vl2b_hico_iif.json \
  --dataset-root "${TOKAG_HICO_PATH}" \
  --cache-dir results/hico_iif/cache \
  --output-dir results/hico_iif_token_rescue
