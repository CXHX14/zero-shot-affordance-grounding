#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

source "${repo_root}/scripts/resolve_conda.sh"

if ! "${conda_executable}" env list | awk '{print $1}' | grep -Fxq affordance-grounding; then
  "${conda_executable}" env create -f environment.yml
fi

"${conda_executable}" run -n affordance-grounding python - <<'PY'
import torch
import transformers

print("python environment import check: ok")
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("cuda available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside affordance-grounding")
print("gpu", torch.cuda.get_device_name(0))
PY

scripts/check_environment.sh environment.txt
"${conda_executable}" run -n affordance-grounding python -m pip freeze >> environment.txt
