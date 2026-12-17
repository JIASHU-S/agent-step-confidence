#!/usr/bin/env bash
# Linux entry point. All subcommands are local-only. The default uses synthetic inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=${PYTHON:-python}
ROOT=${OR2_ROOT:-runs/or2}
HUB=${HF_HUB_CACHE:-.cache/huggingface/hub}
if [[ $# -eq 0 ]]; then set -- dry-run; fi
exec "$PYTHON" -B -u scripts/39_or2_pilot.py --root "$ROOT" --hub "$HUB" "$@"
