#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /root/autodl-tmp/or2-eval-9d334cc
test "$(hostname)" = autodl-container-ag0md7z48n-ded13edd || { echo "Unexpected target instance"; exit 1; }
sha256sum --quiet -c RELEASE.sha256
export PYTHONPATH=/root/autodl-tmp/or2-d86f9f1/deps
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/or1-env/bin/python
case "${1:-status}" in
    prepare|preflight|status|verify)
        exec "$py" -B -u ops/or2_eval/launch.py "${1:-status}"
        ;;
    collect)
        log=$(mktemp "$PWD/collect.XXXXXXXX.log")
        nohup "$py" -B -u ops/or2_eval/launch.py collect >"$log" 2>&1 </dev/null &
        echo "Launcher PID $!   Log $log"
        ;;
    *)
        echo "Choose prepare, verify, preflight, status or collect." >&2
        exit 2
        ;;
esac
