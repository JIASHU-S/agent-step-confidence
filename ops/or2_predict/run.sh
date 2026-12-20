#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /root/autodl-tmp/or2-eval-9d334cc
test "$(hostname)" = autodl-container-ag0md7z48n-ded13edd || { echo "Unexpected target instance"; exit 1; }
sha256sum --quiet -c RELEASE.sha256
sha256sum --quiet -c ops/or2_predict/SHA256SUMS
export PYTHONPATH=/root/autodl-tmp/or2-d86f9f1/deps
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/or1-env/bin/python
action=${1:-status}
shift || true
case "$action" in
    check|encoder|status)
        exec "$py" -B -u ops/or2_predict/predict.py "$action" "$@"
        ;;
    predict)
        flock -n runs/or2_r4/.evaluation.lock true || { echo "A launcher or prediction is already running."; exit 1; }
        log=$(mktemp "$PWD/predict.XXXXXXXX.log")
        nohup "$py" -B -u ops/or2_predict/predict.py predict "$@" >"$log" 2>&1 </dev/null &
        echo "Launcher PID $!"
        echo "Follow it with: tail -f $log"
        ;;
    *)
        echo "Choose check, encoder, predict or status." >&2
        exit 2
        ;;
esac
