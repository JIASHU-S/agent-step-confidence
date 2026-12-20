#!/usr/bin/env bash
# OR2 RC4 single-host C1 only. Run from the original release after separate authorization.
set -euo pipefail
umask 077
cd /root/autodl-tmp/or2-eval-9d334cc
[[ $(hostname) = autodl-container-ag0md7z48n-ded13edd ]] || { echo 'Wrong host'; exit 1; }
[[ $# -le 1 ]] || { echo 'Expected one of status, check or run'; exit 2; }
action=${1:-status}
root=$PWD/runs/or2_r4
verify() {
    echo "$1  $2" | sha256sum --quiet -c -
    sha256sum --quiet -c "$2"
}
verify c88eb79b54106544a9e7ab6f3325ddb85213875b30596915df0fa56152cb66ce RELEASE.sha256
verify 6ba476d51272f9fde70c4774913c7e780dcb071a9b74f0864141ed64a61f469e ops/or2_predict/SHA256SUMS
(cd "$root" && verify 8ac7062350bbb7bda80e91d107425d4e20e170205a022d8217c95aac2e0e0187 prediction.sha256)
models=(qwen2.5-7b llama3.1-8b qwen3-8b)
progress() {
    local m d n final
    for m in "${models[@]}"; do
        d=$root/confirmation/$m
        n=0
        if [[ -d $d/c1 ]]; then
            n=$(find "$d/c1" -mindepth 2 -maxdepth 2 -type f -name '*.json' | wc -l)
        fi
        final=no
        if [[ -f $d/branches.sha256.json ]]; then final=yes; fi
        echo "$m question files=$n branch manifest present=$final"
    done
}
case "$action" in
    status)
        if flock -n "$root/.evaluation.lock" true; then echo 'Writer idle'; else echo 'Writer busy'; fi
        progress
        exit 0 ;;
    check|run) ;;
    *) echo 'Expected one of status, check or run'; exit 2 ;;
esac
exec 9<"$root/.evaluation.lock"
flock -n 9 || { echo 'A writer is active'; exit 1; }
[[ ! -e $root/confirmation/results.json ]] || { echo 'Already scored'; exit 1; }
export PYTHONPATH=/root/autodl-tmp/or2-d86f9f1/deps
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/or1-env/bin/python
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
df -h /root "$root"
"$py" -B -u - <<'PY'
import shutil
from ops.or2_predict import predict as p
op = p.op
lock, record = op.release()
_, items, _ = p.ready(op.RUN, lock, record, op.HUB)
for model, count in zip(op.ORDER, (5287, 8549, 6659)):
    item = items[model]
    op.need(item and item['c1'] and item['terms'] == count, model + ' coverage mismatch')
op.check_gpu(op.RUN, lock, record, False, 9)
op.need(shutil.disk_usage(op.RUN).free > 128 * 1024**2, 'Check output disk space')
print('C1 environment verified. No new predictions or branches.')
PY
if [[ $action == check ]]; then exit 0; fi
for m in "${models[@]}"; do
    echo "$(date -u --iso-8601=seconds) C1 start $m"
    "$py" -B -u scripts/41_or2_confirm.py c1 --root "$root" \
        --hub /root/autodl-tmp/huggingface/hub \
        --record configs/or2/pilot_record.2026-12-17.json \
        --freeze manifests/open_retrieval/or2_freeze.2026-12-18.json \
        --freeze-sha256 944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7 \
        --model "$m"
    [[ -f $root/confirmation/$m/branches.sha256.json ]]
    echo "$(date -u --iso-8601=seconds) C1 verified $m"
done
echo 'All three C1 manifests verified. Stop here before joint scoring.'
