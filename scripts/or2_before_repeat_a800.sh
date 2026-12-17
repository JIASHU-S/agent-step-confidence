#!/usr/bin/env bash
# Convenience commands for the existing A800 job. No hostnames or login information.
set -eu
umask 077
BASE=/root/autodl-tmp/or2-d86f9f1
cd "$BASE/or2-pilot"
export OR2_ROOT="$BASE/runs"
export PYTHONPATH="$BASE/deps"
export HF_HUB_CACHE=/root/autodl-tmp/huggingface/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/autodl-tmp/or1-env/bin/python
launcher=scripts/45_or2_before_repeat.py
record=configs/or2/pilot_record.2026-12-14.json
echo "c394c250e362ed7c255c10bd07f095c28d3c9cb1ebe51a3559eb5da3a50b2bf1  $launcher" | sha256sum --quiet -c -
echo "50384a4d33289b233ff83327ca86117436402af4ef2c342ef5ac709917b63e87  $record" | sha256sum --quiet -c -
case ${1:-status} in
    status)
        date --iso-8601=seconds
        if test -r "$BASE/before-repeat.pid"; then
            ps -p "$(cat "$BASE/before-repeat.pid")" -o pid,etime,stat,comm || true
        fi
        nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
        df -h /root /root/autodl-tmp
        "$PY" -B "$launcher" status --record "$record"
        ;;
    check|preflight)
        "$PY" -B "$launcher" "$1" --record "$record"
        ;;
    resume)
        # Refuse to replace the PID of a live process. The launcher also takes a kernel lock.
        if test -r "$BASE/before-repeat.pid" && kill -0 "$(cat "$BASE/before-repeat.pid")" 2>/dev/null; then
            echo 'A process with the recorded PID is active. Check status.'
            exit 1
        fi
        log=$(mktemp "$BASE/before-repeat.resume.XXXXXXXX")
        nohup "$PY" -B -u "$launcher" run --record "$record" >"$log" 2>&1 </dev/null &
        echo $! >"$BASE/before-repeat.pid"
        echo "Resume PID $!   Progress log $log"
        ;;
    *)
        echo 'Use status, check, preflight or resume.' >&2
        exit 2
        ;;
esac
