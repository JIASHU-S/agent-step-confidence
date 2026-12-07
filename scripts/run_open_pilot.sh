#!/usr/bin/env bash
# Pilot of the open-retrieval study for one model on one Linux GPU (protocols/open_retrieval_v1.md, section 9).
#   bash scripts/run_open_pilot.sh qwen2.5-7b 3      # model key, parallel processes on this GPU
# Each process needs roughly 16 GB for the weights plus working memory. Rerun the same command to resume.
# Llama is gated: run `hf auth login` on the server first.
# Packages, on top of a CUDA build of torch >= 2.6:
#   pip install transformers==4.57.6 accelerate datasets scipy scikit-learn pyarrow
# Where huggingface.co is unreachable: export HF_ENDPOINT=https://hf-mirror.com
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?model key: qwen2.5-7b, llama3.1-8b or qwen3-8b}
N=${2:-1}
LOGS=runs/open/$MODEL/logs
mkdir -p "$LOGS"
python scripts/26_open_questions.py --download
python scripts/26_open_questions.py --verify

for DATASET in hotpot musique 2wiki; do
  PIDS=()
  for ((I = 0; I < N; I++)); do
    python -u scripts/27_open_agent.py --model "$MODEL" --dataset "$DATASET" --split pilot --shard "$I/$N" \
      >>"$LOGS/$DATASET-pilot-$I.log" 2>&1 &
    PIDS+=($!)
  done
  # A failed shard stops the pilot; `wait` without a PID would hide its exit status.
  for P in "${PIDS[@]}"; do wait "$P"; done
  echo "$DATASET pilot finished"
done
python -u scripts/28_open_sources.py --model "$MODEL" --source matched --role pilot 2>&1 | tee -a "$LOGS/source-pilot.log"
python scripts/29_open_pilot_report.py --model "$MODEL"
