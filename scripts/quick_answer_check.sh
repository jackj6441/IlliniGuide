#!/usr/bin/env bash
# Start one vLLM config, collect a few greedy RAG answers, print them, stop.
# Used to bisect quality problems (e.g. garbage output under FP8) quickly.
#
#   bash scripts/quick_answer_check.sh <label> <model> [vllm serve flags...]
#
# Answers land in artifacts/inference_bench/diagnose/<label>.jsonl.

set -uo pipefail
LABEL=$1; MODEL=$2; shift 2
REPO="${REPO:-$HOME/IlliniGuide}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
VLLM="${VLLM:-$REPO/backend/.venv/bin/vllm}"
OUT="${OUT:-$REPO/artifacts/inference_bench/diagnose}"
WORKLOAD="${WORKLOAD:-$REPO/artifacts/inference_bench/rag_workload.jsonl}"
mkdir -p "$OUT"

"$VLLM" serve "$MODEL" --port 8000 --max-model-len 4096 "$@" > "$OUT/$LABEL.server.log" 2>&1 &
pid=$!
waited=0
until curl -sf localhost:8000/v1/models >/dev/null 2>&1; do
    sleep 5; waited=$((waited + 5))
    if ! kill -0 "$pid" 2>/dev/null || [ "$waited" -ge 900 ]; then
        echo "[$LABEL] failed to start"; tail -5 "$OUT/$LABEL.server.log"; kill "$pid" 2>/dev/null; exit 1
    fi
done
(cd "$REPO/backend" && "$PY" -m scripts.quality_probe collect --workload "$WORKLOAD" \
    --n "${N:-4}" --max-tokens 96 --out "$OUT/$LABEL.jsonl" >/dev/null)
"$PY" -c "
import json,sys
for row in map(json.loads, open('$OUT/$LABEL.jsonl')):
    print('[$LABEL]', repr(row['answer'][:160]))
"
kill "$pid"; wait "$pid" 2>/dev/null; sleep 5
