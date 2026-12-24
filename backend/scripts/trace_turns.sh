#!/bin/bash
# Trace real agent turns through the app, the router and one engine:
#   VLLM_URL=http://localhost:8000 MODEL_NAME=Qwen/Qwen3-14B-AWQ scripts/trace_turns.sh out_dir
# The engine must run with --otlp-traces-endpoint http://localhost:4318/v1/traces and
# OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf; it may be started before this script.
# Embeddings are mocked: this shows where time goes, not how good the answers are.
set -euo pipefail
OUT=${1:?output directory}; PY=${PY:-python}; mkdir -p "$OUT"
: "${VLLM_URL:?}" "${MODEL_NAME:?}"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
EMBEDDING_BACKEND=mock $PY -m scripts.build_serverless_db --output "$OUT/corpus.sqlite"
$PY -m scripts.trace_view --port 4318 --save "$OUT/spans.json" &
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 OTEL_BSP_SCHEDULE_DELAY=500
ROUTER_REPLICAS=$VLLM_URL $PY -m uvicorn --factory router.main:create_app --port 9000 --log-level warning > "$OUT/router.log" 2>&1 &
DATABASE_URL="sqlite:///$(cd "$OUT" && pwd)/corpus.sqlite" EMBEDDING_BACKEND=mock LLM_TOOLS=true LLM_TOOLS_ALL=true \
  LLM_BACKEND=vllm_remote VLLM_BASE_URL=http://localhost:9000 \
  $PY -m uvicorn app.main:app --port 8010 --log-level warning > "$OUT/app.log" 2>&1 &
for _ in $(seq 60); do curl -sf localhost:8010/health >/dev/null && curl -sf localhost:9000/ready >/dev/null && break; sleep 1; done
ask() { curl -sS --max-time 120 -H 'Content-Type: application/json' -d "{\"message\": \"$1\"}" localhost:8010/api/chat > "$OUT/answer_$2.json"; }
# One alone, then four at once: the second part shows waiting and shared steps.
ask "What is the difference between ECE 408 and CS 483?" 1
asks=()
ask "Which 400-level ECE courses help with AI infrastructure?" 2 & asks+=($!)
ask "Is ECE 391 harder than CS 341?" 3 & asks+=($!)
ask "I finished ECE 220 and CS 225. What should I take for machine learning?" 4 & asks+=($!)
ask "What do I need before ECE 445?" 5 & asks+=($!)
wait "${asks[@]}"
sleep 6  # vLLM sends its spans every 5 seconds
$PY -m scripts.trace_view "$OUT/spans.json" | tee "$OUT/traces.txt"
