#!/usr/bin/env bash
# Where does a vLLM step with structured output spend its CPU time?
#   VENV=... bash scripts/structured_profile.sh OUT_DIR NAME=FILE [NAME=FILE ...]
# One server for each draft length in KS, without asynchronous scheduling so that the parts add up.
set -uo pipefail
mkdir -p "$1"; OUT=$(realpath "$1"); shift
VENV="${VENV:?a virtualenv with vLLM 0.35}"
cd "$(dirname "$0")/.." || exit 1
curl -sf localhost:8000/health > /dev/null && { echo "port 8000 is in use" >&2; exit 3; }
"$VENV/bin/pip" install -q --no-deps --no-build-isolation ./kernels || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True IG_FUSED_OPS=0
server=""
stop() { [ -n "$server" ] && kill -- "-$server" 2>/dev/null; for _ in $(seq 40); do kill -0 -- "-$server" 2>/dev/null || break; sleep 1; done; server=""; }
trap stop EXIT
for K in ${KS:-8 0}; do
  spec=(); [ "$K" = 0 ] || spec=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$K,\"prompt_lookup_min\":2,\"prompt_lookup_max\":5}")
  IG_STEP_PROFILE="$OUT/k$K.jsonl" setsid "$VENV/bin/vllm" serve "${MODEL:-Qwen/Qwen3-14B-AWQ}" --host 127.0.0.1 --port 8000 --max-model-len 12288 --max-num-seqs 32 \
    --kv-cache-memory 5304287232 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --no-async-scheduling \
    "${spec[@]}" > "$OUT/server_$K.log" 2>&1 < /dev/null &
  server=$!
  for _ in $(seq 300); do curl -sf localhost:8000/health > /dev/null && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  for group in "$@"; do
    echo "K=$K ${group%%=*} from $(date +%s.%N)"
    "$VENV/bin/python" kernels/bench_grammar_draft.py http://localhost:8000 "$OUT/${group%%=*}_k$K.json" --group "$group" --limit 40 --repeats 1
    sleep 2; tail -n 1 "$OUT/k$K.jsonl"
  done
  stop
done
echo "structured profile finished"
