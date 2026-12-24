#!/usr/bin/env bash
# Compare routing policies with two vLLM replicas that share one GPU.
#
#   bash scripts/router_matrix.sh TRACE OUT_DIR [POLICY ...]
#
# Both replicas run on the same slice, so this shows what a policy does to cache
# hits and latency. It does NOT show that two replicas are faster than one.
set -uo pipefail

TRACE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); shift 2
POLICIES=("$@"); [ $# -gt 0 ] || POLICIES=(round_robin least_loaded prefix)
MODEL="${MODEL:-Qwen/Qwen3-4B-AWQ}"
VENV="${VENV:-$HOME/IlliniGuide/backend/.venv}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REPLAY_ARGS="${REPLAY_ARGS:---session-rate 0.3 --duration 150 --ramp 25 --repeats 3}"
export HF_HOME="${HF_HOME:-/tmp/ig/hf}" PATH="/tmp/ig/bin:$PATH"
PORTS=(8000 8100)
pids=()

stop() {
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null; done
  sleep 6
  for pid in "${pids[@]}"; do kill -9 -- "-$pid" 2>/dev/null; done
  pids=()
}
trap stop EXIT

ready() { for _ in $(seq 180); do curl -sf "$1" >/dev/null && return 0; sleep 2; done; echo "$1 is not ready" >&2; return 1; }

for port in "${PORTS[@]}" 9000; do
  # An old process would answer for the new one, under the wrong label.
  if curl -s "localhost:$port/health" >/dev/null; then echo "port $port is in use; stop that process first" >&2; exit 3; fi
done

for policy in "${POLICIES[@]}"; do
  dir="$OUT/$policy"; mkdir -p "$dir"; echo "== $policy"
  rm -f "$dir"/{summary.json,table.md,turns.jsonl.gz}
  # Fresh servers for every policy: no cache survives. One after the other,
  # because vLLM sizes its KV cache from the memory that is free at start-up.
  for n in 0 1; do
    setsid "$VENV/bin/vllm" serve "$MODEL" --port "${PORTS[$n]}" --max-model-len 12288 \
      --gpu-memory-utilization 0.45 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
      > "$dir/server$n.log" 2>&1 < /dev/null &
    pids+=($!)
    ready "localhost:${PORTS[$n]}/health" || { grep -E "Error" "$dir/server$n.log" | tail -n 3; exit 1; }
  done
  grep -hoE "GPU KV cache size: [0-9,]+ tokens" "$dir"/server?.log > "$dir/server_facts.txt"
  # The router should remember about as much as a replica caches: a block of 512
  # characters is taken as 128 tokens. (Agent traffic is nearer to 142; the recorded
  # runs used 128, so the router remembered 11% more than a replica can hold.)
  kv_tokens=$(grep -hoE "KV cache size: [0-9,]+" "$dir"/server?.log | tr -dc '0-9\n' | sort -n | head -n 1)
  (cd "$REPO/backend" && ROUTER_POLICY="$policy" ROUTER_CAPACITY_BLOCKS=$((kv_tokens / 128)) ROUTER_REPLICAS="http://localhost:8000,http://localhost:8100" \
    exec setsid "$VENV/bin/python" -m uvicorn --factory router.main:create_app --port 9000 --log-level warning > "$dir/router.log" 2>&1 < /dev/null) &
  pids+=($!)
  ready "localhost:9000/health" || exit 1
  # shellcheck disable=SC2086
  (cd "$REPO/backend" && "$VENV/bin/python" -m scripts.agent_bench replay "$TRACE" --base-url http://localhost:9000 \
    --metrics-url http://localhost:8000,http://localhost:8100 --label "$policy" --output-dir "$dir" $REPLAY_ARGS) 2>&1 | tee "$dir/run.log"
  [ -f "$dir/summary.json" ] || echo "$policy: replay FAILED"
  curl -s localhost:9000/metrics | grep -E "^router_[a-z_]+total" > "$dir/router_metrics.txt"
  stop
done
echo "router matrix finished"
