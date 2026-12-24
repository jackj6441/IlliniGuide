#!/usr/bin/env bash
# Replay one recorded agent trace against several vLLM configurations.
#
#   bash scripts/agent_matrix.sh TRACE OUT_DIR CONFIG [CONFIG ...]
#
# CONFIG is label|policy|vllm flags, for example
#   'fcfs|none|' 'turn|turn|--scheduling-policy priority'
# QUALITY=1 also saves the answers for scripts.agent_quality.
# REPLAY_ARGS sets the load (default below). Each configuration gets a fresh
# server, so no KV cache survives from the previous one. All get the same
# sessions, arrival times and pauses.
set -uo pipefail

TRACE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); shift 2
MODEL="${MODEL:-Qwen/Qwen3-14B-AWQ}"
VENV="${VENV:-$HOME/IlliniGuide/backend/.venv}"
# The client can keep its own environment, so VENV may hold another vLLM version.
BENCH_PYTHON="${BENCH_PYTHON:-$VENV/bin/python}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8000}"
BASE_FLAGS="${BASE_FLAGS:---max-model-len 12288 --gpu-memory-utilization 0.93}"
REPLAY_ARGS="${REPLAY_ARGS:---session-rate 0.1 --duration 150 --ramp 25 --repeats 3}"
export HF_HOME="${HF_HOME:-/tmp/ig/hf}" PATH="/tmp/ig/bin:$PATH"

server=""
stop() {
  [ -n "$server" ] || return 0
  # Its own process group, so the engine-core child cannot keep the GPU.
  kill -- "-$server" 2>/dev/null
  for _ in $(seq 40); do kill -0 -- "-$server" 2>/dev/null || break; sleep 1; done
  kill -9 -- "-$server" 2>/dev/null
  server=""
}
trap stop EXIT

if curl -sf "localhost:$PORT/v1/models" >/dev/null; then
  echo "port $PORT already serves a model; stop it first" >&2
  exit 3
fi

for config in "$@"; do
  IFS='|' read -r label policy flags <<< "$config"
  dir="$OUT/$label"; mkdir -p "$dir"
  rm -f "$dir"/{summary.json,table.md,turns.jsonl.gz}  # a failed run must not leave old numbers
  echo "== $label: $flags"
  # shellcheck disable=SC2086
  setsid "$VENV/bin/vllm" serve "$MODEL" --port "$PORT" $BASE_FLAGS \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 $flags \
    > "$dir/server.log" 2>&1 < /dev/null &
  server=$!
  for _ in $(seq 180); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null && break
    kill -0 "$server" 2>/dev/null || break
    sleep 2
  done
  if ! curl -sf "localhost:$PORT/v1/models" >/dev/null; then
    echo "$label: server did not start"; grep -E "Error|error" "$dir/server.log" | tail -n 5
    stop; continue
  fi
  { echo "model: $MODEL"; echo "vllm: $("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('vllm'))")"; echo "flags: $BASE_FLAGS $flags"
    grep -oE "GPU KV cache size: [0-9,]+ tokens|Model loading took [^,]*|Maximum concurrency.*|Compiling a graph for compile range.*" "$dir/server.log" | sort -u; } > "$dir/server_facts.txt"
  # shellcheck disable=SC2086
  (cd "$REPO/backend" && "$BENCH_PYTHON" -m scripts.agent_bench replay "$TRACE" --base-url "http://localhost:$PORT" \
    --policy "$policy" --label "$label" --server-args "$BASE_FLAGS $flags" --output-dir "$dir" $REPLAY_ARGS) 2>&1 | tee "$dir/run.log"
  [ -f "$dir/summary.json" ] || echo "$label: replay FAILED"
  if [ "${QUALITY:-0}" = 1 ]; then  # after the replay, so it cannot warm the cache for it
    for run in 1 2; do
      (cd "$REPO/backend" && "$BENCH_PYTHON" -m scripts.agent_quality collect "$TRACE" "$dir/answers_$run.jsonl" --base-url "http://localhost:$PORT")
    done
  fi
  stop
done
echo "matrix finished"
