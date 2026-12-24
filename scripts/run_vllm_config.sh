#!/usr/bin/env bash
# Run one vLLM serving configuration through the engine benchmark.
#
#   bash scripts/run_vllm_config.sh <label> <model> [vllm serve flags...]
#
# Starts `vllm serve`, waits for /v1/models, runs backend/scripts/vllm_bench.py,
# records the server's own KV-cache capacity log lines, then stops the server
# so the next configuration starts from an empty GPU. One label = one
# directory under $OUT_ROOT containing:
#
#   server.log        full vLLM startup + serving log
#   server_facts.txt  vLLM version, GPU, KV-cache capacity lines from the log
#   summary.json      per-concurrency metrics (see vllm_bench.py)
#   requests.jsonl.gz raw per-request records
#   table.md          human-readable result table
#
# Benchmark knobs come from BENCH_ARGS, e.g.
#   BENCH_ARGS="--concurrency 1,8,32,64 --output-tokens 256" bash scripts/run_vllm_config.sh ...

set -uo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <label> <model> [vllm serve flags...]" >&2
    exit 2
fi
LABEL=$1; MODEL=$2; shift 2
FLAGS=("$@")

REPO="${REPO:-$HOME/IlliniGuide}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
VLLM="${VLLM:-$REPO/backend/.venv/bin/vllm}"
PORT="${PORT:-8000}"
OUT_ROOT="${OUT_ROOT:-$REPO/artifacts/inference_bench}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
BENCH_ARGS="${BENCH_ARGS:-}"
OUT="$OUT_ROOT/$LABEL"
mkdir -p "$OUT"

log() { printf '[run_vllm_config %s] %s\n' "$LABEL" "$*"; }

if curl -sf "localhost:$PORT/v1/models" >/dev/null 2>&1; then
    log "port $PORT already serves a model; stop it first" >&2
    exit 3
fi

log "starting vllm: $MODEL ${FLAGS[*]}"
"$VLLM" serve "$MODEL" --port "$PORT" "${FLAGS[@]}" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        for _ in $(seq 1 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
        kill -9 "$SERVER_PID" 2>/dev/null
    fi
    # vLLM spawns an engine-core child; make sure nothing keeps the GPU.
    pkill -f "vllm serve $MODEL" 2>/dev/null
    sleep 3
}
trap cleanup EXIT

elapsed=0
until curl -sf "localhost:$PORT/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "server exited during startup; tail of log:"
        tail -n 30 "$OUT/server.log"
        echo "startup_failed" > "$OUT/STATUS"
        exit 4
    fi
    sleep 5; elapsed=$((elapsed + 5))
    if [ "$elapsed" -ge "$STARTUP_TIMEOUT" ]; then
        log "startup timed out after ${STARTUP_TIMEOUT}s"
        echo "startup_timeout" > "$OUT/STATUS"
        exit 5
    fi
done
log "server ready after ${elapsed}s"

{
    echo "label: $LABEL"
    echo "model: $MODEL"
    echo "flags: ${FLAGS[*]}"
    echo "startup_seconds: $elapsed"
    "$PY" -c "import vllm, torch; print('vllm:', vllm.__version__); print('torch:', torch.__version__)"
    nvidia-smi -L
    echo "--- capacity lines from server.log ---"
    grep -E "KV cache|Maximum concurrency|Model loading took|memory profiling|weights|CUDA graph|quantization|Using .* backend" "$OUT/server.log" | sed -E 's/^.*\] //' | head -40
} > "$OUT/server_facts.txt" 2>&1

cd "$REPO/backend"
# shellcheck disable=SC2086
"$PY" -m scripts.vllm_bench \
    --base-url "http://localhost:$PORT" \
    --label "$LABEL" \
    --server-args "$MODEL ${FLAGS[*]}" \
    --output-dir "$OUT" \
    $BENCH_ARGS 2>&1 | tee "$OUT/bench_stdout.txt"
status=${PIPESTATUS[0]}
echo "bench_exit_$status" > "$OUT/STATUS"
log "done (bench exit $status); artifacts in $OUT"
exit "$status"
