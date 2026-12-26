#!/usr/bin/env bash
# Roll out new versions of a real vLLM behind the router and see which ones it stops.
#
#   VENV=<vLLM 0.19.1> VENV_NEW=<vLLM 0.35> bash scripts/real_canary.sh TRACE OUT_DIR [VARIANT ...]
#
# The old version is vLLM 0.19.1 as deployed (CPU n-gram speculation). New versions:
#   upgrade    vLLM 0.35. It should pass.
#   ngram_gpu  0.19.1 with the other n-gram method. A known vLLM bug ends some tool calls
#              with an error inside a stream whose status is 200.
#   small_steps  0.19.1 that computes at most 64 tokens per step: right, but slow.
# Both engines share one GPU, so this shows the decision, not capacity. A passing
# version needs 300 attempts, hence the large SHARE and long DURATION.
set -uo pipefail
TRACE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); shift 2
VENV="${VENV:?}" VENV_NEW="${VENV_NEW:?}" MODEL="${MODEL:-Qwen/Qwen3-4B-AWQ}" REPO="$(cd "$(dirname "$0")/.." && pwd)"
SEEDS="${SEEDS:-0 1}" SHARE="${SHARE:-0.35}" RATE="${RATE:-0.3}" DURATION="${DURATION:-660}"
[ $# -gt 0 ] || set -- upgrade ngram_gpu small_steps
NGRAM='{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
old="" new="" router=""
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

end() { [ -n "$1" ] || return 0; kill -- "-$1" 2>/dev/null; for _ in $(seq 40); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 1; done; kill -KILL -- "-$1" 2>/dev/null; sleep 2; }
trap 'end "$router"; end "$new"; end "$old"' EXIT
for port in 8000 8100 9000; do curl -s -m 2 localhost:$port/health > /dev/null && { echo "port $port is in use" >&2; exit 3; }; done

serve() {  # serve PORT VENV [flags]: sets $started; a start can fail when memory is tight
  local port=$1 venv=$2 nvcc; shift 2
  # torch.compile calls nvcc for flags that it has not compiled before.
  nvcc=$(command -v nvcc || find "$venv"/lib/python3*/site-packages/nvidia -name nvcc -path '*/bin/*' | head -n 1)
  for _ in 1 2 3; do
    PATH="$venv/bin:$(dirname "$nvcc"):$PATH" setsid "$venv/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port "$port" --max-model-len 12288 --gpu-memory-utilization 0.45 --max-num-seqs 32 \
      --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 "$@" >> "$OUT/server$port.log" 2>&1 < /dev/null &
    started=$!
    while kill -0 $started 2>/dev/null; do curl -sf -m 2 localhost:$port/health > /dev/null && return 0; sleep 1; done
    echo "a start on port $port failed"
  done
  return 1
}

serve 8000 "$VENV" --speculative-config "$NGRAM" || exit 1; old=$started
for seed in $SEEDS; do for variant in "$@"; do
  dir="$OUT/$variant-$seed"; mkdir -p "$dir"; echo "== $variant $seed"
  case $variant in
    upgrade) serve 8100 "$VENV_NEW" --speculative-config "$NGRAM" ;;
    ngram_gpu) serve 8100 "$VENV" --speculative-config "${NGRAM/ngram/ngram_gpu}" ;;
    small_steps) serve 8100 "$VENV" --max-num-batched-tokens 64 --speculative-config "$NGRAM" ;;
    *) echo "unknown variant $variant" >&2; exit 2 ;;
  esac || { echo "$variant did not start"; end "$started"; continue; }
  new=$started
  ROUTER_POLICY=prefix ROUTER_CAPACITY_BLOCKS=100 ROUTER_REPLICAS=http://localhost:8000 ROUTER_CANARY_REPLICAS=http://localhost:8100 ROUTER_CANARY_SHARE=$SHARE \
    PYTHONPATH="$REPO/backend" setsid "$VENV/bin/python" -m uvicorn --factory router.main:create_app --port 9000 --log-level info > "$dir/router.log" 2>&1 < /dev/null &
  router=$!
  for _ in $(seq 60); do curl -sf -m 2 localhost:9000/v1/models > /dev/null && break; sleep 1; done
  (while sleep 1; do echo "$(date +%s) $(curl -s -m 1 localhost:9000/metrics | grep -E '^router_canary' | tr '\n' ' ')"; done > "$dir/canary.log") & watcher=$!
  (cd "$REPO/backend" && "$VENV/bin/python" -m scripts.agent_bench replay "$TRACE" --base-url http://localhost:9000 --session-rate "$RATE" --duration "$DURATION" --ramp 5 \
    --repeats 1 --seed "$seed" --timeout 30 --label "$variant" --output-dir "$dir") > "$dir/run.log" 2>&1
  kill $watcher; grep "^rate" "$dir/run.log" | cut -c1-120 || echo "replay FAILED"
  curl -s localhost:9000/metrics | grep "^router_" > "$dir/router_metrics.txt"; grep -E "canary_(active|passed|doubtful|rollbacks_total|missed_total)" "$dir/router_metrics.txt"
  grep -i "canary" "$dir/router.log" | tail -n 2
  end "$router"; router=; end "$new"; new=
done; done
echo "real canary finished"
