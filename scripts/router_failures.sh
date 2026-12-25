#!/usr/bin/env bash
# Break one of two real vLLM replicas under load and see what the clients notice.
#
#   bash scripts/router_failures.sh TRACE OUT_DIR LABEL=ROUTER_BACKEND_DIR [...]
#
# Each LABEL is one version of the router, for example
#   before=/tmp/old/backend after=$PWD/backend
# LABEL=vllm-router is the official one, with a lower balance threshold for this
# small traffic. Install it apart from vLLM and name it with OFFICIAL_ROUTER.
# For every seed and version these failures are injected at FAIL_AT:
#   hang  SIGSTOP the engine process. The API server lives on and /health says 200.
#   kill  SIGKILL the whole replica, then start it again.
#   engine  SIGKILL the engine process only. vLLM itself decides what clients get.
#         The replica is started again after HANG_S.
# The two replicas share one GPU, so this shows failure handling, not capacity.
set -uo pipefail

TRACE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); shift 2
MODEL="${MODEL:-Qwen/Qwen3-4B-AWQ}"
VENV="${VENV:-$HOME/IlliniGuide/backend/.venv}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SEEDS="${SEEDS:-0 1 2}" FAILURES="${FAILURES:-hang kill engine}" RATE="${RATE:-0.3}" DURATION="${DURATION:-150}"
FAIL_AT="${FAIL_AT:-40}" HANG_S="${HANG_S:-60}" TIMEOUT="${TIMEOUT:-30}"
OFFICIAL_ROUTER="${OFFICIAL_ROUTER:-vllm-router}"
export HF_HOME="${HF_HOME:-/tmp/ig/hf}" PATH="/tmp/ig/bin:$PATH"
PORTS=(8000 8100)
servers=("" "") router=""

ready() { for _ in $(seq 180); do curl -sf -m 2 "$1" >/dev/null && return 0; sleep 1; done; echo "$1 is not ready" >&2; return 1; }
end() { [ -n "$1" ] && kill -"$2" -- "-$1" 2>/dev/null; }
stop() { end "$router" TERM; for s in "${servers[@]}"; do end "$s" CONT; end "$s" TERM; done; sleep 6; for s in "${servers[@]}"; do end "$s" KILL; done; }
trap stop EXIT

serve() {  # serve INDEX: a new process group, so that its pid names all its processes
  # Development mode only for /reset_prefix_cache, so nobody else may reach it.
  VLLM_SERVER_DEV_MODE=1 setsid "$VENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port "${PORTS[$1]}" --max-model-len 12288 --gpu-memory-utilization 0.45 \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 >> "$OUT/server$1.log" 2>&1 < /dev/null &
  servers[$1]=$!
}
revive() {  # serve again until it answers: a start can fail, and Kubernetes would retry as well
  for _ in 1 2 3; do
    serve "$1"
    while kill -0 "${servers[$1]}" 2>/dev/null; do curl -sf -m 2 "localhost:${PORTS[$1]}/health" >/dev/null && return 0; sleep 1; done
    echo "$(date +%s.%N) restart failed" >> "$dir/events.log"; echo "a restart of replica $1 failed"
  done
}
engine_of() { pgrep -g "$1" -f "EngineCore" | head -n 1; }

for port in "${PORTS[@]}" 9000; do
  if curl -s -m 2 "localhost:$port/health" >/dev/null; then echo "port $port is in use; stop that process first" >&2; exit 3; fi
done
for n in 0 1; do serve $n; ready "localhost:${PORTS[$n]}/health" || exit 1; done

versions=("$@")
for seed in $SEEDS; do for failure in $FAILURES; do for n in "${!versions[@]}"; do
  # Another version goes first each time, and nobody inherits a warm cache.
  version="${versions[$(( (n + seed) % ${#versions[@]} ))]}"
  for port in "${PORTS[@]}"; do curl -sf -X POST "localhost:$port/reset_prefix_cache" >/dev/null || echo "cache of $port not cleared"; done
  label="${version%%=*}"; dir="$OUT/$failure-$label-$seed"; mkdir -p "$dir"; echo "== $failure $label seed $seed"
  if [ "${version#*=}" = vllm-router ]; then
    setsid "$OFFICIAL_ROUTER" --host 127.0.0.1 --port 9000 --worker-urls http://localhost:8000 http://localhost:8100 \
      --balance-abs-threshold 1 --balance-rel-threshold 1.1 --log-level info > "$dir/router.log" 2>&1 < /dev/null &
  else
    ROUTER_POLICY=prefix ROUTER_CAPACITY_BLOCKS=100 ROUTER_REPLICAS="http://localhost:8000,http://localhost:8100" PYTHONPATH="${version#*=}" \
      setsid "$VENV/bin/python" -m uvicorn --factory router.main:create_app --port 9000 --log-level info > "$dir/router.log" 2>&1 < /dev/null &
  fi
  router=$!
  ready localhost:9000/v1/models || exit 1
  # Which replicas the router uses, twice per second.
  (while sleep 0.5; do echo "$(date +%s.%N) $(curl -s -m 1 localhost:9000/health)"; done > "$dir/health.log") & watcher=$!
  (sleep "$FAIL_AT"
   echo "$(date +%s.%N) fail" >> "$dir/events.log"
   if [ "$failure" = hang ]; then
     engine=$(engine_of "${servers[0]}"); kill -STOP "$engine"; sleep "$HANG_S"; kill -CONT "$engine"
     echo "$(date +%s.%N) resumed" >> "$dir/events.log"
   elif [ "$failure" = engine ]; then
     kill -KILL "$(engine_of "${servers[0]}")"
   else
     kill -KILL -- "-${servers[0]}"
   fi) & injector=$!
  echo "$(date +%s.%N) start" >> "$dir/events.log"
  (cd "$REPO/backend" && "$VENV/bin/python" -m scripts.agent_bench replay "$TRACE" --base-url http://localhost:9000 --session-rate "$RATE" \
    --duration "$DURATION" --ramp 5 --repeats 1 --seed "$seed" --timeout "$TIMEOUT" --label "$failure-$label" --output-dir "$dir") > "$dir/run.log" 2>&1 & replay=$!
  if [ "$failure" = kill ]; then wait $injector; sleep 3; revive 0; fi
  if [ "$failure" = engine ]; then
    wait $injector; sleep "$HANG_S"
    # Did the API server leave by itself, as a pod restart needs?
    echo "$(date +%s.%N) api server $(curl -s -m 2 -o /dev/null -w '%{http_code}' localhost:8000/health)" >> "$dir/events.log"
    end "${servers[0]}" KILL; sleep 3; revive 0
  fi
  wait $replay; wait $injector; kill $watcher
  grep "^rate" "$dir/run.log" || echo "replay FAILED"
  curl -s localhost:9000/metrics | grep -E "^router_[a-z_]+total" > "$dir/router_metrics.txt"
  end "$router" TERM; sleep 2
  for n in 0 1; do ready "localhost:${PORTS[$n]}/health" || { echo "replica $n did not come back"; exit 1; }; done
done; done; done
echo "router failures finished"
