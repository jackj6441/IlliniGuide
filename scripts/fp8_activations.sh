#!/usr/bin/env bash
# Qwen3-14B-AWQ with its usual FP16 activations against FP8 ones, on a Hopper GPU.
#
#   bash scripts/fp8_activations.sh TRACE CASES OUT_DIR
#
# VLLM_MARLIN_INPUT_DTYPE=fp8 rounds the input of every linear layer to FP8 and
# multiplies in FP8. The weights stay INT4. First speed alone, each engine started
# twice in turn, then the answers, because a faster engine that answers differently
# is not a gain. TRACE is a recorded agent trace, CASES the labelled questions
# (scripts.tool_call_eval build).
set -uo pipefail
TRACE=$(realpath "$1") CASES=$(realpath "$2"); mkdir -p "$3"; OUT=$(realpath "$3")
VENV="${VENV:-$HOME/IlliniGuide/backend/.venv}" MODEL="${MODEL:-Qwen/Qwen3-14B-AWQ}"
NGRAM='{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
cd "$(dirname "$0")/../backend" || exit 1
curl -sf localhost:8000/health > /dev/null && { echo "port 8000 is in use" >&2; exit 3; }

server=""
stop() { [ -n "$server" ] && kill -- "-$server" 2>/dev/null; for _ in $(seq 40); do kill -0 -- "-$server" 2>/dev/null || break; sleep 1; done; server=""; }
trap stop EXIT
for round in 1 2; do for label in fp16 fp8; do
  dtype=(); [ $label = fp8 ] && dtype=(VLLM_MARLIN_INPUT_DTYPE=fp8)
  env "${dtype[@]}" setsid "$VENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 12288 --gpu-memory-utilization 0.93 --max-num-seqs 32 \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --speculative-config "$NGRAM" > "$OUT/server_${label}_$round.log" 2>&1 < /dev/null &
  server=$!
  for _ in $(seq 180); do curl -sf localhost:8000/health > /dev/null && break; sleep 2; done
  grep -oE "GPU KV cache size: [0-9,]+ tokens" "$OUT/server_${label}_$round.log"
  "$VENV/bin/python" -m scripts.step_bench http://localhost:8000 "$OUT/steps.jsonl" --label $label --seed $round
  "$VENV/bin/python" -m scripts.agent_quality collect "$TRACE" "$OUT/trace_${label}_$round.jsonl"
  "$VENV/bin/python" -m scripts.agent_quality collect "$CASES" "$OUT/cases_${label}_$round.jsonl"
  stop
done; done
"$VENV/bin/python" -m scripts.agent_quality compare "$OUT/trace_fp16_1.jsonl" "$OUT/trace_fp16_2.jsonl" "$OUT"/trace_fp8_?.jsonl --trace "$TRACE"
"$VENV/bin/python" -m scripts.tool_call_eval score evaluation/tool_call_cases.v1.json "$OUT"/cases_*.jsonl
echo "fp8 activations finished"
