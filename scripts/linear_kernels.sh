#!/usr/bin/env bash
# Which matrix kernel should Qwen3-14B-AWQ use on an H200, and with which activations?
#
#   VENV=... bash scripts/linear_kernels.sh TRACE CASES OUT_DIR [VARIANT ...]
#
# The weights stay INT4 in every variant:
#   machete       vLLM's choice: FP16 activations
#   humming_f16   the kernels that are to replace Machete and Marlin, FP16 activations
#   humming_fp8   inputs of the linear layers rounded to FP8, multiplied in FP8
#   humming_int8  the same with INT8
# Hopper multiplies 8-bit numbers twice as fast as 16-bit ones. Rounding can change the
# answers, so each variant answers the recorded calls and the labelled questions too.
# The first round is for the answers, with n-gram speculation as deployed. The other
# rounds time the steps without it: how many drafts are accepted hides the kernel.
# SPECULATE=1 speculates in the timing rounds too, for the time per step.
# ADVICE=DIR (made by scripts/icrn_agent_env.sh) also has the agent answer the student
# conversations in backend/evaluation, all of them with the LLM; judge them with blind_pairs.
# MATH=gsm8k_test.jsonl also asks those questions (scripts/math_eval.py).
# Needs vLLM 0.35 with infra/vllm-patches/humming_awq_memory.patch, and an nvcc.
set -uo pipefail
TRACE=$(realpath "$1") CASES=$(realpath "$2"); mkdir -p "$3"; OUT=$(realpath "$3"); shift 3
VENV="${VENV:?a virtualenv with vLLM 0.35}" MODEL="${MODEL:-Qwen/Qwen3-14B-AWQ}" ROUNDS="${ROUNDS:-1 2 3}"
BENCH_PYTHON="${BENCH_PYTHON:-$VENV/bin/python}"
[ $# -gt 0 ] || set -- machete humming_f16 humming_fp8 humming_int8
NGRAM='{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
NVCC=$(command -v nvcc || find "$VENV"/lib/python3*/site-packages/nvidia -name nvcc -path '*/bin/*' | head -n 1)
export PATH="$VENV/bin:$(dirname "$NVCC"):$PATH"
# Converting the weights leaves holes in the memory. Without this the KV cache did not
# always fit any more: 1.45 GiB was reserved and unused.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../backend" || exit 1
curl -sf localhost:8000/health > /dev/null && { echo "port 8000 is in use" >&2; exit 3; }

server=""
stop() { [ -n "$server" ] && kill -- "-$server" 2>/dev/null; for _ in $(seq 40); do kill -0 -- "-$server" 2>/dev/null || break; sleep 1; done; server=""; }
trap stop EXIT
for round in $ROUNDS; do for variant in "$@"; do
  flags=() activations= speculation=()
  [ "$round" = 1 ] || [ -n "${SPECULATE:-}" ] && speculation=(--speculative-config "$NGRAM")
  case $variant in machete) ;; humming_f16) flags=(--quantization humming) ;; humming_fp8) flags=(--quantization humming) activations='{"dtype":"float8_e4m3"}' ;;
    humming_int8) flags=(--quantization humming) activations='{"dtype":"int8"}' ;; *) echo "unknown variant $variant" >&2; exit 2 ;; esac
  log="$OUT/server_${variant}_$round.log"; began=$SECONDS
  # The same KV cache for all, as much as the deployed 0.19.1 has.
  env ${activations:+VLLM_HUMMING_INPUT_QUANT_CONFIG="$activations"} setsid "$VENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --max-model-len 12288 --max-num-seqs 32 --kv-cache-memory 5304287232 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    "${speculation[@]}" "${flags[@]}" > "$log" 2>&1 < /dev/null &
  server=$!
  for _ in $(seq 450); do curl -sf localhost:8000/health > /dev/null && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  echo "== $variant $round, ready after $((SECONDS - began)) s"; grep -oE "linear +\| +[0-9]+ \| [A-Za-z]+Kernel|linear +\| +160 .{40}" "$log" | sort -u
  if ! curl -sf localhost:8000/health > /dev/null; then grep -E "Error" "$log" | tail -n 3; stop; continue; fi
  grep -oE "Model loading took [0-9.]+ GiB" "$log"
  if [ "$round" = 1 ]; then
    "$BENCH_PYTHON" -m scripts.agent_quality collect "$TRACE" "$OUT/trace_$variant.jsonl"
    "$BENCH_PYTHON" -m scripts.agent_quality collect "$CASES" "$OUT/cases_$variant.jsonl"
    [ -z "${MATH:-}" ] || "$BENCH_PYTHON" -m scripts.math_eval ask "$MATH" "$OUT/math_$variant.jsonl"
    [ -z "${ADVICE:-}" ] || for set in dev heldout; do
      # A long timeout: a fallback to the rules engine would hide the model.
      env PYTHONPATH="$ADVICE/onnx" DATABASE_URL="sqlite:///$ADVICE/corpus.sqlite" EMBEDDING_BACKEND=onnx EMBEDDING_ONNX_DIR="$ADVICE/minilm" \
        LLM_BACKEND=vllm_remote VLLM_BASE_URL=http://localhost:8000/v1 VLLM_MODEL="$MODEL" LLM_TOOLS=true LLM_TOOLS_ALL=true LLM_TIMEOUT_SECONDS=120 \
        "$BENCH_PYTHON" -m scripts.ask_conversations "evaluation/conversations_$set.v1.json" "$OUT/advice_${set}_$variant.json" --parallel 4
    done
  else
    "$BENCH_PYTHON" -m scripts.step_bench http://localhost:8000 "$OUT/steps.jsonl" --label "$variant" --seed "$round"
  fi
  stop
done; done
echo "linear kernels finished"
