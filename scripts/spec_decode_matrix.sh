#!/usr/bin/env bash
# N-gram (prompt-lookup) speculative decoding on the production RAG workload.
#
#   nohup bash scripts/spec_decode_matrix.sh > /tmp/ig/spec.log 2>&1 &
#
# RAG answers restate retrieved catalog text, so the next few tokens often
# already appear in the prompt. Prompt lookup proposes them as draft tokens
# and the target model verifies all of them in one forward pass: no draft
# model, no extra weights. It trades extra compute per step for fewer
# memory-bound decode steps, so the win should shrink as batch size grows.
#
# Both runs use the same JSONL workload, temperature 0, and natural EOS
# (no ignore_eos), so outputs are the model's real answers.

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
RUN="$REPO/scripts/run_vllm_config.sh"
PY="${PY:-$REPO/backend/.venv/bin/python}"
WORKLOAD="${WORKLOAD:-$REPO/artifacts/inference_bench/rag_workload.jsonl}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"

if [ ! -s "$WORKLOAD" ]; then
    (cd "$REPO/backend" && "$PY" -m scripts.build_rag_workload --output "$WORKLOAD" --count 200) \
        || { echo "workload build failed; aborting" >&2; exit 1; }
fi

COMMON=(--dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90)
BENCH="--workload-file $WORKLOAD --no-ignore-eos --output-tokens 384 --concurrency 1,4,16,64 --min-prompts 32"

BENCH_ARGS="$BENCH" bash "$RUN" rag-q3b-baseline "$MODEL" "${COMMON[@]}"
BENCH_ARGS="$BENCH" bash "$RUN" rag-q3b-ngram4 "$MODEL" "${COMMON[@]}" \
    --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}'

echo "[spec_decode_matrix] finished"
