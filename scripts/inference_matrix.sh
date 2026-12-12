#!/usr/bin/env bash
# Inference-optimization ablation matrix for one ICRN H200 MIG 1g.18gb slice.
#
#   nohup bash scripts/inference_matrix.sh > /tmp/ig/matrix.log 2>&1 &
#
# Every configuration runs the identical vllm_bench workload, so differences
# come from the serving configuration alone. Results land in
# artifacts/inference_bench/<label>/; scripts/summarize_inference_bench.py
# turns them into the report tables.
#
# Groups (run selectively with ONLY="a b"):
#   a  precision on the same model: Qwen2.5-3B BF16 vs FP8 weights vs FP8 KV
#   b  prefix caching on/off with a long shared system prompt
#   c  7B/8B class models that only fit this 16 GB slice when quantized
#   d  max-num-seqs cap (scheduler admission) on the FP8 3B model

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
RUN="$REPO/scripts/run_vllm_config.sh"
ONLY="${ONLY:-a b c d}"

COMMON=(--max-model-len 4096 --gpu-memory-utilization 0.90)
STD_BENCH="--concurrency 1,4,16,64 --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1"

want() { [[ " $ONLY " == *" $1 "* ]]; }

if want a; then
    BENCH_ARGS="$STD_BENCH" bash "$RUN" q3b-bf16 Qwen/Qwen2.5-3B-Instruct \
        --dtype bfloat16 "${COMMON[@]}"
    BENCH_ARGS="$STD_BENCH" bash "$RUN" q3b-fp8w Qwen/Qwen2.5-3B-Instruct \
        --dtype bfloat16 --quantization fp8 "${COMMON[@]}"
    BENCH_ARGS="$STD_BENCH" bash "$RUN" q3b-fp8w-fp8kv Qwen/Qwen2.5-3B-Instruct \
        --dtype bfloat16 --quantization fp8 --kv-cache-dtype fp8 "${COMMON[@]}"
fi

if want b; then
    # Long shared prefix (~2.6k tokens) makes prefill dominate TTFT.
    LONG_PREFIX="--concurrency 1,16,64 --input-words 100 --shared-prefix-words 2000 --output-tokens 64 --seed 2"
    BENCH_ARGS="$LONG_PREFIX" bash "$RUN" q3b-prefix-on Qwen/Qwen2.5-3B-Instruct \
        --dtype bfloat16 --enable-prefix-caching "${COMMON[@]}"
    BENCH_ARGS="$LONG_PREFIX" bash "$RUN" q3b-prefix-off Qwen/Qwen2.5-3B-Instruct \
        --dtype bfloat16 --no-enable-prefix-caching "${COMMON[@]}"
fi

if want c; then
    BENCH_ARGS="$STD_BENCH" bash "$RUN" q7b-awq Qwen/Qwen2.5-7B-Instruct-AWQ \
        "${COMMON[@]}"
    BENCH_ARGS="$STD_BENCH" bash "$RUN" q7b-fp8w Qwen/Qwen2.5-7B-Instruct \
        --dtype bfloat16 --quantization fp8 "${COMMON[@]}"
    BENCH_ARGS="$STD_BENCH" bash "$RUN" qwen3-8b-fp8 Qwen/Qwen3-8B-FP8 \
        "${COMMON[@]}"
fi

if want d; then
    for seqs in 16 256; do
        BENCH_ARGS="--concurrency 64 --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1" \
            bash "$RUN" "q3b-fp8w-maxseqs$seqs" Qwen/Qwen2.5-3B-Instruct \
            --dtype bfloat16 --quantization fp8 --max-num-seqs "$seqs" "${COMMON[@]}"
    done
fi

echo "[inference_matrix] finished groups: $ONLY"
