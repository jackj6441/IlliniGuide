#!/usr/bin/env bash
# Offline block-FP8 (the working FP8 path on vLLM 0.19.1): convert, gate on
# quality, then benchmark with the same workload as inference_matrix.sh.
#
#   nohup bash scripts/fp8_block_matrix.sh > /tmp/ig/fp8block.log 2>&1 &
#
# Converted checkpoints live in $FP8_DIR (local disk, not NFS home).

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
RUN="$REPO/scripts/run_vllm_config.sh"
export FP8_DIR="${FP8_DIR:-/tmp/ig/fp8}"

for pair in "q3b Qwen/Qwen2.5-3B-Instruct" "q7b Qwen/Qwen2.5-7B-Instruct"; do
    set -- $pair
    if [ ! -s "$FP8_DIR/$1/config.json" ]; then
        (cd "$REPO/backend" && "$PY" -m scripts.fp8_block_quantize --model "$2" --out "$FP8_DIR/$1") \
            || { echo "conversion of $2 failed; aborting" >&2; exit 1; }
    fi
done

# Quality gate first: a fast but wrong configuration is not an optimization.
bash "$REPO/scripts/quality_matrix.sh"

COMMON=(--max-model-len 4096 --gpu-memory-utilization 0.90)
STD_BENCH="--concurrency 1,4,16,64 --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1"
BENCH_ARGS="$STD_BENCH" bash "$RUN" q3b-fp8block "$FP8_DIR/q3b" "${COMMON[@]}"
BENCH_ARGS="$STD_BENCH" bash "$RUN" q3b-fp8block-fp8kv "$FP8_DIR/q3b" --kv-cache-dtype fp8 "${COMMON[@]}"
BENCH_ARGS="$STD_BENCH" bash "$RUN" q7b-fp8block "$FP8_DIR/q7b" "${COMMON[@]}"
BENCH_ARGS="--concurrency 64 --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1" \
    bash "$RUN" q3b-fp8block-maxseqs16 "$FP8_DIR/q3b" --max-num-seqs 16 "${COMMON[@]}"
echo "[fp8_block_matrix] finished"
