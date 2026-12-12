#!/usr/bin/env bash
# Calibrated FP8 KV cache: calibrate scales, gate on quality, then benchmark
# the KV-bound Qwen3-8B-FP8 configuration with FP8 KV.
#
#   nohup bash scripts/kv_calibration_matrix.sh > /tmp/ig/kvcal.log 2>&1 &
#
# Needs /tmp/ig/fp8/q3b from scripts/fp8_block_matrix.sh. Qwen3-8B BF16 does
# not fit the 16 GB slice, so its calibration pass runs on CPU.

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
RUN="$REPO/scripts/run_vllm_config.sh"
WORKLOAD="${WORKLOAD:-$REPO/artifacts/inference_bench/rag_workload.jsonl}"
export FP8_DIR="${FP8_DIR:-/tmp/ig/fp8}"
cd "$REPO/backend" || exit 1

calibrate() {  # calib_model target out device count
    [ -s "$3/kv_calibration.json" ] && { echo "[kvcal] skip $3 (exists)"; return 0; }
    echo "[kvcal] calibrating $1 -> $3 on $4"
    "$PY" -m scripts.kv_scale_calibrate --calib-model "$1" --target "$2" --out "$3" \
        --workload "$WORKLOAD" --device "$4" --count "$5"
}

[ -d "$FP8_DIR/q3b" ] || { echo "missing $FP8_DIR/q3b; run fp8_block_matrix.sh first" >&2; exit 1; }
calibrate Qwen/Qwen2.5-3B-Instruct "$FP8_DIR/q3b" "$FP8_DIR/q3b-kvcal" cuda 32 || exit 1

QWEN3_FP8=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-8B-FP8'))") || exit 1
calibrate Qwen/Qwen3-8B "$QWEN3_FP8" "$FP8_DIR/qwen3-8b-kvcal" cpu 16 || exit 1

bash "$REPO/scripts/quality_matrix.sh"

STD_BENCH="--concurrency 1,4,16,64 --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1"
BENCH_ARGS="$STD_BENCH" bash "$RUN" qwen3-8b-fp8kv-cal "$FP8_DIR/qwen3-8b-kvcal" \
    --kv-cache-dtype fp8 --max-model-len 4096 --gpu-memory-utilization 0.90
echo "[kv_calibration_matrix] finished"
