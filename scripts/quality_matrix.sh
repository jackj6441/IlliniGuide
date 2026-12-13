#!/usr/bin/env bash
# Collect greedy RAG answers per serving configuration, then score each
# quantized configuration against its BF16 reference with quality_probe.
#
#   nohup bash scripts/quality_matrix.sh > /tmp/ig/quality.log 2>&1 &
#
# The 7B BF16 reference does not fit the 16 GB slice, so it runs with
# --cpu-offload-gb (slow, correctness-only; never benchmarked for speed).

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
VLLM="${VLLM:-$REPO/backend/.venv/bin/vllm}"
ROOT="${ROOT:-$REPO/artifacts/inference_bench/quality}"
WORKLOAD="${WORKLOAD:-$REPO/artifacts/inference_bench/rag_workload.jsonl}"
N="${N:-50}"
mkdir -p "$ROOT"

if [ ! -s "$WORKLOAD" ]; then
    (cd "$REPO/backend" && "$PY" -m scripts.build_rag_workload --output "$WORKLOAD" --count 200) \
        || { echo "workload build failed; aborting" >&2; exit 1; }
fi

collect() {  # label model [flags...]
    local label=$1 model=$2; shift 2
    if [ -s "$ROOT/$label.jsonl" ]; then echo "[quality] skip $label (exists)"; return; fi
    echo "[quality] $label: $model $*"
    "$VLLM" serve "$model" --port 8000 --max-model-len 4096 "$@" > "$ROOT/$label.server.log" 2>&1 &
    local pid=$! waited=0
    until curl -sf localhost:8000/v1/models >/dev/null 2>&1; do
        sleep 5; waited=$((waited + 5))
        if ! kill -0 "$pid" 2>/dev/null || [ "$waited" -ge 900 ]; then
            echo "[quality] $label failed to start"; tail -5 "$ROOT/$label.server.log"
            kill "$pid" 2>/dev/null; return
        fi
    done
    (cd "$REPO/backend" && "$PY" -m scripts.quality_probe collect --workload "$WORKLOAD" \
        --n "$N" --out "$ROOT/$label.jsonl")
    kill "$pid"; wait "$pid" 2>/dev/null; sleep 5
}

score() {  # reference candidate
    echo "=== $2 vs $1 ==="
    (cd "$REPO/backend" && "$PY" -m scripts.quality_probe compare \
        --reference "$ROOT/$1.jsonl" --candidate "$ROOT/$2.jsonl") | tee "$ROOT/$2.vs.$1.json"
}

GMU=(--gpu-memory-utilization 0.90)
collect q3b-bf16 Qwen/Qwen2.5-3B-Instruct --dtype bfloat16 "${GMU[@]}"
collect q3b-fp8w Qwen/Qwen2.5-3B-Instruct --dtype bfloat16 --quantization fp8 "${GMU[@]}"
collect q3b-fp8w-fp8kv Qwen/Qwen2.5-3B-Instruct --dtype bfloat16 --quantization fp8 --kv-cache-dtype fp8 "${GMU[@]}"
collect q7b-bf16-offload Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --cpu-offload-gb 8 --enforce-eager "${GMU[@]}"
collect q7b-fp8w Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization fp8 "${GMU[@]}"
collect q7b-awq Qwen/Qwen2.5-7B-Instruct-AWQ "${GMU[@]}"
collect qwen3-8b-fp8 Qwen/Qwen3-8B-FP8 "${GMU[@]}"

# Offline block-FP8 checkpoints from backend/scripts/fp8_block_quantize.py
# (see scripts/fp8_block_matrix.sh). Skipped when not converted yet.
FP8_DIR="${FP8_DIR:-/tmp/ig/fp8}"
if [ -d "$FP8_DIR/q3b" ]; then
    collect q3b-fp8block "$FP8_DIR/q3b" "${GMU[@]}"
    collect q3b-fp8block-fp8kv "$FP8_DIR/q3b" --kv-cache-dtype fp8 "${GMU[@]}"
fi
[ -d "$FP8_DIR/q7b" ] && collect q7b-fp8block "$FP8_DIR/q7b" "${GMU[@]}"

# Noise floor: the same configuration run twice. Measured on ICRN it is exact
# (identical answers), so any similarity below 1.0 comes from the config change.
if [ "${NOISE_FLOOR:-0}" = 1 ]; then
    collect q3b-bf16-rerun Qwen/Qwen2.5-3B-Instruct --dtype bfloat16 "${GMU[@]}"
    collect qwen3-8b-fp8-rerun Qwen/Qwen3-8B-FP8 "${GMU[@]}"
fi

# FP8 KV with calibrated scales (scripts/kv_calibration_matrix.sh).
if [ -d "$FP8_DIR/q3b-kvcal" ]; then
    collect q3b-fp8block-fp8kv-cal "$FP8_DIR/q3b-kvcal" --kv-cache-dtype fp8 "${GMU[@]}"
fi
if [ -d "$FP8_DIR/qwen3-8b-kvcal" ]; then
    collect qwen3-8b-fp8kv-uncal Qwen/Qwen3-8B-FP8 --kv-cache-dtype fp8 "${GMU[@]}"
    collect qwen3-8b-fp8kv-cal "$FP8_DIR/qwen3-8b-kvcal" --kv-cache-dtype fp8 "${GMU[@]}"
fi

score q3b-bf16 q3b-fp8w
score q3b-bf16 q3b-fp8w-fp8kv
score q7b-bf16-offload q7b-fp8w
score q7b-bf16-offload q7b-awq
score q7b-bf16-offload qwen3-8b-fp8
for pair in "q3b-bf16 q3b-fp8block" "q3b-bf16 q3b-fp8block-fp8kv" "q7b-bf16-offload q7b-fp8block" \
    "q3b-bf16 q3b-fp8block-fp8kv-cal" "q3b-fp8block q3b-fp8block-fp8kv" "q3b-fp8block q3b-fp8block-fp8kv-cal" \
    "q3b-bf16 q3b-bf16-rerun" "qwen3-8b-fp8 qwen3-8b-fp8-rerun" "qwen3-8b-fp8 qwen3-8b-fp8kv-uncal" "qwen3-8b-fp8 qwen3-8b-fp8kv-cal"; do
    set -- $pair
    [ -s "$ROOT/$2.jsonl" ] && score "$1" "$2"
done
echo "[quality] finished"
