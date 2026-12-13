#!/usr/bin/env bash
# Concurrency sweep on Qwen3-8B-FP8 with FP8 KV cache, used to choose the
# gateway's CHAT_MAX_INFLIGHT (highest goodput while >=95% of requests meet
# TTFT <= 1 s and TPOT <= 50 ms; see summarize_inference_bench.py).
#
#   nohup bash scripts/qwen3_limit_sweep.sh > /tmp/ig/sweep.log 2>&1 &
#   CONC=4,8,12 LABEL=qwen3-8b-fp8kv-sweep-low bash scripts/qwen3_limit_sweep.sh   # finer low end
#
# KV scale values change what is stored, not how much work is done, so the
# timing sweep uses the stock checkpoint; quality for calibrated scales is in
# artifacts/inference_bench/quality/qwen3-8b-fp8kv-*.json.

set -uo pipefail
REPO="${REPO:-$HOME/IlliniGuide}"
CONC="${CONC:-16,24,32,40,48,56,64}"
LABEL="${LABEL:-qwen3-8b-fp8kv-sweep}"
BENCH_ARGS="--concurrency $CONC --input-words 600 --shared-prefix-words 300 --output-tokens 256 --seed 1" \
    bash "$REPO/scripts/run_vllm_config.sh" "$LABEL" Qwen/Qwen3-8B-FP8 \
    --kv-cache-dtype fp8 --max-model-len 4096 --gpu-memory-utilization 0.90
cd "$REPO/backend" && "${PY:-.venv/bin/python}" -m scripts.summarize_inference_bench \
    ../artifacts/inference_bench > ../artifacts/inference_bench/REPORT.md
echo "[qwen3_limit_sweep] finished"
