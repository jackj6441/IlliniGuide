#!/usr/bin/env bash
# Rebuild everything the agent experiments need on an ICRN GPU session.
#
#   bash scripts/icrn_agent_env.sh [MODEL]
#
# /tmp is a fast local disk but is wiped when the session ends; $HOME is a slow
# network disk that survives. So the venv stays in $HOME, and the model, the
# embedding files and the course database are rebuilt under /tmp/ig.
set -euo pipefail

MODEL="${1:-Qwen/Qwen3-14B-AWQ}"
WORK=/tmp/ig
VENV="${VENV:-$HOME/IlliniGuide/backend/.venv}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MINILM=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41

mkdir -p "$WORK/bin" "$WORK/onnx" "$WORK/minilm"

# One vLLM dependency asks nvcc for its version at start-up. ICRN has no nvcc,
# and the missing command aborts the engine, so give it something to call.
if ! command -v nvcc >/dev/null; then
  printf '#!/bin/sh\necho nvcc-not-available\n' > "$WORK/bin/nvcc"
  chmod +x "$WORK/bin/nvcc"
fi

HF_HOME="$WORK/hf" "$VENV/bin/hf" download "$MODEL" > "$WORK/download.log" 2>&1 &
download=$!

# transformers takes about a minute to import from the network disk; the ONNX
# embedding used by the public site gives the same vectors without it.
"$VENV/bin/python" -m pip install -q --no-deps --target "$WORK/onnx" onnxruntime flatbuffers
curl -sfL -o "$WORK/minilm/model.onnx" "$MINILM/onnx/model.onnx"
curl -sfL -o "$WORK/minilm/tokenizer.json" "$MINILM/tokenizer.json"

if [ ! -f "$WORK/corpus.sqlite" ]; then
  (cd "$REPO/backend" && EMBEDDING_BACKEND=sentence_transformer \
    "$VENV/bin/python" -m scripts.build_serverless_db --output "$WORK/corpus.sqlite")
fi

wait "$download"
echo "ready: $MODEL, $WORK/corpus.sqlite, $WORK/minilm"
