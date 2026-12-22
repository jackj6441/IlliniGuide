#!/usr/bin/env bash
# Build the two Lambda packages into infra/aws/build/.
#
#   deps.zip   Python packages (a layer: changes rarely)
#   app.zip    code, frontend, embedding model, corpus (changes on each release)
#
# Two files because each direct upload is limited to 50 MB; staying below it
# means no S3 bucket to pay for. Unzipped, both together must be < 250 MB.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/infra/aws/build"
PYTHON="${PYTHON:-$ROOT/backend/.venv/bin/python}"  # needs the serverless extra
MODEL_URL=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
PACKAGES=(fastapi pgvector prometheus-client pydantic sqlalchemy uvicorn httpx
          numpy onnxruntime tokenizers)

mkdir -p "$OUT/model"
rm -rf "${OUT:?}/app" "${OUT:?}/app.zip"

fetch() {  # url file sha256: never build from a model file that changed
    [ -s "$2" ] || curl -fsSL -o "$2" "$1"
    echo "$3  $2" | shasum -a 256 -c - >/dev/null || { echo "bad checksum: $2" >&2; exit 1; }
}
fetch "$MODEL_URL/onnx/model_qint8_arm64.onnx" "$OUT/model/model.onnx" \
    4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474
fetch "$MODEL_URL/tokenizer.json" "$OUT/model/tokenizer.json" \
    be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037

# The layer is rebuilt only when its inputs change: a new zip, even of the same
# files, would make Terraform upload 48 MB again.
deps_key=$(cat "$ROOT/backend/constraints.txt" "$ROOT/infra/aws/build.sh" | shasum -a 256 | cut -c1-16)
if [ ! -s "$OUT/deps.zip" ] || [ "$(cat "$OUT/deps.key" 2>/dev/null)" != "$deps_key" ]; then
    echo "== dependencies (Linux arm64)"
    rm -rf "${OUT:?}/deps" "${OUT:?}/deps.zip"
    "$PYTHON" -m pip install -q --disable-pip-version-check --target "$OUT/deps/python" \
        --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 \
        --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 \
        --python-version 3.13 --only-binary=:all: \
        -c "$ROOT/backend/constraints.txt" "${PACKAGES[@]}"
    chmod -R a+rX "$OUT/deps"
    # Left out because serving never imports them: tests, build tools, hub client.
    (cd "$OUT/deps" && zip -qr9 ../deps.zip python -x '*/__pycache__/*' '*/tests/*' 'python/bin/*' \
        'python/hf_xet*' 'python/huggingface_hub*' 'python/sympy*' 'python/mpmath*' 'python/numpy/f2py/*' \
        'python/onnxruntime/tools/*' 'python/onnxruntime/transformers/*' \
        'python/onnxruntime/quantization/*' 'python/onnxruntime/datasets/*')
    echo "$deps_key" > "$OUT/deps.key"
fi

echo "== frontend"
(cd "$ROOT/frontend" && { [ -d node_modules ] || npm ci --silent; } && npm run --silent build >/dev/null)

echo "== application and corpus"
mkdir -p "$OUT/app"
cp -R "$ROOT/backend/app" "$OUT/app/app"
cp -R "$ROOT/frontend/dist" "$OUT/app/web"
cp -R "$OUT/model" "$OUT/app/model"
cp "$ROOT/infra/aws/run.sh" "$OUT/app/run.sh"
(cd "$ROOT/backend" && EMBEDDING_BACKEND=onnx EMBEDDING_ONNX_DIR="$OUT/model" \
    "$PYTHON" -m scripts.build_serverless_db --output "$OUT/app/corpus.sqlite" 2>/dev/null)
chmod -R a+rX "$OUT/app"
chmod 755 "$OUT/app/run.sh"

(cd "$OUT/app" && zip -qr9 ../app.zip . -x '*/__pycache__/*')
for name in deps app; do
    unzip -l "$OUT/$name.zip" | tail -1 | awk -v n="$name" '{printf "%s: %.0f MB unzipped, ", n, $1/1e6}'
    du -m "$OUT/$name.zip" | awk '{print $1 " MB zipped"}'
done
