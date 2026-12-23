#!/usr/bin/env bash
# Compile the CUDA kernel. Uses the nvcc from the pip package (installed with
# vLLM's dependencies) unless NVCC points to another one.
set -euo pipefail
cd "$(dirname "$0")/ig_fused_ops"
if [ -z "${NVCC:-}" ]; then
    NVCC=$("${PYTHON:-python}" -c "import nvidia, pathlib; \
print(next(p for r in nvidia.__path__ for p in pathlib.Path(r).glob('cu*/bin/nvcc')))")
fi
# The CUDA runtime is linked statically: it shares PyTorch's context and
# streams through the driver, so the two runtime versions need not match.
"$NVCC" -O3 -std=c++17 --shared -Xcompiler -fPIC -arch=sm_90 --cudart=static \
    -allow-unsupported-compiler -o libig_fused_ops.so silu_mul_group_quant.cu
ls -l libig_fused_ops.so
