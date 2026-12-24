"""Which step of vLLM's online FP8 path breaks a layer? One layer, no server.

    python -m scripts.fp8_online_repro [--model Qwen/Qwen2.5-3B-Instruct]

``--quantization fp8`` on a BF16 checkpoint gave garbage text with vLLM 0.19.1,
while an FP8 checkpoint made offline worked. This script repeats what
``Fp8OnlineLinearMethod`` does to one weight and checks after every step:

1. quantize the weight on the GPU with one scale, then dequantize it;
2. compare that scale and those bytes with a plain PyTorch implementation;
3. multiply with the CUTLASS FP8 kernel and compare with a BF16 product.

The first step whose error jumps is the broken one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

FP8_MAX = 448.0


def reference_quant(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 the simple way: scale = max|w| / 448."""
    scale = weight.float().abs().max() / FP8_MAX
    return (weight.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm()).item()


def load_weight(model: str, name: str) -> torch.Tensor:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))
    index = root / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][name] if index.exists() else "model.safetensors"
    with safe_open(root / file, framework="pt") as fh:
        return fh.get_tensor(name)


def check(name: str, weight: torch.Tensor) -> dict[str, float | str | list[int]]:
    from vllm import _custom_ops as ops

    weight = weight.cuda().to(torch.bfloat16)
    want_q, want_scale = reference_quant(weight)
    got_q, got_scale = ops.scaled_fp8_quant(weight, scale=None)
    x = torch.randn(64, weight.shape[1], device="cuda", dtype=torch.bfloat16)
    x_q, x_scale = ops.scaled_fp8_quant(x, scale=None)
    exact = x @ weight.t()
    product = ops.cutlass_scaled_mm(x_q, got_q.t(), out_dtype=torch.bfloat16, scale_a=x_scale, scale_b=got_scale)
    reference_product = ops.cutlass_scaled_mm(
        x_q, want_q.t().contiguous(), out_dtype=torch.bfloat16, scale_a=x_scale, scale_b=want_scale.reshape(1)
    )
    return {
        "layer": name, "shape": list(weight.shape),
        "scale_vllm": got_scale.item(), "scale_reference": want_scale.item(),
        "weight_error_vllm": relative_error(got_q.float() * got_scale, weight),
        "weight_error_reference": relative_error(want_q.float() * want_scale, weight),
        "bytes_equal": (got_q.view(torch.uint8) == want_q.view(torch.uint8)).float().mean().item(),
        "product_error_vllm": relative_error(product, exact),
        "product_error_reference": relative_error(reference_product, exact),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    base = f"model.layers.{args.layer}"
    parts = {n: load_weight(args.model, f"{base}.{n}.weight") for n in (
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    )}
    layers = parts | {
        # vLLM merges these, so the online path quantizes them with one scale.
        "qkv_proj (merged)": torch.cat([parts[f"self_attn.{p}_proj"] for p in "qkv"]),
        "gate_up_proj (merged)": torch.cat([parts["mlp.gate_proj"], parts["mlp.up_proj"]]),
    }
    torch.manual_seed(0)
    for name, weight in layers.items():
        print(json.dumps(check(name, weight)))


if __name__ == "__main__":
    main()
