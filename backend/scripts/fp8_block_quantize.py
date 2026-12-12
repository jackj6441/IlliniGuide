"""Offline block-wise FP8 quantization of a Hugging Face checkpoint.

Why this exists: on vLLM 0.19.1 the *online* path (`--quantization fp8` on a
BF16 checkpoint, Fp8OnlineLinearMethod) produced garbage text on this machine
for both Qwen2.5-3B and Qwen2.5-7B, independent of GEMM kernel (CUTLASS or
torch) and of CUDA graphs. The *checkpoint* path (Fp8LinearMethod, used by
Qwen/Qwen3-8B-FP8) produced correct answers. So we move quantization offline
and emit the same format Qwen3-FP8 / DeepSeek-V3 use:

    weight            float8_e4m3fn  [out, in]
    weight_scale_inv  float32        [ceil(out/B), ceil(in/B)]   (dequant multiplier)
    config.json       quantization_config = {quant_method: fp8,
                        activation_scheme: dynamic, weight_block_size: [B, B]}

Dequantized weight = fp8_weight * scale of its BxB block. Activations are
quantized dynamically at run time by vLLM (per token, per 128-group).

Only the decoder Linear weights are quantized (attention q/k/v/o and MLP
gate/up/down). Embeddings, norms, biases and the LM head stay in BF16.

    python -m scripts.fp8_block_quantize --model Qwen/Qwen2.5-3B-Instruct \
        --out /tmp/q3b-fp8-block
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

FP8_MAX = 448.0  # largest finite float8_e4m3fn value
DEFAULT_BLOCK = 128
QUANTIZED_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def should_quantize(name: str, tensor: torch.Tensor) -> bool:
    """Quantize 2-D decoder projection weights only."""
    return tensor.dim() == 2 and ".layers." in name and name.endswith(QUANTIZED_SUFFIXES)


def quantize_block(weight: torch.Tensor, block: int = DEFAULT_BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (fp8 weight, per-block dequant scale) for a 2-D weight."""
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    rows, cols = weight.shape
    br, bc = -(-rows // block), -(-cols // block)  # ceil division
    padded = torch.zeros(br * block, bc * block, dtype=torch.float32, device=weight.device)
    padded[:rows, :cols] = weight.float()

    # [br, block, bc, block] -> per-block absolute max over each BxB tile.
    tiles = padded.view(br, block, bc, block)
    amax = tiles.abs().amax(dim=(1, 3))
    scale = (amax / FP8_MAX).clamp(min=1e-12)

    quantized = (tiles / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    fp8 = quantized.view(br * block, bc * block)[:rows, :cols].to(torch.float8_e4m3fn)
    return fp8.contiguous(), scale.contiguous()


def dequantize_block(fp8: torch.Tensor, scale: torch.Tensor, block: int = DEFAULT_BLOCK) -> torch.Tensor:
    """Inverse of quantize_block (used by tests and sanity checks)."""
    rows, cols = fp8.shape
    expanded = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)[:rows, :cols]
    return fp8.float() * expanded


def quantize_state(tensors: dict[str, torch.Tensor], block: int = DEFAULT_BLOCK) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        if should_quantize(name, tensor):
            fp8, scale = quantize_block(tensor, block)
            out[name] = fp8
            out[name.removesuffix(".weight") + ".weight_scale_inv"] = scale
        else:
            out[name] = tensor
    return out


def patch_config(config: dict, block: int = DEFAULT_BLOCK) -> dict:
    patched = dict(config)
    patched["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [block, block],
    }
    return patched


def convert(src: Path, dst: Path, block: int = DEFAULT_BLOCK) -> dict:
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {src}")

    weight_map: dict[str, str] = {}
    quantized = 0
    for shard in shards:
        state = quantize_state(load_file(str(shard)), block)
        quantized += sum(1 for k in state if k.endswith("weight_scale_inv"))
        save_file(state, str(dst / shard.name), metadata={"format": "pt"})
        weight_map.update({k: shard.name for k in state})

    for path in src.iterdir():
        if path.suffix in {".json", ".txt", ".model", ".tiktoken"} and path.name not in {
            "config.json",
            "model.safetensors.index.json",
        }:
            shutil.copy(path, dst / path.name)

    config = json.loads((src / "config.json").read_text())
    (dst / "config.json").write_text(json.dumps(patch_config(config, block), indent=2))
    if len(shards) > 1:
        index = {"metadata": {}, "weight_map": weight_map}
        (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return {"shards": len(shards), "quantized_tensors": quantized}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="HF repo id or local directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    args = parser.parse_args()

    src = Path(args.model)
    if not src.is_dir():
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    print(json.dumps(convert(src, args.out, args.block)))


if __name__ == "__main__":
    main()
