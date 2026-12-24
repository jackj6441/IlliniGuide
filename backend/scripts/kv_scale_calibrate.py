"""Calibrate FP8 KV-cache (and query) scales and add them to an FP8 checkpoint.

Without scales in the checkpoint, vLLM stores K and V in FP8 with scale 1.0
(it logs "Using KV cache scaling factor 1.0"). E4M3 has 3 mantissa bits and a
range of +-448. The relative precision is the same for large and small values, so
scale 1.0 mostly costs accuracy at the two ends: values near zero underflow and
values above 448 are clipped. Calibration measures each layer's real
absolute maximum on representative prompts and sets

    scale = headroom * amax / 448        (stored_fp8 = value / scale)

so every layer spends the FP8 range on values it actually produces.

Keys and queries are rotated by RoPE *after* the projection (and after
q_norm/k_norm in Qwen3). RoPE rotates dimension pairs (i, i + head_dim/2), so
a single element can grow after rotation, but never beyond the norm of its
pair. We therefore record the max pair norm: a bound that holds for every
position, without running RoPE ourselves.

The calibration model runs in BF16 with Hugging Face transformers (any device;
Qwen3-8B BF16 does not fit the 16 GB slice, so it runs on CPU). Scales are
written as `model.layers.N.self_attn.{q,k,v}_proj.output_scale`, the names
vLLM's Fp8Config maps to `attn.{q,k,v}_scale`. The target checkpoint's files
are symlinked, so the output directory costs only the scale tensors.

    python -m scripts.kv_scale_calibrate --calib-model Qwen/Qwen2.5-3B-Instruct \
        --target /tmp/ig/fp8/q3b --out /tmp/ig/fp8/q3b-kvcal \
        --workload ../artifacts/inference_bench/rag_workload.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

FP8_MAX = 448.0
SCALE_SHARD = "kv_scales.safetensors"


def rope_safe_amax(x: torch.Tensor, head_dim: int) -> float:
    """Upper bound on |element| after any RoPE rotation (max norm of rotated pairs)."""
    flat = x.detach().float().reshape(-1, head_dim)
    half = head_dim // 2
    pair_norm = torch.sqrt(flat[:, :half] ** 2 + flat[:, half:] ** 2)
    return float(pair_norm.max())


def plain_amax(x: torch.Tensor) -> float:
    return float(x.detach().float().abs().max())


def scales_from_amax(amax: dict[int, dict[str, float]], headroom: float = 1.0) -> dict[int, dict[str, float]]:
    """Convert per-layer absmax to dequant scales; never return a zero scale."""
    if headroom < 1.0:
        raise ValueError("headroom below 1.0 would clip calibrated values")
    return {
        layer: {kind: max(value * headroom / FP8_MAX, 1e-8) for kind, value in kinds.items()}
        for layer, kinds in amax.items()
    }


def scale_tensors(scales: dict[int, dict[str, float]]) -> dict[str, torch.Tensor]:
    """Name scales the way vLLM's Fp8Config.get_cache_scale expects."""
    tensors: dict[str, torch.Tensor] = {}
    for layer, kinds in sorted(scales.items()):
        for kind, value in kinds.items():
            name = f"model.layers.{layer}.self_attn.{kind}_proj.output_scale"
            tensors[name] = torch.tensor(value, dtype=torch.float32)
    return tensors


def write_scaled_checkpoint(target: Path, out: Path, tensors: dict[str, torch.Tensor]) -> Path:
    """Symlink the target checkpoint into `out`, add a scale shard, update the index."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    shards = sorted(target.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {target}")
    out.mkdir(parents=True, exist_ok=True)
    for path in target.iterdir():
        link = out / path.name
        if path.name in {"model.safetensors.index.json", SCALE_SHARD} or link.exists():
            continue
        link.symlink_to(path.resolve())

    index_path = target / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        weight_map = {}
        for shard in shards:
            with safe_open(str(shard), framework="pt") as handle:
                weight_map.update({key: shard.name for key in handle.keys()})
        index = {"metadata": {}, "weight_map": weight_map}

    save_file(tensors, str(out / SCALE_SHARD), metadata={"format": "pt"})
    index["weight_map"].update({name: SCALE_SHARD for name in tensors})
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return out


def load_prompts(workload: Path, start: int, count: int) -> list[list[dict[str, str]]]:
    rows = [json.loads(line) for line in workload.read_text().splitlines() if line.strip()]
    chosen = rows[start : start + count]
    if not chosen:
        raise ValueError(f"no prompts in {workload} at offset {start}")
    return [[{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}] for r in chosen]


def collect_amax(model, tokenizer, conversations, device: str) -> dict[int, dict[str, float]]:
    """Run the BF16 model and record per-layer q/k (RoPE-safe) and v absmax."""
    head_dim = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    amax: dict[int, dict[str, float]] = {}
    hooks = []

    def record(layer: int, kind: str, rope: bool):
        def hook(_module, _inputs, output):
            value = rope_safe_amax(output, head_dim) if rope else plain_amax(output)
            slot = amax.setdefault(layer, {})
            slot[kind] = max(slot.get(kind, 0.0), value)

        return hook

    for idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        # Qwen3 normalizes q/k per head before RoPE; Qwen2 applies RoPE to the projection.
        q_src = getattr(attn, "q_norm", None) or attn.q_proj
        k_src = getattr(attn, "k_norm", None) or attn.k_proj
        hooks += [
            q_src.register_forward_hook(record(idx, "q", rope=True)),
            k_src.register_forward_hook(record(idx, "k", rope=True)),
            attn.v_proj.register_forward_hook(record(idx, "v", rope=False)),
        ]
    try:
        with torch.inference_mode():
            for messages in conversations:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_tensors="pt",
                    return_dict=True,
                )
                model(input_ids=encoded["input_ids"].to(device))
    finally:
        for h in hooks:
            h.remove()
    return amax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--calib-model", required=True, help="BF16 model used for calibration")
    parser.add_argument("--target", required=True, type=Path, help="FP8 checkpoint directory to extend")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--start", type=int, default=100, help="skip the quality-gate prompts (0-49)")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--headroom", type=float, default=1.25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.calib_model)
    model = AutoModelForCausalLM.from_pretrained(args.calib_model, torch_dtype=torch.bfloat16).to(args.device)
    model.eval()
    amax = collect_amax(model, tokenizer, load_prompts(args.workload, args.start, args.count), args.device)
    scales = scales_from_amax(amax, args.headroom)
    write_scaled_checkpoint(args.target, args.out, scale_tensors(scales))
    (args.out / "kv_calibration.json").write_text(json.dumps({"amax": amax, "scales": scales}, indent=1))
    ks = [s["k"] for s in scales.values()]
    vs = [s["v"] for s in scales.values()]
    print(json.dumps({"layers": len(scales), "k_scale_range": [min(ks), max(ks)], "v_scale_range": [min(vs), max(vs)]}))


if __name__ == "__main__":
    main()
