"""Why vLLM 0.19.1's online FP8 writes garbage for Qwen2.5: a proof on one GPU.

    python -m scripts.fp8_online_repro layer   # the quantizer and kernel are fine
    python -m scripts.fp8_online_repro model   # the biases are not
    python -m scripts.fp8_online_repro model --fix

``--quantization fp8`` on a BF16 checkpoint quantizes each layer while it loads.
``Fp8OnlineLinearMethod.create_weights`` puts the weight on the meta device and
wraps its loader. Only then does the linear layer register its *bias*, on the
GPU, with the normal loader. When the last weight shard arrives, vLLM calls
``materialize_layer``, which replaces **every** tensor of the layer with
``torch.empty``, including the bias that was already loaded. Qwen2.5 has biases
on q, k and v; Qwen3 has none, so it is not affected.

``--fix`` materializes meta tensors only, as newer vLLM versions do.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

FP8_MAX = 448.0
PROMPT = "What is a prerequisite course? Answer in one sentence."


def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm()).item()


def load_tensors(model: str, names: list[str]) -> dict[str, torch.Tensor]:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))
    index = root / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    tensors = {}
    for name in names:
        with safe_open(root / files.get(name, "model.safetensors"), framework="pt") as fh:
            if name in fh.keys():
                tensors[name] = fh.get_tensor(name)
    return tensors


def check_layer(model: str) -> None:
    """Quantize one layer's weights exactly as the online path does."""
    from vllm import _custom_ops as ops

    base = "model.layers.0"
    parts = load_tensors(model, [f"{base}.{n}_proj.weight" for n in (
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down")])
    short = {name.split(".")[-2]: weight for name, weight in parts.items()}
    # vLLM merges these, so each group shares one scale.
    short["qkv merged"] = torch.cat([short[f"{p}_proj"] for p in "qkv"])
    short["gate_up merged"] = torch.cat([short["gate_proj"], short["up_proj"]])
    torch.manual_seed(0)
    for name, weight in short.items():
        weight = weight.cuda().to(torch.bfloat16)
        x = torch.randn(64, weight.shape[1], device="cuda", dtype=torch.bfloat16)
        w_q, w_scale = ops.scaled_fp8_quant(weight, scale=None)
        x_q, x_scale = ops.scaled_fp8_quant(x, scale=None)
        product = ops.cutlass_scaled_mm(x_q, w_q.t(), out_dtype=torch.bfloat16, scale_a=x_scale, scale_b=w_scale)
        print(json.dumps({
            "layer": name, "scale": w_scale.item(), "expected_scale": weight.float().abs().max().item() / FP8_MAX,
            "weight_error": relative_error(w_q.float() * w_scale, weight),
            "product_error": relative_error(product, x @ weight.t()),
        }))


def patch_materialize_layer() -> None:
    from vllm.model_executor.model_loader.reload import layerwise, meta

    def materialize_layer(layer, info):
        if layer.__class__.__name__ in meta.SKIP_MODULES:
            return
        with info.restore_device:
            for name, tensor in meta.get_layer_tensors(layer).items():
                if name not in meta.SKIP_TENSORS and tensor.is_meta:
                    setattr(layer, name, meta.materialize_meta_tensor(tensor))

    # layerwise imported the function by name, so replace it in both places.
    meta.materialize_layer = layerwise.materialize_layer = materialize_layer


def merged_biases(model: torch.nn.Module) -> list[torch.Tensor | None]:
    layers = model.model.layers
    return [None if layer.self_attn.qkv_proj.bias is None else layer.self_attn.qkv_proj.bias.detach().float().cpu() for layer in layers]


def check_model(model: str, fix: bool, quantization: str | None) -> None:
    """Load with online FP8, compare the biases with the checkpoint, generate."""
    # Keep the engine in this process, so the patch applies and the model is reachable.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if fix:
        patch_materialize_layer()
    import vllm

    llm = vllm.LLM(model, quantization=quantization, enforce_eager=True, max_model_len=1024, gpu_memory_utilization=0.8)
    loaded = llm.apply_model(merged_biases)[0]
    names = [[f"model.layers.{n}.self_attn.{p}_proj.bias" for p in "qkv"] for n in range(len(loaded))]
    want = load_tensors(model, [name for layer in names for name in layer])
    errors = [
        relative_error(got, torch.cat([want[name] for name in layer]))
        for got, layer in zip(loaded, names) if got is not None and layer[0] in want
    ]
    chat = [{"role": "user", "content": PROMPT}]
    output = llm.chat(chat, vllm.SamplingParams(temperature=0, max_tokens=60), chat_template_kwargs={"enable_thinking": False})
    print(json.dumps({
        "vllm": vllm.__version__, "model": model, "quantization": quantization, "fix": fix,
        "layers_with_bias": len(errors), "layers_with_wrong_bias": sum(not e < 1e-3 for e in errors),
        "worst_bias_error": max(errors) if errors else None,
        "finish_reason": output[0].outputs[0].finish_reason, "text": output[0].outputs[0].text,
    }, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=("layer", "model"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--fix", action="store_true")
    parser.add_argument("--no-quantization", action="store_true", help="control: load the checkpoint as BF16")
    args = parser.parse_args()
    if args.check == "layer":
        check_layer(args.model)
    else:
        check_model(args.model, args.fix, None if args.no_quantization else "fp8")


if __name__ == "__main__":
    main()
