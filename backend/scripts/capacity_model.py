"""Analytic memory + decode-roofline model for a decoder-only LLM.

Answers, from a Hugging Face ``config.json`` alone:

1. How many bytes do the weights take under BF16 / FP8 / AWQ-int4?
2. How many bytes of KV cache does one token cost (BF16 vs FP8 KV)?
3. Given a GPU memory budget, how many KV tokens fit after the weights?
4. What is the bandwidth lower bound on decode time per output token?

Decode is memory-bandwidth bound: every decode step streams all weights
(once, shared by the whole batch) plus each sequence's KV cache from HBM.
So the floor for one step is::

    step_time >= (weight_bytes + sum_over_batch(context_len * kv_bytes_per_token))
                 / memory_bandwidth

and the ratio ``floor / measured_TPOT`` is the model-bandwidth utilization
(MBU). Comparing these predictions with what vLLM reports is how we check
that the mental model is right, not a substitute for measurement.

Usage (from ``backend/``)::

    python -m scripts.capacity_model path/to/config.json --mem-gib 16 \\
        --util 0.90 --bandwidth-gbs 600 --context 1200 --batch 1,16,64
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


GIB = 1024**3

# Bytes per parameter of quantized linear layers. AWQ int4 stores 4-bit
# weights plus one fp16 scale and one 4-bit zero per group of 128.
LINEAR_BYTES = {"bf16": 2.0, "fp8": 1.0, "awq_int4": 0.5 + (2 + 0.5) / 128}
KV_BYTES = {"bf16": 2, "fp8": 1}


@dataclass(frozen=True)
class ModelShape:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied_embeddings: bool
    qkv_bias: bool

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ModelShape":
        heads = cfg["num_attention_heads"]
        hidden = cfg["hidden_size"]
        return cls(
            hidden=hidden,
            layers=cfg["num_hidden_layers"],
            heads=heads,
            kv_heads=cfg.get("num_key_value_heads", heads),
            head_dim=cfg.get("head_dim") or hidden // heads,
            intermediate=cfg["intermediate_size"],
            vocab=cfg["vocab_size"],
            tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            # Qwen2 has q/k/v biases; Qwen3 and Llama do not.
            qkv_bias=cfg.get("model_type") == "qwen2",
        )

    # ---- parameter counts -------------------------------------------------

    def linear_params_per_layer(self) -> int:
        q = self.hidden * self.heads * self.head_dim
        kv = 2 * self.hidden * self.kv_heads * self.head_dim
        o = self.heads * self.head_dim * self.hidden
        mlp = 3 * self.hidden * self.intermediate  # gate, up, down
        return q + kv + o + mlp

    def small_params_per_layer(self) -> int:
        """Norms and biases; kept in high precision by every quant scheme."""
        bias = (self.heads + 2 * self.kv_heads) * self.head_dim if self.qkv_bias else 0
        return 2 * self.hidden + bias

    def embedding_params(self) -> int:
        return self.vocab * self.hidden

    def lm_head_params(self) -> int:
        return 0 if self.tied_embeddings else self.vocab * self.hidden

    def total_params(self) -> int:
        return (
            self.layers * (self.linear_params_per_layer() + self.small_params_per_layer())
            + self.embedding_params()
            + self.lm_head_params()
            + self.hidden  # final norm
        )

    # ---- bytes ------------------------------------------------------------

    def weight_bytes(self, scheme: str) -> float:
        """Resident weight bytes. Embeddings / lm_head stay BF16 under FP8 and AWQ."""
        linear = self.layers * self.linear_params_per_layer() * LINEAR_BYTES[scheme]
        high_precision = 2 * (
            self.layers * self.small_params_per_layer()
            + self.embedding_params()
            + self.lm_head_params()
            + self.hidden
        )
        return linear + high_precision

    def decode_weight_bytes(self, scheme: str) -> float:
        """Bytes streamed per decode step: all weights except the embedding table
        (only one row per token is gathered). A tied lm_head re-reads the table."""
        embed = 2 * self.embedding_params()
        lm_head_reread = embed if self.tied_embeddings else 0
        return self.weight_bytes(scheme) - embed + lm_head_reread

    def kv_bytes_per_token(self, kv_dtype: str) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * KV_BYTES[kv_dtype]


def kv_token_capacity(
    shape: ModelShape,
    *,
    scheme: str,
    kv_dtype: str,
    mem_gib: float,
    util: float,
    overhead_gib: float,
) -> int:
    """KV tokens that fit in ``mem * util - weights - overhead``.

    ``overhead_gib`` covers activations, CUDA graphs, and the CUDA context;
    vLLM measures it by profiling, so it is an input here, not a guess baked
    into the formula.
    """
    budget = mem_gib * GIB * util - shape.weight_bytes(scheme) - overhead_gib * GIB
    return max(0, int(budget // shape.kv_bytes_per_token(kv_dtype)))


def decode_floor_ms(
    shape: ModelShape,
    *,
    scheme: str,
    kv_dtype: str,
    batch: int,
    context: int,
    bandwidth_gbs: float,
) -> float:
    step_bytes = shape.decode_weight_bytes(scheme) + batch * context * shape.kv_bytes_per_token(kv_dtype)
    return step_bytes / (bandwidth_gbs * 1e9) * 1000


def report(
    shape: ModelShape,
    *,
    mem_gib: float,
    util: float,
    overhead_gib: float,
    bandwidth_gbs: float,
    context: int,
    batches: Sequence[int],
) -> str:
    lines = [
        f"params: {shape.total_params() / 1e9:.2f} B  "
        f"(layers={shape.layers}, heads={shape.heads}, kv_heads={shape.kv_heads}, "
        f"head_dim={shape.head_dim}, GQA ratio={shape.heads // shape.kv_heads})",
        "",
        "| weights | KV dtype | weight GiB | KV KiB/token | KV tokens that fit "
        + "".join(f"| floor TPOT ms @B={b} " for b in batches)
        + "|",
        "|---|---|---:|---:|---:" + "|---:" * len(batches) + "|",
    ]
    for scheme in ("bf16", "fp8", "awq_int4"):
        for kv_dtype in ("bf16", "fp8"):
            cap = kv_token_capacity(
                shape, scheme=scheme, kv_dtype=kv_dtype,
                mem_gib=mem_gib, util=util, overhead_gib=overhead_gib,
            )
            floors = "".join(
                f"| {decode_floor_ms(shape, scheme=scheme, kv_dtype=kv_dtype, batch=b, context=context, bandwidth_gbs=bandwidth_gbs):.1f} "
                for b in batches
            )
            lines.append(
                f"| {scheme} | {kv_dtype} | {shape.weight_bytes(scheme) / GIB:.2f} "
                f"| {shape.kv_bytes_per_token(kv_dtype) / 1024:.0f} | {cap:,} {floors}|"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path, help="Hugging Face config.json")
    p.add_argument("--mem-gib", type=float, default=16.0)
    p.add_argument("--util", type=float, default=0.90)
    p.add_argument("--overhead-gib", type=float, default=1.5)
    p.add_argument("--bandwidth-gbs", type=float, default=600.0,
                   help="HBM bandwidth available to this GPU/MIG slice, GB/s.")
    p.add_argument("--context", type=int, default=1200,
                   help="Average tokens of KV each sequence holds during decode.")
    p.add_argument("--batch", default="1,16,64")
    a = p.parse_args(argv)
    shape = ModelShape.from_config(json.loads(a.config.read_text()))
    print(report(
        shape, mem_gib=a.mem_gib, util=a.util, overhead_gib=a.overhead_gib,
        bandwidth_gbs=a.bandwidth_gbs, context=a.context,
        batches=[int(b) for b in a.batch.split(",")],
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
