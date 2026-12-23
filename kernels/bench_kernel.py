"""Compare the fused kernel with vLLM's two separate kernels: results, then time.

    python kernels/bench_kernel.py [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import vllm._C_stable_libtorch  # noqa: F401  (registers vLLM's FP8 operators)

import ig_fused_ops  # noqa: F401  (registers ig.silu_mul_group_quant)


def swiglu(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[:, :d]) * x[:, d:]


def group_quant(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, d = y.shape
    q = torch.empty_like(y, dtype=torch.float8_e4m3fn)
    scale = torch.empty((d // 128, rows), device=y.device, dtype=torch.float32).permute(-1, -2)
    torch.ops._C.per_token_group_fp8_quant(
        y, q, scale, 128, 1e-10, -448.0, 448.0, False, True, False
    )
    return q, scale


def check_every_product(compiled, d: int) -> dict[str, int]:
    """Compare all products silu(gate) * up, for every BF16 gate up to 128.

    ``up`` takes all 128 BF16 mantissas of one binade; other exponents only
    scale the result. Each group of 128 repeats a single pair, so its scale is
    |y| / 448 and shows y exactly. Random input almost never hits the values
    where two implementations of sigmoid round differently.
    """
    bits = torch.arange(1 << 16, dtype=torch.int32, device="cuda").to(torch.int16)
    gates = bits.view(torch.bfloat16)
    gates = gates[gates.isfinite() & (gates.abs() <= 128)]
    groups = d // 128
    gates = torch.cat([gates, gates.new_zeros(-len(gates) % groups)])
    gate = gates.repeat_interleave(128).view(-1, d)
    total = {"pairs": 0, "products_different": 0, "q_bytes_different": 0}
    for mantissa in range(128):
        up = torch.full_like(gate, 1 + mantissa / 128)
        result = differences(compiled, torch.cat([gate, up], dim=1))
        total["pairs"] += len(gates)
        total["products_different"] += result["scales_different"]
        total["q_bytes_different"] += result["q_bytes_different"]
    return total


def differences(compiled, x: torch.Tensor) -> dict[str, int]:
    q_ref, s_ref = group_quant(compiled(x))
    q, s = torch.ops.ig.silu_mul_group_quant(x)
    return {
        "q_bytes": q.numel(),
        "q_bytes_different": (q.view(torch.uint8) != q_ref.view(torch.uint8)).sum().item(),
        "scales_different": (s != s_ref).sum().item(),
    }


def gpu_time_us(run, repeats: int = 200) -> float:
    """Median GPU time of one call, from CUDA events."""
    for _ in range(20):
        run()
    events = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in events) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hidden", type=int, default=11008, help="d of Qwen2.5-3B")
    parser.add_argument("--out")
    args = parser.parse_args()

    # The baseline is what the engine runs: Inductor merges silu and mul into
    # one Triton kernel, and quantization is a second kernel.
    compiled = torch.compile(swiglu, dynamic=True)
    torch.manual_seed(0)
    exhaustive = check_every_product(compiled, args.hidden)
    print("every product:", exhaustive, flush=True)
    rows = []
    for tokens in (1, 4, 64, 256, 1024, 4096):
        x = torch.randn(tokens, 2 * args.hidden, device="cuda", dtype=torch.bfloat16) * 3
        rows.append(
            {
                "tokens": tokens,
                **differences(compiled, x),
                "separate_us": round(gpu_time_us(lambda: group_quant(compiled(x))), 2),
                "fused_us": round(gpu_time_us(lambda: torch.ops.ig.silu_mul_group_quant(x)), 2),
            }
        )
        print(rows[-1], flush=True)
    if args.out:
        with open(args.out, "w") as handle:
            result = {
                "gpu": torch.cuda.get_device_name(),
                "hidden": args.hidden,
                "every_product": exhaustive,
                "random_input": rows,
            }
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
