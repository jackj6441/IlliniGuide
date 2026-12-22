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
    rows = []
    for tokens in (1, 4, 64, 256, 1024, 4096):
        x = torch.randn(tokens, 2 * args.hidden, device="cuda", dtype=torch.bfloat16) * 3
        q_ref, s_ref = group_quant(compiled(x))
        q, s = torch.ops.ig.silu_mul_group_quant(x)
        different = (q.view(torch.uint8) != q_ref.view(torch.uint8)).sum().item()
        rows.append(
            {
                "tokens": tokens,
                "q_bytes_different": different,
                "q_bytes": q.numel(),
                "scales_different": (s != s_ref).sum().item(),
                "separate_us": round(gpu_time_us(lambda: group_quant(compiled(x))), 2),
                "fused_us": round(gpu_time_us(lambda: torch.ops.ig.silu_mul_group_quant(x)), 2),
            }
        )
        print(rows[-1], flush=True)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"gpu": torch.cuda.get_device_name(), "hidden": args.hidden, "rows": rows}, handle, indent=2)


if __name__ == "__main__":
    main()
