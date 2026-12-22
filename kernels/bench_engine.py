"""Prefill and decode time of the whole engine, for A/B runs of the plugin.

    IG_FUSED_OPS=0 python kernels/bench_engine.py off --model <block-FP8 model>
    IG_FUSED_OPS=1 python kernels/bench_engine.py on  --model <block-FP8 model>

Run each side at least twice and set VLLM_DISABLE_COMPILE_CACHE=1, so that one
side cannot reuse the graph compiled for the other. ``--capture-sizes default``
keeps vLLM's CUDA graph sizes. Prefill rows are [median, min, max] of 9 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("--model", required=True)
    parser.add_argument("--capture-sizes", default="[4, 8, 16, 32, 64]")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    graphs = (
        {}
        if args.capture_sizes == "default"
        else {"compilation_config": {"cudagraph_capture_sizes": json.loads(args.capture_sizes)}}
    )
    llm = LLM(
        args.model, max_model_len=4096, gpu_memory_utilization=0.85, max_num_seqs=64,
        enable_prefix_caching=False, disable_log_stats=True, **graphs,
    )

    def run(batch: int, prompt_tokens: int, new_tokens: int):
        prompts = [
            {"prompt_token_ids": [1000 + (i * 7919 + j * 31) % 50000 for j in range(prompt_tokens)]}
            for i in range(batch)
        ]
        params = SamplingParams(temperature=0, max_tokens=new_tokens, ignore_eos=True)
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        return (time.perf_counter() - start) * 1000, outputs

    result: dict[str, object] = {"label": args.label}
    run(8, 800, 8)  # warm-up
    for batch, tokens in ((1, 800), (1, 3200), (16, 800), (64, 800)):
        times = [run(batch, tokens, 1)[0] for _ in range(9)]
        result[f"prefill_{batch}x{tokens}_ms"] = [
            round(value, 2) for value in (statistics.median(times), min(times), max(times))
        ]
    for batch in (1, 16, 64):
        per_token = []
        for _ in range(3):
            prefill, _outputs = run(batch, 64, 1)
            total, outputs = run(batch, 64, 65)
            per_token.append((total - prefill) / 64)
        result[f"tpot_b{batch}_ms"] = round(statistics.median(per_token), 3)
        if batch == 1:
            tokens = json.dumps(list(outputs[0].outputs[0].token_ids))
            result["tokens_b1"] = hashlib.sha1(tokens.encode()).hexdigest()[:10]
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
