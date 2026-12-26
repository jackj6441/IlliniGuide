"""How fast is one engine at prefill alone and at decode alone?

    python -m scripts.step_bench http://localhost:8000 out.jsonl --label fp16

The agent replay shows what users notice, but mixes everything. Here prompts are random
token ids, so nothing is cached and n-gram speculation finds nothing to copy:
prefill is the time of a request for one token, decode the time between later tokens.
A server that speculates also gets the time per step: vLLM 0.35 computes the last token
and every draft in each step, whether or not a draft is accepted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

PROMPTS = (256, 750, 2000)  # an agent call computes about 750 tokens that are not cached
STREAMS = (1, 8, 16)


def prompt(tokens: int, rng: random.Random) -> list[int]:
    return [rng.randrange(1000, 100_000) for _ in range(tokens)]


async def complete(client: httpx.AsyncClient, model: str, ids: list[int], tokens: int) -> tuple[float, float]:
    """Seconds until the first token, and from the first to the last."""
    body = {"model": model, "prompt": ids, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True}
    began, first, last = perf_counter(), 0.0, 0.0
    async with client.stream("POST", "/v1/completions", json=body) as answer:
        answer.raise_for_status()
        async for line in answer.aiter_lines():
            if line.startswith("data: {"):
                last = perf_counter()
                first = first or last
    if not first:
        raise RuntimeError("the engine sent no token")
    return first - began, last - first


async def drafts(client: httpx.AsyncClient) -> float:
    """How often the engine has drafted: once per request and step. 0 without speculation."""
    lines = (await client.get("/metrics")).text.splitlines()
    return sum(float(line.rsplit(" ", 1)[1]) for line in lines if line.startswith("vllm:spec_decode_num_drafts_total"))


async def measure(url: str, rounds: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    async with httpx.AsyncClient(base_url=url, timeout=300) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        for _ in range(3):  # the first requests compile and allocate
            await complete(client, model, prompt(500, rng), 16)
        result: dict[str, Any] = {"prefill_ms": {}, "decode_ms_per_token": {}}
        for size in PROMPTS:
            times = [(await complete(client, model, prompt(size, rng), 1))[0] for _ in range(rounds)]
            result["prefill_ms"][size] = 1000 * statistics.median(times)
        for streams in STREAMS:
            each, steps = [], []
            for _ in range(3):
                before = await drafts(client)
                runs = await asyncio.gather(*(complete(client, model, prompt(64, rng), 129) for _ in range(streams)))
                each.append(statistics.median(decode for _, decode in runs) / 128)
                if drafted := await drafts(client) - before:
                    steps.append(128 * each[-1] * streams / drafted)
            result["decode_ms_per_token"][streams] = 1000 * statistics.median(each)
            if steps:
                result.setdefault("decode_ms_per_step", {})[streams] = 1000 * statistics.median(steps)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    row = {"label": args.label, "seed": args.seed} | asyncio.run(measure(args.url, args.rounds, args.seed))
    with args.out.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
