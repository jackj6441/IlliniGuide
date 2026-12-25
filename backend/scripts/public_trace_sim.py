"""Do the routing policies hold on traffic that is not ours? SIMULATED replicas.

    python -m scripts.public_trace_sim conversation_trace.jsonl --part 1 --load 1.0

The traces are those of Mooncake (Apache-2.0, github.com/kvcache-ai/Mooncake, folder
FAST25-release/traces): arrival time, input and output length, and one hash for each
512 tokens of the prompt. Requests arrive as recorded, only faster or slower, and don't
wait for each other. Part 0 is for choosing settings, parts 1 to 5 for the report.

A request is in time when its first token comes within 5 s. Later tokens need no
objective here: one step computes at most 2,048 tokens, so none waits more than about
0.11 s, whatever the router does. The router never sees the output length, it is known to the engine only.
"""

from __future__ import annotations

import argparse
import heapq
import json
from collections.abc import Sequence as Seq
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

from router.policy import POLICIES as ROUTER_POLICIES, Picker, Replica
from scripts.other_routers import llmd
from scripts.vllm_bench import mean_and_ci, percentile
from scripts.vllm_sim import BLOCK_TOKENS, Engine, Sequence, Settings

TRACE_BLOCK = 512
PARTS = 6
WARM_UP = 0.2  # of the requests of a part: the caches are empty at first
TTFT_S = 5.0
# ASSUMED, not measured: a whole H200 has about 7 to 8 times the compute of the 16 GB
# slice that Settings was fitted to, and room for 700k tokens of Qwen3-14B's KV cache.
WHOLE_GPU = Settings(kv_tokens=700_000, step_ms=10.0, seq_ms=0.08, prefill_tok_s=20_000.0)
POLICIES = ("round_robin", "least_loaded", "prefix:1.05", "loadaware:1", "llmd", "work:3000")


@dataclass
class Request:
    at: float
    prompt: int
    output: int
    chain: list[bytes]


def read(path: Path, part: int) -> list[Request]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    size = len(rows) // PARTS
    rows = rows[part * size : (part + 1) * size]
    first = rows[0]["timestamp"]
    return [
        Request((r["timestamp"] - first) / 1000, r["input_length"], max(1, r["output_length"]), [n.to_bytes(8) for n in r["hash_ids"][: r["input_length"] // TRACE_BLOCK]])
        for r in rows
    ]


def choose(choice: str, picker: Picker, engines: Seq[Engine], request: Request, turn: int) -> int:
    policy, _, value = choice.partition(":")
    replicas = picker.replicas
    if policy == "loadaware":  # production-stack's rule, with its weight as a setting
        mean = sum(r.inflight for r in replicas) / len(replicas)
        scores = [r.matched(request.chain) / max(1, len(request.chain)) - float(value) * (r.inflight - mean) / max(1.0, mean) for r in replicas]
        return scores.index(max(scores))
    if policy == "llmd":
        return llmd(replicas, engines, request.chain, "", turn)
    chosen = picker.pick(request.chain)
    assert chosen is not None
    return replicas.index(chosen)


def simulate(requests: list[Request], choice: str, replicas: int, load: float, settings: Settings) -> dict[str, float]:
    policy, _, value = choice.partition(":")
    own = policy in ROUTER_POLICIES
    engines = [Engine(settings) for _ in range(replicas)]
    picker = Picker(
        [Replica(str(n), settings.kv_tokens // TRACE_BLOCK) for n in range(replicas)],
        policy if own else "prefix", float(value) if policy == "prefix" and value else 1.05,
        request_weight=float(value or 0) / TRACE_BLOCK,  # "work:3000": a request in flight counts for 3,000 tokens
    )
    # The engine's blocks are smaller than those of the trace.
    pieces = TRACE_BLOCK // BLOCK_TOKENS
    order = count()
    events: list[tuple[float, int, str, Any]] = [(r.at / load, next(order), "arrival", n) for n, r in enumerate(requests)]
    heapq.heapify(events)
    busy = [False] * replicas
    first: dict[int, float] = {}
    last: dict[int, float] = {}
    # The sequences of each replica, by request: (sequence, blocks the router expects to be computed).
    active: list[dict[int, tuple[Sequence, int]]] = [{} for _ in range(replicas)]
    prompt_tokens = [0] * replicas

    def step(n: int, now: float) -> None:
        busy[n] = bool(engines[n].running or engines[n].waiting)
        if busy[n]:
            heapq.heappush(events, (now + engines[n].step(), next(order), "stepped", n))

    while events:
        now, _, kind, n = heapq.heappop(events)
        if kind == "arrival":
            request = requests[n]
            place = choose(choice, picker, engines, request, n)
            replica = picker.replicas[place]
            work = len(request.chain) - replica.matched(request.chain)
            replica.remember(request.chain)
            replica.inflight += 1
            replica.pending += work
            prompt_tokens[place] += request.prompt
            sequence = Sequence([block + bytes([k]) for block in request.chain for k in range(pieces)], request.prompt, request.output)
            active[place][n] = sequence, work
            engines[place].add(sequence)
            if not busy[place]:
                step(place, now)
            continue
        for number, (sequence, work) in list(active[n].items()):
            if sequence.generated and number not in first:
                first[number] = now
                picker.replicas[n].pending -= work
            if sequence.generated >= sequence.max_tokens:
                last[number] = now
                picker.replicas[n].inflight -= 1
                del active[n][number]
        step(n, now)

    counted = range(int(WARM_UP * len(requests)), len(requests))
    ttft = [first[n] - requests[n].at / load for n in counted]
    tpot = [(last[n] - first[n]) / max(1, requests[n].output - 1) for n in counted]
    return {
        "in_time": 100 * sum(t <= TTFT_S for t in ttft) / len(ttft),
        "ttft_p50": percentile(ttft, 50) or 0.0, "ttft_p99": percentile(ttft, 99) or 0.0, "tpot_p99": percentile(tpot, 99) or 0.0,
        "hit": 100 * sum(e.counters["prefix_cache_hits"] for e in engines) / sum(e.counters["prefix_cache_queries"] for e in engines),
        "preemptions": sum(e.counters["num_preemptions"] for e in engines),
        "busiest": max(prompt_tokens) * replicas / sum(prompt_tokens),
    }


def capacity(runs: dict[float, float], goal: float = 90) -> float:
    """The load at which this share of the requests is in time, between two measured loads."""
    below: tuple[float, float] | None = None
    for load, share in sorted(runs.items()):
        if share < goal:
            if below is None:
                raise ValueError(f"already below {goal:g}% at the lowest load, {load:g}")
            return below[0] + (load - below[0]) * (below[1] - goal) / (below[1] - share)
        below = load, share
    raise ValueError("still in time at the highest load")


def table(rows: list[dict[str, Any]], baseline: str = "prefix:1.05") -> str:
    setups: dict[tuple[Any, ...], dict[str, dict[int, dict[float, dict[str, Any]]]]] = {}
    for row in rows:
        setup = setups.setdefault((row["trace"].removesuffix("_trace"), row["kv_tokens"], row["prefill_tok_s"]), {})
        setup.setdefault(row["policy"], {}).setdefault(row["part"], {})[row["load"]] = row
    lines = ["| trace | KV tokens | prefill tok/s | policy | capacity, x recorded rate | against the router's policy | first token p99, s | cache hits |", "|---|---:|---:|---|---:|---:|---:|---:|"]
    for (trace, kv, speed), policies in setups.items():
        found = {policy: {part: capacity({x: r["in_time"] for x, r in loads.items()}) for part, loads in parts.items()} for policy, parts in policies.items()}
        # Latency and hits at one load that the baseline still carries in every part.
        fits = [x for x in next(iter(policies[baseline].values())) if x <= min(found[baseline].values())]
        for policy, parts in policies.items():
            values, base = found[policy], found[baseline]
            mean, plus_minus = mean_and_ci([values[p] for p in sorted(values)])
            change, change_ci = mean_and_ci([100 * (values[p] / base[p] - 1) for p in sorted(values)])
            at = [loads[max(fits)] for loads in parts.values()]
            lines.append(
                f"| {trace} | {kv:,} | {speed:,.0f} | {policy} | {mean:.2f} ± {plus_minus or 0:.2f} | "
                f"{'–' if policy == baseline else f'{change:+.0f} ± {change_ci or 0:.0f}%'} | {sum(r['ttft_p99'] for r in at) / len(at):.1f} at {max(fits):g}x | {sum(r['hit'] for r in at) / len(at):.0f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="a trace, or with --table a file that --out wrote")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--part", default="0", help="0 to 5, comma-separated")
    parser.add_argument("--load", default="1", help="times the recorded arrival rate, comma-separated")
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--kv-tokens", type=int, default=WHOLE_GPU.kv_tokens)
    parser.add_argument("--prefill-tok-s", type=float, default=WHOLE_GPU.prefill_tok_s)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="one JSON line per run is added to it")
    args = parser.parse_args()
    if args.table:
        print(table([json.loads(line) for line in args.trace.read_text().splitlines()]))
        return
    settings = Settings(args.kv_tokens, WHOLE_GPU.step_ms, WHOLE_GPU.seq_ms, args.prefill_tok_s)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            ({"trace": args.trace.stem, "part": part, "load": load, "policy": policy, "replicas": args.replicas, "kv_tokens": args.kv_tokens, "prefill_tok_s": args.prefill_tok_s},
             pool.submit(simulate, requests, policy, args.replicas, load, settings))
            for part in map(int, args.part.split(",")) for requests in [read(args.trace, part)]
            for load in map(float, args.load.split(",")) for policy in args.policies.split(",")
        ]
        for labels, job in jobs:
            line = json.dumps(labels | {name: round(value, 3) for name, value in job.result().items()})
            print(line, flush=True)
            if args.out:
                with args.out.open("a") as out:
                    out.write(line + "\n")


if __name__ == "__main__":
    main()
