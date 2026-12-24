"""What does losing a router pod cost? SIMULATED engines, real routing code.

    python -m scripts.router_loss ../artifacts/agent_serving/trace_shape.json

Halfway through ten minutes one router pod dies. With others left they take over its
conversations, which they have never seen. Alone, it comes back at once with an empty
memory; a real one also needs the seconds to start, which are not simulated. The
requests it was streaming would break: they are counted, and then finish anyway.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.router_sim import simulate
from scripts.trace_shape import load
from scripts.vllm_bench import mean_and_ci
from scripts.vllm_sim import Settings

DEPLOYED = Settings(kv_tokens=32_368, step_ms=20.0)
REPLICAS = 8
MAX_INFLIGHT = 10  # of all router pods together, for each engine


def run(path: Path, case: tuple[float, int, bool, int]) -> dict[str, float]:
    rate, routers, lose, repeat = case
    return simulate(load(path), "prefix", REPLICAS, rate * REPLICAS, 600, repeat, DEPLOYED, routers=routers, sticky=routers > 1, lose_router=lose, max_inflight=MAX_INFLIGHT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    repeats = range(200, 200 + args.repeats)
    cases = [(rate, routers, lose, r) for rate in (0.2, 0.26) for routers in (1, 2, 3) for lose in (False, True) for r in repeats]
    with ProcessPoolExecutor(args.workers) as pool:
        done = dict(zip(cases, pool.map(partial(run, args.trace), cases), strict=True))
    print(f"SIMULATED, {REPLICAS} engines, sticky entry, limit {MAX_INFLIGHT}, {args.repeats} arrival sequences, {DEPLOYED}.\n")
    print("| sessions/s each | router pods | requests it was streaming | turns <= 15 s in the next minute, no loss | change with the loss, points | refused in that minute, no loss -> loss |\n|---:|---:|---:|---:|---:|---:|")
    for rate in (0.2, 0.26):
        for routers in (1, 2, 3):
            kept, lost = ([done[rate, routers, lose, r] for r in repeats] for lose in (False, True))
            change, ci = mean_and_ci([b["after"] - a["after"] for a, b in zip(kept, lost, strict=True)])
            print(f"| {rate} | {routers} | {mean_and_ci([x['broken'] for x in lost])[0]:.0f} | {mean_and_ci([x['after'] for x in kept])[0]:.0f}% | {change:+.1f} ± {ci:.1f} | {mean_and_ci([x['shed_after'] for x in kept])[0]:.1f}% -> {mean_and_ci([x['shed_after'] for x in lost])[0]:.1f}% |")


if __name__ == "__main__":
    main()
