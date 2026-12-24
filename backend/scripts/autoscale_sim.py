"""How many requests per replica should the autoscaler aim for? SIMULATED engines.

    python -m scripts.autoscale_sim ../artifacts/agent_serving/trace_shape.json

An hour in which the load rises to its peak and falls again, on engines that need
minutes to start. A low target buys more replicas earlier; the result is the trade
between turns answered in time and GPU hours. The rules are those of the HPA with
infra/k8s-vllm/base/autoscale.yaml; the router's policy and refusals are the real code.
"""

from __future__ import annotations

import argparse
import math
from bisect import bisect_left
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SYNC_S = 15.0  # of the HPA
TOLERANCE = 0.1  # of the HPA: no change when this close to the target
DOWN_WINDOW_S, DOWN_EVERY_S = 600.0, 120.0
SHED_WINDOW_S, SHED_WEIGHT = 120.0, 8.0  # in the query

DURATION = 3600.0
# (seconds, sessions/s for the whole service), straight lines in between.
SHAPES = {
    "slow rise": [(0, 0.2), (600, 0.2), (1500, 0.8), (2700, 0.8), (3300, 0.2), (3600, 0.2)],
    "sudden peak": [(0, 0.2), (900, 0.2), (901, 0.8), (2700, 0.8), (2701, 0.2), (3600, 0.2)],
}


@dataclass
class Autoscaler:
    target: float
    start_s: float = 180.0
    least: int = 1
    most: int = 6  # above the need, so that the target decides and not the limit
    first: int = 2
    _wanted: deque[tuple[float, int]] = field(default_factory=deque)
    _shed: deque[float] = field(default_factory=deque)
    _down_at: float = -math.inf

    def refused(self, now: float) -> None:
        self._shed.append(now)

    def replicas(self, now: float, inflight: int, current: int) -> int:
        while self._shed and self._shed[0] < now - SHED_WINDOW_S:
            self._shed.popleft()
        demand = inflight + SHED_WEIGHT * len(self._shed) / SHED_WINDOW_S
        wanted = current if abs(demand / (self.target * current) - 1) <= TOLERANCE else math.ceil(demand / self.target)
        wanted = min(max(wanted, self.least), self.most)
        self._wanted.append((now, wanted))
        while self._wanted[0][0] < now - DOWN_WINDOW_S:
            self._wanted.popleft()
        if wanted > current:
            return min(wanted, current + max(4, current))
        if max(w for _, w in self._wanted) < current and now - self._down_at >= DOWN_EVERY_S:
            self._down_at = now
            return current - 1
        return current


def warp(arrivals: list[float], shape: list[tuple[float, float]]) -> list[float]:
    """Arrivals at a constant rate -> the same number of arrivals with this shape."""
    total = [0.0]
    for (t0, r0), (t1, r1) in zip(shape, shape[1:], strict=False):
        total.append(total[-1] + (t1 - t0) * (r0 + r1) / 2)
    out = []
    for at in arrivals:
        area = at / shape[-1][0] * total[-1]
        n = max(1, bisect_left(total, area))
        (t0, r0), (t1, r1), left = shape[n - 1], shape[n], area - total[n - 1]
        slope = (r1 - r0) / (t1 - t0)
        out.append(t0 + (left / r0 if abs(slope) < 1e-12 else (math.sqrt(r0 * r0 + 2 * slope * left) - r0) / slope))
    return out


def mean_rate(shape: list[tuple[float, float]]) -> float:
    return sum((t1 - t0) * (r0 + r1) / 2 for (t0, r0), (t1, r1) in zip(shape, shape[1:], strict=False)) / shape[-1][0]


def run(path: Path, name: str, target: float, start_s: float, repeat: int, fixed: int = 0) -> dict[str, float]:
    from scripts.router_loss import DEPLOYED, MAX_INFLIGHT
    from scripts.router_sim import simulate
    from scripts.trace_shape import load

    shape = SHAPES[name]
    scaler = Autoscaler(target, start_s, first=fixed or 2, least=fixed or 1, most=fixed or 6)
    return simulate(load(path), "prefix", scaler.most, mean_rate(shape), DURATION, repeat, DEPLOYED, ramp=0, max_inflight=MAX_INFLIGHT, scaler=scaler, shape=shape)


def main() -> None:
    from scripts.vllm_bench import mean_and_ci

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--targets", default="4,5,6,8,10")
    parser.add_argument("--start-s", default="180")
    parser.add_argument("--fixed", default="", help="also this many replicas all the time")
    parser.add_argument("--first-repeat", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    repeats = range(args.first_repeat, args.first_repeat + args.repeats)
    cases = [(name, float(t), float(s), 0) for name in SHAPES for s in args.start_s.split(",") for t in args.targets.split(",")]
    cases += [(name, 1.0, 0.0, int(n)) for name in SHAPES for n in args.fixed.split(",") if n]
    print(f"SIMULATED. {args.repeats} arrival sequences from {repeats[0]}, mean ± 95% interval.\n")
    print("| load | starting a replica takes | target per replica | turns <= 15 s % | in the worst 10 minutes % | refused % | GPU hours | most replicas |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {case: [pool.submit(run, args.trace, case[0], case[1], case[2], r, case[3]) for r in repeats] for case in cases}
        for (name, target, start_s, fixed), futures in jobs.items():
            cells = []
            for key, digits in (("slo", 1), ("worst", 0), ("shed", 1), ("gpu_hours", 2), ("most", 1)):
                mean, ci = mean_and_ci([f.result()[key] for f in futures])
                cells.append(f"{mean:.{digits}f} ± {ci or 0:.{digits}f}")
            what = f"– | always {fixed} replicas" if fixed else f"{start_s:g} s | {target:g}"
            print(f"| {name} | {what} | {' | '.join(cells)} |", flush=True)


if __name__ == "__main__":
    main()
