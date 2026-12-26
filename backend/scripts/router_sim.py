"""Compare routing policies on SIMULATED replicas, in virtual time.

    python -m scripts.router_sim ../artifacts/agent_serving/trace_shape.json --replicas 2,4,8

Uses the router's real policy code and a recorded agent trace, or its published
shape (scripts/trace_shape.py); only the engines are simulated (scripts/vllm_sim.py).
Every policy gets the same sessions. It answers "which policy, and does that change
with the number of replicas?", not "how fast is the GPU?".
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
from collections.abc import Generator
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from pathlib import Path
from typing import Any

from router.canary import Canary
from router.policy import BLOCK_CHARS, POLICIES, Picker, Replica, prefix_hashes, prompt_text
from scripts.agent_bench import ReplayConfig, session_plan, tagged
from scripts.autoscale_sim import SYNC_S, Autoscaler, warp
from scripts.other_routers import OTHERS
from scripts.trace_shape import load
from scripts.vllm_bench import mean_and_ci, percentile
from scripts.vllm_sim import BLOCK_TOKENS, Engine, Sequence, Settings, needs_grammar

THINK_S = 10.0
WINDOW_S = 600.0
PEER_GONE_S = 10.0  # until the probe fails and DNS drops a dead router pod
BASELINE = "least_loaded"  # what a normal load balancer can do
Trace = list[dict[str, Any]]


class KnownReplica(Replica):
    """For the policy "known": prefix, but told what the engine has cached, and not
    guessing. The most that vLLM's KV cache events could give a router."""

    real = 0

    def matched(self, chain: Any) -> int:
        return min(self.real, len(chain))


def cached_blocks(engine: Engine, chain: list[bytes]) -> int:
    return next((n for n, block in enumerate(chain) if block not in engine.refs and block not in engine.idle), len(chain))


def chars_per_token(trace: Trace) -> float:
    calls = [call for session in trace for turn in session["turns"] for call in turn]
    return sum(len(prompt_text(c["request"])) for c in calls) / sum(c["prompt_tokens"] for c in calls)


def simulate(trace: Trace, choice: str, replicas: int, rate: float, duration: float, repeat: int, settings: Settings, ramp: float | None = None, max_inflight: int = 0, routers: int = 1, sticky: bool = False, lose_router: bool = False, scaler: Autoscaler | None = None, shape: list[tuple[float, float]] | None = None, shared_gpu: float = 1.0) -> dict[str, float]:
    engines = [Engine(settings) for _ in range(replicas)]
    # The router guesses with blocks of characters; the engine has its own, finer
    # blocks of tokens. So the simulated router can be wrong, as the real one.
    ratio = chars_per_token(trace)
    engine_block = round(BLOCK_TOKENS * ratio)
    # Router pods share nothing: each remembers and counts only its own requests.
    known = choice == "known"
    views = [[(KnownReplica if known else Replica)(str(n), int(settings.kv_tokens * ratio / BLOCK_CHARS)) for n in range(replicas)] for _ in range(routers)]
    # "prefix:1.1" sets the load factor, "work:3000" the tokens a request in flight counts for.
    policy, _, value = choice.partition(":")
    other = OTHERS.get(policy)
    pickers = [Picker(view, "prefix" if other or known else policy, **({"request_weight": float(value) * ratio / BLOCK_CHARS} if policy == "work" and value else {"load_factor": float(value)} if value else {})) for view in views]
    entry = random.Random(f"entry-{rate}-{repeat}")  # a Service picks a pod at random

    # Halfway pod 0 dies. With others left they take over; alone, it comes back at
    # once with an empty memory. Requests it was streaming are counted as broken.
    lost_at = duration / 2 if lose_router else math.inf
    broken = 0

    def limit(now: float) -> int:  # shared by the router pods, as ROUTER_PEERS does
        alive = routers - (routers > 1 and now >= lost_at + PEER_GONE_S)
        return math.ceil(max_inflight / alive)

    def router_for(conversation: bytes, now: float) -> int:
        pod = int.from_bytes(conversation) % routers if sticky else entry.randrange(routers)
        if now < lost_at or pod or routers == 1:
            return pod
        return 1 + int.from_bytes(conversation[:4]) % (routers - 1)

    config = ReplayConfig("", [rate], duration, 0, THINK_S, "none", 1, 0, 15, "", "")
    arrivals, chosen, run = session_plan(len(trace), config, rate, repeat)
    if shape:
        arrivals = warp(arrivals, shape)
    turns: list[float] = []
    after: list[float] = []  # turns that begin in the minute after the loss
    shed = shed_after = 0
    windows: dict[int, list[bool]] = {}
    ramp = duration / 6 if ramp is None else ramp

    def session(number: int) -> Generator[tuple[str, Any], float, None]:
        """Yields ("sleep", seconds) and ("call", sequence); gets the time back."""
        pauses = random.Random(f"{config.seed}-{rate}-{repeat}-{number}")  # as in agent_bench
        nonlocal shed, shed_after
        now = arrivals[number]
        for calls in trace[chosen[number]]["turns"]:
            began = now
            if began >= duration:
                return
            for place, call in enumerate(calls):
                yield "sleep", call["before_s"]
                body = call["request"] | {"messages": tagged(call["request"]["messages"], f"{run}-{number}")}
                if not place and pickers[router_for(Canary.conversation(body), now)].full(limit(now)):
                    # The app answers with its rules engine at once.
                    if scaler:
                        scaler.refused(now)
                    shed += ramp <= began < duration - ramp
                    windows.setdefault(int(began // WINDOW_S), []).append(False)
                    shed_after += duration / 2 <= began < duration / 2 + 60
                    break
                now = yield "call", (f"{run}-{number}", Canary.conversation(body), prefix_hashes(body), Sequence(prefix_hashes(body, engine_block), call["prompt_tokens"], call["completion_tokens"], grammar=needs_grammar(body)))
            else:
                if ramp <= began < duration - ramp:
                    turns.append(now - began)
                    windows.setdefault(int(began // WINDOW_S), []).append(now - began <= 15)
                if duration / 2 <= began < duration / 2 + 60:
                    after.append(now - began)
            now = yield "sleep", pauses.expovariate(1 / THINK_S)

    order, asked = count(), count()
    events: list[tuple[float, int, str, Any]] = [(at, next(order), "start", session(n)) for n, at in enumerate(arrivals)]
    heapq.heapify(events)
    busy = [False] * replicas
    expected = 0.0  # tokens the router believed to be cached
    owners: list[dict[int, tuple[Any, Sequence, Replica, int]]] = [{} for _ in range(replicas)]

    def push(at: float, kind: str, what: Any) -> None:
        heapq.heappush(events, (at, next(order), kind, what))

    # Autoscaling, with one router: the first ``active`` replicas exist, in the order
    # they were made; the HPA removes the newest. A new one is cold.
    active = list(range(scaler.first if scaler else replicas))
    gpu_s, most = 0.0, len(active)
    if scaler:
        assert routers == 1
        for n, replica in enumerate(views[0]):
            replica.healthy = n in active
        push(SYNC_S, "scale", None)

    def scale(now: float) -> None:
        nonlocal gpu_s, most
        assert scaler
        gpu_s += len(active) * SYNC_S
        wanted = scaler.replicas(now, sum(r.inflight for r in views[0]), len(active))
        while len(active) > wanted:
            views[0][active.pop()].healthy = False  # finishes what it has
        for n in [n for n in range(replicas) if n not in active and not busy[n]][: max(0, wanted - len(active))]:
            active.append(n)
            engines[n] = Engine(settings)
            views[0][n].seen.clear()
            push(now + scaler.start_s, "started", (n, engines[n]))
        most = max(most, len(active))
        if now + SYNC_S <= duration:
            push(now + SYNC_S, "scale", None)

    while events:
        now, _, kind, what = heapq.heappop(events)
        if kind == "scale":
            scale(now)
            continue
        if kind == "started":
            n, engine = what
            views[0][n].healthy = n in active and engines[n] is engine
            continue
        if now >= lost_at and not broken:
            broken = sum(r.inflight for r in views[0]) or -1
            if routers == 1:
                views[0][:] = [Replica(r.url, r.capacity_blocks) for r in views[0]]
                pickers[0] = Picker(views[0], pickers[0].policy, pickers[0].load_factor)
        if kind != "step":
            try:  # a new generator accepts only None
                action, value = what.send(now if kind == "resume" else None)
            except StopIteration:
                continue
            if action == "sleep":
                push(now + value, "resume", what)
                continue
            name, conversation, chain, seq = value
            pod = router_for(conversation, now)
            targets, picker = views[pod], pickers[pod]
            if known:
                for replica, engine in zip(targets, engines, strict=True):
                    replica.real = cached_blocks(engine, seq.chain) * engine_block // BLOCK_CHARS
            chosen_target = targets[other(targets, engines, chain, name, next(asked))] if other else picker.pick(chain)
            assert chosen_target is not None
            target, n = chosen_target, targets.index(chosen_target)
            matched = target.matched(chain)
            expected += matched * BLOCK_CHARS / ratio
            target.pending += len(chain) - matched
            target.remember(chain)
            target.inflight += 1
            owners[n][id(seq)] = (what, seq, target, len(chain) - matched)
            engines[n].add(seq)
            if not busy[n]:
                busy[n] = True
                push(now, "step", n)
            continue
        engine, took = engines[what], engines[what].step()
        if sum(busy) > 1:  # all engines on one GPU
            took *= shared_gpu
        for key, (owner, seq, target, missing) in list(owners[what].items()):
            if seq.generated and missing:
                target.pending -= missing
                owners[what][key] = (owner, seq, target, 0)
            if seq.generated >= seq.max_tokens:
                del owners[what][key]
                target.inflight -= 1
                push(now + took, "resume", owner)
        busy[what] = bool(engine.running or engine.waiting)
        if busy[what]:
            push(now + took, "step", what)
    hits = sum(e.counters["prefix_cache_hits"] for e in engines)
    return {
        "turns": len(turns), "shed": 100 * shed / max(1, len(turns) + shed),
        "p50": percentile(turns, 50) or 0.0, "p95": percentile(turns, 95) or 0.0,
        # Of all turns: one that is refused gets no answer from the model.
        "slo": 100 * sum(t <= 15 for t in turns) / max(1, len(turns) + shed),
        "worst": min(100 * sum(w) / len(w) for w in windows.values()) if windows else 100.0,
        "gpu_hours": gpu_s / 3600, "most": most,
        "broken": max(0, broken), "after": 100 * sum(t <= 15 for t in after) / max(1, len(after) + shed_after),
        "shed_after": 100 * shed_after / max(1, len(after) + shed_after),
        "hit": 100 * hits / max(1, sum(e.counters["prefix_cache_queries"] for e in engines)),
        "expected": 100 * expected / max(1, sum(e.counters["prefix_cache_queries"] for e in engines)),
        "busiest": max(e.counters["generation_tokens"] for e in engines) * replicas / max(1, sum(e.counters["generation_tokens"] for e in engines)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("--replicas", default="2,4,8")
    parser.add_argument("--rate-per-replica", default="0.2,0.3")
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--ramp", type=float, help="seconds left out at both ends (default: a sixth)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--policies", default=",".join(POLICIES), help=f"also known (prefix with the real cache contents) and {', '.join(OTHERS)}: see scripts/other_routers.py")
    parser.add_argument("--first-repeat", type=int, default=0, help="a repeat is a new set of arrivals: tune on others than you report")
    parser.add_argument("--kv-tokens", type=int, default=Settings.kv_tokens)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--step-ms", type=float, default=Settings.step_ms)
    parser.add_argument("--seq-ms", type=float, default=Settings.seq_ms)
    parser.add_argument("--prefill-tok-s", type=float, default=Settings.prefill_tok_s)
    parser.add_argument("--overtake", type=int, default=0, help="see Settings.overtake in vllm_sim")
    parser.add_argument("--max-inflight", type=int, default=0, help="refuse new turns when every replica has this many requests (0: never)")
    parser.add_argument("--routers", type=int, default=1, help="router pods, each with its own memory")
    parser.add_argument("--sticky", action="store_true", help="a conversation always enters at the same router pod")
    parser.add_argument("--shared-gpu", type=float, default=1.0, help="the replicas share one GPU: a step takes this many times longer while another engine works")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    trace = load(args.trace)
    cases = [(n, float(r), p) for n in map(int, args.replicas.split(",")) for r in args.rate_per_replica.split(",") for p in args.policies.split(",")]
    settings = Settings(args.kv_tokens, args.step_ms, args.seq_ms, args.prefill_tok_s, args.overtake)
    rows = [f"SIMULATED engines, real routing code. Mean ± 95% interval over {args.repeats} arrival sequences of {args.duration:g} s "
            f"(from repeat {args.first_repeat}), {args.routers} router pod(s){', sticky' * args.sticky}; {settings}. The last two columns are differences from {BASELINE} "
            "within the same arrivals.", "",
            "| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def interval(values: list[float], digits: int, sign: str = "") -> str:
        mean, ci = mean_and_ci(values)
        return f"{mean:{sign}.{digits}f} ± {ci or 0:.{digits}f}"

    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            case: [pool.submit(simulate, trace, case[2], case[0], case[1] * case[0], args.duration, repeat, settings, args.ramp, args.max_inflight, args.routers, args.sticky, shared_gpu=args.shared_gpu) for repeat in range(args.first_repeat, args.first_repeat + args.repeats)]
            for case in cases
        }
        for (n, rate, policy), futures in jobs.items():
            runs = [f.result() for f in futures]
            cells = [interval([r[key] for r in runs], digits) for key, digits in (("p50", 1), ("p95", 1), ("slo", 0), ("shed", 0), ("hit", 0), ("expected", 0), ("busiest", 2))]
            base = [f.result() for f in jobs.get((n, rate, BASELINE), futures)]
            cells += [interval([r[key] - b[key] for r, b in zip(runs, base, strict=True)], digits, "+") for key, digits in (("p50", 1), ("slo", 0))]
            rows.append(f"| {n} | {rate:g} | {policy} | {sum(int(r['turns']) for r in runs)} | {' | '.join(cells)} |")
            print(rows[-1], flush=True)
    if args.out:
        args.out.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
