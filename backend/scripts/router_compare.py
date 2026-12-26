"""The official vLLM router (github.com/vllm-project/router) and this one, end to end.

    pip install vllm-router   # Linux only
    python -m scripts.router_compare steady 0 --out out   # 0, 1, 2...: another set of arrivals
    python -m scripts.router_compare faults 0 --out out
    python -m scripts.router_compare policies 0 --out out   # this router only, all its settings from the environment
    python -m scripts.router_compare table out

Real router processes over HTTP, SIMULATED engines, and the recorded agent traffic
(its published shape). One call runs every router on the same machine with the same
arrivals, in an order that changes with the number, and ``prefix`` twice: the
difference between those two is what chance and the machine alone can do.

``faults`` breaks one of the engines in the middle and counts what the clients lose.
Not a test of speed: a simulated engine is far slower than either router.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from scripts.agent_bench import ReplayConfig, Trace, replay
from scripts.trace_shape import load
from scripts.vllm_bench import mean_and_ci

SHAPE = Path(__file__).parents[2] / "artifacts/agent_serving/trace_shape.json"
FIRST, ROUTER = 18100, 18099
# The deployed engine, as fitted to the GPU: artifacts/router/ngram_engine_simulated.md
ENGINE = {"SIM_KV_TOKENS": "32368", "SIM_STEP_MS": "20", "SIM_MAX_SEQS": "32", "SIM_CHARS_PER_TOKEN": "3.56"}
# cache_aware is the default policy. It balances the load only when two replicas are
# more than 64 requests apart; "tuned" lets it do so for this much smaller traffic.
OFFICIAL = {
    "vllm_router": [],
    "vllm_router_tuned": ["--balance-abs-threshold", "1", "--balance-rel-threshold", "1.1"],
}
OWN = {"prefix": "prefix", "prefix_again": "prefix", "work": "work", "least_loaded": "least_loaded"}
STEADY = ("prefix", "prefix_again", "least_loaded", *OFFICIAL)
POLICIES = ("prefix", "work", "least_loaded")
# The defaults send most requests to one engine, so there a fault would measure that.
FAULTY = ("prefix", "vllm_router_tuned")
FAULTS = ("hang", "crash", "errors", "stream_errors", "slow")
REPLICAS, FAULT_AT_S = 4, 40.0


def valid(trace: Trace) -> Trace:
    """The published shape has no real tools and no call ids. The official router
    checks requests and refuses such ones; ours passes everything on."""
    for call in (call for session in trace for turn in session["turns"] for call in turn):
        body = call["request"]
        if "tools" in body:
            body["tools"] = [{"type": "function", "function": {"name": "tool", "description": tool["x"], "parameters": {"type": "object", "properties": {}}}} for tool in body["tools"]]
        body["messages"] = [m | {"tool_call_id": "call"} if m["role"] == "tool" else m for m in body["messages"]]
    return trace


async def accepted(url: str, trace: Trace) -> None:
    """Every kind of request must get through, or the comparison measures refusals."""
    kinds = {(tuple(m["role"] for m in body["messages"]), body.get("tool_choice")): body for s in trace for t in s["turns"] for c in t for body in [c["request"]]}
    async with httpx.AsyncClient(timeout=60) as client:
        for body in kinds.values():
            answer = await client.post(f"{url}/v1/chat/completions", json=body | {"model": "simulated", "max_tokens": 1})
            if answer.status_code != 200:
                raise RuntimeError(f"refused with {answer.status_code}: {answer.text[:500]}")


def start(command: list[str], **env: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(command, env=os.environ | env)


def uvicorn(app: str, port: int) -> list[str]:
    return [sys.executable, "-m", "uvicorn", "--factory", app, "--port", str(port), "--log-level", "error"]


async def up(url: str) -> None:
    async with httpx.AsyncClient() as client:
        for _ in range(240):
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"{url} did not answer")


def value(text: str, name: str) -> float:
    return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(f"vllm:{name}"))


async def measure(name: str, rates: list[float], seconds: float, seed: int, fault: str = "") -> dict[str, Any]:
    """Rates are for each replica. A fault hits the engine that has had the most work."""
    engines = [f"http://127.0.0.1:{FIRST + n}" for n in range(REPLICAS)]
    processes = [start(uvicorn("scripts.vllm_sim:create_app", FIRST + n), **ENGINE) for n in range(REPLICAS)]
    try:
        await asyncio.gather(*(up(f"{url}/health") for url in engines))
        if name in OWN:
            router = start(uvicorn("router.main:create_app", ROUTER), ROUTER_REPLICAS=",".join(engines), ROUTER_POLICY=OWN[name], ROUTER_CAPACITY_BLOCKS="228")
        else:
            router = start(["vllm-router", "--host", "127.0.0.1", "--port", str(ROUTER), "--worker-urls", *engines, "--log-level", "warning", *OFFICIAL[name]])
        processes.append(router)
        await asyncio.sleep(3)
        if router.poll() is not None:
            raise RuntimeError(f"{name} stopped at once")
        await up(f"http://127.0.0.1:{ROUTER}/v1/models")
        trace = valid(load(SHAPE))
        await accepted(f"http://127.0.0.1:{ROUTER}", trace)
        config = ReplayConfig(
            base_url=f"http://127.0.0.1:{ROUTER}", session_rates=[rate * REPLICAS for rate in rates], duration_s=seconds, ramp_s=0 if fault else seconds / 6,
            think_s=10, policy="none", repeats=1, seed=seed, slo_s=15, label=name, server_args="SIMULATED",
            # A crashed engine has no metrics to read.
            metrics_urls=[] if fault else engines,
            timeout_s=30,  # as in the application
        )
        hit: list[str] = []

        async def break_one() -> None:
            await asyncio.sleep(FAULT_AT_S)
            async with httpx.AsyncClient() as client:
                work = {url: value((await client.get(f"{url}/metrics")).text, "prompt_tokens_total") for url in engines}
                hit.append(max(work, key=work.__getitem__))
                (await client.post(f"{hit[0]}/sim/fault/{fault}")).raise_for_status()

        breaking = asyncio.create_task(break_one()) if fault else None
        summary, turns = await replay(trace, config)
        if breaking:
            await breaking
        async with httpx.AsyncClient() as client:
            alive = [url for url in engines if not (fault == "crash" and url in hit)]
            work = [value((await client.get(f"{url}/metrics")).text, "prompt_tokens_total") for url in alive]
            own = await client.get(f"http://127.0.0.1:{ROUTER if name in OWN else 29000}/metrics")
        summary["prompt_share_pct"] = sorted((round(100 * w / sum(work)) for w in work), reverse=True)
        # Why the router chose as it did: kept in the file, not in the table.
        summary["router_metrics"] = [line for line in own.text.splitlines() if not line.startswith("#") and "_bucket" not in line and "_created" not in line]
        failed = [t["arrived_s"] for t in turns if any(c["error"] for c in t["calls"])]
        summary["failed"] = {"turns": len(turns), "failed": len(failed), "last_failure_s": max(failed, default=None)}
        return summary
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
        time.sleep(1)


async def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    names = {"steady": STEADY, "policies": POLICIES, "faults": FAULTY}[args.command]
    turn = args.number % len(names)
    for name in (*names[turn:], *names[:turn]):
        if args.command != "faults":
            result = await measure(name, [0.2, 0.26], args.seconds, args.number)
            (args.out / f"steady-{name}-{args.number}.json").write_text(json.dumps(result))
            continue
        for fault in FAULTS:
            result = await measure(name, [0.1], args.seconds, args.number, fault)
            (args.out / f"{fault}-{name}-{args.number}.json").write_text(json.dumps(result))


def table(folder: Path) -> str:
    runs: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for path in folder.rglob("*.json"):
        test, name, number = path.stem.split("-")
        runs[test, name][int(number)] = json.loads(path.read_text())

    def shown(values: list[float], sign: str = "") -> str:
        mean, plus_minus = mean_and_ci(values)
        return f"{mean:{sign}.0f} ± {plus_minus or 0:.0f}"

    lines = ["| router | sessions/s, total | turns within 15 s, % | against prefix, points | failed turns | busiest replica, % of the prompt tokens |", "|---|---:|---:|---:|---:|---:|"]
    base = runs["steady", "prefix"]
    for place, level in enumerate(next(iter(base.values()))["levels"]):
        for name in (*OWN, *OFFICIAL):
            mine = {number: 100 * (run["levels"][place]["slo_attainment"] or 0) for number, run in sorted(runs["steady", name].items())}
            if not mine:
                continue
            change = [value - 100 * base[number]["levels"][place]["slo_attainment"] for number, value in mine.items()]
            levels = [run["levels"][place] for run in runs["steady", name].values()]
            lines.append(
                f"| {name} | {level['session_rate']:g} | {shown(list(mine.values()))} | {'–' if name == 'prefix' else shown(change, '+')} | "
                f"{sum(lv['errors'] for lv in levels)} of {sum(lv['turns'] for lv in levels)} | {max(run['prompt_share_pct'][0] for run in runs['steady', name].values())} |"
            )
    lines += ["", f"One of {REPLICAS} engines breaks after {FAULT_AT_S:.0f} s, and nothing restarts it. A client gives up after 30 s without a byte. One number per run.", "",
              "| fault | router | turns | failed | last failed turn began after, s | turns within 15 s, % |", "|---|---|---:|---:|---:|---:|"]
    for fault in FAULTS:
        for name in FAULTY:
            if not (found := [run for _, run in sorted(runs[fault, name].items())]):
                continue
            last = [run["failed"]["last_failure_s"] for run in found]
            in_time = [f"{100 * (run['levels'][0]['slo_attainment'] or 0):.0f}" for run in found]
            lines.append(
                f"| {fault} | {name} | {sum(run['failed']['turns'] for run in found)} | {', '.join(str(run['failed']['failed']) for run in found)} | "
                f"{', '.join('–' if s is None else f'{s:.0f}' for s in last)} | {', '.join(in_time)} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for test, seconds in (("steady", 300), ("policies", 300), ("faults", 160)):
        one = commands.add_parser(test)
        one.add_argument("number", type=int, help="which arrivals, and which router goes first")
        one.add_argument("--out", type=Path, default=Path("out"))
        one.add_argument("--seconds", type=float, default=seconds)
    commands.add_parser("table").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "table":
        print(table(args.out))
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
