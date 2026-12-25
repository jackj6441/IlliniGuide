"""The official vLLM router (github.com/vllm-project/router) and this one, end to end.

    pip install vllm-router   # Linux only
    python -m scripts.router_compare run vllm_router --out out
    python -m scripts.router_compare run prefix --out out
    python -m scripts.router_compare table out

Real router processes over HTTP, SIMULATED engines, and the recorded agent traffic
(its published shape) with the same arrivals for every router. ``run`` also hangs one
engine while /health still says 200, and counts what the clients lose.

Not a test of speed: a simulated engine is far slower than either router. It shows
where each router sends the requests, and what it does when an engine stops.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from scripts.agent_bench import ReplayConfig, Trace, replay
from scripts.trace_shape import load
from scripts.vllm_bench import mean_and_ci

SHAPE = Path(__file__).parents[2] / "artifacts/agent_serving/trace_shape.json"
FIRST, ROUTER = 18100, 18099
# The deployed engine, as fitted to the GPU: artifacts/router/ngram_engine_simulated.md
ENGINE = {"SIM_KV_TOKENS": "32368", "SIM_STEP_MS": "20"}
# cache_aware is the default policy. It balances the load only when two replicas are
# more than 64 requests apart; "tuned" lets it do so for this much smaller traffic.
OFFICIAL = {
    "vllm_router": [],
    "vllm_router_tuned": ["--balance-abs-threshold", "1", "--balance-rel-threshold", "1.1"],
}
OWN = ("prefix", "least_loaded")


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


async def measure(name: str, replicas: int, rates: list[float], seconds: float, repeats: int, hang_at: float | None = None) -> dict[str, Any]:
    engines = [f"http://127.0.0.1:{FIRST + n}" for n in range(replicas)]
    processes = [start(uvicorn("scripts.vllm_sim:create_app", FIRST + n), **ENGINE) for n in range(replicas)]
    try:
        await asyncio.gather(*(up(f"{url}/health") for url in engines))
        if name in OWN:
            router = start(uvicorn("router.main:create_app", ROUTER), ROUTER_REPLICAS=",".join(engines), ROUTER_POLICY=name, ROUTER_CAPACITY_BLOCKS="228")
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
            base_url=f"http://127.0.0.1:{ROUTER}", session_rates=[rate * replicas for rate in rates], duration_s=seconds, ramp_s=0 if hang_at else seconds / 6,
            think_s=10, policy="none", repeats=repeats, seed=7, slo_s=15, label=name, server_args="SIMULATED", metrics_urls=engines,
            timeout_s=30,  # as in the application
        )

        async def hang() -> None:
            if hang_at is not None:
                await asyncio.sleep(hang_at)
                async with httpx.AsyncClient() as client:
                    # The busiest one, or a router that ignores some replicas looks good.
                    load = {}
                    for url in engines:
                        text = (await client.get(f"{url}/metrics")).text
                        load[url] = sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith("vllm:prompt_tokens_total"))
                    await client.post(f"{max(load, key=load.__getitem__)}/sim/hang")

        hanging = asyncio.create_task(hang())
        summary, turns = await replay(trace, config)
        await hanging
        async with httpx.AsyncClient() as client:
            texts = [(await client.get(f"{url}/metrics")).text for url in engines]
            own = await client.get(f"http://127.0.0.1:{ROUTER if name in OWN else 29000}/metrics")
        prompts = [sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith("vllm:prompt_tokens_total")) for text in texts]
        # Why the router chose as it did: kept in the file, not in the table.
        summary["router_metrics"] = [line for line in own.text.splitlines() if not line.startswith("#") and "_bucket" not in line]
        summary["prompt_share_pct"] = sorted((round(100 * p / sum(prompts)) for p in prompts), reverse=True)
        if hang_at is not None:
            failed = [t for t in turns if any(c["error"] for c in t["calls"])]
            summary["after_hang"] = {"turns": len(turns), "failed": len(failed), "last_failure_s": max((t["arrived_s"] for t in failed), default=None)}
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
    result = {
        "steady": await measure(args.router, args.replicas, args.rates, args.seconds, args.repeats),
        "hang": await measure(args.router, args.replicas, [args.rates[0] / 2], 180, 1, hang_at=40),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.router}.json").write_text(json.dumps(result))


def table(folder: Path) -> str:
    runs = {path.stem: json.loads(path.read_text()) for path in sorted(folder.rglob("*.json"))}
    base = runs["prefix"]["steady"]["levels"]
    lines = ["| router | sessions/s, total | turns within 15 s | against ours, points | turn p50 | prompt tokens by replica, all rates |", "|---|---:|---:|---:|---:|---|"]
    for name, both in runs.items():
        levels = both["steady"]["levels"]
        for rate in dict.fromkeys(lv["session_rate"] for lv in levels):
            here = [lv for lv in levels if lv["session_rate"] == rate]
            ours = [lv for lv in base if lv["session_rate"] == rate]
            change, plus_minus = mean_and_ci([100 * ((a["slo_attainment"] or 0) - (b["slo_attainment"] or 0)) for a, b in zip(here, ours, strict=True)])
            medians = [lv["turn_s"]["p50"] for lv in here if lv["turn_s"]["p50"] is not None]
            lines.append(
                f"| {name} | {rate:g} | {100 * sum(lv['slo_attainment'] or 0 for lv in here) / len(here):.0f}% | "
                f"{'–' if name == 'prefix' else f'{change:+.0f} ± {plus_minus or 0:.0f}'} | {sum(medians) / len(medians):.1f} s | {both['steady']['prompt_share_pct']} |"
            )
    lines += ["", "One engine hangs 40 s after the start; the client gives up after 30 s without a byte.", "", "| router | turns in 180 s | failed | last failed turn began after |", "|---|---:|---:|---:|"]
    for name, both in runs.items():
        hung = both["hang"]["after_hang"]
        lines.append(f"| {name} | {hung['turns']} | {hung['failed']} | {'–' if hung['last_failure_s'] is None else format(hung['last_failure_s'], '.0f') + ' s'} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("router", choices=(*OWN, *OFFICIAL))
    one.add_argument("--out", type=Path, default=Path("out"))
    one.add_argument("--replicas", type=int, default=4)
    one.add_argument("--rates", type=lambda text: [float(x) for x in text.split(",")], default=[0.2, 0.26], help="sessions/s and replica")
    one.add_argument("--seconds", type=float, default=300)
    one.add_argument("--repeats", type=int, default=3)
    commands.add_parser("table").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    else:
        print(table(args.out))


if __name__ == "__main__":
    main()
