"""Does the router stop a bad new version, and leave a good one alone?

    python -m scripts.canary_drill odds           # the rule alone, on random numbers
    python -m scripts.canary_drill verdicts       # which versions it calls "passed"
    python -m scripts.canary_drill run            # real router over HTTP, SIMULATED engines

``run`` starts two old engines, one new engine and the router for every scenario,
sends requests at a fixed rate and prints what the clients saw. No GPU, about a
minute per scenario. The engines are ``scripts.vllm_sim``: the numbers say what the
rollback does, not how fast vLLM is.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import httpx

from router.canary import CANARY, ENOUGH, STABLE, Canary

SCENARIOS: dict[str, dict[str, str]] = {
    "as good as the old one": {},
    "30% of its requests fail": {"SIM_FAIL_RATE": "0.3"},
    "30% of its streams end in an error, status 200": {"SIM_STREAM_ERROR_RATE": "0.3", "stream": "1"},
    "3 times slower": {"SIM_STEP_MS": "90", "SIM_PREFILL_TOK_S": "870"},
    "so slow that clients give up": {"SIM_STEP_MS": "1200"},
    "hangs, /health stays 200": {"hang": "1"},
    "good, but one client retries a bad request": {"bad_client": "1"},
}
PORT = 19100


def odds(old: float, new: float, slow: float, peak: int = 0, share: float = 0.05, attempts: int = 500, runs: int = 300) -> str:
    """How often, and how soon, a version with these properties is stopped. During the
    first ``peak`` requests both versions are 4 times slower and fail 10 points more."""
    stopped, every = [], round(1 / share)
    for seed in range(runs):
        rng, canary = random.Random(seed), Canary(share)
        for n in range(attempts * every):
            group = STABLE if n % every else CANARY
            rate, factor = (new, slow) if group == CANARY else (old, 1.0)
            if n < peak:
                rate, factor = rate + 0.1, factor * 4
            if canary.record(group, rng.random() > rate, rng.lognormvariate(1, 0.6) * factor):
                stopped.append(n // every + 1)
                break
    after = sorted(stopped)[len(stopped) // 2] if stopped else "–"
    early = sum(n <= ENOUGH for n in stopped)
    return f"| {100 * share:g}% | {100 * old:g}% | {100 * new:g}% | {slow:g}x | {peak or '–'} | {100 * early / runs:.0f}% | {100 * len(stopped) / runs:.0f}% | {after} |"


def verdicts(old: float, new: float, share: float, attempts: int, runs: int = 300) -> str:
    """What the router says about such a version after this many attempts of it."""
    said = {"stopped": 0, "doubtful": 0, "passed": 0}
    for seed in range(runs):
        rng, canary = random.Random(seed), Canary(share)
        while canary.judged < attempts and not canary.stopped:
            group = CANARY if rng.random() < share else STABLE
            canary.record(group, rng.random() >= (new if group == CANARY else old))
        said["stopped" if canary.stopped else "doubtful" if canary.doubtful else "passed"] += 1
    return f"| {100 * share:g}% | {100 * old:g}% | {100 * new:g}% | {attempts} | " + " | ".join(f"{100 * n / runs:.0f}%" for n in said.values()) + " |"


async def ready(client: httpx.AsyncClient, url: str) -> None:
    for _ in range(100):
        try:
            if (await client.get(url)).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError(f"{url} did not start")


async def scenario(name: str, settings: dict[str, str], share: float, rate: float, seconds: float) -> str:
    def serve(app: str, port: int, **env: str) -> subprocess.Popen[bytes]:
        command = [sys.executable, "-m", "uvicorn", "--factory", app, "--port", str(port), "--log-level", "error"]
        return subprocess.Popen(command, env=os.environ | env)

    urls = [f"http://127.0.0.1:{PORT + n}" for n in range(4)]
    processes = [
        *(serve("scripts.vllm_sim:create_app", PORT + n) for n in (0, 1)),
        serve("scripts.vllm_sim:create_app", PORT + 2, **{k: v for k, v in settings.items() if k.startswith("SIM_")}),
        serve("router.main:create_app", PORT + 3, ROUTER_REPLICAS=",".join(urls[:2]), ROUTER_CANARY_REPLICAS=urls[2], ROUTER_CANARY_SHARE=str(share)),
    ]
    results: list[tuple[int, float, bool]] = []  # status, seconds, sent to the new version
    try:
        async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=None)) as client:
            await asyncio.gather(*(ready(client, f"{url}/health") for url in urls))
            if "hang" in settings:
                await client.post(f"{urls[2]}/sim/hang")

            async def one(number: int) -> None:
                body = {"messages": [{"role": "system", "content": "word " * 1500}, {"role": "user", "content": f"{number} " + "text " * 200}], "max_tokens": 40, "stream": "stream" in settings}
                began = time.monotonic()
                try:
                    answer = await client.post(f"{urls[3]}/v1/chat/completions", json=body)
                    results.append((502 if b'data: {"error"' in answer.content else answer.status_code, time.monotonic() - began, answer.headers.get("x-routed-to") == urls[2]))
                except httpx.HTTPError:
                    results.append((0, time.monotonic() - began, False))

            async def bad_client() -> None:
                """The same request, too long for the engine, every half second."""
                for number in range(1000):
                    body = {"messages": [{"role": "system", "content": "word " * 1500}, {"role": "user", "content": f"bad {number} " + "text " * 60_000}]}
                    if Canary(share).group(Canary.conversation(body)) == CANARY:
                        break
                while True:
                    refused.append((await client.post(f"{urls[3]}/v1/chat/completions", json=body)).status_code)
                    await asyncio.sleep(0.5)

            refused: list[int] = []
            bad = asyncio.create_task(bad_client()) if "bad_client" in settings else None

            async def gauge() -> float:
                text = (await client.get(f"{urls[3]}/metrics")).text
                return float(re.search(r"^router_canary_active (\S+)$", text, re.M)[1])  # type: ignore[index]

            tasks, started, stopped_after = [], time.monotonic(), None
            rng = random.Random(0)
            while (now := time.monotonic() - started) < seconds:
                tasks.append(asyncio.create_task(one(len(tasks))))
                if stopped_after is None and not await gauge():
                    stopped_after = now
                await asyncio.sleep(rng.expovariate(rate))
            await asyncio.gather(*tasks)
            if stopped_after is None and not await gauge():
                stopped_after = time.monotonic() - started
            if bad:
                bad.cancel()
                name += f" ({len(refused)} times {refused[0]})"
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:  # a hung engine waits for its requests forever
                process.kill()
    failed = sum(status != 200 for status, *_ in results)
    slowest = max(seconds for _, seconds, _ in results)
    verdict = "kept" if stopped_after is None else f"stopped after {stopped_after:.0f} s"
    return f"| {name} | {verdict} | {sum(new for *_, new in results)} | {failed} of {len(results)} | {slowest:.1f} s |"


async def run(args: argparse.Namespace) -> None:
    print(f"SIMULATED engines, real router. {args.share:.0%} of the requests to the new version, {args.rate:g} requests/s, {args.seconds:g} s.\n")
    print("| new version | verdict | answered by it | failed for the client | slowest answer |\n|---|---|---:|---:|---:|")
    for name, settings in SCENARIOS.items():
        print(await scenario(name, settings, args.share, args.rate, args.seconds), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("odds", "run", "verdicts"))
    parser.add_argument("--share", type=float, default=0.1)
    parser.add_argument("--rate", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
        return
    if args.command == "verdicts":
        print("| share | old fails | new fails | attempts | stopped | doubtful | passed |\n|---:|---:|---:|---:|---:|---:|---:|")
        rates = [(0.0, 0.0), (0.01, 0.01), (0.03, 0.03), (0.0, 0.013), (0.01, 0.03), (0.01, 0.05), (0.03, 0.1)]
        cases = [(old, new, share, attempts) for share in (0.05, 0.35) for old, new in rates for attempts in (ENOUGH, 1000)]
        with ProcessPoolExecutor(3) as pool:
            for row in pool.map(verdicts, *zip(*cases)):
                print(row, flush=True)
        return
    print(f"| share | old fails | new fails | new is slower | peak, requests | stopped within {ENOUGH} attempts | within 500 | median attempts |\n|---:|---:|---:|---:|---:|---:|---:|---:|")
    cases = [(0.01, 0.01, 1), (0.03, 0.03, 1), (0.01, 0.05, 1), (0.03, 0.1, 1), (0.01, 0.1, 1), (0.01, 0.3, 1), (0.01, 0.01, 1.5), (0.01, 0.01, 2)]
    cases += [(0.01, 0.01, 1, peak) for peak in (500, 1000, 1500, 4000)] + [(0.01, 0.1, 1, 1500)]
    cases += [(rate, rate, 1, 0, share) for share in (0.2, 0.5) for rate in (0.01, 0.03, 0.07)]
    cases += [(0.01, new, 1, 0, share) for share in (0.2, 0.5) for new in (0.1, 0.3)]
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(odds, *zip(*((*case, 0, 0.05)[:5] if len(case) == 3 else (*case, 0.05)[:5] for case in cases))):
            print(row, flush=True)


if __name__ == "__main__":
    main()
