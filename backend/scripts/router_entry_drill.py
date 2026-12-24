"""Kill one of two router processes while agent turns are running.

    python -m scripts.router_entry_drill
    python -m scripts.router_entry_drill --routers vllm-router-pods:9000 --seconds 120

Real router processes and the app's real client; the engines are SIMULATED.
Shows whether a turn survives, not how fast anything is. The first form starts
everything on this machine and takes about 15 seconds. The second only sends turns, to
routers that are found by DNS, and prints one line per 5 seconds: something else kills
the pods meanwhile (scripts/k8s_routers_test.sh). It exits with 1 if a call failed.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from collections import Counter

import httpx

from app.services.llm.router_entry import RouterEntry, conversation_key
from app.services.llm.vllm_backend import VLLMRemoteClient

ENGINES = (18000, 18001)
ROUTERS = (19000, 19001)
TURNS, CALLS = 40, 3  # in each phase; calls per turn


def url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def serve(app: str, port: int, **env: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", app, "--port", str(port), "--log-level", "error"], env=os.environ | env)


async def ready(port: int) -> None:
    async with httpx.AsyncClient() as http:
        for _ in range(60):
            try:
                if (await http.get(f"{url(port)}/ready")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"router on port {port} did not start")


async def drill(victim: subprocess.Popen[bytes]) -> Counter[tuple[str, str]]:
    async def pods(_: str) -> list[str]:  # like DNS before the probe fails: also the dead one
        return [url(port) for port in ROUTERS]

    entry = RouterEntry("routers", pods)
    results: Counter[tuple[str, str]] = Counter()

    async def turn(phase: str, number: int) -> None:
        client = VLLMRemoteClient("http://127.0.0.1:1", "sim", entry=entry)
        messages = [{"role": "system", "content": "rules " * 200}, {"role": "user", "content": f"{phase} {number}"}]
        for call in range(CALLS):
            try:
                await client.chat(messages, [], max_tokens=16)
                results[phase, f"answered, now enters at {await entry.pick(conversation_key(messages))}"] += 1
            except Exception as exc:  # noqa: BLE001 - every failure is a result here
                results[phase, f"FAILED: {type(exc).__name__}"] += 1
            messages += [{"role": "assistant", "content": f"step {call}"}, {"role": "user", "content": "go on"}]

    await asyncio.gather(*(turn("1 before", n) for n in range(TURNS)))
    running = asyncio.gather(*(turn("2 during", n) for n in range(TURNS)))
    await asyncio.sleep(0.4)
    victim.kill()
    await running
    await asyncio.gather(*(turn("3 after", n) for n in range(TURNS)))
    return results


async def send(name: str, seconds: float, rate: float) -> int:
    """Turns arrive at a fixed rate, whatever happens. Returns the failed calls."""
    entry, began = RouterEntry(name), time.monotonic()
    calls: list[tuple[int, float, str]] = []  # start (5 s slots), duration, the error or ""

    async def turn(number: int) -> None:
        client = VLLMRemoteClient("http://no-fixed-address.invalid", "sim", entry=entry)
        messages = [{"role": "system", "content": "rules " * 200}, {"role": "user", "content": f"question {number}"}]
        for call in range(CALLS):
            start, error = time.monotonic(), ""
            try:
                await client.chat(messages, [], max_tokens=32)
            except Exception as exc:  # noqa: BLE001 - every failure is a result here
                error = f"{type(exc).__name__}: {exc}"[:150]
            calls.append((int((start - began) // 5) * 5, time.monotonic() - start, error))
            messages += [{"role": "assistant", "content": f"step {call}"}, {"role": "user", "content": "go on"}]

    turns = []
    while time.monotonic() - began < seconds:
        turns.append(asyncio.create_task(turn(len(turns))))
        await asyncio.sleep(1 / rate)
    await asyncio.gather(*turns)
    print("start_s,calls,failed,slowest_s")
    for slot in sorted({start for start, *_ in calls}):
        here = [(took, error) for start, took, error in calls if start == slot]
        print(f"{slot},{len(here)},{sum(bool(e) for _, e in here)},{max(took for took, _ in here):.1f}")
    for error, times in Counter(e for *_, e in calls if e).most_common(5):
        print(f"# {times} x {error}")
    failed = sum(bool(e) for *_, e in calls)
    print(f"# calls={len(calls)} failed={failed} pods={','.join(entry.pods)}")
    return failed


async def main() -> None:
    started = [serve("scripts.vllm_sim:create_app", port) for port in ENGINES]
    routers = [serve("router.main:create_app", port, ROUTER_REPLICAS=",".join(map(url, ENGINES))) for port in ROUTERS]
    try:
        await asyncio.gather(*map(ready, ROUTERS))
        for (phase, result), n in sorted((await drill(routers[0])).items()):
            print(f"{phase}: {n} calls {result}")
    finally:
        for process in [*started, *routers]:
            process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--routers", help="host:port of a headless Service")
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--rate", type=float, default=2, help="turns per second")
    args = parser.parse_args()
    if args.routers:
        sys.exit(bool(asyncio.run(send(args.routers, args.seconds, args.rate))))
    asyncio.run(main())
