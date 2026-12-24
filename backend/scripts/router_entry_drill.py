"""Kill one of two router processes while agent turns are running.

    python -m scripts.router_entry_drill

Real router processes and the app's real client; the engines are SIMULATED.
Shows whether a turn survives, not how fast anything is. Takes about 15 seconds.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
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
    asyncio.run(main())
