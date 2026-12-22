"""Send steady chat traffic and report every failure with its time.

Run it while you restart or kill something:

    python -m scripts.availability_probe --base-url http://127.0.0.1:18081 --seconds 40

Requests are sent on a fixed schedule (open loop), so a stalled server makes
requests pile up and fail instead of quietly slowing the probe down.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter

import httpx


QUESTION = {"message": "Can I take ECE 391?", "completed_courses": ["ECE 220"]}
EXPECTED_TEXT = "cover the listed prerequisites"


async def _one(client: httpx.AsyncClient, index: int, started_at: float) -> dict:
    sent_at = time.monotonic()
    # One address per request, or the per-client rate limit would answer. Only
    # honoured when the probe reaches nginx from a private network.
    headers = {"X-Forwarded-For": f"203.0.{index // 250 % 250}.{index % 250 + 1}"}
    try:
        response = await client.post("/api/chat", json=QUESTION, headers=headers)
        if response.status_code != 200:
            outcome = f"http_{response.status_code}"
        else:
            outcome = "ok" if EXPECTED_TEXT in response.json()["answer"] else "wrong_answer"
    except httpx.HTTPError as exc:
        outcome = type(exc).__name__
    return {
        "at_s": round(sent_at - started_at, 1),
        "latency_ms": (time.monotonic() - sent_at) * 1000,
        "outcome": outcome,
    }


async def probe(base_url: str, seconds: float, rate: float, timeout_s: float) -> dict:
    started_at = time.monotonic()
    # No keep-alive: every request must find a working backend on its own.
    limits = httpx.Limits(max_keepalive_connections=0)
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout_s, limits=limits) as client:
        tasks = []
        for index in range(int(seconds * rate)):
            await asyncio.sleep(max(0.0, started_at + index / rate - time.monotonic()))
            tasks.append(asyncio.create_task(_one(client, index, started_at)))
        results = await asyncio.gather(*tasks)
    return summarize(results)


def summarize(results: list[dict]) -> dict:
    failures = [item for item in results if item["outcome"] != "ok"]
    latencies = sorted(item["latency_ms"] for item in results if item["outcome"] == "ok")
    return {
        "requests": len(results),
        "failed": len(failures),
        "outcomes": dict(Counter(item["outcome"] for item in results)),
        "failure_window_s": [failures[0]["at_s"], failures[-1]["at_s"]] if failures else None,
        "ok_latency_ms": {
            "p50": round(latencies[len(latencies) // 2], 1),
            "p99": round(latencies[int(len(latencies) * 0.99)], 1),
            "max": round(latencies[-1], 1),
        }
        if latencies
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--rate", type=float, default=20.0, help="Requests per second.")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(probe(args.base_url, args.seconds, args.rate, args.timeout)), indent=2))


if __name__ == "__main__":
    main()
