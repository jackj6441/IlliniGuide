"""What `vllm serve --stream-interval N` saves on a real server, and in the router in front of it.

    # vLLM on port 8000; run once for each server setting
    python -m scripts.stream_interval_bench --model NAME --label every_4 --out out.jsonl

A closed loop of short prompts with long answers: the load that produces the most tokens,
and therefore the most events. Clients are plain sockets in several processes, so that
they are not what is measured. CPU time is read from /proc (Linux only).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

from scripts.router_compare import start, up, uvicorn
from scripts.router_cost import ROUTER, cpu_s
from scripts.vllm_bench import percentile

CLIENTS = 4  # processes
WARM_S = 4.0
Answer = tuple[float, float, float, float, int]


async def ask(port: int, body: bytes) -> Answer:
    """Start, first event, end, longest silence between two reads, events."""
    began = time.time()
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=1 << 20)
    try:
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nhost: a\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: %d\r\n\r\n%s" % (len(body), body))
        head = await reader.readuntil(b"data:")
        if not head.startswith(b"HTTP/1.1 200"):
            raise RuntimeError(head[:300])
        first = last = time.time()
        tail, events, silence = b"", 1, 0.0
        while data := await reader.read(1 << 16):
            now = time.time()
            silence, last = max(silence, now - last), now
            events += (tail + data).count(b"data:") - tail.count(b"data:")
            tail = data[-4:]
        if events < 2:
            raise RuntimeError("no tokens")
        return began, first, last, silence, events - 1  # without [DONE]
    finally:
        writer.close()


async def loop(port: int, model: str, streams: int, tokens: int, until: float, seed: int) -> list[Answer]:
    rng = random.Random(seed)

    async def one(delay: float) -> list[Answer]:
        await asyncio.sleep(delay)
        rows = []
        while time.time() < until:
            prompt = f"Story {rng.randrange(10**9)}: write a long story about a student who plans four years of courses."
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "ignore_eos": True, "stream": True, "temperature": 0}
            rows.append(await ask(port, json.dumps(body).encode()))
        return rows

    return [row for rows in await asyncio.gather(*(one(rng.random() * 2) for _ in range(streams))) for row in rows]


def client(*args: Any) -> list[Answer]:
    return asyncio.run(loop(*args))


def generated(port: int) -> float:
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=20).read().decode()
    return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith("vllm:generation_tokens_total"))


def processes(server: int) -> dict[str, int]:
    """The API server and its engine process."""
    found = {"api": server}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            name, rest = stat.read_text().rsplit(")", 1)
        except OSError:
            continue
        if int(rest.split()[1]) == server and "Engine" in name:
            found["engine"] = int(stat.parent.name)
    return found


def measure(port: int, args: argparse.Namespace, streams: int, pids: dict[str, int], seed: int) -> dict[str, Any]:
    until = time.time() + WARM_S + args.seconds
    with ProcessPoolExecutor(CLIENTS) as pool:
        jobs = [pool.submit(client, port, args.model, streams // CLIENTS, args.tokens, until, seed * 100 + n) for n in range(CLIENTS)]
        time.sleep(WARM_S)
        began, tokens, used = time.time(), generated(args.port), {k: cpu_s(p) for k, p in pids.items()}
        time.sleep(args.seconds - 0.5)
        ended = time.time()
        tokens, used = generated(args.port) - tokens, {k: cpu_s(p) - used[k] for k, p in pids.items()}
        rows = [row for job in jobs for row in job.result()]
    took = ended - began
    rows = [row for row in rows if row[0] >= began]
    if len(rows) < 20:
        raise RuntimeError(f"only {len(rows)} answers")
    return {
        "streams": streams, "answers": len(rows), "tokens_s": round(tokens / took),
        "first_ms": {q: round(1000 * (percentile([r[1] - r[0] for r in rows], q) or 0)) for q in (50, 99)},
        "answer_s": round(median(r[2] - r[0] for r in rows), 2),
        "longest_silence_ms": round(1000 * median(r[3] for r in rows)),
        "events_per_answer": median(r[4] for r in rows),
        "cores": {k: round(v / took, 2) for k, v in used.items()},
        "us_per_token": {k: round(1e6 * v / tokens, 1) for k, v in used.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--pid", type=int, required=True, help="of `vllm serve`")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--streams", default="16,64,128")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pids = processes(args.pid)
    if "engine" not in pids:
        raise SystemExit("engine process not found")
    router = start(uvicorn("router.main:create_app", ROUTER), ROUTER_REPLICAS=f"http://127.0.0.1:{args.port}", ROUTER_POLICY="prefix")
    try:
        asyncio.run(up(f"http://127.0.0.1:{ROUTER}/v1/models"))
        for number, streams in enumerate(map(int, args.streams.split(","))):
            for place, port in (("direct", args.port), ("router", ROUTER)):
                watched = pids | ({"router": router.pid} if place == "router" else {})
                row = {"label": args.label, "through": place} | measure(port, args, streams, watched, number)
                print(json.dumps(row), flush=True)
                with args.out.open("a") as out:
                    out.write(json.dumps(row) + "\n")
    finally:
        router.terminate()
        router.wait(20)


if __name__ == "__main__":
    main()
