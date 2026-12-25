"""What a router costs: added delay, and CPU time per request and per token.

    python -m scripts.router_cost run --out out.jsonl      # `pip install vllm-router` adds the official one (Linux)
    python -m scripts.router_cost table out.jsonl

The servers behind the router are stubs that answer at once and then send one token
every 20 ms, so all other time is the router's (and the machine's: the same load is
also sent to the stubs directly). The prompts have the recorded sizes. vLLM sends one
event per token, and a router must pass on each of them: the load that matters is
tokens per second over all replicas, not requests per second. `prefix_every_4` is the
router behind servers that act like `vllm serve --stream-interval 4`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

from scripts.router_compare import OFFICIAL, SHAPE, start, up, uvicorn, valid
from scripts.trace_shape import load
from scripts.vllm_bench import percentile

STUB, ROUTER, REPLICAS = 18200, 18199, 4
TOKENS, GAP_S = 96, 0.02  # the recorded answers have 94 tokens on average
EVENT = b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" word"},"logprobs":null,"finish_reason":null}]}\n\n'


def chunk(data: bytes) -> bytes:
    return b"%x\r\n%s\r\n" % (len(data), data)


def sends(token: int, interval: int) -> bool:
    """As in vLLM's output processor: the first token at once, then every few, and the last."""
    return token % interval == 0 or token == TOKENS - 1


async def stub(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, interval: int = 1) -> None:
    """A minimal HTTP server: it must cost less than what is measured."""
    tokens = json.dumps({"token_ids": list(range(3000))}).encode()
    models = b'{"object":"list","data":[{"id":"simulated","object":"model"}]}'
    try:
        while head := await reader.readuntil(b"\r\n\r\n"):
            lowered = head.lower()
            length = int(lowered.split(b"content-length:")[1].split(b"\r\n")[0]) if b"content-length:" in lowered else 0
            await reader.readexactly(length)
            path = head.split(b" ", 2)[1]
            if path == b"/v1/chat/completions":
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
                due = time.monotonic()
                for token in range(TOKENS):
                    if sends(token, interval):
                        writer.write(chunk(EVENT))
                    due += GAP_S
                    await asyncio.sleep(max(0, due - time.monotonic()))
                writer.write(chunk(b"data: [DONE]\n\n") + b"0\r\n\r\n")
            else:
                body = tokens if path.endswith(b"/render") else models
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(body), body))
            await writer.drain()
            if b"connection: close" in lowered:
                break
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        writer.close()


async def serve(port: int, interval: int) -> None:
    async with await asyncio.start_server(partial(stub, interval=interval), "127.0.0.1", port, limit=1 << 20) as server:
        await server.serve_forever()


async def ask(port: int, body: bytes, interval: int = 1) -> tuple[float, float]:
    """Seconds to the first event, and to the end."""
    began = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=1 << 20)
    try:
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nhost: a\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: %d\r\n\r\n%s" % (len(body), body))
        head = await reader.readuntil(b"data:")
        first = time.monotonic() - began
        if not head.startswith(b"HTTP/1.1 200"):
            raise RuntimeError(head[:200])
        tail, events = b"", 1
        while data := await reader.read(1 << 16):
            events += (tail + data).count(b"data:") - tail.count(b"data:")
            tail = data[-4:]
        expected = sum(sends(token, interval) for token in range(TOKENS)) + 1  # and [DONE]
        if events != expected:
            raise RuntimeError(f"{events} events, not {expected}")
        return first, time.monotonic() - began
    finally:
        writer.close()


def cpu_s(pid: int) -> float:
    """User and system time of a process so far."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except FileNotFoundError:  # macOS
        minutes, seconds = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout.strip().rsplit(":", 1)
        return 60 * int(minutes.rsplit(":", 1)[-1]) + float(seconds)


async def measure(ports: list[int], pid: int, bodies: list[bytes], rate: float, seconds: float, interval: int = 1) -> dict[str, Any]:
    """Requests at fixed times, whatever the answers do."""
    began, used = time.monotonic(), cpu_s(pid)
    asked = []
    for n in range(int(rate * seconds)):
        await asyncio.sleep(max(0, began + n / rate - time.monotonic()))
        asked.append(asyncio.create_task(ask(ports[n % len(ports)], bodies[n % len(bodies)], interval)))
    answers = await asyncio.gather(*asked, return_exceptions=True)
    took = time.monotonic() - began
    good = [a for a in answers if isinstance(a, tuple)]
    cpu = cpu_s(pid) - used
    return {
        "rate": rate, "requests": len(answers), "failed": len(answers) - len(good), "error": next((repr(a)[:200] for a in answers if not isinstance(a, tuple)), ""),
        "tokens_s": rate * TOKENS,
        "first_ms": {str(q): 1000 * (percentile([a[0] for a in good], q) or 0) for q in (50, 99)},
        # Behind an ideal stream; a router that can't keep up falls behind here.
        "late_ms": {str(q): 1000 * ((percentile([a[1] for a in good], q) or 0) - TOKENS * GAP_S) for q in (50, 99)},
        "cpu_s": cpu, "cores": cpu / took,
    }


async def run(args: argparse.Namespace) -> None:
    trace = valid(load(SHAPE))
    bodies = [json.dumps(c["request"] | {"model": "simulated", "stream": True}).encode() for s in trace for t in s["turns"] for c in t]
    stubs = {every: [start([sys.executable, "-m", "scripts.router_cost", "stub", str(STUB + every * 10 + n), str(every)]) for n in range(REPLICAS)] for every in (1, 4)}
    names = ["direct", "prefix", "prefix_every_4"] + ["vllm_router_tuned"] * bool(shutil.which("vllm-router"))
    try:
        await asyncio.gather(*(up(f"http://127.0.0.1:{STUB + every * 10 + n}/v1/models") for every in stubs for n in range(REPLICAS)))
        for repeat in range(args.repeats):
            for name in names[repeat % len(names) :] + names[: repeat % len(names)]:
                every = 4 if name == "prefix_every_4" else 1
                ports, router = [STUB + every * 10 + n for n in range(REPLICAS)], stubs[every][0]
                urls = [f"http://127.0.0.1:{port}" for port in ports]
                if name.startswith("prefix"):
                    ports, router = [ROUTER], start(uvicorn("router.main:create_app", ROUTER), ROUTER_REPLICAS=",".join(urls), ROUTER_POLICY="prefix")
                elif name != "direct":
                    ports, router = [ROUTER], start(["vllm-router", "--host", "127.0.0.1", "--port", str(ROUTER), "--worker-urls", *urls, "--log-level", "warning", *OFFICIAL[name]])
                try:
                    await asyncio.sleep(3)
                    await up(f"http://127.0.0.1:{ports[0]}/v1/models")
                    await measure(ports, router.pid, bodies, 5, 4, every)  # connections, imports
                    for rate in map(float, args.rates.split(",")):
                        row = {"router": name, "repeat": repeat} | await measure(ports, router.pid, bodies, rate, args.seconds, every)
                        print(json.dumps(row), flush=True)
                        with args.out.open("a") as out:
                            out.write(json.dumps(row) + "\n")
                finally:
                    if name != "direct":
                        router.terminate()
                        router.wait(20)
    finally:
        for process in (p for group in stubs.values() for p in group):
            process.terminate()


def table(rows: list[dict[str, Any]]) -> str:
    """The middle repeat of each number; one busy moment of the machine is not the router."""
    lines = ["| requests/s | tokens/s | router | first token p50 / p99, ms | end of the stream p50 / p99, ms late | CPU cores | failed |", "|---:|---:|---|---:|---:|---:|---:|"]
    for rate in dict.fromkeys(r["rate"] for r in rows):
        for name in dict.fromkeys(r["router"] for r in rows):
            same = [r for r in rows if (r["rate"], r["router"]) == (rate, name)]

            def middle(key: str, q: str) -> float:
                return percentile([r[key][q] for r in same], 50) or 0.0

            lines.append(
                f"| {rate:g} | {same[0]['tokens_s']:,.0f} | {name} | {middle('first_ms', '50'):.1f} / {middle('first_ms', '99'):.1f} | "
                f"{middle('late_ms', '50'):.0f} / {middle('late_ms', '99'):.0f} | {'–' if name == 'direct' else format(percentile([r['cores'] for r in same], 50) or 0, '.2f')} | {sum(r['failed'] for r in same)} of {sum(r['requests'] for r in same)} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("stub")
    server.add_argument("port", type=int)
    server.add_argument("interval", type=int, nargs="?", default=1)
    one = commands.add_parser("run")
    one.add_argument("--rates", default="40,60,80,120,240")
    one.add_argument("--seconds", type=float, default=15)
    one.add_argument("--repeats", type=int, default=3)
    one.add_argument("--out", type=Path, required=True)
    commands.add_parser("table").add_argument("rows", type=Path)
    args = parser.parse_args()
    if args.command == "stub":
        asyncio.run(serve(args.port, args.interval))
    elif args.command == "table":
        print(table([json.loads(line) for line in args.rows.read_text().splitlines()]))
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
