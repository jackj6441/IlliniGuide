"""Time structured calls against a running vLLM server and count the draft tokens.

    python kernels/bench_grammar_draft.py http://localhost:8000 out.json --group json=requests.json.gz --group tools=cases.json.gz

A group is a file in the trace format of ``backend/scripts/agent_bench.py``. Each group is
sent once to warm the prefix cache, which also gives the answers to compare, then timed one
at a time and eight at a time.

Look at ``cached`` before calling the result decoding speed: when the prompts of a group do
not all fit in the KV cache, sending them in a circle evicts each one just before it is
needed again, and most of the time goes to prefill. Use a smaller ``--limit`` then.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median


def requests_in(path: Path, limit: int) -> list[dict]:
    trace = json.loads(gzip.decompress(path.read_bytes()))
    return [call["request"] for session in trace for turn in session["turns"] for call in turn][:limit]


def send(url: str, model: str, request: dict) -> tuple[float, int, str]:
    body = {k: v for k, v in request.items() if k != "stream_options"} | {"model": model, "temperature": 0.0, "stream": False}
    call = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.perf_counter()
    with urllib.request.urlopen(call, timeout=300) as response:
        answer = json.load(response)
    message = answer["choices"][0]["message"]
    said = [message.get("content"), [[c["function"]["name"], c["function"]["arguments"]] for c in message.get("tool_calls") or []]]
    return time.perf_counter() - began, answer["usage"]["completion_tokens"], json.dumps(said, ensure_ascii=False)


def counters(url: str) -> dict[str, float]:
    text = urllib.request.urlopen(f"{url}/metrics", timeout=30).read().decode()
    names = ("spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens", "prefix_cache_queries", "prefix_cache_hits")
    return {n.removeprefix("spec_decode_"): sum(map(float, re.findall(rf"^vllm:{n}_total{{[^}}]*}} (\S+)", text, re.M))) for n in names}


def measure(url: str, model: str, requests: list[dict], parallel: int, repeats: int) -> dict:
    before, began = counters(url), time.perf_counter()
    with ThreadPoolExecutor(parallel) as pool:
        rows = list(pool.map(lambda r: send(url, model, r), requests * repeats))
    wall, after = time.perf_counter() - began, counters(url)
    seconds = sorted(row[0] for row in rows)
    tokens = sum(row[1] for row in rows)
    change = {n: after[n] - before[n] for n in after}
    prompt, hits = change.pop("prefix_cache_queries"), change.pop("prefix_cache_hits")
    return {
        "p50_ms": round(1000 * median(seconds), 1), "p95_ms": round(1000 * seconds[int(0.95 * len(seconds))], 1),
        "tokens": tokens, "tokens_per_s": round(tokens / wall, 1),
        # Each token is an accepted draft or the one a step always adds.
        "tokens_per_step": round(tokens / max(1, tokens - change["num_accepted_tokens"]), 2),
        "cached": round(hits / max(1, prompt), 2), "computed_per_request": round((prompt - hits) / len(rows)),
        **change,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    parser.add_argument("--group", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    model = json.load(urllib.request.urlopen(f"{args.url}/v1/models", timeout=30))["data"][0]["id"]
    result = {}
    for group in args.group:
        name, path = group.split("=", 1)
        requests = requests_in(Path(path), args.limit)
        with ThreadPoolExecutor(4) as pool:
            answers = [row[2] for row in pool.map(lambda r: send(args.url, model, r), requests)]
        result[name] = {"answers": answers} | {
            f"at_{n}": measure(args.url, model, requests, n, args.repeats) for n in (1, 8)
        }
        print(name, json.dumps({k: v for k, v in result[name].items() if k != "answers"}), flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
