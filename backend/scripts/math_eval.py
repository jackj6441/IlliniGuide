"""Did a quantization make the model worse at something it could do? Paired, on GSM8K.

    python -m scripts.math_eval ask gsm8k_test.jsonl base.jsonl --base-url http://localhost:8000
    python -m scripts.math_eval compare base.jsonl candidate.jsonl

The questions are public (github.com/openai/grade-school-math, MIT) and have one
right number. They say nothing about course advice. They show damage that 60
labelled questions of our own are too few to show: with 1,319 pairs the interval is about one point wide on each side.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from math import comb, sqrt
from pathlib import Path

import httpx

PROMPT = "Solve the problem step by step. End with a line '#### ' and the number alone.\n\n"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_number(text: str) -> float | None:
    """The number after the last ####, else the last number of the answer."""
    marked = text.rpartition("####")[2]
    found = _NUMBER.findall(marked)[:1] or _NUMBER.findall(text)[-1:]
    return float(found[0].replace(",", "")) if found else None


async def ask(questions: Path, out: Path, url: str, parallel: int) -> None:
    items = [json.loads(line) for line in questions.read_text().splitlines()]
    gate = asyncio.Semaphore(parallel)
    async with httpx.AsyncClient(base_url=url, timeout=300) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]

        async def one(item: dict[str, str]) -> dict[str, object]:
            body = {"model": model, "messages": [{"role": "user", "content": PROMPT + item["question"]}], "temperature": 0, "max_tokens": 800,
                    "chat_template_kwargs": {"enable_thinking": False}}
            async with gate:
                answer = await client.post("/v1/chat/completions", json=body)
            answer.raise_for_status()
            reply = answer.json()
            text = reply["choices"][0]["message"]["content"] or ""
            return {"right": final_number(text) == final_number(item["answer"]), "tokens": reply["usage"]["completion_tokens"], "text": text}

        rows = await asyncio.gather(*(one(item) for item in items))
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{out.stem}: {sum(bool(r['right']) for r in rows)} of {len(rows)} right")


def by_chance(lost: int, won: int) -> float:
    """Exact McNemar test, two-sided: only questions with different results count."""
    n = lost + won
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, won) + 1)) / 2**n)


def compare(base: Path, candidate: Path) -> str:
    old, new = ([json.loads(line) for line in path.read_text().splitlines()] for path in (base, candidate))
    if len(old) != len(new):
        raise ValueError("the two files hold different numbers of questions")
    lost = sum(a["right"] and not b["right"] for a, b in zip(old, new, strict=True))
    won = sum(b["right"] and not a["right"] for a, b in zip(old, new, strict=True))
    n = len(old)
    change = 100 * (won - lost) / n
    margin = 196 * sqrt(lost + won - (won - lost) ** 2 / n) / n
    same = 100 * sum(a["text"] == b["text"] for a, b in zip(old, new, strict=True)) / n
    return (f"| {candidate.stem} | {100 * sum(a['right'] for a in old) / n:.1f}% | {100 * sum(b['right'] for b in new) / n:.1f}% | {lost} | {won} "
            f"| {change:+.1f} ± {margin:.1f} | {by_chance(lost, won):.2f} | {same:.0f}% | {sum(b['tokens'] for b in new) / n:.0f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ask")
    asking.add_argument("questions", type=Path)
    asking.add_argument("out", type=Path)
    asking.add_argument("--base-url", default="http://localhost:8000")
    asking.add_argument("--parallel", type=int, default=24)
    comparing = commands.add_parser("compare")
    comparing.add_argument("base", type=Path)
    comparing.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "ask":
        asyncio.run(ask(args.questions, args.out, args.base_url, args.parallel))
        return
    print("| candidate | base right | right | lost | won | change, points | p | same text | tokens per answer |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in args.candidates:
        print(compare(args.base, path))


if __name__ == "__main__":
    main()
