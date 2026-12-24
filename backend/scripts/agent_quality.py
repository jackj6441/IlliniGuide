"""Does a server change what the agent does? Compare decisions, not just speed.

A new vLLM version, quantization or speculative decoding may be faster because it
behaves differently. ``collect`` sends every LLM call of a recorded agent trace
once, greedy and with its natural length, and saves the answers. ``compare``
counts how often the candidate picks the same tool, with the same arguments, and
writes the same text.

Greedy output is not bit-exact between runs: batches differ, so rounding differs.
Always collect the reference twice, and read a candidate against that noise.

    python -m scripts.agent_quality collect TRACE out.jsonl --base-url http://localhost:8000
    python -m scripts.agent_quality compare reference.jsonl again.jsonl candidate.jsonl

With ``--trace`` the calls are also split by ``tool_choice``, because a server
constrains ``required`` and ``auto`` in different ways. With ``--min-same-tool 95``
the exit code is 1 if a candidate picks the same tools less often than that, in
total or for one ``tool_choice``, so an upgrade script can stop there.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
from pathlib import Path
from typing import Any

import httpx

from scripts.agent_bench import _read_trace

Answer = dict[str, Any]


def parse_answer(message: dict[str, Any]) -> Answer:
    """Keep what the application acts on: tool calls with parsed arguments, and text."""
    tools = []
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments") or "{}"
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"not json": arguments}
        tools.append([call["function"]["name"], arguments])
    return {"tools": tools, "text": (message.get("content") or "").strip()}


async def collect(
    trace: list[dict[str, Any]], base_url: str, parallel: int, transport: httpx.AsyncBaseTransport | None = None
) -> list[Answer]:
    calls = [call["request"] for session in trace for turn in session["turns"] for call in turn]
    gate = asyncio.Semaphore(parallel)
    async with httpx.AsyncClient(base_url=base_url, timeout=300, transport=transport) as client:
        model = (await client.get("/v1/models")).raise_for_status().json()["data"][0]["id"]

        async def one(request: dict[str, Any]) -> Answer:
            async with gate:
                payload = request | {"model": model, "temperature": 0.0, "stream": False}
                payload.pop("stream_options", None)
                try:
                    response = await client.post("/v1/chat/completions", json=payload)
                    response.raise_for_status()
                    body = response.json()
                    tokens = (body.get("usage") or {}).get("completion_tokens")
                    return parse_answer(body["choices"][0]["message"]) | {"tokens": tokens}
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    return {"error": f"{type(exc).__name__}: {exc}"[:200]}

        return await asyncio.gather(*map(one, calls))


def compare(reference: list[Answer], candidate: list[Answer]) -> dict[str, float | int | None]:
    if len(reference) != len(candidate):
        raise ValueError("the files hold different calls")
    pairs = [(r, c) for r, c in zip(reference, candidate, strict=True) if "error" not in r and "error" not in c]
    tool_calls = [(r["tools"], c["tools"]) for r, c in pairs if r["tools"] or c["tools"]]
    texts = [(r["text"], c["text"]) for r, c in pairs if not r["tools"] and not c["tools"]]

    def share(hits: list[bool]) -> float | None:
        return round(100 * sum(hits) / len(hits), 1) if hits else None

    return {
        "calls": len(reference),
        "errors": sum("error" in c for c in candidate),
        "tool_calls": len(tool_calls),
        "same_tool_pct": share([[t[0] for t in r] == [t[0] for t in c] for r, c in tool_calls]),
        "same_arguments_pct": share([r == c for r, c in tool_calls]),
        "texts": len(texts),
        "same_text_pct": share([r == c for r, c in texts]),
        "text_similarity": round(
            sum(difflib.SequenceMatcher(None, r, c, autojunk=False).ratio() for r, c in texts) / len(texts), 3
        ) if texts else None,
    }


def compare_by_choice(
    trace: list[dict[str, Any]], reference: list[Answer], candidate: list[Answer]
) -> dict[str, dict[str, float | int | None]]:
    """The same comparison for each value of ``tool_choice`` in the recorded requests."""
    choices = [str(call["request"].get("tool_choice")) for session in trace for turn in session["turns"] for call in turn]
    if not len(choices) == len(reference) == len(candidate):
        raise ValueError("the files hold different calls")
    return {
        choice: compare(*([a for a, c in zip(answers, choices, strict=True) if c == choice] for answers in (reference, candidate)))
        for choice in dict.fromkeys(choices)
    }


def table(rows: dict[str, dict[str, Any]]) -> str:
    columns = list(next(iter(rows.values())))
    lines = ["| candidate | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    lines += [f"| {name} | " + " | ".join(str(row[c]) for c in columns) + " |" for name, row in rows.items()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    col = commands.add_parser("collect")
    col.add_argument("trace", type=Path)
    col.add_argument("out", type=Path)
    col.add_argument("--base-url", default="http://localhost:8000")
    col.add_argument("--parallel", type=int, default=4)
    com = commands.add_parser("compare")
    com.add_argument("reference", type=Path)
    com.add_argument("candidates", type=Path, nargs="+")
    com.add_argument("--trace", type=Path, help="the recorded requests, to split the result by tool_choice")
    com.add_argument("--min-same-tool", type=float, metavar="PCT")
    args = parser.parse_args()
    if args.command == "collect":
        answers = asyncio.run(collect(_read_trace(args.trace), args.base_url, args.parallel))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
        print(f"{len(answers)} answers, {sum('error' in a for a in answers)} errors -> {args.out}")
        return

    def read(path: Path) -> list[Answer]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    reference = read(args.reference)
    trace = _read_trace(args.trace) if args.trace else None
    rows, failed = {}, []
    for path in args.candidates:
        # The matrix names every file answers_N.jsonl, so the directory is part of the name.
        name, answers = f"{path.parent.name}/{path.stem}", read(path)
        rows[name] = compare(reference, answers)
        if trace:
            rows |= {f"{name}, {choice}": row for choice, row in compare_by_choice(trace, reference, answers).items()}
        if args.min_same_tool is not None and not rows[name]["tool_calls"]:
            failed.append(f"{name} (no tool call to compare)")
    print(table(rows))
    if args.min_same_tool is not None:
        if any("error" in answer for answer in reference):
            failed.append("the reference itself has errors")
        for name, row in rows.items():
            if row["errors"] or (row["same_tool_pct"] is not None and row["same_tool_pct"] < args.min_same_tool):
                failed.append(name)
    if failed:
        raise SystemExit(f"not the same decisions as the reference: {', '.join(failed)}")


if __name__ == "__main__":
    main()
