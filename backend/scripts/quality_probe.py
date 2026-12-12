"""Quality guardrail for serving optimizations: greedy outputs vs a reference.

Speed-ups such as FP8 weights, FP8 KV cache, or AWQ change the numerics, so
a faster configuration is only acceptable if its answers stay close to the
reference (BF16) answers on the real workload. Two subcommands:

``collect``  send the first N prompts of a JSONL workload (temperature 0,
             natural EOS) to a running server and save the answers.
``compare``  score candidate answers against reference answers:
             - exact-match rate (identical greedy output),
             - mean character-level similarity (difflib ratio, 0..1),
             - citation rate: answer mentions the asked-about course ID,
               a cheap proxy for "still grounded in the evidence".

This is a regression check, not an answer-quality benchmark: similarity to
a BF16 answer says nothing about whether the BF16 answer was right.

Usage (from ``backend/``)::

    python -m scripts.quality_probe collect --base-url http://localhost:8000 \\
        --workload ../artifacts/inference_bench/rag_workload.jsonl --out outputs.jsonl
    python -m scripts.quality_probe compare --reference bf16/outputs.jsonl \\
        --candidate fp8/outputs.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import httpx

_COURSE_IN_QUESTION = re.compile(r"User question: .*?\b([A-Z]{2,4} \d{3})\b")


def asked_course_id(user_prompt: str) -> str | None:
    match = _COURSE_IN_QUESTION.search(user_prompt)
    return match.group(1) if match else None


async def collect(
    base_url: str,
    prompts: Sequence[dict[str, str]],
    *,
    max_tokens: int,
    concurrency: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=300, transport=transport) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]

        async def one(i: int, prompt: dict[str, str]) -> dict[str, Any]:
            async with sem:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": prompt["system"]},
                            {"role": "user", "content": prompt["user"]},
                        ],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        # Qwen3 templates think by default; advising answers
                        # must not. Templates without the flag ignore it.
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                return {
                    "index": i,
                    "model": model,
                    "course_id": asked_course_id(prompt["user"]),
                    "answer": body["choices"][0]["message"]["content"],
                    "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
                }

        return list(await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts))))


def compare(reference: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ref_by_idx = {row["index"]: row for row in reference}
    pairs = [(ref_by_idx[c["index"]], c) for c in candidate if c["index"] in ref_by_idx]
    if not pairs:
        raise ValueError("no overlapping prompt indexes between reference and candidate")

    def cites(row: dict[str, Any]) -> bool:
        return bool(row.get("course_id")) and row["course_id"] in row["answer"]

    sims = [difflib.SequenceMatcher(None, r["answer"], c["answer"]).ratio() for r, c in pairs]
    return {
        "pairs": len(pairs),
        "exact_match_rate": sum(r["answer"] == c["answer"] for r, c in pairs) / len(pairs),
        "mean_similarity": sum(sims) / len(sims),
        "min_similarity": min(sims),
        "reference_citation_rate": sum(cites(r) for r, _ in pairs) / len(pairs),
        "candidate_citation_rate": sum(cites(c) for _, c in pairs) / len(pairs),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--base-url", default="http://localhost:8000")
    c.add_argument("--workload", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--n", type=int, default=50)
    c.add_argument("--max-tokens", type=int, default=384)
    c.add_argument("--concurrency", type=int, default=16)
    k = sub.add_parser("compare")
    k.add_argument("--reference", type=Path, required=True)
    k.add_argument("--candidate", type=Path, required=True)
    a = p.parse_args(argv)

    if a.cmd == "collect":
        prompts = _read_jsonl(a.workload)[: a.n]
        rows = asyncio.run(
            collect(a.base_url, prompts, max_tokens=a.max_tokens, concurrency=a.concurrency)
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"wrote {len(rows)} answers to {a.out}")
    else:
        print(json.dumps(compare(_read_jsonl(a.reference), _read_jsonl(a.candidate)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
