"""Rules against the LLM: which courses has the student completed?

    # needs the catalog database (DATABASE_URL) and a vLLM server
    python -m scripts.course_history_eval evaluation/course_history_cases.v1.json out.json --url http://localhost:8000 --model NAME

Prints, for each split: messages with every course right, completed courses that were
missed, other courses counted as completed, and the latency with one request at a time
and with several, because this call comes before the first answer token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from app.services.advisor.catalog import Catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import understand
from app.services.agent.course_history import DONE, course_status
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.rag.normalize import extract_course_ids
from app.services.tools.trace import ToolTraceCollector

Case = dict[str, Any]


def score(cases: list[Case], found: list[set[str]]) -> dict[str, int]:
    missed = [set(case["done"]) - done for case, done in zip(cases, found, strict=True)]
    extra = [set(case["not_done"]) & done for case, done in zip(cases, found, strict=True)]
    return {
        "messages": len(cases), "right": sum(not m and not e for m, e in zip(missed, extra)),
        "missed": sum(map(len, missed)), "of_done": sum(len(c["done"]) for c in cases),
        "wrongly_done": sum(map(len, extra)), "of_not_done": sum(len(c["not_done"]) for c in cases),
    }


def read_by_rules(cases: list[Case], catalog: Catalog) -> list[Any]:
    return [understand(case["text"], [], [], ConversationContext(), catalog) for case in cases]


async def ask(client: VLLMRemoteClient, turns: list[Any], parallel: int, short: bool) -> tuple[list[dict[str, str] | None], list[float]]:
    limit = asyncio.Semaphore(parallel)

    async def one(turn: Any) -> tuple[dict[str, str] | None, float]:
        async with limit:
            began = perf_counter()
            status = await course_status(client, turn.raw, extract_course_ids(turn.text), ToolTraceCollector(), short=short)
            return status, perf_counter() - began

    rows = await asyncio.gather(*(one(turn) for turn in turns))
    return [row[0] for row in rows], [row[1] for row in rows]


async def run(args: argparse.Namespace, catalog: Catalog) -> None:
    client = VLLMRemoteClient(args.url, args.model, timeout_seconds=60)
    data, out = json.loads(args.cases.read_text()), {}
    for split in ("dev", "heldout"):
        cases = data[split]
        turns = read_by_rules(cases, catalog)
        rules = [catalog.expand(turn.done) for turn in turns]
        alone, seconds = await ask(client, turns, 1, args.short)
        _, busy = await ask(client, turns, 8, args.short)
        llm = [catalog.expand(i for i, s in (status or {}).items() if s in DONE) for status in alone]
        out[split] = {
            "rules": score(cases, rules), "llm": score(cases, llm), "unusable": sum(status is None for status in alone),
            "p50_ms": round(median(seconds) * 1000), "p95_ms": round(sorted(seconds)[int(0.95 * len(seconds))] * 1000),
            "p50_ms_8_parallel": round(median(busy) * 1000),
            "answers": [{"text": case["text"], "llm": status} for case, status in zip(cases, alone)],
        }
        print(split, json.dumps({k: v for k, v in out[split].items() if k != "answers"}))
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))


def main() -> None:
    from sqlalchemy.orm import Session

    from app.db.session import create_db_engine
    from app.services.advisor.catalog import load_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--short", action="store_true", help="one letter for each course instead of JSON")
    args = parser.parse_args()
    with Session(create_db_engine()) as session:
        catalog = load_catalog(session)
    asyncio.run(run(args, catalog))


if __name__ == "__main__":
    main()
