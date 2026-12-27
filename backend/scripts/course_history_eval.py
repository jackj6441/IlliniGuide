"""Rules against the LLM: which courses has the student completed?

    # needs the catalog database (DATABASE_URL) and a vLLM server
    python -m scripts.course_history_eval evaluation/course_history_cases.v1.json out.json --url http://localhost:8000 --model NAME

Prints, for each split: messages with every course right, completed courses that were
missed, other courses counted as completed, and the latency with one request at a time
and with several, because this call comes before the first answer token.

``--layout`` fixes where the JSON has spaces and line breaks. A grammar without that choice
can draft more tokens (docs/grammar_draft.md), and this says what it does to the answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from app.services.advisor.catalog import Catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import understand
from app.services.agent.course_history import courses_taken
from app.services.agent.elsewhere import EQUIVALENT
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.tools.trace import ToolTraceCollector

Case = dict[str, Any]
# Between the brackets and the entries, between two entries, after a key.
LAYOUTS = {"compact": ("", ",", ":"), "spaced": ("", ", ", ": "), "lines": ("\n  ", ",\n  ", ": ")}


def fixed_layout(schema: dict[str, Any], layout: str) -> str:
    """A regular expression for the JSON object of ``schema``, with the values as its only choices."""
    edge, between, after_key = LAYOUTS[layout]
    entries = [
        f'"{re.sub(r"([^A-Za-z0-9 _&/-])", r"\\\1", key)}"{after_key}"({"|".join(value["enum"])})"' for key, value in schema["properties"].items()
    ]
    return rf"\{{{edge}{between.join(entries)}{edge.rstrip(' ')}\}}"


class FixedLayoutClient(VLLMRemoteClient):
    layout = "spaced"

    async def chat(self, messages: Any, tools: Any, *, json_schema: Any = None, **options: Any) -> Any:
        if json_schema:
            options["regex"] = fixed_layout(json_schema, self.layout)
        return await super().chat(messages, tools, **options)


def score(cases: list[Case], found: list[set[str]]) -> dict[str, int]:
    missed = [set(case["done"]) - done for case, done in zip(cases, found, strict=True)]
    extra = [set(case["not_done"]) & done for case, done in zip(cases, found, strict=True)]
    return {
        "messages": len(cases), "right": sum(not m and not e for m, e in zip(missed, extra)),
        "missed": sum(map(len, missed)), "of_done": sum(len(c["done"]) for c in cases),
        "wrongly_done": sum(map(len, extra)), "of_not_done": sum(len(c["not_done"]) for c in cases),
    }


def messages_of(case: Case) -> list[str]:
    return case.get("messages") or [case["text"]]


def read(case: Case, catalog: Catalog, taken: dict[str, bool] | None = None) -> Any:
    *earlier, last = messages_of(case)
    return understand(last, [], earlier, ConversationContext(), catalog, taken)


async def ask(
    client: VLLMRemoteClient, cases: list[Case], catalog: Catalog, parallel: int, short: bool
) -> tuple[list[dict[str, bool] | None], list[float]]:
    limit = asyncio.Semaphore(parallel)

    async def one(case: Case) -> tuple[dict[str, bool] | None, float]:
        async with limit:
            began = perf_counter()
            taken = await courses_taken(client, read(case, catalog), messages_of(case), [], ToolTraceCollector(), short=short)
            return taken, perf_counter() - began

    rows = await asyncio.gather(*(one(case) for case in cases))
    return [row[0] for row in rows], [row[1] for row in rows]


async def run(args: argparse.Namespace, catalog: Catalog) -> None:
    client = (FixedLayoutClient if args.layout else VLLMRemoteClient)(args.url, args.model, timeout_seconds=60)
    if args.layout:
        client.layout = args.layout
    data, out = json.loads(args.cases.read_text()), {}
    if isinstance(data, list):  # subjects completed at another school
        cases = [{"messages": c["messages"], "done": c["completed"], "not_done": c["not_completed"]} for c in data]
        alone, seconds = await ask(client, cases, catalog, 8, args.short)
        found = [{item for item, done in (taken or {}).items() if done and item in EQUIVALENT} for taken in alone]
        out = {"llm": score(cases, found), "not_asked_or_unusable": sum(taken is None for taken in alone),
               "answers": [{"messages": c["messages"], "llm": taken} for c, taken in zip(cases, alone)]}
        print("subjects", json.dumps({k: v for k, v in out.items() if k != "answers"}))
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        return
    for split in (name for name, cases in data.items() if isinstance(cases, list)):
        cases = data[split]
        rules = [catalog.expand(read(case, catalog).done) for case in cases]
        alone, seconds = await ask(client, cases, catalog, 1, args.short)
        _, busy = await ask(client, cases, catalog, 8, args.short)
        # The whole path of the service: the rules again where the model gave nothing usable.
        llm = [catalog.expand(read(case, catalog, taken).done) for case, taken in zip(cases, alone)]
        out[split] = {
            "rules": score(cases, rules), "llm": score(cases, llm), "not_asked_or_unusable": sum(taken is None for taken in alone),
            "p50_ms": round(median(seconds) * 1000), "p95_ms": round(sorted(seconds)[int(0.95 * len(seconds))] * 1000),
            "p50_ms_8_parallel": round(median(busy) * 1000),
            "answers": [{"messages": messages_of(case), "llm": taken} for case, taken in zip(cases, alone)],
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
    parser.add_argument("--layout", choices=LAYOUTS, help="fixed white space instead of what the model likes")
    parser.add_argument("--short", action="store_true", help="one letter for each course instead of JSON")
    args = parser.parse_args()
    with Session(create_db_engine()) as session:
        catalog = load_catalog(session)
    asyncio.run(run(args, catalog))


if __name__ == "__main__":
    main()
