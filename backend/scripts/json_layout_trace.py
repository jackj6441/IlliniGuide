"""Which tokens does the model use to write each value of a fixed JSON layout, and which are wrong?

    # needs the catalog database (DATABASE_URL) and a vLLM server
    python -m scripts.json_layout_trace evaluation/course_history_cases.v1.json --layout compact --url http://localhost:8000 --model NAME

A grammar allows characters, the model chooses tokens. In compact JSON the token ``"c`` is
allowed where the model wanted a space, and after it only "completed" is possible, whatever
the student wrote (docs/grammar_draft.md, section 4). ``--ban ID`` forbids a token through
``logit_bias``, to see whether the answers come back without it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.services.advisor.catalog import Catalog, load_catalog
from app.services.agent.course_history import courses_taken
from app.services.tools.trace import ToolTraceCollector
from scripts.course_history_eval import LAYOUTS, FixedLayoutClient, messages_of, read


def spellings(tokens: list[str], keys: list[str], length: int = 3) -> dict[str, tuple[str, ...]]:
    """For each key, the token that closes its name and the ones after it."""
    found: dict[str, tuple[str, ...]] = {}
    text = ""
    for index, token in enumerate(tokens):
        text += token
        for key in keys:
            if key not in found and f'"{key}":' in text:
                found[key] = tuple(tokens[index : index + length])
    return found


class TracingClient(FixedLayoutClient):
    banned: tuple[int, ...] = ()

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = payload | {"logprobs": True}
        if self.banned:
            payload["logit_bias"] = {str(token): -100 for token in self.banned}
        body = await super()._post_with_retry(payload)
        self.tokens = [item["token"] for item in body["choices"][0]["logprobs"]["content"]]
        return body


async def run(args: argparse.Namespace, catalog: Catalog) -> None:
    client = TracingClient(args.url, args.model, timeout_seconds=60)
    client.layout, client.banned = args.layout, tuple(args.ban)
    counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for case in json.loads(args.cases.read_text())[args.split]:
        client.tokens = []
        # The same call as the evaluation: another order of the courses gives other answers.
        taken = await courses_taken(client, read(case, catalog), messages_of(case), [], ToolTraceCollector()) or {}
        for key, tokens in spellings(client.tokens, list(taken)).items():
            if key in case["done"] or key in case["not_done"]:
                counts[tokens]["right" if taken[key] == (key in case["done"]) else "wrong"] += 1
    for tokens, count in sorted(counts.items(), key=lambda item: -item[1].total()):
        print(f"{count['right']:4} right {count['wrong']:4} wrong  {' | '.join(tokens)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--layout", choices=LAYOUTS, default="compact")
    parser.add_argument("--ban", type=int, nargs="*", default=[], metavar="ID")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    with Session(create_db_engine()) as session:
        catalog = load_catalog(session)
    asyncio.run(run(args, catalog))


if __name__ == "__main__":
    main()
