"""Build a production-shaped RAG prompt workload for ``scripts.vllm_bench``.

Each line of the output JSONL is one chat request in exactly the format the
IlliniGuide ``course_qa`` path sends to vLLM: the production system prompt
plus a user prompt with "Retrieved evidence:" lines. Evidence text is real
UIUC catalog descriptions (fetched with the same parser as ingestion), so
the model's answers naturally restate retrieved text.

That copy-from-context property is what n-gram (prompt lookup) speculative
decoding exploits, so this workload is the right one for measuring it; the
synthetic random-word workload in ``vllm_bench`` would understate it.

Usage (from ``backend/``)::

    python -m scripts.build_rag_workload --output /tmp/ig/rag_workload.jsonl --count 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Sequence

from app.ingestion.catalog_details import (
    CS_CATALOG_DETAILS_SOURCE_URL,
    ECE_CATALOG_DETAILS_SOURCE_URL,
    CatalogCourseRecord,
    fetch_catalog_details_html,
    parse_catalog_detail_records,
)
from app.services.llm.prompt_templates import SYSTEM_PROMPTS

QUESTION_TEMPLATES = (
    "What is {cid} about?",
    "Describe {cid} and what topics it covers.",
    "What will I learn in {cid}, and what are its prerequisites?",
    "Summarize the catalog description of {cid}.",
)
SOURCE_NAME = "UIUC Course Catalog"


def build_prompts(
    records: Sequence[CatalogCourseRecord],
    *,
    count: int,
    evidence_per_prompt: int,
    seed: int,
) -> list[dict[str, str]]:
    """Return ``count`` {system, user} prompts mirroring the course_qa path."""
    usable = [r for r in records if r.description and len(r.description) > 80]
    if len(usable) < evidence_per_prompt:
        raise ValueError(
            f"need at least {evidence_per_prompt} described courses, got {len(usable)}"
        )
    rng = random.Random(seed)
    system = SYSTEM_PROMPTS["course_qa"]
    prompts = []
    for i in range(count):
        target = usable[i % len(usable)]
        others = rng.sample([r for r in usable if r is not target], evidence_per_prompt - 1)
        question = QUESTION_TEMPLATES[i % len(QUESTION_TEMPLATES)].format(
            cid=target.course_id
        )
        lines = [f"User question: {question}", "", "Course profiles from the database:"]
        lines.append(f"- {target.course_id} — {target.title}")
        if target.prerequisites:
            lines.append(f"  Prerequisites: {target.prerequisites}")
        lines += ["", "Retrieved evidence:"]
        for doc in [target, *others]:
            lines.append(f"- [{doc.course_id} · {SOURCE_NAME}] {doc.description}")
        prompts.append({"system": system, "user": "\n".join(lines)})
    return prompts


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--evidence-per-prompt", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    records: list[CatalogCourseRecord] = []
    for url, dept in (
        (ECE_CATALOG_DETAILS_SOURCE_URL, "ECE"),
        (CS_CATALOG_DETAILS_SOURCE_URL, "CS"),
    ):
        records += parse_catalog_detail_records(fetch_catalog_details_html(url), department=dept)

    prompts = build_prompts(
        records, count=a.count, evidence_per_prompt=a.evidence_per_prompt, seed=a.seed
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as fh:
        for prompt in prompts:
            fh.write(json.dumps(prompt) + "\n")
    print(f"wrote {len(prompts)} prompts from {len(records)} catalog records to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
