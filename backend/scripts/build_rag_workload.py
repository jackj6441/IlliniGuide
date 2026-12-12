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
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence
from urllib.request import Request, urlopen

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
EXPLORER_ROOT = "https://courses.illinois.edu/cisapp/explorer/catalog"
USER_AGENT = "IlliniGuideServe/0.1 (academic project)"


def parse_subject_xml(xml_text: str) -> list[str]:
    """Course numbers listed in a Course Explorer subject document."""
    root = ET.fromstring(xml_text)
    return [c.get("id") for c in root.iter("course") if c.get("id")]


def parse_course_xml(xml_text: str, *, subject: str) -> CatalogCourseRecord:
    root = ET.fromstring(xml_text)
    number = root.get("id", "").split()[-1]
    section_info = root.findtext("courseSectionInformation") or ""
    prereq = None
    if "Prerequisite:" in section_info:
        prereq = section_info.split("Prerequisite:", 1)[1].strip()
    return CatalogCourseRecord(
        course_id=f"{subject} {number}",
        department=subject,
        course_number=number,
        title=root.findtext("label") or "",
        prerequisites=prereq,
        description=root.findtext("description"),
        credit_hours=root.findtext("creditHours"),
    )


def _get(url: str) -> str:
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=30) as resp:
        return resp.read().decode("utf-8")


def fetch_course_explorer_records(
    *, year: str, term: str, subjects: Sequence[str], limit_per_subject: int, delay_s: float
) -> list[CatalogCourseRecord]:
    """Fetch course descriptions from the public Course Explorer XML API (politely)."""
    records = []
    for subject in subjects:
        numbers = parse_subject_xml(_get(f"{EXPLORER_ROOT}/{year}/{term}/{subject}.xml"))
        for number in numbers[:limit_per_subject]:
            xml_text = _get(f"{EXPLORER_ROOT}/{year}/{term}/{subject}/{number}.xml")
            records.append(parse_course_xml(xml_text, subject=subject))
            time.sleep(delay_s)
    return records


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
    p.add_argument("--source", choices=("catalog", "course-explorer"), default="course-explorer",
                   help="catalog.illinois.edu HTML (may serve a bot challenge) or the "
                        "Course Explorer XML API.")
    p.add_argument("--year", default="2026")
    p.add_argument("--term", default="fall")
    p.add_argument("--limit-per-subject", type=int, default=60)
    p.add_argument("--delay", type=float, default=0.2, help="Seconds between API requests.")
    a = p.parse_args(argv)

    records: list[CatalogCourseRecord] = []
    if a.source == "catalog":
        for url, dept in (
            (ECE_CATALOG_DETAILS_SOURCE_URL, "ECE"),
            (CS_CATALOG_DETAILS_SOURCE_URL, "CS"),
        ):
            records += parse_catalog_detail_records(fetch_catalog_details_html(url), department=dept)
    else:
        records = fetch_course_explorer_records(
            year=a.year, term=a.term, subjects=("ECE", "CS"),
            limit_per_subject=a.limit_per_subject, delay_s=a.delay,
        )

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
