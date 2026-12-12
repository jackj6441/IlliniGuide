import pytest

from app.ingestion.catalog_details import CatalogCourseRecord
from app.services.llm.prompt_templates import SYSTEM_PROMPTS
from scripts.build_rag_workload import build_prompts


def _rec(cid: str, desc: str | None = "x" * 100) -> CatalogCourseRecord:
    return CatalogCourseRecord(
        course_id=cid, department=cid.split()[0], course_number=cid.split()[1],
        title=f"Title {cid}", prerequisites="Credit in ECE 220.", description=desc,
        credit_hours="4",
    )


def test_prompts_match_production_course_qa_format() -> None:
    records = [_rec(f"ECE {n}") for n in (391, 408, 411, 385)]
    prompts = build_prompts(records, count=5, evidence_per_prompt=3, seed=0)

    assert len(prompts) == 5
    assert all(p["system"] == SYSTEM_PROMPTS["course_qa"] for p in prompts)
    first = prompts[0]["user"]
    assert first.startswith("User question: What is ECE 391 about?")
    assert "Retrieved evidence:" in first
    assert first.count("· UIUC Course Catalog]") == 3
    assert "Prerequisites: Credit in ECE 220." in first


def test_prompts_skip_courses_without_descriptions() -> None:
    records = [_rec("ECE 1", None), _rec("ECE 2", "short"), _rec("ECE 3"), _rec("ECE 4")]
    prompts = build_prompts(records, count=2, evidence_per_prompt=2, seed=0)
    assert all("ECE 1 " not in p["user"] and "ECE 2 " not in p["user"] for p in prompts)


def test_prompts_need_enough_described_courses() -> None:
    with pytest.raises(ValueError):
        build_prompts([_rec("ECE 1")], count=1, evidence_per_prompt=3, seed=0)
