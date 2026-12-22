import pytest

from app.services.rag.normalize import extract_course_ids, normalize_course_id
from app.services.rag.retriever import search_course_docs_from_db


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ece391", "ECE 391"),
        ("ECE391", "ECE 391"),
        ("cs 433", "CS 433"),
        ("ece-408", "ECE 408"),
    ],
)
def test_normalize_course_id(raw: str, expected: str) -> None:
    assert normalize_course_id(raw) == expected


def test_normalize_course_id_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        normalize_course_id("not a course")


def test_ordinary_words_before_a_number_are_not_courses() -> None:
    assert extract_course_ids("this is 400 pages and give me 485 reasons") == []


def test_extract_course_ids_preserves_order_and_deduplicates() -> None:
    assert extract_course_ids("Compare ece408 with CS 433 and ECE 408") == [
        "ECE 408",
        "CS 433",
    ]


def test_search_course_docs_from_db_builds_course_profile_chunks() -> None:
    class FakeScalars:
        def all(self):
            return [
                type(
                    "Course",
                    (),
                    {
                        "course_id": "ECE 210",
                        "title": "Analog Signal Processing",
                        "description": None,
                        "prerequisites": (
                            "Credit in ECE 110 Credit in PHYS 212 "
                            "Credit or concurrent registration in MATH 285 or MATH 286"
                        ),
                        "career_tags": None,
                        "source_url": "https://ece.illinois.edu/academics/courses",
                    },
                )()
            ]

    class FakeSession:
        def scalars(self, statement):
            return FakeScalars()

    chunks = search_course_docs_from_db(
        FakeSession(),
        "What are prerequisites for ECE 210?",
        top_k=3,
    )

    assert len(chunks) == 1
    assert chunks[0].course_id == "ECE 210"
    assert chunks[0].source_url == "https://ece.illinois.edu/academics/courses"
    assert "Prerequisites: Credit in ECE 110" in chunks[0].chunk_text
