"""Catalog sentences here are real (Fall 2026) unless a test says otherwise."""

import pytest

from app.services.tools.prereq_parser import parse_prerequisites
from app.services.tools.prereq_tools import evaluate_prerequisites


def _clauses(text: str) -> list[str]:
    return [str(clause) for clause in parse_prerequisites(text).clauses]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ECE 220.", ["ECE 220"]),
        ("CS 225; ECE 391.", ["CS 225", "ECE 391"]),
        ("CS 233 or ECE 220.", ["CS 233 or ECE 220"]),
        ("Credit in ECE 110 Credit in PHYS 212", ["ECE 110", "PHYS 212"]),
    ],
)
def test_and_or_structure(text: str, expected: list[str]) -> None:
    assert _clauses(text) == expected


def test_either_side_of_or_satisfies_the_requirement() -> None:
    for completed in ("CS 233", "ECE 220"):
        check = evaluate_prerequisites("ECE 391", "CS 233 or ECE 220.", [completed])
        assert check.readiness == "likely_ready"


def test_only_the_unmet_requirement_is_reported_missing() -> None:
    check = evaluate_prerequisites("ECE 411", "ECE 391 and ECE 385.", ["ECE 385"])

    assert check.readiness == "missing_prerequisites"
    assert check.missing_prerequisites == ["ECE 391"]


def test_no_completed_courses_means_not_evaluated() -> None:
    check = evaluate_prerequisites("ECE 391", "ECE 220.")

    assert check.readiness == "not_evaluated"
    assert check.missing_prerequisites == []
    assert check.requirements == ["ECE 220"]


def test_consent_of_instructor_is_never_a_definite_no() -> None:
    check = evaluate_prerequisites("CS 598", "CS 225 or consent of instructor.", ["ECE 110"])

    assert check.readiness == "unknown"


def test_standing_is_surfaced_instead_of_silently_dropped() -> None:
    check = evaluate_prerequisites("ECE 445", "ECE 385; senior standing.", ["ECE 385"])

    assert any("senior standing" in note.lower() for note in check.notes)


def test_catalog_sentence_is_always_quoted_for_verification() -> None:
    check = evaluate_prerequisites("ECE 391", "ECE 220.", ["ECE 220"])

    assert "Catalog text: ECE 220." in check.notes


def test_cross_listed_credit_counts() -> None:
    check = evaluate_prerequisites(
        "CS 525", "CS 425.", ["ECE 428"], equivalent_ids={"ECE 428", "CS 425"}
    )

    assert check.readiness == "likely_ready"
