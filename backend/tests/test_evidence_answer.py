from app.db.models import CorpusState  # noqa: F401  (registers the table)
from app.services.citations import MAX_SNIPPET_CHARS, citations_from_results
from app.services.evidence_answer import render_evidence_answer, term_label
from app.services.tools.dispatcher import DispatchedResults
from app.services.tools.prereq_tools import evaluate_prerequisites
from app.services.tools.schemas import (
    CourseProfile,
    CourseRecommendation,
    CourseRecommendations,
    GPAStats,
)


def _profile(**overrides) -> CourseProfile:
    fields = dict(
        course_id="ECE 391",
        title="Computer Systems Engineering",
        description="Systems programming.",
        credit_hours="4 hours",
        prerequisites="ECE 220.",
        career_tags=[],
        source_url="https://example.edu/ECE/391",
    )
    return CourseProfile(**{**fields, **overrides})


def _gpa(average: float | None = 3.0) -> GPAStats:
    return GPAStats(
        course_id="ECE 391",
        average_gpa=average,
        instructor_stats=[],
        student_count=1234,
        first_term="2021-sp",
        last_term="2025-fa",
        source_url="https://example.edu/gpa",
    )


def test_unknown_course_is_reported_not_described() -> None:
    answer = render_evidence_answer(
        "course_qa", DispatchedResults(course_profiles={"ECE 999": None})
    )

    assert "couldn't find ECE 999" in answer


def test_gpa_answer_states_sample_and_period() -> None:
    results = DispatchedResults(
        course_profiles={"ECE 391": _profile()}, gpa_stats={"ECE 391": _gpa()}, focus="difficulty"
    )

    answer = render_evidence_answer("course_qa", results)

    assert "Average GPA: 3.00 (1,234 students, Spring 2021 to Fall 2025)." in answer


def test_missing_gpa_is_explained() -> None:
    results = DispatchedResults(
        course_profiles={"ECE 391": _profile()}, gpa_stats={"ECE 391": None}, focus="difficulty"
    )

    assert "No grade data is published" in render_evidence_answer("course_qa", results)


def test_recommendation_without_direction_asks_for_one() -> None:
    assert "Which direction" in render_evidence_answer("recommendation", DispatchedResults())


def test_recommendation_text_hides_scores_and_reason_codes() -> None:
    recs = CourseRecommendations(
        target_direction="ai_infra",
        completed_courses=["ECE 220"],
        recommendations=[
            CourseRecommendation(
                course_id="ECE 408",
                title="Applied Parallel Programming",
                score=0.8712,
                score_breakdown={"direction_match": 1.0},
                reason_codes=["ai_infra_match", "prerequisites_satisfied"],
                notes=[],
                average_gpa=3.5,
            )
        ],
        notes=["Scores are internal debug signals."],
    )

    answer = render_evidence_answer("recommendation", DispatchedResults(recommendations=recs))

    assert "**ECE 408: Applied Parallel Programming**" in answer
    for internal in ("0.8712", "ai_infra_match", "internal debug"):
        assert internal not in answer


def test_prereq_answer_quotes_the_catalog() -> None:
    check = evaluate_prerequisites("ECE 391", "ECE 220.", ["ECE 110"])

    answer = render_evidence_answer(
        "prereq_check", DispatchedResults(prereq_checks={"ECE 391": check})
    )

    assert "still missing:\n- ECE 220" in answer
    assert "Catalog text: ECE 220." in answer
    assert "Confirm with an advisor" in answer


def test_unknown_term_format_is_left_alone() -> None:
    assert term_label("2025-fa") == "Fall 2025"
    assert term_label("legacy") == "legacy"


def test_citations_are_unique_per_course_and_source_and_bounded() -> None:
    results = DispatchedResults(
        course_profiles={"ECE 391": _profile(description="x" * 1000)},
        prereq_checks={
            "ECE 391": evaluate_prerequisites("ECE 391", "ECE 220.", [], source_url="https://e.edu")
        },
        gpa_stats={"ECE 391": _gpa()}, focus="difficulty",
    )

    citations = citations_from_results(results)

    assert [c.source_name for c in citations] == ["UIUC Course Catalog", "UIUC GPA Dataset"]
    assert len(citations[0].snippet) <= MAX_SNIPPET_CHARS


def test_no_gpa_value_means_no_gpa_citation() -> None:
    assert citations_from_results(DispatchedResults(gpa_stats={"ECE 391": _gpa(None)})) == []
