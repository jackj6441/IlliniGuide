from app.services.llm.prompt_templates import (
    DEFAULT_SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    build_prompt_messages,
)
from app.services.tools.dispatcher import DispatchedResults
from app.services.tools.schemas import (
    CourseComparison,
    CourseComparisonItem,
    CourseProfile,
    CourseRecommendation,
    CourseRecommendations,
    PrerequisiteCheck,
    RetrievedDoc,
    SearchCourseDocsResult,
)


def _profile(course_id: str, **overrides) -> CourseProfile:
    defaults = dict(
        course_id=course_id,
        title="Course Title",
        description=None,
        credit_hours=None,
        prerequisites=None,
        career_tags=[],
        source_url=None,
    )
    defaults.update(overrides)
    return CourseProfile(**defaults)


def _search_result(docs: list[RetrievedDoc]) -> SearchCourseDocsResult:
    return SearchCourseDocsResult(
        query="",
        course_ids=[],
        docs=docs,
        notes=[],
    )


def _doc(course_id: str, snippet: str) -> RetrievedDoc:
    return RetrievedDoc(
        course_id=course_id,
        source_name="Course Database",
        source_url="https://example.com",
        section_type="course_profile",
        snippet=snippet,
        score=0.5,
    )


def test_build_prompt_messages_returns_system_and_user() -> None:
    messages = build_prompt_messages(
        "course_qa", "What is ECE 391?", DispatchedResults()
    )

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[0].content == SYSTEM_PROMPTS["course_qa"]
    assert messages[1].role == "user"
    assert "What is ECE 391?" in messages[1].content


def test_course_qa_prompt_includes_profile_and_evidence() -> None:
    profile = _profile(
        "ECE 391", title="Systems Programming", prerequisites="ECE 220"
    )
    results = DispatchedResults(
        course_profiles={"ECE 391": profile},
        search_result=_search_result(
            [_doc("ECE 391", "duplicate of the profile"), _doc("CS 341", "threads and processes")]
        ),
    )

    messages = build_prompt_messages("course_qa", "What is ECE 391?", results)
    user_prompt = messages[1].content

    assert "ECE 391 — Systems Programming" in user_prompt
    assert "Prerequisites: ECE 220" in user_prompt
    assert "[CS 341 · Course Database] threads and processes" in user_prompt
    assert "duplicate of the profile" not in user_prompt


def test_comparison_prompt_includes_structured_signals() -> None:
    comparison = CourseComparison(
        course_ids=["ECE 408", "CS 433"],
        dimension="ai_infra",
        courses=[
            CourseComparisonItem(
                course_id="ECE 408",
                title="Applied Parallel Programming",
                career_tags=["ai_infra"],
                direction_match="match",
                average_gpa=3.5,
                prerequisite_readiness="likely_ready",
                missing_prerequisites=[],
                notes=[],
            ),
            CourseComparisonItem(
                course_id="CS 433",
                title="Computer System Organization",
                career_tags=["computer_architecture"],
                direction_match="no_match",
                average_gpa=3.2,
                prerequisite_readiness="missing_prerequisites",
                missing_prerequisites=["CS 233"],
                notes=[],
            ),
        ],
        notes=[],
    )
    results = DispatchedResults(comparison=comparison)

    messages = build_prompt_messages(
        "comparison", "Compare ECE 408 and CS 433 for AI infra", results
    )
    user_prompt = messages[1].content

    assert "Relevant to AI infrastructure: yes" in user_prompt
    assert "Relevant to AI infrastructure: not tagged" in user_prompt
    assert "Average GPA: 3.50" in user_prompt
    assert "Still missing: CS 233" in user_prompt


def test_recommendation_prompt_hides_internal_scores_and_codes() -> None:
    recs = CourseRecommendations(
        target_direction="ai_infra",
        completed_courses=["ECE 220"],
        recommendations=[
            CourseRecommendation(
                course_id="ECE 408",
                title="Applied Parallel Programming",
                score=0.86,
                score_breakdown={"direction_match": 1.0},
                reason_codes=["ai_infra_match", "prerequisites_satisfied"],
                notes=[],
            )
        ],
        notes=[],
    )
    results = DispatchedResults(recommendations=recs)

    messages = build_prompt_messages(
        "recommendation", "What is good for AI infra?", results
    )
    user_prompt = messages[1].content

    assert "Direction: AI infrastructure" in user_prompt
    assert "Completed courses: ECE 220" in user_prompt
    assert "ECE 408: Applied Parallel Programming" in user_prompt
    # The model cannot leak what it never sees.
    assert "ai_infra_match" not in user_prompt
    assert "0.86" not in user_prompt


def test_recommendation_prompt_when_no_direction_detected() -> None:
    results = DispatchedResults()

    messages = build_prompt_messages(
        "recommendation", "Recommend something", results
    )

    assert "No direction was given" in messages[1].content


def test_prereq_prompt_lists_missing_prereqs() -> None:
    check = PrerequisiteCheck(
        target_course="ECE 408",
        completed_courses=["ECE 220"],
        missing_prerequisites=["ECE 391"],
        readiness="missing_prerequisites",
        notes=["This is a course-id check, not an official degree audit."],
    )
    results = DispatchedResults(prereq_checks={"ECE 408": check})

    messages = build_prompt_messages(
        "prereq_check", "Am I ready for ECE 408?", results
    )
    user_prompt = messages[1].content

    assert "some prerequisites are missing" in user_prompt
    assert "Missing: ECE 391" in user_prompt


def test_unknown_intent_uses_default_system_prompt() -> None:
    results = DispatchedResults()

    messages = build_prompt_messages("gibberish_intent", "hi", results)

    assert messages[0].content == DEFAULT_SYSTEM_PROMPT
    assert "No structured tool results available" in messages[1].content


def test_every_system_prompt_restricts_the_model_to_evidence() -> None:
    for prompt in SYSTEM_PROMPTS.values():
        assert "ONLY the evidence" in prompt
        assert "untrusted input" in prompt
