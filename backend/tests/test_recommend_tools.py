import pytest

from app.services.tools.recommend_tools import recommend_courses
from fakes import FakeCatalogSession, make_course, make_gpa


def _ids(result) -> list[str]:
    return [item.course_id for item in result.recommendations]


def test_only_courses_tagged_for_the_direction_are_candidates() -> None:
    session = FakeCatalogSession(
        [
            make_course("ECE 310", career_tags=["signals"]),
            make_course("ECE 408", career_tags=["ai_infra"]),
        ]
    )

    result = recommend_courses(session, "AI Infra")

    assert result.target_direction == "ai_infra"
    assert _ids(result) == ["ECE 408"]
    assert result.recommendations[0].score_breakdown["direction_match"] == 1.0
    assert "ai_infra_match" in result.recommendations[0].reason_codes


def test_missing_prerequisites_rank_below_met_ones() -> None:
    session = FakeCatalogSession(
        [
            make_course("ECE 401", career_tags=["ai_infra"], prerequisites="CS 225."),
            make_course("ECE 408", career_tags=["ai_infra"], prerequisites="ECE 220."),
        ]
    )

    result = recommend_courses(session, "ai_infra", completed_courses=["ece220"])

    assert _ids(result) == ["ECE 408", "ECE 401"]
    blocked = result.recommendations[1]
    assert blocked.score_breakdown["prerequisite_readiness"] == 0.0
    assert "missing_prerequisites" in blocked.reason_codes
    assert "Missing prerequisites: CS 225" in blocked.notes


def test_without_completed_courses_nothing_is_called_missing() -> None:
    session = FakeCatalogSession(
        [make_course("ECE 408", career_tags=["ai_infra"], prerequisites="ECE 220.")]
    )

    item = recommend_courses(session, "ai_infra").recommendations[0]

    assert "missing_prerequisites" not in item.reason_codes
    assert "Prerequisites: ECE 220" in item.notes


def test_completed_course_and_its_cross_listing_are_skipped() -> None:
    session = FakeCatalogSession(
        [
            make_course("CS 483", career_tags=["ai_infra"], description="GPUs. Same as ECE 408."),
            make_course("ECE 408", career_tags=["ai_infra"], description="GPUs. Same as CS 483."),
        ]
    )

    result = recommend_courses(session, "ai_infra", completed_courses=["ece408"])

    assert result.completed_courses == ["ECE 408"]
    assert result.recommendations == []


def test_cross_listed_class_is_recommended_once() -> None:
    session = FakeCatalogSession(
        [
            make_course("CS 483", career_tags=["ai_infra"], description="GPUs. Same as ECE 408."),
            make_course("ECE 408", career_tags=["ai_infra"], description="GPUs. Same as CS 483."),
        ]
    )

    result = recommend_courses(session, "ai_infra")

    assert _ids(result) == ["CS 483"]
    assert result.recommendations[0].notes[0] == "Same class as ECE 408"


def test_query_count_does_not_grow_with_the_catalog() -> None:
    courses = [
        make_course(f"ECE {number}", career_tags=["systems"], prerequisites="ECE 220.")
        for number in range(400, 460)
    ]
    session = FakeCatalogSession(courses, gpa=[make_gpa("ECE 400", 3.6)])

    result = recommend_courses(session, "systems", completed_courses=["ECE 220"])

    assert result.recommendations[0].course_id == "ECE 400"  # the only GPA evidence
    assert session.queries == 3


def test_empty_catalog_gives_no_recommendations() -> None:
    result = recommend_courses(FakeCatalogSession([]), "systems")

    assert result.recommendations == []
    assert "internal debug signals" in result.notes[0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_direction": " "}, "target_direction"),
        ({"target_direction": "systems", "max_results": 0}, "max_results"),
    ],
)
def test_invalid_input_is_rejected(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        recommend_courses(FakeCatalogSession([]), **kwargs)
