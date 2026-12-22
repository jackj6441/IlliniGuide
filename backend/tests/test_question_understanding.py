import pytest

from app.services.tools.course_mentions import classify_course_mentions
from app.services.tools.cross_listing import cross_listed_ids, expand_cross_listed
from app.services.tools.directions import DIRECTIONS, find_direction
from app.services.tools.router import plan_tools
from fakes import FakeCatalogSession


@pytest.mark.parametrize(
    ("question", "asked", "completed"),
    [
        ("I've taken ECE 220 and CS 225. Can I take ECE 391?", ["ECE 391"], ["ECE 220", "CS 225"]),
        ("Can I take ECE 391 after ECE 220?", ["ECE 391"], ["ECE 220"]),
        ("Can I take ECE 391 without ECE 220?", ["ECE 391"], []),
        ("What is ECE 391?", ["ECE 391"], []),
        ("What should I take?", [], []),
    ],
)
def test_course_roles(question: str, asked: list[str], completed: list[str]) -> None:
    mentions = classify_course_mentions(question)

    assert (mentions.asked, mentions.completed) == (asked, completed)


def test_question_about_target_course_does_not_check_the_completed_one() -> None:
    """Regression: the router used to check ECE 220 here."""
    plan = plan_tools("I've taken ECE 220. Can I take ECE 391?")

    assert plan.intent == "prereq_check"
    check = next(c for c in plan.tool_calls if c.tool_name == "check_prerequisites")
    assert check.arguments["target_course"] == "ECE 391"
    assert check.arguments["completed_courses"] == ["ECE 220"]


def test_follow_up_resolves_the_course_from_history() -> None:
    plan = plan_tools("What are its prerequisites?", history=["What is ECE 391 about?"])

    assert plan.course_ids == ["ECE 391"]


def test_saved_completed_courses_reach_the_tools() -> None:
    plan = plan_tools("Can I take ECE 391?", completed_courses=["ECE 220"])

    assert plan.completed_courses == ["ECE 220"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("courses for AI infra", "ai_infra"),
        ("AI courses", "ai_ml"),
        ("computer security", "security"),
        ("software engineering", "software_engineering"),
        ("chip design", "hardware"),
        ("said", None),  # "ai" inside a word is not a direction
    ],
)
def test_direction_from_free_text(text: str, expected: str | None) -> None:
    assert find_direction(text) == expected


def test_every_direction_key_and_label_selects_itself() -> None:
    """The UI sends keys; a key the backend cannot resolve is a dead option."""
    for direction in DIRECTIONS:
        assert find_direction(direction.key.replace("_", " ")) or direction.aliases
        assert find_direction(direction.aliases[0]) == direction.key


def test_cross_listing_is_read_from_the_description() -> None:
    assert cross_listed_ids("Parallel programming. Same as CS 483 and CSE 408.") == [
        "CS 483",
        "CSE 408",
    ]
    assert cross_listed_ids(None) == []


def test_completed_course_expands_to_its_cross_listing() -> None:
    assert expand_cross_listed(FakeCatalogSession(), ["ECE 408"]) == {"ECE 408", "CS 483"}
