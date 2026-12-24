import pytest

from scripts.tool_call_eval import score, wrong_filters


@pytest.mark.parametrize("expected, used, wrong", [
    ({"avoid": ""}, {"avoid": "signal processing"}, ["avoid"]),
    ({"avoid": ""}, {}, []),
    ({"avoid": ["signal", "dsp"]}, {"avoid": "Signals"}, []),
    ({"avoid": ["signal"]}, {}, ["avoid"]),
    ({"can_take_now": False}, {}, []),
    ({"can_take_now": False}, {"can_take_now": True}, ["can_take_now"]),
    ({"min_level": 400, "max_level": 499}, {"min_level": 400, "max_level": 400}, []),
    ({"max_level": 400}, {}, ["max_level"]),
    ({"min_gpa": 3.3}, {"min_gpa": 3.3, "sort": "gpa_high"}, []),
    ({"subject": "CS"}, {"subject": ""}, ["subject"]),
])
def test_filters(expected, used, wrong):
    assert wrong_filters(expected, used) == wrong


def test_score_counts_tools_and_ignores_filters_of_other_tools():
    said = {"history": [], "question": "which one is not hard"}
    cases = [
        {"id": "a", "tools": ["search_courses"], "args": {"avoid": ""}},
        {"id": "b", "tools": ["course_details"], "args": {}},
        {"id": "c", "tools": ["search_courses"], "args": {"avoid": ["math"]}},
    ]
    cases = [case | said for case in cases]
    answers = [
        {"tools": [["search_courses", {"avoid": "x"}]], "tokens": 5},
        {"tools": [["search_courses", {"avoid": "x"}]], "tokens": 5},
        {"error": "HTTP 500"},
    ]
    result = score(cases, answers)
    assert (result["right_tool"], result["searches"], result["errors"]) == (1, 1, 1)
    assert result["invented_avoid"] == "1/1" and result["asked_avoid_kept"] == "0/0" and result["output_tokens"] == 10


def test_a_filter_nobody_asked_for_is_dropped():
    case = {"id": "a", "tools": ["search_courses"], "args": {"avoid": ""}, "history": ["I like games"], "question": "what fits?"}
    answer = {"tools": [["search_courses", {"avoid": "signal processing"}]]}
    assert score([case], [answer], guard=False)["invented_avoid"] == "1/1"
    assert score([case], [answer])["invented_avoid"] == "0/1"
