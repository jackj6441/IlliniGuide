import json

import pytest

from scripts.eval_advising import CASES, failures


def _body(**overrides) -> dict:
    body = {
        "answer": "**ECE 391** covers systems.",
        "citations": [{"course_id": "ECE 391"}],
        "debug_trace": {
            "intent": "prereq_check",
            "tool_calls": [
                {"tool_name": "check_prerequisites", "result_summary": {"readiness": "likely_ready"}}
            ],
        },
    }
    return body | overrides


def test_matching_answer_passes() -> None:
    case = {"intent": "prereq_check", "readiness": "likely_ready", "answer_has": ["ECE 391"], "cites": ["ECE 391"]}

    assert failures(case, _body()) == []


@pytest.mark.parametrize(
    "case",
    [
        {"intent": "course_qa"},
        {"readiness": "missing_prerequisites"},
        {"answer_has": ["ECE 411"]},
        {"answer_lacks": ["systems"]},
        {"cites": ["ECE 411"]},
        {"cites_nothing": True},
    ],
)
def test_each_kind_of_mismatch_is_reported(case) -> None:
    assert len(failures(case, _body())) == 1


def test_missing_prerequisite_call_is_a_failure() -> None:
    body = _body(debug_trace={"intent": "prereq_check", "tool_calls": []})

    assert failures({"readiness": "likely_ready"}, body)


def test_case_ids_are_unique() -> None:
    ids = [case["id"] for case in json.loads(CASES.read_text())["cases"]]

    assert len(ids) == len(set(ids))
