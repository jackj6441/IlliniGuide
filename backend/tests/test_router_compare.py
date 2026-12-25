import json

from scripts.router_compare import SHAPE, table, valid
from scripts.trace_shape import load


def test_the_requests_have_the_form_that_a_strict_router_wants() -> None:
    for session in valid(load(SHAPE)):
        for body in (call["request"] for turn in session["turns"] for call in turn):
            assert all(tool["type"] == "function" and tool["function"]["name"] for tool in body.get("tools", []))
            assert all(m["tool_call_id"] for m in body["messages"] if m["role"] == "tool")


def test_the_table_compares_the_same_arrivals(tmp_path) -> None:
    def result(*in_time: float) -> str:
        levels = [{"session_rate": 0.8, "repeat": n, "slo_attainment": x, "turn_s": {"p50": 5.0}} for n, x in enumerate(in_time)]
        return json.dumps({"steady": {"levels": levels, "prompt_share_pct": [50, 50]}, "hang": {"after_hang": {"turns": 9, "failed": 2, "last_failure_s": 41.0}}})

    (tmp_path / "prefix.json").write_text(result(0.9, 0.8))
    (tmp_path / "vllm_router.json").write_text(result(0.8, 0.7))
    text = table(tmp_path)
    assert "| vllm_router | 0.8 | 75% | -10 ± 0 |" in text and "| vllm_router | 9 | 2 | 41 s |" in text
