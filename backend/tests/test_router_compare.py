import json

from scripts.router_compare import SHAPE, table, valid
from scripts.trace_shape import load


def test_the_requests_have_the_form_that_a_strict_router_wants() -> None:
    for session in valid(load(SHAPE)):
        for body in (call["request"] for turn in session["turns"] for call in turn):
            assert all(tool["type"] == "function" and tool["function"]["name"] for tool in body.get("tools", []))
            assert all(m["tool_call_id"] for m in body["messages"] if m["role"] == "tool")


def test_the_table_compares_the_same_arrivals(tmp_path) -> None:
    def write(name: str, in_time: float) -> None:
        level = {"session_rate": 0.8, "slo_attainment": in_time, "errors": 1, "turns": 9}
        (tmp_path / f"{name}.json").write_text(json.dumps({"levels": [level], "prompt_share_pct": [60, 40], "failed": {"turns": 9, "failed": 2, "last_failure_s": 41.0}}))

    for number, (ours, theirs) in enumerate([(0.9, 0.8), (0.7, 0.6)]):
        write(f"steady-prefix-{number}", ours)
        write(f"steady-vllm_router-{number}", theirs)
        write(f"hang-prefix-{number}", ours)
    text = table(tmp_path)
    assert "| vllm_router | 0.8 | 70 ± 127 | -10 ± 0 | 2 of 18 | 60 |" in text
    assert "| hang | prefix | 18 | 2, 2 | 41, 41 | 90, 70 |" in text
