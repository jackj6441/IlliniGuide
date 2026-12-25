import json
import sys

import pytest

from scripts.upgrade_gate import check_decisions, check_kv, check_labelled_errors, check_replays, check_text, compiled_at_start, kv_tokens, labelled_change, main


def call(tool: str) -> dict:
    return {"tools": [[tool, {}]], "text": ""}


OLD, OTHER = [call("search")] * 10, [call("search")] * 7 + [call("profile")] * 3


def verdict(old, new, labelled=None) -> bool:
    return all(c.passed for c in check_decisions(old, new, 95, labelled, 1))


def test_kv_tokens_takes_the_smallest_replica() -> None:
    assert kv_tokens("GPU KV cache size: 30,304 tokens\nGPU KV cache size: 17,408 tokens") == 17408
    with pytest.raises(ValueError):
        kv_tokens("nothing here")


def test_less_kv_cache_fails() -> None:
    assert not check_kv(30304, 17408, 90).passed
    assert check_kv(30304, 28000, 90).passed


def test_a_start_that_compiled_is_named_as_a_possible_reason() -> None:
    cold = "Compiling a graph for compile range (1, 2048) takes 6.46 s\nGPU KV cache size: 19,456 tokens"
    assert compiled_at_start(cold) and not compiled_at_start("GPU KV cache size: 25,600 tokens")
    assert "new server compiled" in check_kv(32368, 19456, 90, new_compiled=True).detail
    assert "compiled" not in check_kv(32368, 32368, 90, new_compiled=True).detail
    # An old number that is too low could hide a real loss.
    assert "old server compiled" in check_kv(19456, 19456, 90, old_compiled=True).detail


def test_changed_decisions_need_labels_and_must_not_be_worse() -> None:
    assert verdict(OLD, OLD)
    assert not verdict(OLD, OTHER)
    assert verdict(OLD, OTHER, labelled=(3, 3))
    assert not verdict(OLD, OTHER, labelled=(4, 1))


def test_a_loss_on_labelled_questions_fails_even_when_traffic_agrees() -> None:
    assert not verdict(OLD, OLD, labelled=(5, 0))


def test_errors_and_missing_evidence_fail() -> None:
    assert not verdict(OLD, [*OLD[:9], {"error": "timeout"}])
    assert not verdict([*OLD[:9], {"error": "timeout"}], OLD)
    text = [{"tools": [], "text": "hi"}]
    assert not verdict(text, text)


def test_labelled_change_counts_both_directions() -> None:
    cases = [{"tools": [t], "args": {}, "history": [], "question": ""} for t in ("search", "profile", "search")]
    assert labelled_change(cases, [call("search")] * 3, [call("profile")] * 3) == (2, 1)
    with pytest.raises(ValueError):
        labelled_change(cases, OLD, OLD)


@pytest.mark.parametrize(("tokens", "code"), [("30,000", None), ("17,000", 1)])
def test_exit_code(tmp_path, monkeypatch, tokens, code) -> None:
    (tmp_path / "old.txt").write_text("GPU KV cache size: 30,304 tokens")
    (tmp_path / "new.txt").write_text(f"GPU KV cache size: {tokens} tokens")
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(a) + "\n" for a in OLD))
    monkeypatch.setattr(sys, "argv", ["gate", *(x for k, f in (("old-facts", "old.txt"), ("new-facts", "new.txt"), ("old-answers", "a.jsonl"), ("new-answers", "a.jsonl")) for x in (f"--{k}", str(tmp_path / f)))])
    if code is None:
        main()
    else:
        with pytest.raises(SystemExit) as stop:
            main()
        assert stop.value.code == code


def test_labelled_runs_that_fail_everywhere_do_not_pass() -> None:
    failed = [{"error": "timeout"}] * 3
    assert not check_labelled_errors(failed, failed).passed
    assert check_labelled_errors(OLD, OTHER).passed


def test_the_right_tool_with_a_wrong_filter_is_a_lost_question() -> None:
    case = {"tools": ["search_courses"], "args": {"max_level": 499, "avoid": ""}, "history": [], "question": "an undergraduate systems course"}
    right, wrong = ({"tools": [["search_courses", args]], "text": ""} for args in ({"max_level": 400}, {"max_level": 599}))
    invented = {"tools": [["search_courses", {"max_level": 400, "avoid": "hardware"}]], "text": ""}
    assert labelled_change([case], [right], [wrong]) == (1, 0)
    assert labelled_change([case], [right], [invented]) == (0, 0)  # the application drops it


def test_other_arguments_are_shown() -> None:
    other = [{"tools": [["search", {"q": "x"}]], "text": ""}] * 10
    assert "same arguments in 0.0%" in check_decisions(OLD, other, 95, None, 1)[-1].detail


def replay(*medians: float | None, rate: float = 0.2, errors: int = 0, slo: float = 0.9) -> dict:
    return {"levels": [{"session_rate": rate, "repeat": n, "errors": errors, "slo_attainment": slo, "turn_s": {"p50": value}} for n, value in enumerate(medians)]}


def passes(old: dict, new: dict) -> bool:
    return all(c.passed for c in check_replays(old, new, 10, 5))


def test_a_slower_version_fails() -> None:
    assert passes(replay(10, 12), replay(11, 12))
    assert not passes(replay(10, 12), replay(13, 13))
    assert not passes(replay(10), replay(None))
    with pytest.raises(ValueError):
        check_replays(replay(10), replay(10, rate=0.3), 10, 5)


def test_replays_with_different_settings_are_not_compared() -> None:
    old = replay(10) | {"trace_sha": "a", "config": {"slo_s": 15, "duration_s": 300}}
    assert passes(old, old | {"config": old["config"] | {"timeout_s": 600}})  # its value before it was recorded
    for new in (old | {"trace_sha": "b"}, old | {"config": {"slo_s": 60, "duration_s": 300}}, old | {"config": old["config"] | {"timeout_s": 30}}):
        with pytest.raises(ValueError, match="not comparable"):
            check_replays(old, new, 10, 5)


def test_a_good_median_does_not_hide_failed_or_late_turns() -> None:
    assert not passes(replay(10), replay(9, errors=50))
    assert not passes(replay(10), replay(9, slo=0.6))
    assert passes(replay(10, errors=2), replay(10, errors=1, slo=0.87))


@pytest.mark.parametrize(("texts", "passed"), [(["ECE 391 needs ECE 220."] * 10, True), (["!!!!!!!!"] * 10, False), ([""] * 10, False), (["ECE 391 needs ECE 220."] * 9 + [""], False)])
def test_garbage_or_missing_text_fails_although_the_tool_calls_agree(texts, passed) -> None:
    old = OLD + [{"tools": [], "text": "ECE 391 needs ECE 220."}] * 10
    new = OLD + [{"tools": [], "text": text} for text in texts]
    assert verdict(old, new) and check_text(old, new, 0.9).passed == passed


def test_calls_without_text_have_nothing_to_compare() -> None:
    assert check_text(OLD, OLD, 0.9).passed
