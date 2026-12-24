import json
import sys

import pytest

from scripts.upgrade_gate import check_decisions, check_kv, kv_tokens, labelled_change, main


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
    cases = [{"tools": ["search"]}, {"tools": ["profile"]}, {"tools": ["search"]}]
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
