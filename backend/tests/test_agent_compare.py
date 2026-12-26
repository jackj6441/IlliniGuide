import gzip
import json

import pytest

from scripts.agent_compare import compare, compare_same_turns, read_turns


def _run(label: str, p50: list[float], **config) -> dict:
    server = dict.fromkeys(("queue_s", "prefill_s", "decode_s", "spec_acceptance", "external_hit", "max_kv"))
    return {
        "label": label,
        "config": {"session_rates": [0.2], "duration_s": 1, "ramp_s": 0, "think_s": 1, "seed": 0, "slo_s": 15} | config,
        "levels": [
            {"session_rate": 0.2, "repeat": n, "turns": 5, "errors": 0, "slo_attainment": 1.0, "turn_s": {"p50": v, "p95": v}, "server": server}
            for n, v in enumerate(p50)
        ],
    }


def test_a_steady_gain_is_found_although_the_repeats_differ_a_lot() -> None:
    text = compare([_run("base", [5.0, 10.0, 20.0]), _run("new", [4.0, 8.9, 19.1])])
    assert "| new | 15 | 0 | 10.7 (**-1.0 ± 0.2**)" in text


def test_a_difference_within_the_noise_is_not_bold() -> None:
    assert "**-" not in compare([_run("base", [5.0, 10.0, 20.0]), _run("new", [4.0, 12.0, 18.0])])


def test_other_sessions_cannot_be_compared() -> None:
    with pytest.raises(ValueError, match="same sessions"):
        compare([_run("base", [1.0]), _run("new", [1.0], seed=7)])
    with pytest.raises(ValueError, match="model or trace"):
        compare([_run("base", [1.0]) | {"trace_sha": "a"}, _run("new", [1.0]) | {"trace_sha": "b"}])


def _write(directory, turns) -> None:
    directory.mkdir()
    with gzip.open(directory / "turns.jsonl.gz", "wt") as fh:
        for number, arrived, seconds, error in turns:
            row = {"session_rate": 0.2, "repeat": 0, "session": number, "turn": 0, "arrived_s": arrived, "seconds": seconds, "calls": [{"error": error}]}
            fh.write(json.dumps(row) + "\n")


def test_only_turns_of_both_runs_in_the_window_count_and_a_failure_never_ends(tmp_path) -> None:
    _write(tmp_path / "a", [(1, 5, 100, None), (2, 60, 10, None), (3, 70, 20, None), (4, 80, 12, None), (5, 90, 99, None)])
    _write(tmp_path / "b", [(1, 5, 1, None), (2, 60, 8, None), (3, 70, 9, None), (4, 80, 1, "failed")])
    text = compare_same_turns([(n, read_turns(tmp_path / n, 60, 100)) for n in "ab"], slo_s=15)
    assert "| 0.2 | b | 3 (4 / 3) | 12.0 → 9.0 | -3.0 | 67 → 67 | +0 |" in text


def test_only_the_loads_that_both_runs_measured_are_compared() -> None:
    base, other = _run("x", [10.0], session_rates=[0.2, 0.3]), _run("x", [8.0])
    assert compare([base, other]).count("sessions/s**") == 1
    with pytest.raises(ValueError, match="no load in common"):
        compare([_run("x", [10.0], session_rates=[0.3]), other])
