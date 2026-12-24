import pytest

from scripts.agent_compare import compare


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
