import json

import pytest

from scripts.public_trace_sim import POLICIES, WHOLE_GPU, Request, capacity, read, simulate, table


def requests(number: int = 60, gap: float = 0.5) -> list[Request]:
    """Ten conversations that share their first block."""
    return [Request(n * gap, 2048 + 100 * (n % 7), 20, [b"all"] + [b"%d-%d" % (n % 10, k) for k in range(3)]) for n in range(number)]


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_answers_all_requests_and_repeats_exactly(policy) -> None:
    first = simulate(requests(), policy, 3, 1.0, WHOLE_GPU)
    assert first == simulate(requests(), policy, 3, 1.0, WHOLE_GPU)
    assert first["in_time"] == 100 and 0 < first["hit"] < 100


def test_more_load_is_never_free() -> None:
    slow, fast = (simulate(requests(200), "work:8", 2, load, WHOLE_GPU) for load in (1.0, 40.0))
    assert fast["ttft_p99"] > slow["ttft_p99"]


def test_capacity_lies_between_the_two_loads_around_the_goal() -> None:
    assert capacity({1: 100, 2: 95, 3: 85}) == 2.5
    for runs in ({1: 80}, {1: 99, 2: 95}):  # the goal is outside what was measured
        with pytest.raises(ValueError):
            capacity(runs)


def test_parts_are_read_in_order_and_start_at_zero(tmp_path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps({"timestamp": 1000 * n, "input_length": 1100, "output_length": 0, "hash_ids": [0, n + 1, n + 2]}) for n in range(12)))
    first, second = read(path, 0), read(path, 1)
    assert [r.at for r in second] == [0, 1] and first[0].chain != second[0].chain
    assert len(first[0].chain) == 2 and first[0].output == 1  # only full blocks; at least one token


def test_table_compares_within_each_part() -> None:
    def row(policy: str, part: int, load: float, share: float) -> dict:
        return {"trace": "x_trace", "kv_tokens": 1000, "prefill_tok_s": 10.0, "policy": policy, "part": part, "load": load, "in_time": share, "ttft_p99": 1.0, "hit": 50.0}

    shares = {"prefix:1.05": (100, 80, 0), "work:8": (100, 100, 80)}  # capacity 1.5 and 3
    rows = [row(p, part, load, share) for p, runs in shares.items() for part in (1, 2) for load, share in zip((1, 2, 4), runs, strict=True)]
    assert "| 3.00 ± 0.00 | +100 ± 0% | 1.0 at 1x |" in table(rows).splitlines()[-1]
