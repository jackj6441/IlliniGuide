import gzip
import json
import random

import httpx
import pytest

from scripts import vllm_bench
from scripts.vllm_bench import (
    RequestRecord,
    ServerSnapshot,
    build_workload,
    mean_and_ci,
    output_lengths,
    parse_args,
    parse_prometheus,
    percentile,
    poisson_arrivals,
    render_table,
    summarize_level,
)


def test_workload_is_deterministic_and_shares_only_the_system_prefix() -> None:
    a = build_workload(num_prompts=3, shared_prefix_words=20, input_words=10, seed=7)
    b = build_workload(num_prompts=3, shared_prefix_words=20, input_words=10, seed=7)

    assert a == b
    assert len({p.system for p in a}) == 1
    assert len({p.user for p in a}) == 3
    assert all(p.user.startswith(f"[request 7-{i}]") for i, p in enumerate(a))


def test_workload_without_shared_prefix_keeps_only_header() -> None:
    prompts = build_workload(num_prompts=1, shared_prefix_words=0, input_words=5, seed=0)
    assert prompts[0].system == vllm_bench._SYSTEM_HEADER


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_prompts": 0, "shared_prefix_words": 1, "input_words": 1},
        {"num_prompts": 1, "shared_prefix_words": -1, "input_words": 1},
        {"num_prompts": 1, "shared_prefix_words": 1, "input_words": 0},
    ],
)
def test_workload_rejects_invalid_sizes(kwargs) -> None:
    with pytest.raises(ValueError):
        build_workload(seed=0, **kwargs)


def test_percentile_interpolates_like_numpy() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 99) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0


def test_parse_prometheus_sums_label_sets_and_skips_comments() -> None:
    text = """# HELP vllm:num_requests_running x
vllm:num_requests_running{model_name="m",engine="0"} 3.0
vllm:num_requests_running{model_name="m",engine="1"} 2.0
vllm:prefix_cache_hits_total{model_name="m"} 1.5e3
garbage line
"""
    parsed = parse_prometheus(text)
    assert parsed["vllm:num_requests_running"] == 5.0
    assert parsed["vllm:prefix_cache_hits_total"] == 1500.0


def test_tpot_excludes_first_token_and_handles_short_outputs() -> None:
    r = RequestRecord(index=0, ok=True, ttft_s=0.1, e2e_s=1.1, completion_tokens=101)
    assert r.tpot_s == pytest.approx(0.01)
    assert RequestRecord(index=1, ok=True, ttft_s=0.1, e2e_s=0.2, completion_tokens=1).tpot_s is None


def test_summarize_level_reports_throughput_goodput_and_server_view() -> None:
    fast = RequestRecord(index=0, ok=True, ttft_s=0.2, e2e_s=1.2,
                         prompt_tokens=100, completion_tokens=101, itl_s=[0.01] * 100)
    slow = RequestRecord(index=1, ok=True, ttft_s=2.0, e2e_s=3.0,
                         prompt_tokens=100, completion_tokens=101, itl_s=[0.01] * 100)
    failed = RequestRecord(index=2, error="HTTP 500")
    server = ServerSnapshot(
        gauges_max={"kv_cache_usage": 0.4, "num_waiting": 3},
        counters_delta={"prefix_cache_hits": 80, "prefix_cache_queries": 100},
        samples=4,
    )

    summary = summarize_level(
        [fast, slow, failed], concurrency=2, duration_s=2.0,
        slo_ttft_ms=1000, slo_tpot_ms=50, server=server,
    )

    assert summary["successful"] == 2 and summary["errors"] == 1
    assert summary["error_rate"] == pytest.approx(1 / 3)
    assert summary["output_throughput_tok_s"] == pytest.approx(101.0)
    assert summary["total_throughput_tok_s"] == pytest.approx(201.0)
    assert summary["goodput_rps"] == pytest.approx(0.5)  # only `fast` meets TTFT SLO
    assert summary["tpot_ms"]["p50"] == pytest.approx(10.0)
    assert summary["server"]["prefix_cache_hit_rate"] == pytest.approx(0.8)
    assert summary["server"]["max_waiting"] == 3


def test_summarize_level_handles_all_failures() -> None:
    summary = summarize_level(
        [RequestRecord(index=0, error="boom")], concurrency=1, duration_s=1.0,
        slo_ttft_ms=1000, slo_tpot_ms=50,
    )
    assert summary["successful"] == 0
    assert summary["ttft_ms"]["p50"] is None
    assert summary["mean_completion_tokens"] is None


def _fake_vllm(output_tokens: int, fail_every: int | None = None):
    calls = {"chat": 0}
    counter = {"gen": 0.0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fake-model"}]})
        if request.url.path == "/metrics":
            text = (
                "vllm:kv_cache_usage_perc 0.25\n"
                "vllm:num_requests_waiting 1\n"
                f"vllm:generation_tokens_total {counter['gen']}\n"
            )
            return httpx.Response(200, text=text)
        calls["chat"] += 1
        if fail_every and calls["chat"] % fail_every == 0:
            return httpx.Response(503, text="busy")
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["ignore_eos"] is True
        n = body["max_tokens"]
        counter["gen"] += n
        lines = ['data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}']
        lines += ['data: {"choices":[{"index":0,"delta":{"content":"tok"}}]}'] * n
        lines.append(
            'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":%d}}' % n
        )
        lines.append("data: [DONE]")
        return httpx.Response(
            200, content=("\n\n".join(lines) + "\n\n").encode(),
            headers={"content-type": "text/event-stream"},
        )

    return httpx.MockTransport(handler), calls


@pytest.mark.anyio
async def test_run_benchmark_end_to_end_against_fake_server(tmp_path) -> None:
    transport, calls = _fake_vllm(output_tokens=8)
    config = parse_args([
        "--concurrency", "1,4", "--min-prompts", "4", "--output-tokens", "8",
        "--input-words", "5", "--shared-prefix-words", "5", "--warmup", "2",
        "--metrics-interval", "0.01", "--label", "fake", "--output-dir", str(tmp_path),
    ])

    result = await vllm_bench.run_benchmark(config, transport=transport)

    assert result["model"] == "fake-model"
    assert [lv["concurrency"] for lv in result["levels"]] == [1, 4]
    level = result["levels"][1]
    assert level["requests"] == 16 and level["errors"] == 0
    assert level["mean_completion_tokens"] == 8
    assert level["server"]["max_kv_cache_usage"] == pytest.approx(0.25)
    assert level["server"]["counters_delta"]["generation_tokens"] == 16 * 8
    assert (tmp_path / "summary.json").exists()
    with gzip.open(tmp_path / "requests.jsonl.gz", "rt") as fh:
        rows = [json.loads(line) for line in fh]
    assert len(rows) == 4 + 16 and {row["concurrency"] for row in rows} == {1, 4}
    assert "fake-model" in (tmp_path / "table.md").read_text()


@pytest.mark.anyio
async def test_run_benchmark_records_http_errors_without_crashing() -> None:
    transport, _ = _fake_vllm(output_tokens=4, fail_every=2)
    config = parse_args([
        "--concurrency", "2", "--num-prompts", "6", "--output-tokens", "4",
        "--warmup", "0", "--metrics-interval", "0.01",
    ])
    result = await vllm_bench.run_benchmark(config, transport=transport)
    level = result["levels"][0]
    assert level["errors"] == 3
    assert level["successful"] == 3
    assert "–" not in render_table(result).splitlines()[-1].split("|")[3]


def test_parse_args_rejects_bad_concurrency() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--concurrency", "0"])


def test_load_workload_file_cycles_with_offset(tmp_path) -> None:
    f = tmp_path / "w.jsonl"
    f.write_text("\n".join(json.dumps({"system": "s", "user": f"u{i}"}) for i in range(3)) + "\n")
    specs = vllm_bench.load_workload_file(f, num_prompts=4, offset=2)
    assert [s.user for s in specs] == ["u2", "u0", "u1", "u2"]


def test_load_workload_file_rejects_empty(tmp_path) -> None:
    f = tmp_path / "empty.jsonl"
    f.write_text("\n")
    with pytest.raises(ValueError):
        vllm_bench.load_workload_file(f, num_prompts=1, offset=0)


def test_every_load_level_shares_one_prefix() -> None:
    # Regression: the prefix was drawn from the per-level seed, so warmup
    # warmed a different prefix than the one that was measured.
    def system(seed: int, prefix_seed: int = 0) -> str:
        return build_workload(num_prompts=1, shared_prefix_words=50, input_words=5, seed=seed, prefix_seed=prefix_seed)[0].system

    assert len({system(seed) for seed in range(5)}) == 1
    assert system(0, prefix_seed=1) != system(0, prefix_seed=2)


def test_poisson_arrivals_have_the_asked_rate() -> None:
    times = poisson_arrivals(5.0, 1000.0, random.Random(1))

    assert times == sorted(times) and 0 < times[0] and times[-1] < 1000
    assert len(times) == pytest.approx(5000, rel=0.05)
    gaps = [b - a for a, b in zip(times, times[1:])]
    mean = sum(gaps) / len(gaps)
    # Exponential gaps: standard deviation equals the mean. Even spacing gives 0.
    assert (sum((g - mean) ** 2 for g in gaps) / len(gaps)) ** 0.5 == pytest.approx(mean, rel=0.1)
    with pytest.raises(ValueError):
        poisson_arrivals(0, 10, random.Random(1))


def test_output_lengths_keep_the_mean() -> None:
    rng = random.Random(1)
    assert output_lengths(3, 256, 0, rng) == [256] * 3
    varied = output_lengths(2000, 200, 0.5, rng)
    assert 100 <= min(varied) < 110 and 290 < max(varied) <= 300
    assert sum(varied) / len(varied) == pytest.approx(200, rel=0.03)


def test_mean_and_ci_matches_the_t_interval() -> None:
    assert mean_and_ci([3.0]) == (3.0, None)
    mean, half = mean_and_ci([1.0, 2.0, 3.0])
    assert mean == 2.0 and half == pytest.approx(4.30 / 3**0.5)


@pytest.mark.anyio
async def test_open_loop_measures_only_between_the_ramps(tmp_path) -> None:
    transport, _ = _fake_vllm(output_tokens=8)
    config = parse_args([
        "--request-rate", "100", "--duration", "0.6", "--ramp", "0.2", "--repeats", "2",
        "--output-tokens", "8", "--input-words", "5", "--warmup", "1", "--output-dir", str(tmp_path),
    ])

    result = await vllm_bench.run_benchmark(config, transport=transport)

    assert [(lv["request_rate"], lv["repeat"]) for lv in result["levels"]] == [(100, 0), (100, 1)]
    assert all(0 < lv["requests"] < lv["sent"] for lv in result["levels"])
    with gzip.open(tmp_path / "requests.jsonl.gz", "rt") as fh:
        rows = [json.loads(line) for line in fh]
    assert all(row["measured"] == (0.2 <= row["arrived_s"] < 0.4) for row in rows)
    assert "| 100/s | 2 |" in (tmp_path / "table.md").read_text()


@pytest.mark.parametrize("bad", [["--request-rate", "1", "--duration", "10", "--ramp", "5"], ["--request-rate", "-1"], ["--repeats", "0"]])
def test_parse_args_rejects_bad_open_loop(bad) -> None:
    with pytest.raises(SystemExit):
        parse_args(bad)


def test_open_loop_throughput_counts_completions_not_arrivals() -> None:
    late = [RequestRecord(i, ok=True, ttft_s=0.1, e2e_s=60.0, prompt_tokens=1, completion_tokens=10) for i in range(50)]
    summary = summarize_level(late, concurrency=None, duration_s=10, slo_ttft_ms=1000, slo_tpot_ms=1e9, finished=late[:5])
    assert summary["request_throughput_rps"] == 0.5 and summary["output_throughput_tok_s"] == 5
    assert summary["successful"] == 50


def test_percentile_below_a_failed_turn_is_a_number() -> None:
    assert percentile([1.0, 2.0, float("inf")], 50) == 2.0
