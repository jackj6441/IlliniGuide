import json

from scripts.summarize_inference_bench import (
    load_runs,
    parse_server_facts,
    render_report,
)

FACTS = """label: q3b-bf16
(EngineCore_DP0 pid=1) INFO 12-12 19:50:01 [gpu_model_runner.py:2000] Model loading took 5.79 GiB and 3.1 seconds
INFO [gpu_worker.py:300] Available KV cache memory: 7.25 GiB
INFO [kv_cache_utils.py:900] GPU KV cache size: 211,184 tokens
INFO [kv_cache_utils.py:901] Maximum concurrency for 4,096 tokens per request: 51.56x
"""


def _level(conc, tok_s, ttft, tpot):
    return {
        "concurrency": conc, "successful": 10, "errors": 0,
        "output_throughput_tok_s": tok_s, "request_throughput_rps": 1.0,
        "ttft_ms": {"p50": ttft, "p99": ttft * 2},
        "tpot_ms": {"p50": tpot, "p99": tpot * 2},
        "e2e_ms": {"p99": 1000.0}, "goodput_rps": 0.5,
        "server": {"max_kv_cache_usage": 0.5, "preemptions": 0},
    }


def _write_run(root, label, levels, facts=None):
    d = root / label
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"label": label, "model": "m", "levels": levels}))
    if facts:
        (d / "server_facts.txt").write_text(facts)


def test_parse_server_facts_extracts_capacity_numbers() -> None:
    facts = parse_server_facts(FACTS)
    assert facts == {
        "weights_gib": 5.79,
        "kv_cache_gib": 7.25,
        "kv_cache_tokens": 211184.0,
        "max_concurrency_at_max_len": 51.56,
    }


def test_parse_server_facts_tolerates_missing_lines() -> None:
    assert parse_server_facts("nothing here")["kv_cache_tokens"] is None


def test_render_report_includes_ratios_against_baseline(tmp_path) -> None:
    _write_run(tmp_path, "base", [_level(1, 100.0, 50.0, 10.0)], FACTS)
    _write_run(tmp_path, "fp8", [_level(1, 150.0, 40.0, 7.0), _level(64, 900.0, 300.0, 20.0)])

    report = render_report(load_runs(tmp_path), baseline="base")

    assert "| fp8 | 1 | 1.50× | 0.80× | 0.70× |" in report
    assert "| fp8 | 64 |" in report  # main table row
    assert "211,184" in report
    # no baseline level at concurrency 64 -> no ratio row for it
    assert "| fp8 | 64 | " not in report.split("## Relative")[1]


def test_render_report_handles_empty_root(tmp_path) -> None:
    assert "No runs found." in render_report(load_runs(tmp_path), baseline=None)


def _slo_level(conc, goodput, attainment):
    return {"concurrency": conc, "goodput_rps": goodput, "slo_attainment": attainment}


def test_recommend_picks_highest_goodput_within_slo():
    from scripts.summarize_inference_bench import recommend_concurrency

    levels = [_slo_level(16, 1.8, 1.0), _slo_level(32, 2.9, 0.97), _slo_level(48, 3.4, 0.6), _slo_level(64, 0.3, 0.05)]
    assert recommend_concurrency(levels)["concurrency"] == 32


def test_recommend_none_when_no_level_meets_slo():
    from scripts.summarize_inference_bench import recommend_concurrency

    assert recommend_concurrency([_slo_level(64, 0.3, 0.1)]) is None


def test_recommend_prefers_lower_concurrency_on_tie():
    from scripts.summarize_inference_bench import recommend_concurrency

    levels = [_slo_level(24, 2.0, 1.0), _slo_level(32, 2.0, 1.0)]
    assert recommend_concurrency(levels)["concurrency"] == 24


def test_recommend_ignores_missing_fields():
    from scripts.summarize_inference_bench import recommend_concurrency

    assert recommend_concurrency([{"concurrency": 1, "goodput_rps": None, "slo_attainment": None}]) is None


def test_render_recommendations_skips_single_level_runs():
    from scripts.summarize_inference_bench import render_recommendations

    runs = [
        {"label": "sweep", "levels": [_slo_level(16, 1.8, 1.0), _slo_level(32, 2.9, 0.97)]},
        {"label": "one", "levels": [_slo_level(64, 1.0, 1.0)]},
        {"label": "bad", "levels": [_slo_level(16, 0.1, 0.2), _slo_level(32, 0.1, 0.1)]},
    ]
    text = render_recommendations(runs)
    assert "| sweep | 32 |" in text
    assert "| one |" not in text
    assert "| bad | none meets the SLO |" in text
