"""Combine vllm_bench artifacts into one comparison report.

Reads every ``<root>/<label>/summary.json`` (written by ``scripts.vllm_bench``)
plus the optional ``server_facts.txt`` (written by
``scripts/run_vllm_config.sh``) and prints a Markdown report:

1. one row per (configuration, concurrency) with throughput and latency,
2. the KV-cache capacity vLLM reported at startup for each configuration,
3. relative speedups of each configuration against a named baseline.

Usage (from ``backend/``)::

    python -m scripts.summarize_inference_bench ../artifacts/inference_bench \\
        --baseline q3b-bf16 > ../artifacts/inference_bench/REPORT.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence


_KV_TOKENS = re.compile(r"KV cache size:\s*([\d,]+)\s*tokens", re.IGNORECASE)
_MAX_CONC = re.compile(
    r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x",
    re.IGNORECASE,
)
_KV_GIB = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB", re.IGNORECASE)
_WEIGHTS_GIB = re.compile(r"Model loading took\s*([\d.]+)\s*GiB", re.IGNORECASE)


def parse_server_facts(text: str) -> dict[str, float | None]:
    """Extract KV-cache capacity numbers vLLM logs during startup."""

    def grab(pattern: re.Pattern[str], group: int = 1) -> float | None:
        match = pattern.search(text)
        if not match:
            return None
        return float(match.group(group).replace(",", ""))

    return {
        "weights_gib": grab(_WEIGHTS_GIB),
        "kv_cache_gib": grab(_KV_GIB),
        "kv_cache_tokens": grab(_KV_TOKENS),
        "max_concurrency_at_max_len": grab(_MAX_CONC, 2),
    }


def load_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for summary_path in sorted(root.glob("*/summary.json")):
        data = json.loads(summary_path.read_text())
        facts_path = summary_path.parent / "server_facts.txt"
        data["facts"] = (
            parse_server_facts(facts_path.read_text()) if facts_path.exists() else {}
        )
        runs.append(data)
    return runs


def _f(value: float | None, digits: int = 0) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


def render_report(runs: Sequence[dict[str, Any]], baseline: str | None) -> str:
    lines = ["# Inference benchmark comparison", ""]
    if not runs:
        return "\n".join(lines + ["No runs found."])

    lines += [
        "## Throughput and latency",
        "",
        "| config | conc | ok/err | out tok/s | req/s | TTFT p50 / p99 ms "
        "| TPOT p50 / p99 ms | E2E p99 ms | goodput req/s | max KV % | max wait | preempt |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        for lv in run["levels"]:
            server = lv.get("server") or {}
            kv = server.get("max_kv_cache_usage")
            lines.append(
                f"| {run['label']} | {lv['concurrency']} "
                f"| {lv['successful']}/{lv['errors']} "
                f"| {_f(lv['output_throughput_tok_s'])} "
                f"| {_f(lv['request_throughput_rps'], 2)} "
                f"| {_f(lv['ttft_ms']['p50'])} / {_f(lv['ttft_ms']['p99'])} "
                f"| {_f(lv['tpot_ms']['p50'], 1)} / {_f(lv['tpot_ms']['p99'], 1)} "
                f"| {_f(lv['e2e_ms']['p99'])} "
                f"| {_f(lv.get('goodput_rps'), 2)} "
                f"| {_f(None if kv is None else kv * 100, 1)} "
                f"| {_f(server.get('max_waiting'))} "
                f"| {_f(server.get('preemptions'))} |"
            )

    lines += [
        "",
        "## Memory: what vLLM reported at startup",
        "",
        "| config | model | weights GiB | KV cache GiB | KV cache tokens "
        "| max concurrency @ max_model_len |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for run in runs:
        facts = run.get("facts") or {}
        lines.append(
            f"| {run['label']} | `{run['model']}` "
            f"| {_f(facts.get('weights_gib'), 2)} "
            f"| {_f(facts.get('kv_cache_gib'), 2)} "
            f"| {_f(facts.get('kv_cache_tokens'))} "
            f"| {_f(facts.get('max_concurrency_at_max_len'), 2)} |"
        )

    base = next((r for r in runs if r["label"] == baseline), None)
    if base is not None:
        lines += [
            "",
            f"## Relative to `{baseline}` (same concurrency)",
            "",
            "| config | conc | out tok/s × | TTFT p50 × | TPOT p50 × |",
            "|---|---:|---:|---:|---:|",
        ]
        base_levels = {lv["concurrency"]: lv for lv in base["levels"]}
        for run in runs:
            if run is base:
                continue
            for lv in run["levels"]:
                ref = base_levels.get(lv["concurrency"])
                if ref is None:
                    continue
                lines.append(
                    f"| {run['label']} | {lv['concurrency']} "
                    f"| {_ratio(lv['output_throughput_tok_s'], ref['output_throughput_tok_s'])} "
                    f"| {_ratio(lv['ttft_ms']['p50'], ref['ttft_ms']['p50'])} "
                    f"| {_ratio(lv['tpot_ms']['p50'], ref['tpot_ms']['p50'])} |"
                )
    return "\n".join(lines)


def recommend_concurrency(
    levels: Sequence[dict[str, Any]], min_attainment: float = 0.95
) -> dict[str, Any] | None:
    """Pick a gateway concurrency limit from a sweep.

    Among levels where at least `min_attainment` of requests met the SLO,
    return the one with the highest goodput. Peak throughput is not the
    target: past the knee, extra in-flight requests add tokens/s but push
    everyone's latency out of the SLO.
    """
    safe = [
        lv for lv in levels
        if (lv.get("slo_attainment") or 0.0) >= min_attainment and lv.get("goodput_rps")
    ]
    if not safe:
        return None
    best = max(safe, key=lambda lv: (lv["goodput_rps"], -lv["concurrency"]))
    return {
        "concurrency": best["concurrency"],
        "goodput_rps": best["goodput_rps"],
        "slo_attainment": best["slo_attainment"],
    }


def render_recommendations(runs: Sequence[dict[str, Any]], min_attainment: float = 0.95) -> str:
    lines = [
        "## SLO-safe concurrency (gateway limit candidates)",
        "",
        f"Highest-goodput level with ≥ {min_attainment:.0%} of requests inside the SLO.",
        "",
        "| config | recommended concurrency | goodput req/s | SLO attainment |",
        "|---|---:|---:|---:|",
    ]
    for run in runs:
        if len(run["levels"]) < 2:
            continue
        rec = recommend_concurrency(run["levels"], min_attainment)
        if rec is None:
            lines.append(f"| {run['label']} | none meets the SLO | – | – |")
        else:
            lines.append(
                f"| {run['label']} | {rec['concurrency']} | {rec['goodput_rps']:.2f} "
                f"| {rec['slo_attainment']:.0%} |"
            )
    return "\n".join(lines)


def _ratio(value: float | None, ref: float | None) -> str:
    if value is None or not ref:
        return "–"
    return f"{value / ref:.2f}×"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--min-attainment", type=float, default=0.95)
    args = parser.parse_args(argv)
    runs = load_runs(args.root)
    print(render_report(runs, args.baseline))
    print()
    print(render_recommendations(runs, args.min_attainment))
    return 0


if __name__ == "__main__":
    sys.exit(main())
