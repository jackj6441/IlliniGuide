"""Compare agent_bench runs that replayed the same sessions: python -m scripts.agent_compare fcfs/ turn/ ...

The first directory is the baseline. Repeats differ in their arrivals, so the
spread between them hides a change; the difference *within* a repeat doesn't.
The table shows the mean of the per-repeat differences and its 95% interval.

Read "turn p50 s" as the result and the other columns as its explanation: with
six columns and an interval of 95%, about one bold cell in twenty is chance. The
repeats of a configuration share one server start, so the interval covers the
arrivals, not differences between starts.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scripts.vllm_bench import mean_and_ci

Level = dict[str, Any]
COLUMNS: dict[str, tuple[Callable[[Level], float | None], int]] = {
    "turn p50 s": (lambda lv: lv["turn_s"]["p50"], 1),
    "turn p95 s": (lambda lv: lv["turn_s"]["p95"], 1),
    "SLO points": (lambda lv: None if lv["slo_attainment"] is None else 100 * lv["slo_attainment"], 0),
    "queue s/call": (lambda lv: lv["server"]["queue_s"], 2),
    "prefill s/call": (lambda lv: lv["server"]["prefill_s"], 2),
    "decode s/call": (lambda lv: lv["server"]["decode_s"], 2),
}


def differences(base: Sequence[Level], other: Sequence[Level], read: Callable[[Level], float | None]) -> list[float]:
    """other - base, for each repeat that both have."""
    before = {lv["repeat"]: read(lv) for lv in base}
    pairs = [(before.get(lv["repeat"]), read(lv)) for lv in other]
    return [b - a for a, b in pairs if a is not None and b is not None]


def compare(results: Sequence[dict[str, Any]]) -> str:
    base = results[0]
    keys = ("session_rates", "duration_s", "ramp_s", "think_s", "seed", "slo_s", "natural_length")
    for result in results[1:]:
        if any(result["config"].get(k) != base["config"].get(k) for k in keys):
            raise ValueError(f"{result['label']} did not replay the same sessions as {base['label']}")
        # Older runs have no trace_sha.
        if any(k in result and k in base and result[k] != base[k] for k in ("model", "trace_sha")):
            raise ValueError(f"{result['label']} used another model or trace than {base['label']}")
    rows = []
    for rate in base["config"]["session_rates"]:
        rows += [f"**{rate:g} sessions/s**", "", f"| config | turns | errors | {' | '.join(COLUMNS)} | prompt cached % | acceptance % | external hit % | KV tokens used max % |",
                 "|---|---:|---:|" + "---:|" * (len(COLUMNS) + 4)]
        same = [[lv for lv in result["levels"] if lv["session_rate"] == rate] for result in results]
        for result, levels in zip(results, same, strict=True):
            cells = []
            for read, digits in COLUMNS.values():
                values = [v for lv in levels if (v := read(lv)) is not None]
                text = f"{sum(values) / len(values):.{digits}f}" if values else "–"
                if result is not base and (change := differences(same[0], levels, read)):
                    mean, ci = mean_and_ci(change)
                    # Bold only when the interval excludes zero.
                    note = f"{mean:+.{digits}f}" + ("" if ci is None else f" ± {ci:.{digits}f}")
                    text += f" (**{note}**)" if ci is not None and abs(mean) > ci else f" ({note})"
                cells.append(text)
            for name in ("cached", "spec_acceptance", "external_hit", "max_kv"):
                values = [v for lv in levels if (v := lv["server"].get(name)) is not None]
                cells.append(f"{100 * sum(values) / len(values):.0f}" if values else "–")
            rows.append(f"| {result['label']} | {sum(lv['turns'] for lv in levels)} | {sum(lv['errors'] for lv in levels)} | {' | '.join(cells)} |")
        rows.append("")
    return "\n".join(rows)


if __name__ == "__main__":
    print(compare([json.loads((Path(d) / "summary.json").read_text()) for d in sys.argv[1:]]))
