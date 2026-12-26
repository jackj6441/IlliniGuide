"""Compare agent_bench runs that replayed the same sessions: python -m scripts.agent_compare fcfs/ turn/ ...

The first directory is the baseline. Repeats differ in their arrivals, so the
spread between them hides a change; the difference *within* a repeat doesn't.
The table shows the mean of the per-repeat differences and its 95% interval.

Read "turn p50 s" as the result and the other columns as its explanation: with
six columns and an interval of 95%, about one bold cell in twenty is chance. The
repeats of a configuration share one server start, so the interval covers the
arrivals, not differences between starts.

    python -m scripts.agent_compare --same-turns 60 100 fcfs/ ngram/

A slow server answers late, so the student's next question comes late too and may
miss the measured window: the runs then contain different turns. --same-turns keeps
only turns that arrived between the two times in *both* runs, and counts a failed
turn as one that never ended. Start it after the load has settled.
"""

from __future__ import annotations

import gzip
import json
import math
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
    # Runs may have measured different loads: the arrivals of one do not depend on the others.
    rates = [r for r in base["config"]["session_rates"] if all(r in result["config"]["session_rates"] for result in results)]
    if not rates:
        raise ValueError("these runs have no load in common")
    keys = ("duration_s", "ramp_s", "think_s", "seed", "slo_s", "natural_length")
    for result in results[1:]:
        if any((result["config"].get(k) or 0) != (base["config"].get(k) or 0) for k in keys):
            raise ValueError(f"{result['label']} did not replay the same sessions as {base['label']}")
        # Older runs have no trace_sha.
        if any(k in result and k in base and result[k] != base[k] for k in ("model", "trace_sha")):
            raise ValueError(f"{result['label']} used another model or trace than {base['label']}")
    rows = []
    for rate in rates:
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


Turns = dict[tuple[float, int], dict[tuple[int, int], float]]


def read_turns(directory: Path, start_s: float, end_s: float) -> Turns:
    """Seconds of each turn that arrived in the window, by (rate, repeat) and (session, turn)."""
    found: Turns = {}
    with gzip.open(directory / "turns.jsonl.gz", "rt") as fh:
        for line in fh:
            turn = json.loads(line)
            if start_s <= turn["arrived_s"] < end_s:
                failed = any(call["error"] for call in turn["calls"])
                level = found.setdefault((turn["session_rate"], turn["repeat"]), {})
                level[turn["session"], turn["turn"]] = math.inf if failed else turn["seconds"]
    return found


def _middle(values: Sequence[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def compare_same_turns(runs: Sequence[tuple[str, Turns]], slo_s: float) -> str:
    base = runs[0][1]
    rows = [f"| sessions/s | config vs {runs[0][0]} | turns in both (of base / of config) | turn p50 s | change | SLO % | change |", "|---:|---|---:|---:|---:|---:|---:|"]
    for rate in sorted({rate for rate, _ in base}):
        for label, turns in runs[1:]:
            medians, targets, common, sizes = [], [], 0, [0, 0]
            for level in sorted(key for key in base if key[0] == rate and key in turns):
                shared = sorted(base[level].keys() & turns[level].keys())
                sizes = [sizes[0] + len(base[level]), sizes[1] + len(turns[level])]
                if not shared:
                    continue
                common += len(shared)
                pair = [[run[level][key] for key in shared] for run in (base, turns)]
                medians.append([_middle(values) for values in pair])
                targets.append([100 * sum(v <= slo_s for v in values) / len(values) for values in pair])
            if not medians:
                continue
            cells = []
            for pairs, digits in ((medians, 1), (targets, 0)):
                before, after = (sum(p[n] for p in pairs) / len(pairs) for n in (0, 1))
                mean, ci = mean_and_ci([b - a for a, b in pairs])
                note = f"{mean:+.{digits}f}" + ("" if ci is None else f" ± {ci:.{digits}f}")
                cells += [f"{before:.{digits}f} → {after:.{digits}f}", f"**{note}**" if ci is not None and abs(mean) > ci else note]
            rows.append(f"| {rate:g} | {label} | {common} ({sizes[0]} / {sizes[1]}) | {' | '.join(cells)} |")
    return "\n".join(rows)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[:1] == ["--same-turns"]:
        start, end, directories = float(arguments[1]), float(arguments[2]), [Path(d) for d in arguments[3:]]
        summaries = [json.loads((d / "summary.json").read_text()) for d in directories]
        compare(summaries)  # refuses runs that replayed other sessions
        print(compare_same_turns([(s["label"], read_turns(d, start, end)) for s, d in zip(summaries, directories, strict=True)], summaries[0]["config"]["slo_s"]))
    else:
        print(compare([json.loads((Path(d) / "summary.json").read_text()) for d in arguments]))
