"""Summarise scripts/router_failures.sh: python -m scripts.router_failures OUT_DIR

One row per failure and router version, summed over the seeds. A turn is hit when
it was running, or arrived, while the first replica was broken or not yet back.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.vllm_bench import percentile

BROKEN = "http://localhost:8000"


def seconds_out(health: list[tuple[float, list[str]]], failed_at: float) -> tuple[float | None, float | None]:
    """When the router stopped using the broken replica and when it used it again, after the failure."""
    out = next((t for t, up in health if t >= failed_at and BROKEN not in up), None)
    back = next((t for t, up in health if out is not None and t > out and BROKEN in up), None)
    return (None if out is None else out - failed_at, None if back is None else back - failed_at)


def read_run(directory: Path) -> dict[str, Any]:
    events = {name: float(at) for at, name in (line.split() for line in (directory / "events.log").read_text().splitlines())}
    health = []
    for line in (directory / "health.log").read_text().splitlines():
        at, _, body = line.partition(" ")
        if body:  # empty while the router restarts
            health.append((float(at), json.loads(body)["up"]))
    with gzip.open(directory / "turns.jsonl.gz", "rt") as fh:
        turns = [json.loads(line) for line in fh]
    out, back = seconds_out(health, events["fail"])
    # The replay starts a moment after "start", which is good enough for a window.
    begin = events["fail"] - events["start"]
    end = begin + (back if back is not None else float("inf"))
    hit = [t for t in turns if t["arrived_s"] + t["seconds"] >= begin and t["arrived_s"] < end]
    failed = [t for t in turns if any(c["error"] for c in t["calls"])]
    return {"out_after": out, "back_after": back, "turns": turns, "failed": failed, "hit": hit}


def report(root: Path) -> str:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for directory in sorted(root.iterdir()):
        if (directory / "turns.jsonl.gz").exists():
            failure, label, _ = directory.name.split("-")
            groups[failure, label].append(read_run(directory))
    rows = ["| failure | router | runs | turns | failed turns | taken out after s | used again after s | p95 s of answered turns during the failure |",
            "|---|---|---:|---:|---:|---|---|---:|"]
    show = lambda values: ", ".join("never" if v is None else f"{v:.0f}" for v in values)  # noqa: E731
    for (failure, label), runs in groups.items():
        answered = [t["seconds"] for r in runs for t in r["hit"] if t not in r["failed"]]
        p95 = percentile(answered, 95)
        rows.append(
            f"| {failure} | {label} | {len(runs)} | {sum(len(r['turns']) for r in runs)} | {sum(len(r['failed']) for r in runs)} "
            f"| {show([r['out_after'] for r in runs])} | {show([r['back_after'] for r in runs])} | {'–' if p95 is None else f'{p95:.1f}'} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
