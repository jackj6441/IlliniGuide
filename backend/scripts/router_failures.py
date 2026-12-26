"""Summarise scripts/router_failures.sh: python -m scripts.router_failures OUT_DIR

One row per failure and router version, summed over the seeds. A turn is hit when
it was running, or arrived, in the WINDOW_S after the failure. The window is the
same for both versions: one that ends when the router uses the replica again
would favour a router that never notices. A failed turn never ends. The official
router does not say which replicas it uses, so its two columns show a "?".
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.vllm_bench import percentile

WINDOW_S = 80  # a hang lasts 60 s, a restart about 75 s
TARGET_S = 15
BROKEN = "http://localhost:8000"


def seconds_out(health: list[tuple[float, list[str]]], failed_at: float) -> tuple[float | None, float | None]:
    """When the router stopped using the broken replica and when it used it again, after the failure."""
    out = next((t for t, up in health if t >= failed_at and BROKEN not in up), None)
    back = next((t for t, up in health if out is not None and t > out and BROKEN in up), None)
    return (None if out is None else out - failed_at, None if back is None else back - failed_at)


def read_run(directory: Path) -> dict[str, Any]:
    events = {name: float(at) for at, name in (line.split(maxsplit=1) for line in (directory / "events.log").read_text().splitlines())}
    health = []
    for line in (directory / "health.log").read_text().splitlines():
        at, _, body = line.partition(" ")
        if body.startswith("{") and "up" in (state := json.loads(body)):  # empty while the router restarts
            health.append((float(at), state["up"]))
    with gzip.open(directory / "turns.jsonl.gz", "rt") as fh:
        turns = [json.loads(line) for line in fh]
    out, back = seconds_out(health, events["fail"])
    # The replay's own clock starts 2 to 3 s after "start". A turn that fails with its
    # replica ends just before "begin" for that reason, and must not be missed.
    begin = events["fail"] - events["start"]
    failed = [t for t in turns if any(c["error"] for c in t["calls"])]
    hit = [
        float("inf") if t in failed else t["seconds"]
        for t in turns if t in failed or (t["arrived_s"] + t["seconds"] >= begin and t["arrived_s"] < begin + WINDOW_S)
    ]
    return {"known": bool(health), "out_after": out, "back_after": back, "turns": turns, "failed": failed, "hit": hit}


def report(root: Path) -> str:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for directory in sorted(root.iterdir()):
        if (directory / "turns.jsonl.gz").exists():
            failure, label, _ = directory.name.split("-")
            groups[failure, label].append(read_run(directory))
    rows = [f"| failure | router | runs | turns | failed turns, by run | taken out after s | used again after s | turns hit | hit: p50 s | hit: p95 s | hit: <= {TARGET_S} s % |",
            "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|"]

    def show(runs: list[dict[str, Any]], key: str) -> str:
        return ", ".join("?" if not r["known"] else "never" if r[key] is None else f"{r[key]:.0f}" for r in runs)

    for (failure, label), runs in groups.items():
        hit = [seconds for r in runs for seconds in r["hit"]]
        p50, p95 = percentile(hit, 50), percentile(hit, 95)
        in_time = 100 * sum(seconds <= TARGET_S for seconds in hit) / max(1, len(hit))
        rows.append(
            f"| {failure} | {label} | {len(runs)} | {sum(len(r['turns']) for r in runs)} | {', '.join(str(len(r['failed'])) for r in runs)} "
            f"| {show(runs, 'out_after')} | {show(runs, 'back_after')} | {len(hit)} | {p50 or 0:.1f} | {p95 or 0:.1f} | {in_time:.0f} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
