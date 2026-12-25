"""Is a new serving configuration safe to roll out? One verdict, one exit code.

``agent_quality compare`` says whether decisions are *different*. Different is not
worse, so on its own it rejects good upgrades. This gate adds what decides:

1. KV cache: the new server must hold nearly as many tokens as the old one.
2. Errors: no failed call, on the traffic or on the labelled questions.
3. Decisions: the same tools as before on recorded traffic, or, if they changed,
   not worse on labelled questions. A change without labels fails. "Right" means the
   right tool, and for a search also the filters the student asked for.
4. Speed (optional): ``agent_bench`` replays with the same load. The median turn, the
   turns that failed, and the turns answered in time: the median alone passed a
   version that lost half of its turns.

    python -m scripts.upgrade_gate \
        --old-facts old/server_facts.txt --new-facts new/server_facts.txt \
        --old-answers old/answers.jsonl --new-answers new/answers.jsonl \
        --cases evaluation/tool_call_cases.v1.json \
        --old-labelled old/required.jsonl --new-labelled new/required.jsonl \
        --old-replay old/summary.json --new-replay new/summary.json

The facts files hold vLLM's startup line "GPU KV cache size: N tokens", and the line
"Compiling a graph ..." if the server compiled during that start. With 60
labelled questions the gate sees a large loss of quality, not one of a few percent.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.agent_quality import Answer, compare
from scripts.tool_call_eval import Case, search_in, wrong_filters


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def kv_tokens(facts: str) -> int:
    """The smallest KV cache in the log: several replicas may differ."""
    found = re.findall(r"KV cache size: ([\d,]+) tokens", facts)
    if not found:
        raise ValueError('no "GPU KV cache size: N tokens" line')
    return min(int(n.replace(",", "")) for n in found)


def compiled_at_start(facts: str) -> bool:
    """Such a start may understate the KV cache: 0.35.0 counts the compiler's memory too."""
    return "Compiling a graph" in facts


def check_kv(old: int, new: int, min_pct: float, old_compiled: bool = False, new_compiled: bool = False) -> Check:
    pct = 100 * new / old
    detail = f"{old:,} -> {new:,} tokens ({pct:.0f}%, at least {min_pct:g}% wanted)"
    if pct < min_pct and new_compiled:
        detail += "; the new server compiled during this start, which can lower the number: compare with a restart"
    if pct >= min_pct and old_compiled:
        detail += "; the old server compiled during its start, so its number may be too low: compare with a restart"
    return Check("KV cache", pct >= min_pct, detail)


def labelled_change(cases: list[Case], old: list[Answer], new: list[Answer]) -> tuple[int, int]:
    """(questions only the old server got right, questions only the new one did)."""
    if not len(cases) == len(old) == len(new):
        raise ValueError("one answer per case is needed")

    def right(case: Case, answer: Answer) -> bool:
        tools = answer.get("tools") or []
        if not tools or tools[0][0] not in case["tools"]:
            return False
        search = search_in(case, answer)
        return search is None or not wrong_filters(case["args"], search)

    pairs = [(right(c, o), right(c, n)) for c, o, n in zip(cases, old, new, strict=True)]
    return sum(o and not n for o, n in pairs), sum(n and not o for o, n in pairs)


def check_decisions(
    old: list[Answer], new: list[Answer], min_same: float, labelled: tuple[int, int] | None, max_net_loss: int
) -> list[Check]:
    result = compare(old, new)
    broken = sum("error" in a for a in old) + sum("error" in a for a in new)
    checks = [Check("errors", broken == 0, f"{broken} failed calls in the two runs")]
    same = result["same_tool_pct"]
    if same is None:
        return [*checks, Check("decisions", False, "no tool call to compare")]
    detail = f"same tool in {same}% of {result['tool_calls']} calls, with the same arguments in {result['same_arguments_pct']}%"
    if labelled is None:
        if same < min_same:
            detail += "; changed, and no labelled questions to judge it"
        return [*checks, Check("decisions", same >= min_same, detail)]
    lost, gained = labelled
    not_worse = lost - gained <= max_net_loss
    detail += f"; labelled questions: {lost} lost, {gained} gained"
    if same < min_same and not_worse:
        detail += "; CHANGED, NOT WORSE: read the differences before the rollout"
    return [*checks, Check("decisions", not_worse, detail)]


def check_text(old: list[Answer], new: list[Answer], min_similarity: float) -> Check:
    """A server that writes garbage can still call the right tools."""
    result = compare(old, new)
    if not result["texts"]:
        return Check("text", True, "no written answer to compare")
    empty = [sum(not a.get("tools") and not a.get("text") for a in answers) for answers in (old, new)]
    similar = result["text_similarity"]
    return Check(
        "text", similar >= min_similarity and empty[1] <= empty[0],
        f"similarity {similar} over {result['texts']} written answers (at least {min_similarity:g} wanted), empty answers {empty[0]} -> {empty[1]}",
    )


def check_labelled_errors(old: list[Answer], new: list[Answer]) -> Check:
    # Two runs that fail everywhere lose nothing against each other.
    broken = sum("error" in a for a in old) + sum("error" in a for a in new)
    return Check("errors, labelled", broken == 0, f"{broken} failed calls in the two labelled runs")


# What two replays must share, and the value from before the setting was recorded.
SAME = {"slo_s": None, "duration_s": None, "ramp_s": None, "think_s": None, "seed": None, "policy": None, "timeout_s": 600, "natural_length": False}


def check_replays(old: dict[str, Any], new: dict[str, Any], max_slower: float, max_lost: float) -> list[Check]:
    """Failed turns are not in the times, so times alone would reward dropping slow turns."""
    if not old["levels"] or [(lv["session_rate"], lv["repeat"]) for lv in old["levels"]] != [(lv["session_rate"], lv["repeat"]) for lv in new["levels"]]:
        raise ValueError("the two replays ran different loads")
    settings = [{"trace_sha": run.get("trace_sha")} | {name: run.get("config", {}).get(name, usual) for name, usual in SAME.items()} for run in (old, new)]
    if differ := [name for name in settings[0] if settings[0][name] != settings[1][name]]:
        raise ValueError(f"the two replays are not comparable, they differ in: {', '.join(differ)}")
    failed = [sum(lv["errors"] for lv in run["levels"]) for run in (old, new)]
    checks = [Check("errors, replay", failed[1] <= failed[0], f"{failed[0]} -> {failed[1]} failed turns")]
    worst, most_lost, notes, times = 0.0, 0.0, [], []
    for rate in dict.fromkeys(lv["session_rate"] for lv in old["levels"]):
        before, after = ([lv for lv in run["levels"] if lv["session_rate"] == rate] for run in (old, new))
        medians = [[lv["turn_s"]["p50"] for lv in run] for run in (before, after)]
        if None in medians[0] or None in medians[1]:
            return [*checks, Check("speed", False, f"no finished turn at {rate:g} sessions/s")]
        in_time = [100 * sum(lv["slo_attainment"] or 0 for lv in run) / len(run) for run in (before, after)]
        worst = max(worst, 100 * (sum(medians[1]) / sum(medians[0]) - 1))
        most_lost = max(most_lost, in_time[0] - in_time[1])
        times.append(f"{sum(medians[0]) / len(before):.1f} -> {sum(medians[1]) / len(after):.1f} s at {rate:g} sessions/s")
        notes.append(f"{in_time[0]:.0f} -> {in_time[1]:.0f}% at {rate:g} sessions/s")
    return [
        *checks,
        Check("speed", worst <= max_slower, f"median turn {', '.join(times)} (at most {max_slower:g}% slower wanted)"),
        Check("in time", most_lost <= max_lost, f"turns within the objective {', '.join(notes)} (at most {max_lost:g} points fewer wanted)"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("old-facts", "new-facts", "old-answers", "new-answers"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("cases", "old-labelled", "new-labelled", "old-replay", "new-replay"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--min-kv", type=float, default=90, metavar="PCT")
    parser.add_argument("--min-same-tool", type=float, default=95, metavar="PCT")
    parser.add_argument("--min-text-similarity", type=float, default=0.9, metavar="RATIO", help="0.35.0 against 0.19.1: 0.98")
    parser.add_argument("--max-slower", type=float, default=10, metavar="PCT")
    parser.add_argument("--max-lost-in-time", type=float, default=5, metavar="POINTS")
    parser.add_argument("--max-net-loss", type=int, default=1, help="labelled questions that may get worse, net")
    args = parser.parse_args()
    labels = (args.cases, args.old_labelled, args.new_labelled)
    if any(labels) and not all(labels):
        parser.error("--cases, --old-labelled and --new-labelled belong together")
    if bool(args.old_replay) != bool(args.new_replay):
        parser.error("--old-replay and --new-replay belong together")

    def read(path: Path) -> list[Any]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    labelled = labelled_change(json.loads(args.cases.read_text()), read(args.old_labelled), read(args.new_labelled)) if args.cases else None
    old_facts, new_facts = args.old_facts.read_text(), args.new_facts.read_text()
    checks = [
        check_kv(kv_tokens(old_facts), kv_tokens(new_facts), args.min_kv, compiled_at_start(old_facts), compiled_at_start(new_facts)),
        *check_decisions(read(args.old_answers), read(args.new_answers), args.min_same_tool, labelled, args.max_net_loss),
        check_text(read(args.old_answers), read(args.new_answers), args.min_text_similarity),
    ]
    if args.cases:
        checks.append(check_labelled_errors(read(args.old_labelled), read(args.new_labelled)))
    if args.old_replay:
        checks += check_replays(json.loads(args.old_replay.read_text()), json.loads(args.new_replay.read_text()), args.max_slower, args.max_lost_in_time)
    else:
        print("note  speed: not checked, no replays given")
    for check in checks:
        print(f"{'pass' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    if not all(check.passed for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
