"""Is a new serving configuration safe to roll out? One verdict, one exit code.

``agent_quality compare`` says whether decisions are *different*. Different is not
worse, so on its own it rejects good upgrades. This gate adds what decides:

1. KV cache: the new server must hold nearly as many tokens as the old one.
2. Errors: no failed call, on the traffic or on the labelled questions.
3. Decisions: the same tools as before on recorded traffic, or, if they changed,
   not worse on labelled questions. A change without labels fails.
4. Speed (optional): the median turn of ``agent_bench`` replays with the same load.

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
from scripts.tool_call_eval import Case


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
        return bool(tools) and tools[0][0] in case["tools"]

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
    detail = f"same tool in {same}% of {result['tool_calls']} calls"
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


def check_labelled_errors(old: list[Answer], new: list[Answer]) -> Check:
    # Two runs that fail everywhere lose nothing against each other.
    broken = sum("error" in a for a in old) + sum("error" in a for a in new)
    return Check("errors, labelled", broken == 0, f"{broken} failed calls in the two labelled runs")


def check_speed(old: dict[str, Any], new: dict[str, Any], max_slower: float) -> Check:
    if not old["levels"] or [(lv["session_rate"], lv["repeat"]) for lv in old["levels"]] != [(lv["session_rate"], lv["repeat"]) for lv in new["levels"]]:
        raise ValueError("the two replays ran different loads")
    worst, notes = 0.0, []
    for rate in dict.fromkeys(lv["session_rate"] for lv in old["levels"]):
        before, after = ([lv["turn_s"]["p50"] for lv in run["levels"] if lv["session_rate"] == rate] for run in (old, new))
        if None in before or None in after:
            return Check("speed", False, f"no finished turn at {rate:g} sessions/s")
        ratio = sum(after) / sum(before)
        worst = max(worst, 100 * (ratio - 1))
        notes.append(f"{sum(before) / len(before):.1f} -> {sum(after) / len(after):.1f} s at {rate:g} sessions/s")
    return Check("speed", worst <= max_slower, f"median turn {', '.join(notes)} (at most {max_slower:g}% slower wanted)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("old-facts", "new-facts", "old-answers", "new-answers"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("cases", "old-labelled", "new-labelled", "old-replay", "new-replay"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--min-kv", type=float, default=90, metavar="PCT")
    parser.add_argument("--min-same-tool", type=float, default=95, metavar="PCT")
    parser.add_argument("--max-slower", type=float, default=10, metavar="PCT")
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
    ]
    if args.cases:
        checks.append(check_labelled_errors(read(args.old_labelled), read(args.new_labelled)))
    if args.old_replay:
        checks.append(check_speed(json.loads(args.old_replay.read_text()), json.loads(args.new_replay.read_text()), args.max_slower))
    for check in checks:
        print(f"{'pass' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    if not all(check.passed for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
