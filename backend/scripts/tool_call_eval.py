"""Does the model choose the right tool, with only the filters the student asked for?

The first call of an agent turn decides what the answer can be about. A filter
nobody asked for hides courses without any error, so no log shows it.

    # needs the catalog database; writes one request per case
    python -m scripts.tool_call_eval build evaluation/tool_call_cases.v1.json requests.json.gz
    # needs only a server
    python -m scripts.agent_quality collect requests.json.gz answers.jsonl
    python -m scripts.tool_call_eval score evaluation/tool_call_cases.v1.json old.jsonl new.jsonl

``build`` writes the trace format of ``agent_bench``, so the same collector sends it.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from app.services.agent.toolbox import asked_to_avoid

Case = dict[str, Any]
_LIMITS = {"min_level": 100, "max_level": 500, "min_gpa": 0, "max_gpa": 4}


def drafts_for(cases: list[Case], session: Any) -> list[str]:
    """The rules engine's draft, as the service adds it to every real request.

    Without it the test is too easy: the model made up filters almost only when a
    draft was in the prompt. Chinese questions are not translated first here.
    """
    from app.schemas import ChatRequest
    from app.services.advising_service import _draft
    from app.services.tools.trace import ToolTraceCollector

    texts = []
    for case in cases:
        request = ChatRequest(
            message=case["question"], completed_courses=case["completed"], history=case["history"], answers=case["answers"]
        )
        (_, _, reply), _ = _draft(session, request, ToolTraceCollector())
        texts.append(reply.text)
    return texts


def build(cases: list[Case], catalog: Any, drafts: list[str]) -> list[dict[str, Any]]:
    from app.services.agent.loop import MAX_ANSWER_TOKENS, _opening
    from app.services.agent.toolbox import Toolbox, tool_schemas

    trace = []
    for case, draft in zip(cases, drafts, strict=True):
        box = Toolbox(catalog, case["completed"])
        request = {
            "messages": _opening(box, case["question"], case["history"], case["answers"], draft),
            "tools": tool_schemas(), "tool_choice": "required", "max_tokens": MAX_ANSWER_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        trace.append({"id": case["id"], "turns": [[{"request": request, "before_s": 0.0}]]})
    return trace


def wrong_filters(expected: dict[str, Any], used: dict[str, Any]) -> list[str]:
    """Names of the filters that differ from what the student asked for."""
    wrong = []
    for name, want in expected.items():
        got = used.get(name)
        if name == "avoid":
            got = (got or "").lower()
            good = not got if want == "" else any(word in got for word in want)
        elif name in ("can_take_now", "no_math", "no_projects"):
            good = bool(got) == want
        elif name == "max_level":  # 499 and 400 are the same limit
            good = (got or 500) // 100 == want // 100
        elif name in _LIMITS:
            good = (_LIMITS[name] if got is None else got) == want
        else:
            good = got == want
        if not good:
            wrong.append(name)
    return wrong


def search_in(case: Case, answer: dict[str, Any], guard: bool = True) -> dict[str, Any] | None:
    """The filters of the first search as the application would use them, or None if
    the question needs no search or the model made none."""
    search = next((args for name, args in answer.get("tools") or [] if name == "search_courses"), None)
    if search is None or "search_courses" not in case["tools"]:
        return None
    # The toolbox ignores an "avoid" that nothing in the student's words supports.
    said = "\n".join([*case["history"], case["question"]])
    return search | {"avoid": ""} if guard and not asked_to_avoid(search.get("avoid") or "", said) else search


def score(cases: list[Case], answers: list[dict[str, Any]], guard: bool = True) -> dict[str, Any]:
    if len(cases) != len(answers):
        raise ValueError("one answer per case is needed")
    right_tool = searches = clean = invented = empty_avoid = kept = named_avoid = 0
    by_filter: dict[str, int] = {}
    details = []
    for case, answer in zip(cases, answers, strict=True):
        tools = answer.get("tools") or []
        right_tool += bool(tools) and tools[0][0] in case["tools"]
        if (search := search_in(case, answer, guard)) is None:
            continue
        searches += 1
        wrong = wrong_filters(case["args"], search)
        clean += not wrong
        for name in wrong:
            by_filter[name] = by_filter.get(name, 0) + 1
        if (want := case["args"].get("avoid")) is not None:
            if want == "":
                empty_avoid += 1
                invented += "avoid" in wrong
            else:
                named_avoid += 1
                kept += "avoid" not in wrong
        if wrong:
            details.append({"id": case["id"], "wrong": wrong, "used": search})
    return {
        "cases": len(cases), "errors": sum("error" in a for a in answers), "right_tool": right_tool,
        "searches": searches, "all_filters_right": clean,
        "invented_avoid": f"{invented}/{empty_avoid}", "asked_avoid_kept": f"{kept}/{named_avoid}",
        "wrong_by_filter": by_filter, "output_tokens": sum(a.get("tokens") or 0 for a in answers), "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("cases", type=Path)
    make.add_argument("out", type=Path)
    rate = commands.add_parser("score")
    rate.add_argument("cases", type=Path)
    rate.add_argument("answers", type=Path, nargs="+")
    rate.add_argument("--details", action="store_true")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if args.command == "build":
        from sqlalchemy.orm import Session

        from app.db.session import create_db_engine
        from app.services.advisor.catalog import load_catalog

        with Session(create_db_engine()) as session:
            trace = build(cases, load_catalog(session), drafts_for(cases, session))
        with gzip.open(args.out, "wt") as fh:
            json.dump(trace, fh, ensure_ascii=False)
        print(f"{len(trace)} requests -> {args.out}")
        return
    for path in args.answers:
        answers = [json.loads(line) for line in path.read_text().splitlines()]
        for guard in (False, True):
            result = score(cases, answers, guard)
            details = result.pop("details")
            print(path.stem, "after the toolbox check:" if guard else "as the model wrote it:", json.dumps(result))
        if args.details:
            for row in details:
                print("  ", json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
