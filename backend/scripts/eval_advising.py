"""Run the frozen advising questions against a running API.

    python -m scripts.eval_advising --base-url http://localhost:8001 --output out.json

Needs debug traces (any non-production server), because intent and readiness
are checked on the structured result rather than guessed from the wording.
Exits non-zero if any case fails.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import httpx


CASES = Path(__file__).resolve().parents[1] / "evaluation" / "advising_cases.v1.json"


def failures(case: dict, body: dict) -> list[str]:
    """Everything wrong with one answer; empty means the case passed."""
    problems: list[str] = []
    trace = body.get("debug_trace") or {}
    if "intent" in case and trace.get("intent") != case["intent"]:
        problems.append(f"intent {trace.get('intent')!r}, expected {case['intent']!r}")
    if "readiness" in case:
        observed = [
            (call.get("result_summary") or {}).get("readiness")
            for call in trace.get("tool_calls", [])
            if (call.get("result_summary") or {}).get("readiness") is not None
        ]
        if observed != [case["readiness"]]:
            problems.append(f"readiness {observed}, expected {case['readiness']!r}")
    answer = body["answer"]
    problems += [f"answer lacks {text!r}" for text in case.get("answer_has", []) if text not in answer]
    problems += [f"answer contains {text!r}" for text in case.get("answer_lacks", []) if text in answer]
    cited = {citation["course_id"] for citation in body["citations"]}
    if not set(case.get("cites", [])) <= cited:
        problems.append(f"cites {sorted(cited)}, expected {case['cites']}")
    if case.get("cites_nothing") and cited:
        problems.append(f"cites {sorted(cited)}, expected none")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8001")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    case_set = json.loads(CASES.read_text(encoding="utf-8"))
    results = []
    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        for case in case_set["cases"]:
            response = client.post(
                "/api/chat",
                json={"message": case["message"], "completed_courses": case["completed"], "debug": True},
            )
            response.raise_for_status()
            body = response.json()
            if body.get("debug_trace") is None:
                parser.error("this server does not return debug traces (production mode?)")
            problems = failures(case, body)
            results.append(
                {"id": case["id"], "passed": not problems, "problems": problems,
                 "answer_mode": body["answer_mode"], "answer": body["answer"]}
            )
            if problems:
                print(f"FAIL {case['id']}: {'; '.join(problems)}\n     {body['answer'][:200]!r}")

    passed = sum(item["passed"] for item in results)
    report = {
        "case_set_id": case_set["case_set_id"],
        "passed": passed,
        "total": len(results),
        "answer_modes": dict(Counter(item["answer_mode"] for item in results)),
        "results": results,
    }
    print(f"{passed}/{len(results)} passed; answer modes: {report['answer_modes']}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
