"""Run conversations through the chat service and save every answer.

    python -m scripts.ask_conversations questions.json answers.json [--parallel 8]

Input: [{"id", "completed": [...], "turns": [...]}]. The environment picks the
backend (LLM_BACKEND, LLM_TOOLS, VLLM_BASE_URL, DATABASE_URL), exactly as for
the server. Used to compare the rules engine with the LLM on the same questions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response


async def run_one(
    conversation: dict, engine, slots: asyncio.Semaphore,
    before_turn: Callable[[str, int], None] = lambda conversation_id, turn: None,
) -> dict:
    history: list[str] = []
    answers: list[str] = []
    context = None
    turns = []
    async with slots:
        for number, message in enumerate(conversation["turns"]):
            before_turn(conversation["id"], number)
            request = ChatRequest(
                message=message, completed_courses=conversation.get("completed", []),
                history=history[-6:], answers=answers[-6:], context=context, debug=True,
            )
            response = await build_chat_response(request, Session(engine))
            trace = response.debug_trace
            turns.append({
                "question": message, "answer": response.answer, "mode": response.answer_mode,
                "latency_ms": response.latency_ms, "tools": response.used_tools,
                "calls": [{"tool": c["tool_name"], "args": c["arguments"]} for c in trace.tool_calls] if trace else [],
                "notes": trace.notes if trace else [],
            })
            history.append(message)
            answers.append(response.answer[:4000])
            context = response.context
    return {**{k: v for k, v in conversation.items() if k != "turns"}, "turns": turns}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--every", type=int, default=1, help="use every n-th conversation, for a quick look")
    args = parser.parse_args()
    conversations = json.loads(args.questions.read_text())[:: args.every]
    slots = asyncio.Semaphore(args.parallel)
    engine = create_db_engine()
    done = await asyncio.gather(*(run_one(item, engine, slots) for item in conversations))
    args.output.write_text(json.dumps(done, ensure_ascii=False, indent=1))
    turns = [turn for item in done for turn in item["turns"]]
    waits = sorted(turn["latency_ms"] for turn in turns)
    from_llm = sum(turn["mode"] == "llm" for turn in turns)
    print(f"{len(turns)} turns, {from_llm} written by the LLM, latency p50 {waits[len(waits) // 2]} ms, max {waits[-1]} ms")


if __name__ == "__main__":
    asyncio.run(main())
