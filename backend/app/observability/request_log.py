"""Structured JSON logs: one line per HTTP request, plus failures.

Question text is never logged: it can contain personal academic details.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable
from contextvars import ContextVar
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:  # the LLM client logs too, and must not pull in the whole app
    from app.services.tools.trace import ToolCallTrace


REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
logger = logging.getLogger("illiniguide.request")
# Follows a request into the services and the vLLM call, so one id finds all of
# its lines in the logs of the gateway, the router and the engine.
current_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def configure_logging() -> None:
    if logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def request_id_from(header: str | None) -> str:
    """Reuse the proxy's id when it is well-formed; never log raw input."""
    if header and _SAFE_REQUEST_ID.fullmatch(header):
        return header
    return uuid4().hex


def log_request(
    *, request_id: str, method: str, route: str, status: int, duration_s: float
) -> None:
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": method,
                "route": route,
                "status": status,
                "duration_ms": round(duration_s * 1000, 1),
            }
        )
    )


def log_agent_turn(*, calls: Iterable[ToolCallTrace], outcome: str, duration_s: float) -> None:
    """Where one agent turn spent its time: model calls, tools, the rest."""
    steps = [
        {"step": c.tool_name, "ms": c.latency_ms, "status": c.status}
        | {k: v for k, v in (c.result_summary or {}).items() if k in ("prompt_tokens", "completion_tokens")}
        for c in calls
    ]
    llm_ms = sum(s["ms"] for s in steps if s["step"] == "llm_chat")
    tool_ms = sum(s["ms"] for s in steps if s["step"] != "llm_chat")
    logger.info(json.dumps({
        "request_id": current_request_id.get(), "agent_turn": outcome,
        "duration_ms": round(duration_s * 1000, 1), "llm_ms": llm_ms, "tool_ms": tool_ms, "steps": steps,
    }))


def log_failure(where: str, exc: BaseException) -> None:
    """Say why a request was degraded or refused.

    Only the first line of the message: SQLAlchemy appends the statement and
    its parameters after it.
    """
    message = str(exc).partition("\n")[0][:300]
    logger.warning(
        json.dumps({"request_id": current_request_id.get(), "failure": where, "error": type(exc).__name__, "message": message})
    )
