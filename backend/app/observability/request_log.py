"""Structured JSON logs: one line per HTTP request, plus failures.

Question text is never logged: it can contain personal academic details.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from uuid import uuid4


REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
logger = logging.getLogger("illiniguide.request")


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


def log_failure(where: str, exc: BaseException) -> None:
    """Say why a request was degraded or refused.

    Only the first line of the message: SQLAlchemy appends the statement and
    its parameters after it.
    """
    message = str(exc).partition("\n")[0][:300]
    logger.warning(
        json.dumps({"failure": where, "error": type(exc).__name__, "message": message})
    )
