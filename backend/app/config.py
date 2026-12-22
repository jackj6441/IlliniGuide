"""Runtime configuration checks.

Development defaults (mock LLM, hash embeddings, the sample password) keep
``git clone && pytest`` working. The same defaults in production would serve
fake answers without any error, so ``APP_ENV=production`` refuses to start
with them instead.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from app.services.llm.client import (
    BACKEND_EVIDENCE_ONLY,
    BACKEND_VLLM_REMOTE,
)
from app.services.rag.embeddings import BACKEND_ONNX, BACKEND_SENTENCE_TRANSFORMER


PRODUCTION = "production"
_DEV_DB_CREDENTIALS = "illiniguideserve:illiniguideserve@"


class ConfigurationError(RuntimeError):
    """The process must not serve traffic with this configuration."""


def is_production(env: Mapping[str, str] = os.environ) -> bool:
    return env.get("APP_ENV", "local").strip().lower() == PRODUCTION


def debug_trace_allowed(env: Mapping[str, str] = os.environ) -> bool:
    """Debug traces expose scores and raw prompts' evidence; off in production."""
    default = "false" if is_production(env) else "true"
    return env.get("ALLOW_DEBUG_TRACE", default).strip().lower() in {"1", "true", "yes"}


def production_problems(env: Mapping[str, str]) -> list[str]:
    problems: list[str] = []
    backend = env.get("LLM_BACKEND", "mock").strip().lower()
    if backend not in {BACKEND_VLLM_REMOTE, BACKEND_EVIDENCE_ONLY}:
        problems.append(
            f"LLM_BACKEND={backend!r} is not a production backend; "
            f"use {BACKEND_VLLM_REMOTE!r} or {BACKEND_EVIDENCE_ONLY!r}."
        )
    if backend == BACKEND_VLLM_REMOTE:
        for name in ("VLLM_BASE_URL", "MODEL_NAME"):
            if not env.get(name):
                problems.append(f"{name} is required when LLM_BACKEND={BACKEND_VLLM_REMOTE}.")
        if not env.get("CHAT_MAX_INFLIGHT"):
            problems.append(
                "CHAT_MAX_INFLIGHT is required with vLLM: an unbounded gateway lets one "
                "burst degrade every user's latency."
            )
    real_embeddings = (BACKEND_SENTENCE_TRANSFORMER, BACKEND_ONNX)
    if env.get("EMBEDDING_BACKEND", "mock").strip().lower() not in real_embeddings:
        problems.append(f"EMBEDDING_BACKEND must be one of {real_embeddings}.")
    database_url = env.get("DATABASE_URL", "")
    if not database_url:
        problems.append("DATABASE_URL is required.")
    elif _DEV_DB_CREDENTIALS in database_url:
        problems.append("DATABASE_URL still uses the development password.")
    return problems


def validate_runtime_config(env: Mapping[str, str] = os.environ) -> None:
    if not is_production(env):
        return
    problems = production_problems(env)
    if problems:
        raise ConfigurationError("Refusing to start in production:\n- " + "\n- ".join(problems))
