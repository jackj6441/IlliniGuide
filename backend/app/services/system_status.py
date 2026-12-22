"""Readiness and public metadata."""

from __future__ import annotations

import logging
import os

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import debug_trace_allowed
from app.db.models import CorpusState
from app.schemas import DirectionOption, MetaResponse, ReadinessResponse
from app.services.rag.embeddings import get_default_embedding_client
from app.services.tools.directions import DIRECTIONS


logger = logging.getLogger(__name__)


def check_readiness(session: Session) -> ReadinessResponse:
    """Check what a correct answer needs: a corpus embedded by our own model.

    The LLM is deliberately only reported, not required. Without it we still
    give evidence-only answers, and failing readiness on every replica at once
    would turn a partial outage into a full one.
    """
    checks = {"llm_backend": os.getenv("LLM_BACKEND", "mock")}
    try:
        state = session.get(CorpusState, 1)
    except SQLAlchemyError as exc:
        # Includes "table does not exist": bootstrap has not run yet.
        logger.warning("readiness: database check failed: %s", type(exc).__name__)
        checks["database"] = "unavailable or not bootstrapped"
        return ReadinessResponse(status="not_ready", checks=checks)

    checks["database"] = "ok"
    if state is None:
        checks["corpus"] = "not loaded; run scripts.bootstrap"
        return ReadinessResponse(status="not_ready", checks=checks)

    client = get_default_embedding_client()
    if (state.embedding_backend, state.embedding_model) != (
        client.backend_name,
        client.model_name,
    ):
        checks["corpus"] = "embedded with a different model"
        return ReadinessResponse(status="not_ready", checks=checks)
    checks["corpus"] = "ok"
    return ReadinessResponse(status="ready", checks=checks)


def build_meta(session: Session) -> MetaResponse:
    state = session.get(CorpusState, 1)
    return MetaResponse(
        catalog_term=state.catalog_term if state else None,
        course_count=state.course_count if state else 0,
        directions=[DirectionOption(key=item.key, label=item.label) for item in DIRECTIONS],
        debug_available=debug_trace_allowed(),
    )
