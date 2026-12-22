"""Load a versioned corpus snapshot into PostgreSQL.

The load replaces the whole corpus in one transaction, so readers see either
the old corpus or the new one, never a mix. A PostgreSQL advisory lock makes
it safe for several replicas to run it at the same time: one loads, the rest
wait and then find the work already done.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, text
from sqlalchemy.orm import Session

from app.db.models import CorpusState, Course, CourseChunk, GPAStat
from app.ingestion.career_tags import tags_by_course
from app.ingestion.embed_chunks import ingest_course_embeddings
from app.services.rag.embeddings import EmbeddingClient


SUPPORTED_SCHEMA_VERSION = 1
# Bump when tags or chunking change, so an unchanged file is still reloaded.
LOADER_VERSION = 1
_ADVISORY_LOCK_KEY = 4_110_391


@dataclass(frozen=True)
class CorpusSnapshot:
    sha256: str
    catalog_term: str
    gpa_source_url: str
    courses: list[dict[str, Any]]
    gpa: list[dict[str, Any]]


@dataclass(frozen=True)
class LoadResult:
    loaded: bool
    course_count: int
    chunk_count: int


def read_snapshot(path: Path) -> CorpusSnapshot:
    raw = path.read_bytes()
    payload = json.loads(raw)
    version = payload.get("schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(f"Unsupported corpus schema_version: {version!r}")
    if not payload["courses"]:
        raise ValueError("Corpus snapshot contains no courses")
    digest = hashlib.sha256(raw + f"|loader={LOADER_VERSION}".encode()).hexdigest()
    return CorpusSnapshot(
        sha256=digest,
        catalog_term=payload["catalog_term"],
        gpa_source_url=payload["sources"]["gpa"],
        courses=payload["courses"],
        gpa=payload["gpa"],
    )


def load_snapshot(
    session: Session,
    snapshot: CorpusSnapshot,
    embedding_client: EmbeddingClient,
    *,
    force: bool = False,
) -> LoadResult:
    """Make the database hold exactly ``snapshot``; no-op when it already does."""
    if session.get_bind().dialect.name == "postgresql":
        # Released automatically when this transaction ends.
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _ADVISORY_LOCK_KEY})

    state = session.get(CorpusState, 1)
    if state is not None and not force and _is_current(state, snapshot, embedding_client):
        result = LoadResult(False, state.course_count, state.chunk_count)
        session.rollback()
        return result

    session.execute(delete(CourseChunk))
    session.execute(delete(GPAStat))
    session.execute(delete(Course))
    _insert_rows(session, snapshot)
    session.flush()

    report = ingest_course_embeddings(session, embedding_client, commit=False)
    session.merge(
        CorpusState(
            id=1,
            snapshot_sha256=snapshot.sha256,
            catalog_term=snapshot.catalog_term,
            embedding_backend=embedding_client.backend_name,
            embedding_model=embedding_client.model_name,
            course_count=len(snapshot.courses),
            chunk_count=report.chunks_written,
        )
    )
    session.commit()
    return LoadResult(True, len(snapshot.courses), report.chunks_written)


def _is_current(
    state: CorpusState, snapshot: CorpusSnapshot, embedding_client: EmbeddingClient
) -> bool:
    # Vectors from another model are not comparable with new query vectors.
    return (
        state.snapshot_sha256 == snapshot.sha256
        and state.embedding_backend == embedding_client.backend_name
        and state.embedding_model == embedding_client.model_name
    )


def _insert_rows(session: Session, snapshot: CorpusSnapshot) -> None:
    tags = tags_by_course()
    session.add_all(
        Course(**course, career_tags=tags.get(course["course_id"])) for course in snapshot.courses
    )
    session.add_all(
        GPAStat(
            course_id=row["course_id"],
            term=row["term"],
            average_gpa=row["average_gpa"],
            grade_distribution={"num_students": row["num_students"]},
            source_url=snapshot.gpa_source_url,
        )
        for row in snapshot.gpa
    )
