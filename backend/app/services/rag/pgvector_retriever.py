"""Semantic top-k retrieval over `course_chunks`, via pgvector or SQLite.

Uses pgvector's cosine distance operator (`<=>`) with the HNSW index created
in D3. Embeddings are unit-normalized at embed time, so cosine distance falls
in [0, 1] for related content and `similarity = 1 - distance` is directly
interpretable as a confidence score for the D5 threshold fallback.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CourseChunk
from app.db.sqlite_vectors import nearest_chunk_ids
from app.services.rag.embeddings import EmbeddingClient
from app.services.rag.normalize import extract_course_ids
from app.services.rag.retriever import (
    RetrievedChunk,
    has_catalog_signal,
    search_course_docs_from_db,
)


LOW_CONFIDENCE_THRESHOLD = 0.35


def semantic_search(
    session: Session,
    query: str,
    embedding_client: EmbeddingClient,
    *,
    course_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Return the top-k chunks most similar to `query`, or [] if out of scope.

    Passing `course_ids` restricts retrieval to a fixed set — used by the
    compare/prereq tools where the query already knows which courses matter.
    """
    candidates = _nearest_chunks(
        session, query, embedding_client, course_ids=course_ids, top_k=top_k
    )
    return candidates if _in_scope(query, candidates, course_ids) else []


def _nearest_chunks(
    session: Session,
    query: str,
    embedding_client: EmbeddingClient,
    *,
    course_ids: list[str] | None,
    top_k: int,
) -> list[RetrievedChunk]:
    if top_k <= 0:
        return []

    query_vec = embedding_client.embed([query])[0]

    if session.get_bind().dialect.name == "sqlite":
        nearest = nearest_chunk_ids(
            session.get_bind(), query_vec, course_ids=course_ids, top_k=top_k
        )
        return [_row_to_chunk(session.get(CourseChunk, id_), dist) for id_, dist in nearest]

    # Chunks with a NULL embedding (never ingested) are filtered so pgvector's
    # distance operator never sees a NULL operand.
    distance = CourseChunk.embedding.cosine_distance(query_vec)
    statement = (
        select(CourseChunk, distance.label("distance"))
        .where(CourseChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(top_k)
    )
    if course_ids:
        statement = statement.where(CourseChunk.course_id.in_(course_ids))

    return [_row_to_chunk(chunk, dist) for chunk, dist in session.execute(statement).all()]


def _in_scope(query: str, chunks: list[RetrievedChunk], course_ids: list[str] | None) -> bool:
    if course_ids or extract_course_ids(query):
        return True
    return has_catalog_signal(query, chunks)


def _row_to_chunk(chunk: CourseChunk, distance: float) -> RetrievedChunk:
    similarity = max(0.0, min(1.0, 1.0 - float(distance)))
    return RetrievedChunk(
        course_id=chunk.course_id or "",
        source_name=chunk.source_name,
        source_url=chunk.source_url or "",
        section_type=chunk.section_type or "",
        chunk_text=chunk.chunk_text,
        score=round(similarity, 4),
    )


def hybrid_search(
    session: Session,
    query: str,
    embedding_client: EmbeddingClient,
    *,
    course_ids: list[str] | None = None,
    top_k: int = 5,
) -> tuple[list[RetrievedChunk], list[str]]:
    """Semantic-first retrieval with a keyword safety net.

    Behaviour:
    - Embedded chunks exist and the question is in scope: return them, with an
      explicit "low confidence" note below ``LOW_CONFIDENCE_THRESHOLD`` so the
      LLM knows not to over-index on the evidence.
    - Embedded chunks exist but the question is out of scope: return nothing.
      That is a decision, not a failure, so the keyword path must not run and
      overrule it with incidental word matches.
    - No embedded chunks at all (ingestion has not run): use the keyword
      retriever so a development database still works.
    """
    candidates = _nearest_chunks(
        session, query, embedding_client, course_ids=course_ids, top_k=top_k
    )
    if not candidates:
        keyword = search_course_docs_from_db(
            session, query, course_ids=course_ids, top_k=top_k
        )
        return keyword, []
    if not _in_scope(query, candidates, course_ids):
        return [], []

    notes: list[str] = []
    top_score = candidates[0].score
    if top_score < LOW_CONFIDENCE_THRESHOLD:
        notes.append(
            f"Retrieval confidence low (top similarity={top_score:.2f}). "
            "Response may not be well-grounded in course data."
        )
    return candidates, notes


__all__ = ["semantic_search", "hybrid_search", "LOW_CONFIDENCE_THRESHOLD"]
