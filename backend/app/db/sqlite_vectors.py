"""Vector storage and exact search for the read-only SQLite corpus.

The serverless deployment has no PostgreSQL. Its corpus is ~1,500 vectors, so
an exact scan (one matrix product, well under a millisecond) is simpler than
an index and has perfect recall. With 100x more chunks, use pgvector instead.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from sqlalchemy import Engine, LargeBinary, text
from sqlalchemy.types import TypeDecorator


class Float32Blob(TypeDecorator[list[float]]):
    """A vector as raw little-endian float32 bytes."""

    impl = LargeBinary
    cache_ok = True

    def process_bind_param(self, value: list[float] | None, dialect: Any) -> bytes | None:
        import numpy as np

        return None if value is None else np.asarray(value, dtype="<f4").tobytes()

    def process_result_value(self, value: bytes | None, dialect: Any) -> list[float] | None:
        import numpy as np

        return None if value is None else np.frombuffer(value, dtype="<f4").tolist()


@lru_cache(maxsize=2)
def _load_index(engine: Engine) -> tuple[list[int], list[str], Any]:
    """Every vector, once per process: the file never changes while serving."""
    import numpy as np

    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT id, course_id, embedding FROM course_chunks "
                "WHERE embedding IS NOT NULL ORDER BY id"
            )
        ).all()
    matrix = np.stack([np.frombuffer(row[2], dtype="<f4") for row in rows]) if rows else None
    return [row[0] for row in rows], [row[1] for row in rows], matrix


def nearest_chunk_ids(
    engine: Engine, query: list[float], *, course_ids: list[str] | None, top_k: int
) -> list[tuple[int, float]]:
    """``(chunk id, cosine distance)`` pairs, nearest first.

    Vectors are unit length, so cosine similarity is a dot product.
    """
    import numpy as np

    ids, courses, matrix = _load_index(engine)
    if matrix is None:
        return []
    distances = 1.0 - matrix @ np.asarray(query, dtype="<f4")
    order = np.argsort(distances, kind="stable")
    if course_ids:
        wanted = set(course_ids)
        order = [i for i in order if courses[i] in wanted]
    return [(ids[i], float(distances[i])) for i in order[:top_k]]
