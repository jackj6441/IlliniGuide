"""Prepare a database for serving: schema, corpus, and embeddings.

    python -m scripts.bootstrap

Safe to run on every deployment and from several replicas at once. When the
database already holds this snapshot it exits in well under a second.

WARNING: the snapshot replaces the courses, gpa_stats and course_chunks
tables. Rows added there by other ingestion scripts are removed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sqlalchemy.exc import OperationalError

from app.db.init_db import init_database
from app.db.session import SessionLocal
from app.ingestion.corpus_snapshot import load_snapshot, read_snapshot
from app.services.rag.embeddings import get_embedding_client


DEFAULT_SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "corpus.v1.json"


def wait_for_database(timeout_s: float, *, sleep=time.sleep, clock=time.monotonic) -> None:
    """Create the schema, retrying while PostgreSQL is still starting."""
    deadline = clock() + timeout_s
    while True:
        try:
            init_database()
            return
        except OperationalError:
            if clock() >= deadline:
                raise
            sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the schema and load the corpus.")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--force", action="store_true", help="Reload even if already current.")
    parser.add_argument("--db-timeout", type=float, default=60.0)
    args = parser.parse_args()

    started_at = time.monotonic()
    snapshot = read_snapshot(args.snapshot)
    wait_for_database(args.db_timeout)
    client = get_embedding_client()
    with SessionLocal() as session:
        result = load_snapshot(session, snapshot, client, force=args.force)

    action = "Loaded" if result.loaded else "Already current:"
    print(
        f"{action} {result.course_count} courses / {result.chunk_count} chunks "
        f"({snapshot.catalog_term}, {client.backend_name}:{client.model_name}) "
        f"in {time.monotonic() - started_at:.1f}s"
    )


if __name__ == "__main__":
    main()
