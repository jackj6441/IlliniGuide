"""Write the corpus and its embeddings to one read-only SQLite file.

    EMBEDDING_BACKEND=onnx EMBEDDING_ONNX_DIR=... \\
        python -m scripts.build_serverless_db --output corpus.sqlite
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.init_db import init_database
from app.db.session import create_db_engine
from app.ingestion.corpus_snapshot import LoadResult, load_snapshot, read_snapshot
from app.services.rag.embeddings import EmbeddingClient, get_embedding_client
from scripts.bootstrap import DEFAULT_SNAPSHOT


def build(output: Path, client: EmbeddingClient, snapshot_path: Path = DEFAULT_SNAPSHOT) -> LoadResult:
    output.unlink(missing_ok=True)
    engine = create_db_engine(f"sqlite:///{output}")
    init_database(engine)
    with Session(engine) as session:
        result = load_snapshot(session, read_snapshot(snapshot_path), client)
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text("VACUUM"))
    engine.dispose()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.output, get_embedding_client())
    size_mb = args.output.stat().st_size / 1e6
    print(f"{result.course_count} courses, {result.chunk_count} chunks, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
