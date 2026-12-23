"""Behaviour that only a real PostgreSQL + pgvector can prove.

    TEST_DATABASE_URL=postgresql+psycopg://user:pw@localhost:5432/postgres pytest

Every test runs in its own throwaway database, created and dropped here; the
database named in the URL is only used to issue CREATE/DROP DATABASE.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.db.init_db import init_database
from app.db.models import CorpusState, Course, CourseChunk, GPAStat
from app.db.session import get_db_session
from app.ingestion.corpus_snapshot import CorpusSnapshot, load_snapshot
from app.main import create_app
from app.services.rag.embeddings import MockEmbeddingClient


ADMIN_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="TEST_DATABASE_URL is not set")


@pytest.fixture
def engine():
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    name = f"it_{uuid4().hex}"
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    engine = create_engine(make_url(ADMIN_URL).set(database=name), pool_size=10)
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


def _course(course_id: str, **fields) -> dict:
    department, number = course_id.split()
    return {
        "course_id": course_id,
        "department": department,
        "course_number": number,
        "title": f"{course_id} title",
        "description": "Systems programming.",
        "prerequisites": "ECE 220.",
        "credit_hours": "4 hours",
        "source_url": f"https://example.edu/{number}",
        **fields,
    }


def _snapshot(sha: str = "a", ids: tuple[str, ...] = ("ECE 391", "ECE 408")) -> CorpusSnapshot:
    return CorpusSnapshot(
        sha256=sha,
        catalog_term="Fall 2026",
        gpa_source_url="https://example.edu/gpa",
        courses=[_course(course_id) for course_id in ids],
        gpa=[
            {"course_id": ids[0], "term": "2025-fa", "average_gpa": 3.0, "num_students": 300},
            {"course_id": ids[0], "term": "2025-sp", "average_gpa": 4.0, "num_students": 100},
        ],
    )


def _bootstrap(engine, snapshot: CorpusSnapshot, client=None):
    init_database(engine)
    with sessionmaker(engine)() as session:
        return load_snapshot(session, snapshot, client or MockEmbeddingClient())


def test_concurrent_bootstrap_of_an_empty_database_loads_once(engine) -> None:
    """Regression: replicas starting together collided on CREATE EXTENSION."""
    replicas = 4
    barrier = Barrier(replicas)

    def replica(_index: int):
        barrier.wait()
        return _bootstrap(engine, _snapshot())

    with ThreadPoolExecutor(replicas) as pool:
        results = list(pool.map(replica, range(replicas)))

    assert sorted(result.loaded for result in results) == [False, False, False, True]
    with sessionmaker(engine)() as session:
        assert session.scalar(select(func.count()).select_from(Course)) == 2


def test_new_snapshot_replaces_the_old_corpus_completely(engine) -> None:
    _bootstrap(engine, _snapshot("a"))

    result = _bootstrap(engine, _snapshot("b", ids=("CS 225",)))

    assert result.loaded
    with sessionmaker(engine)() as session:
        assert session.scalars(select(Course.course_id)).all() == ["CS 225"]
        assert set(session.scalars(select(CourseChunk.course_id))) == {"CS 225"}
        assert set(session.scalars(select(GPAStat.course_id))) == {"CS 225"}
        assert session.get(CorpusState, 1).snapshot_sha256 == "b"


def test_failed_load_leaves_the_old_corpus_in_place(engine) -> None:
    class BrokenEmbeddings(MockEmbeddingClient):
        def embed(self, texts):
            raise RuntimeError("model crashed")

    _bootstrap(engine, _snapshot("a"))

    with pytest.raises(RuntimeError, match="model crashed"):
        _bootstrap(engine, _snapshot("b", ids=("CS 225",)), BrokenEmbeddings())

    with sessionmaker(engine)() as session:
        assert set(session.scalars(select(Course.course_id))) == {"ECE 391", "ECE 408"}
        assert session.get(CorpusState, 1).snapshot_sha256 == "a"


def test_api_answers_from_a_bootstrapped_database(engine, monkeypatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "evidence_only")
    monkeypatch.setenv("EMBEDDING_BACKEND", "mock")
    _bootstrap(engine, _snapshot())
    session_factory = sessionmaker(engine)

    def session():
        with session_factory() as db_session:
            yield db_session

    app = create_app()
    app.dependency_overrides[get_db_session] = session
    client = TestClient(app)

    assert client.get("/ready").json()["status"] == "ready"

    gpa = client.post("/api/chat", json={"message": "What is the average GPA of ECE 391?"}).json()
    assert "3.25" in gpa["answer"]  # weighted by students, not 3.50
    assert "UIUC GPA Dataset" in {c["source_name"] for c in gpa["citations"]}

    prereq = client.post(
        "/api/chat", json={"message": "Can I take ECE 391?", "completed_courses": ["ECE 220"]}
    ).json()
    assert "Yes, you have the listed prerequisites" in prereq["answer"]

    unknown = client.post("/api/chat", json={"message": "What is ECE 999?"}).json()
    assert "can't find **ECE 999**" in unknown["answer"]
    assert unknown["citations"] == []


def test_missing_schema_is_not_ready(engine) -> None:
    app = create_app()

    def session():
        with sessionmaker(engine)() as db_session:
            yield db_session

    app.dependency_overrides[get_db_session] = session

    assert TestClient(app).get("/ready").status_code == 503
