"""The single-process deployment: static files, rate limits, SQLite corpus."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db.models import Course, CourseChunk
from app.db.session import create_db_engine
from app.main import create_app
from app.services.rag.embeddings import MockEmbeddingClient
from app.services.rag.pgvector_retriever import semantic_search
from app.services.rate_limit import RateLimiter
from scripts.build_serverless_db import build


@pytest.fixture
def web(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<title>app</title>")
    (tmp_path / "assets" / "a-123.js").write_text("x" * 5000)
    monkeypatch.setenv("FRONTEND_DIST", str(tmp_path))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    return TestClient(create_app())


def test_page_and_deep_links_return_the_app_with_security_headers(web):
    for path in ("/", "/compare", "/anything/else"):
        response = web.get(path)
        assert response.status_code == 200 and "<title>app" in response.text
        assert "default-src 'self'" in response.headers["content-security-policy"]
        assert response.headers["cache-control"] == "no-cache"


def test_assets_are_compressed_and_cached_for_a_long_time(web):
    response = web.get("/assets/a-123.js")
    assert response.headers["content-encoding"] == "gzip"
    assert "immutable" in response.headers["cache-control"]
    assert web.get("/assets/missing.js").status_code == 404


def test_internal_endpoints_are_not_public(web):
    for path in ("/metrics", "/docs", "/openapi.json"):
        assert "<title>app" in web.get(path).text
    assert web.get("/api/nope").status_code == 404


def test_missing_frontend_build_fails_at_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("FRONTEND_DIST", str(tmp_path))
    with pytest.raises(RuntimeError, match="index.html"):
        create_app()


def test_api_is_limited_per_client_and_a_forged_address_does_not_help(web):
    def hit(forwarded):
        return web.get("/api/nope", headers={"x-forwarded-for": forwarded})

    statuses = [hit(f"9.9.9.{i}, 1.1.1.1").status_code for i in range(25)]
    assert statuses[:20] == [404] * 20
    assert statuses[-1] == 429
    assert int(hit("1.1.1.1").headers["retry-after"]) >= 1
    assert hit("2.2.2.2").status_code == 404  # someone else is unaffected
    assert web.get("/").status_code == 200  # pages are not limited


def test_on_lambda_only_the_address_seen_by_aws_counts(web, monkeypatch):
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "site")

    def hit(source_ip, i):
        headers = {
            "x-forwarded-for": f"9.9.9.{i}",
            "x-amzn-request-context": json.dumps({"http": {"sourceIp": source_ip}}),
        }
        return web.get("/api/nope", headers=headers).status_code

    assert [hit("1.1.1.1", i) for i in range(25)][-1] == 429
    assert hit("2.2.2.2", 0) == 404


def test_bucket_refills_and_forgets_old_clients():
    now = [0.0]
    limiter = RateLimiter(per_minute=60, burst=2, max_clients=2, clock=lambda: now[0])
    assert [limiter.retry_after("a") for _ in range(3)] == [0.0, 0.0, 1.0]
    now[0] = 1.0
    assert limiter.retry_after("a") == 0.0
    limiter.retry_after("b"), limiter.retry_after("c")
    assert len(limiter._buckets) == 2
    with pytest.raises(ValueError):
        RateLimiter(per_minute=0, burst=1)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "corpus.sqlite"
    result = build(path, MockEmbeddingClient())
    return path, result


def test_sqlite_corpus_is_complete_and_works_read_only(corpus):
    path, result = corpus
    engine = create_db_engine(f"sqlite:///file:{path}?mode=ro&immutable=1&uri=true")
    with Session(engine) as session:
        assert session.query(Course).count() == result.course_count == 366
        chunk = session.query(CourseChunk).first()
        assert len(chunk.embedding) == 384 and isinstance(chunk.metadata_, dict)

        query = session.query(CourseChunk).filter_by(course_id="ECE 391").first()
        hits = semantic_search(session, query.chunk_text, MockEmbeddingClient(), top_k=3)
        assert hits[0].score == pytest.approx(1, abs=1e-4)
        assert hits == sorted(hits, key=lambda hit: -hit.score)

        only = semantic_search(
            session, "operating systems", MockEmbeddingClient(), course_ids=["CS 341"], top_k=50
        )
        assert {hit.course_id for hit in only} == {"CS 341"}
        nothing = semantic_search(session, "x", MockEmbeddingClient(), course_ids=["CS 9999"])
        assert nothing == []
