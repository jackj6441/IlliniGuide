"""Which courses has the student completed, from the way they say it."""

import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import understand
from app.services.rag.embeddings import MockEmbeddingClient
from scripts.build_serverless_db import build

CASES = json.loads((Path(__file__).parents[1] / "evaluation" / "course_history_cases.v1.json").read_text())


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    path = tmp_path_factory.mktemp("history") / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    with Session(create_db_engine(f"sqlite:///{path}")) as session:
        catalog = load_catalog(session)
    return lambda text: catalog.expand(understand(text, [], [], ConversationContext(), catalog).done)


@pytest.mark.parametrize(("text", "done", "not_done"), [
    ("took 340 over 341 bc of scheduling. did i screw myself out of any 400 levels", {"CS 340"}, {"CS 341"}),
    ("got a C+ in 120 and now im kinda terrified of 220. whats actually in it", {"ECE 120"}, {"ECE 220"}),
    ("I took CS 340 instead of CS 341", {"CS 340"}, {"CS 341"}),
    ("just passed ECE 220, scared of ECE 391", {"ECE 220"}, {"ECE 391"}),
    ("I took CS 225 because CS 374 needs it", {"CS 225"}, {"CS 374"}),
    ("passed 110 and 120, 220 is on my schedule for next term", {"ECE 110", "ECE 120"}, {"ECE 220"}),
    ("I took CS 225. My friend took CS 374 and hated it.", {"CS 225"}, {"CS 374"}),
    ("cs124 A, cs128 A-, cs173 B, math 221 done", {"CS 124", "CS 128", "CS 173", "MATH 221"}, set()),
    ("I have CS 124 (fall, A), CS 128 (spring, B+, the MPs took forever), and CS 173", {"CS 124", "CS 128", "CS 173"}, set()),
    ("taking 391 rn. is 411 worse", {"ECE 391"}, {"ECE 411"}),
    ("dropped 233, but i did pass 225. can i take 341", {"CS 225"}, {"CS 233", "CS 341"}),
])
def test_only_the_courses_the_student_completed(completed, text, done, not_done):
    found = completed(text)
    assert done <= found and not not_done & found


@pytest.mark.parametrize(("split", "right", "wrongly_done"), [("dev", 68, 0), ("heldout", 49, 2)])
def test_messages_written_by_others_do_not_get_worse(completed, split, right, wrongly_done):
    """A floor, not a claim: 31 of the 80 held-out messages are still read wrongly."""
    results = [(set(case["done"]) - completed(case["text"]), set(case["not_done"]) & completed(case["text"])) for case in CASES[split]]
    assert sum(not missed and not extra for missed, extra in results) >= right
    assert sum(len(extra) for _, extra in results) <= wrongly_done
