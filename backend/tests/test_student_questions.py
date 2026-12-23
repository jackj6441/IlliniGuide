"""Questions asked on the live site, answered from the real corpus.

Each case failed or answered something else in the first round of using the
deployed site. The whole pipeline runs, with the site's sentence model when it
is present and hashes otherwise.
"""

from __future__ import annotations

import asyncio
import os

import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response
from app.services.rag.embeddings import MockEmbeddingClient, OnnxBackend, set_default_embedding_client
from app.services.rag.retriever import RetrievedChunk, has_catalog_signal
from app.services.tools.router import plan_tools
from scripts.build_serverless_db import build

MODEL_DIR = os.environ.get("TEST_ONNX_DIR") or os.path.join(os.path.dirname(__file__), "../../infra/aws/build/model")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    return create_db_engine(f"sqlite:///{path}")


@pytest.fixture
def ask(engine, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "evidence_only")
    has_model = os.path.exists(os.path.join(MODEL_DIR, "model.onnx"))
    set_default_embedding_client(OnnxBackend(MODEL_DIR) if has_model else MockEmbeddingClient())
    yield lambda text, **kw: asyncio.run(
        build_chat_response(ChatRequest(message=text, **kw), Session(engine))
    )
    set_default_embedding_client(None)


@pytest.mark.skipif(not os.path.exists(os.path.join(MODEL_DIR, "model.onnx")), reason="needs the sentence model")
@pytest.mark.parametrize(
    ("question", "expected", "unwanted"),
    [
        ("hi", ["Hi!", "ECE 391"], ["won't guess"]),
        ("thanks!", ["You're welcome"], ["won't guess"]),
        ("what can you do?", ["I can help you", "for example"], ["won't guess"]),
        ("我想学操作系统", ["用英文回答", "**CS 423"], []),
        ("How many credits is ECE 408?", ["**ECE 408**: 4 hours"], ["paradigms"]),
        ("who teaches CS 225", ["doesn't say who teaches"], ["Data abstractions"]),
        ("Does ECE 411 count as a tech elective?", ["can't tell whether something counts", "advising office"], []),
        ("What is the workload of ECE 391?", ["no workload data"], []),
        ("when is CS 425 offered", ["spring (", "2026", "not the schedule"], []),
        ("What do I need before CS 446?", ["**CS 446** needs CS 225 and"], []),
        ("is ECE 428 the same as CS 425?", ["are the same class"], []),
        ("is CS 440 the same as CS 446?", ["they are different courses"], []),
        ("Is ECE 210 a prerequisite for ECE 310?", ["**ECE 310** requires **ECE 210**"], []),
        ("Do I need ECE 313 for CS 446?", ["Not strictly", "CS 361"], []),
        ("Can I take ECE 484 without ECE 210?", ["**ECE 210** is not a prerequisite of **ECE 484**", "**ECE 484** needs"], []),
        ("What courses does ECE 220 unlock?", ["**ECE 385", "**ECE 391"], ["Which direction"]),
        ("what is CS 225 a prerequisite for?", ["**CS 374"], ["requires all of"]),
        ("Does CS 357 have a final exam?", ["don't have syllabus details"], ["floating-point"]),
        ("difference between cs 440 and 446", ["**CS 440", "**CS 446"], []),
        ("I've taken ECE 391, ECE 408 and CS 225, what's next for AI infrastructure?",
         ["AI infrastructure", "**CS 420"], ["**ECE 408: Applied"]),
        ("im a freshman what cs class should i start with", ["Start with **CS 124**"], ["- **CS 225"]),
        ("Can I take ECE 411 with only ECE 220?", ["**ECE 411**"], ["**ECE 220** requires"]),
        ("I got a C in ECE 210, should I take ECE 310?", ["**ECE 310"], ["**ECE 210:"]),
        ("CS225", ["Average GPA"], []),
        ("Tell me more about it", ["Which course"], []),
        ("prerequsites for ece391", ["ECE 220 or CS 233", "Confirm with"], ["Average GPA"]),
        ("Which is harder, ECE 391 or CS 341?", ["**ECE 391** looks harder"], []),
    ],
)
def test_the_asked_fact_comes_first(ask, question, expected, unwanted):
    answer = ask(question).answer
    for text in expected:
        assert text in answer
    for text in unwanted:
        assert text not in answer


def test_easiest_courses_are_filtered_and_sorted(ask):
    response = ask("What are the easiest 400 level ECE classes?")
    lines = [line for line in response.answer.splitlines() if line.startswith("- **")]
    gpas = [float(line.split("average GPA ")[1][:4]) for line in lines]
    assert len(lines) == 5 and gpas == sorted(gpas, reverse=True)
    assert all(line.startswith("- **ECE 4") for line in lines)
    assert "Special Topics" not in response.answer
    assert len({c.course_id for c in response.citations}) == 5


def test_next_courses_are_ones_the_student_just_unlocked(ask):
    answer = ask("I finished CS 124, CS 128, CS 173. What can I take next?").answer
    assert "**CS 225: Data Structures**" in answer
    assert "CS 341" not in answer  # needs CS 225 first


def test_next_courses_use_the_saved_list_too(ask):
    answer = ask("what should I take next?", completed_courses=["CS 225", "CS 173"]).answer
    assert "**CS 233" in answer and "you'd have the prerequisites" in answer
    assert "Which direction" in ask("what should I take next?").answer


@pytest.mark.parametrize(
    ("question", "arguments"),
    [
        ("hardest CS classes", {"order": "gpa_low", "subject": "CS", "level": None}),
        ("ECE 400-level courses", {"order": "enrollment", "subject": "ECE", "level": 400}),
        ("easy 300 level security classes", {"order": "gpa_high", "level": 300, "direction": "security"}),
        ("I finished CS 124. Any easy courses?", {"subject": None, "completed_courses": ["CS 124"]}),
    ],
)
def test_list_questions_become_filters(question, arguments):
    [call] = plan_tools(question).tool_calls
    assert call.tool_name == "list_courses"
    assert arguments.items() <= call.arguments.items()


def test_a_question_about_one_course_is_never_a_list():
    assert plan_tools("Is ECE 391 easy?").intent == "course_qa"
    assert plan_tools("easy to understand intro to ECE 391").course_ids == ["ECE 391"]


def test_plural_topic_words_match_the_catalog():
    chunk = RetrievedChunk("CS 426", "", "", "overview", "CS 426 — Compiler Construction", 0.5)
    assert has_catalog_signal("classes about compilers", [chunk])
    assert not has_catalog_signal("classes about dogs", [chunk])


def test_which_one_compares_the_last_two_courses(ask):
    history = ["What is ECE 391 about?", "what about CS 341?"]
    answer = ask("which one is easier?", history=history).answer
    assert "**CS 341** looks easier" in answer
    # With one course in the conversation there is nothing to compare.
    assert plan_tools("which one is easier?", history=history[:1]).intent != "comparison"


def test_which_of_those_keeps_the_direction(ask):
    history = ["Which courses are good for security?"]
    answer = ask("which of those is the easiest?", history=history).answer
    assert "for Security & privacy with the highest average GPA" in answer


def test_easy_courses_after_a_record_are_ones_they_can_take(ask):
    answer = ask("something with a high gpa", history=["I've taken ECE 220 and CS 225"]).answer
    assert "highest-GPA" in answer and "you have the listed prerequisites" in answer
    assert "Orientation" not in answer
