"""The LLM sorts the courses; the schema keeps it to the ones that were mentioned."""

import asyncio
import json
import re

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import understand
from app.services.agent.elsewhere import EQUIVALENT, subjects_named
from app.services.agent.course_history import course_status, courses_taken, schema_for
from app.services.llm.schemas import ChatMessage
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.rag.embeddings import MockEmbeddingClient
from app.services.tools.trace import ToolTraceCollector
from scripts.build_serverless_db import build
from scripts.course_history_eval import fixed_layout, score
from scripts.json_layout_trace import spellings


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("history") / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    with Session(create_db_engine(f"sqlite:///{path}")) as session:
        return load_catalog(session)


class Model:
    model_name = "scripted"

    def __init__(self, reply):
        self.reply, self.sent = reply, []

    async def chat(self, messages, tools, **options):
        self.sent.append((messages, options))
        if isinstance(self.reply, Exception):
            raise self.reply
        return ChatMessage(self.reply)


def ask(model, courses=("CS 340", "CS 341")):
    trace = ToolTraceCollector()
    return asyncio.run(course_status(model, "took 340 over 341", courses, trace)), trace


def test_every_mentioned_course_gets_a_status():
    model = Model('{"CS 340": "completed", "CS 341": "not_taken"}')
    status, trace = ask(model)
    assert status == {"CS 340": "completed", "CS 341": "not_taken"} and trace.tool_names() == ["llm_course_history"]
    messages, options = model.sent[0]
    assert options["json_schema"] == schema_for(["CS 340", "CS 341"]) and options["temperature"] == 0
    assert "took 340 over 341" in messages[1]["content"]


def test_no_course_needs_no_model():
    model = Model("unused")
    assert ask(model, ())[0] == {} and not model.sent


@pytest.mark.parametrize("reply", [
    "CS 340 is completed", '{"CS 340": "completed"}', '{"CS 340": "completed", "CS 341": "maybe"}',
    '{"CS 340": "completed", "CS 341": "not_taken", "CS 999": "completed"}', "[]", TimeoutError(),
])
def test_an_unusable_reply_falls_back_to_the_rules(reply):
    assert ask(Model(reply))[0] is None


def test_the_server_gets_the_schema():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"CS 340": "completed"}'}}]})

    client = VLLMRemoteClient("http://vllm", "m", transport=httpx.MockTransport(handler))
    status = asyncio.run(course_status(client, "took 340", ["CS 340"], ToolTraceCollector()))
    assert status == {"CS 340": "completed"}
    assert sent[0]["response_format"]["json_schema"]["schema"]["required"] == ["CS 340"] and "tools" not in sent[0]


def test_score_counts_messages_and_courses():
    cases = [{"done": ["CS 1"], "not_done": ["CS 2"]}, {"done": ["CS 1", "CS 3"], "not_done": ["CS 2"]}]
    assert score(cases, [{"CS 1"}, {"CS 1", "CS 2"}]) == {
        "messages": 2, "right": 1, "missed": 1, "of_done": 3, "wrongly_done": 1, "of_not_done": 2,
    }


def test_the_short_form_names_courses_by_number():
    model = Model("1c 2n")
    status = asyncio.run(course_status(model, "took 340 over 341", ["CS 340", "CS 341"], ToolTraceCollector(), short=True))
    assert status == {"CS 340": "completed", "CS 341": "not_taken"} and model.sent[0][1]["regex"] == "1[ctn] 2[ctn]"
    assert asyncio.run(course_status(Model("1c"), "x", ["CS 340", "CS 341"], ToolTraceCollector(), short=True)) is None


def test_the_service_asks_only_about_courses_the_student_did_not_enter(catalog):
    messages = ["i took 225 last sem", "is 374 hard"]
    turn = understand(messages[1], ["CS 124"], messages[:1], ConversationContext(), catalog)
    model = Model('{"CS 225": "completed", "CS 374": "not_taken"}')
    taken = asyncio.run(courses_taken(model, turn, messages, ["CS 124"], ToolTraceCollector()))
    assert taken == {"CS 225": True, "CS 374": False}
    assert asyncio.run(courses_taken(model, turn, messages, ["CS 225", "CS 374"], ToolTraceCollector())) is None and len(model.sent) == 1


def test_what_the_llm_read_replaces_the_rules_but_not_the_entered_list(catalog):
    def read(message, taken, entered=()):
        return understand(message, list(entered), [], ConversationContext(), catalog, taken)

    # The rules take the first as completed, and miss the second.
    assert read("i took CS 225, what about CS 374", {"CS 225": False, "CS 374": False}).done == []
    turn = read("CS 225 is behind me, how about CS 374", {"CS 225": True, "CS 374": False})
    assert turn.done == ["CS 225"] and turn.named == ["CS 374"]
    # A question about a course that is being taken keeps its subject.
    assert read("is CS 225 hard", {"CS 225": True}).named == ["CS 225"]
    assert read("is CS 225 hard", {"CS 225": False}, ["CS 225"]).done == ["CS 225"]


def test_the_verdict_of_the_service_uses_what_the_llm_read(catalog, tmp_path, monkeypatch):
    """The rules miss "behind me"; without it the student would be told to take CS 225 first."""
    path = tmp_path / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    monkeypatch.setenv("LLM_TOOLS", "true")

    def answer(reads):
        class Service(Model):
            backend_name = "vllm_remote"

            async def chat(self, messages, tools, **options):
                if not options.get("json_schema"):
                    raise TimeoutError  # the engine's own answer is shown
                return ChatMessage(json.dumps(reads))

        with Session(create_db_engine(f"sqlite:///{path}")) as session:
            request = ChatRequest(message="CS 225 is behind me, can I take CS 411?")
            return asyncio.run(build_chat_response(request, session, Service(""))).answer

    assert "CS 225" in answer({"CS 225": "not_taken", "CS 411": "not_taken"}).split("CS 411", 1)[1]
    assert answer({"CS 225": "completed", "CS 411": "not_taken"}).startswith("Yes")


@pytest.mark.parametrize(("said", "found"), [
    ("In my home university I completed Signals and Systems, DSP, Probability Theory and lin alg", ["Signals and Systems", "Digital Signal Processing", "Probability"]),
    ("我本科在国内学过算法设计与分析", ["Algorithms"]),
    ("which machine learning courses are good?", []),  # nothing about having studied
    ("I took CS 225", []),
])
def test_subjects_are_looked_for_only_next_to_words_about_having_studied(said, found):
    assert [name for name in subjects_named(said) if name != "Linear Algebra"] == found


@pytest.mark.parametrize("said, found", [
    ("done w/ DSA at my old uni", {"Data Structures", "Algorithms"}),
    ("comp arch was my fav class, os i failed", {"Computer Architecture", "Operating Systems"}),
    ("did prob & lin alg as dual enrollment", {"Probability", "Linear Algebra"}),
    ("I passed EM fields and feedback control", {"Electromagnetics", "Control Systems"}),
    ("自控原理和电路都学过了", {"Control Systems", "Circuits"}),
    ("I took both physics courses (mechanics and E&M)", set()),
    ("I took deep neural networks", set()),
    ("I will probably take it", set()),
])
def test_what_students_call_a_subject(said, found):
    assert set(subjects_named(said)) == found


def test_the_equivalents_exist_in_the_catalog(catalog):
    assert all(catalog.get(item) for item in EQUIVALENT.values() if item.startswith(("ECE", "CS")))


def test_a_subject_is_asked_about_with_the_courses(catalog):
    messages = ["I finished DSP and probability at my old school, and CS 225 here. machine learning next?"]
    turn = understand(messages[0], [], [], ConversationContext(), catalog)
    model = Model('{"CS 225": "completed", "Digital Signal Processing": "completed", "Probability": "completed", "Machine Learning": "not_taken"}')
    taken = asyncio.run(courses_taken(model, turn, messages, [], ToolTraceCollector()))
    assert taken["Digital Signal Processing"] and not taken["Machine Learning"]
    assert "Some entries are subjects" in model.sent[0][0][0]["content"]
    # ECE 313 is in the student's list: the subject says nothing new.
    model.reply = '{"CS 225": "completed", "Digital Signal Processing": "completed", "Machine Learning": "not_taken"}'
    assert "Probability" not in asyncio.run(courses_taken(model, turn, messages, ["ECE 313"], ToolTraceCollector()))


def test_a_subject_from_another_school_opens_courses_and_is_called_an_assumption(catalog, tmp_path, monkeypatch):
    path = tmp_path / "corpus.sqlite"
    build(path, MockEmbeddingClient())
    monkeypatch.setenv("LLM_TOOLS", "true")
    monkeypatch.setenv("LLM_TOOLS_ALL", "true")
    seen = []

    class Service(Model):
        backend_name = "vllm_remote"

        async def chat(self, messages, tools, **options):
            if schema := options.get("json_schema"):
                return ChatMessage(json.dumps({key: "completed" for key in schema["properties"] if key != "ECE 551"} | {"ECE 551": "not_taken"}))
            seen.append(messages)
            return ChatMessage("Yes. **ECE 551** is open to you, if the department accepts your earlier classes.")

    with Session(create_db_engine(f"sqlite:///{path}")) as session:
        request = ChatRequest(message="I completed digital signal processing and probability at my home university. Can I take ECE 551?")
        reply = asyncio.run(build_chat_response(request, session, Service("")))
    notes = seen[0][-1]["content"]
    assert "Digital Signal Processing = ECE 310" in notes and "department decides" in notes and "you have the listed prerequisites" in notes
    assert reply.answer.startswith("Yes") and request.completed_courses == []


@pytest.mark.parametrize("layout, form", [("compact", {"separators": (",", ":")}), ("spaced", {}), ("lines", {"indent": 2})])
def test_a_fixed_layout_is_the_same_json(layout, form):
    answer = json.dumps({"CS 225": "completed", "C++ (x)": "not_taken"}, **form)
    assert re.fullmatch(fixed_layout(schema_for(["CS 225", "C++ (x)"]), layout), answer)


def test_spellings_start_at_the_token_that_closes_the_course_name():
    # The same compact JSON in two splits: only the second decides the status with the quote.
    tokens = ['{"', "CS", " 225", '":"', "not", "_taken", '","', "CS", " 233", '":', '"c', "om", "pleted", '"}']
    assert spellings(tokens, ["CS 225", "CS 233", "CS 374"]) == {
        "CS 225": ('":"', "not", "_taken"), "CS 233": ('":', '"c', "om"),
    }
