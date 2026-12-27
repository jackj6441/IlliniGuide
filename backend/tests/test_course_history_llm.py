"""The LLM sorts the courses; the schema keeps it to the ones that were mentioned."""

import asyncio
import json

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.session import create_db_engine
from app.schemas import ChatRequest
from app.services.advising_service import build_chat_response
from app.services.advisor.catalog import load_catalog
from app.services.advisor.context import ConversationContext
from app.services.advisor.language import understand
from app.services.agent.course_history import course_status, courses_taken, schema_for
from app.services.llm.schemas import ChatMessage
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.rag.embeddings import MockEmbeddingClient
from app.services.tools.trace import ToolTraceCollector
from scripts.build_serverless_db import build
from scripts.course_history_eval import score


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
