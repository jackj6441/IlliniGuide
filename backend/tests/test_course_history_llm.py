"""The LLM sorts the courses; the schema keeps it to the ones that were mentioned."""

import asyncio
import json

import httpx
import pytest

from app.services.agent.course_history import course_status, schema_for
from app.services.llm.schemas import ChatMessage
from app.services.llm.vllm_backend import VLLMRemoteClient
from app.services.tools.trace import ToolTraceCollector
from scripts.course_history_eval import score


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
