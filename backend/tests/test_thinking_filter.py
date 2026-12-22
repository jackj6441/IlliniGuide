import json

import httpx
import pytest

from app.services.llm.schemas import LLMMessage
from app.services.llm.thinking_filter import ThinkingFilter, strip_thinking
from app.services.llm.vllm_backend import VLLMRemoteClient


def _stream(chunks: list[str]) -> str:
    thinking = ThinkingFilter()
    return "".join(thinking.feed(chunk) for chunk in chunks) + thinking.finish()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ECE 391 is a systems course.", "ECE 391 is a systems course."),
        ("<think>\nhmm\n</think>\n\nECE 391", "ECE 391"),
        ("<think>\n\n</think>\n\nECE 391", "ECE 391"),
        ("\n<think>a</think>b", "b"),
        ("<think>cut off by max_tokens", ""),
        ("Use <think> tags", "Use <think> tags"),
        ("<thin", "<thin"),
        ("<b>bold</b>", "<b>bold</b>"),
        ("", ""),
    ],
)
def test_same_result_whole_and_one_character_at_a_time(text: str, expected: str) -> None:
    assert strip_thinking(text) == expected
    assert _stream(list(text)) == expected


def test_normal_text_is_not_delayed() -> None:
    thinking = ThinkingFilter()

    assert thinking.feed("ECE") == "ECE"
    assert thinking.feed(" 391") == " 391"


async def _payload_and_answer(backend_name: str) -> tuple[dict, str]:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        message = {"role": "assistant", "content": "<think>secret</think>\n\nanswer"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    client = VLLMRemoteClient(
        base_url="http://test",
        model_name="m",
        backend_name=backend_name,
        transport=httpx.MockTransport(handler),
    )
    response = await client.generate([LLMMessage(role="user", content="hi")])
    return seen, response.content


@pytest.mark.anyio
async def test_vllm_is_asked_not_to_think_and_output_is_filtered() -> None:
    payload, answer = await _payload_and_answer("vllm_remote")

    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert answer == "answer"


@pytest.mark.anyio
async def test_vllm_extension_is_not_sent_to_other_apis() -> None:
    payload, _ = await _payload_and_answer("external_debug")

    assert "chat_template_kwargs" not in payload
