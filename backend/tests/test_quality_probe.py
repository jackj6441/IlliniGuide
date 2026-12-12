import json

import httpx
import pytest

from scripts.quality_probe import asked_course_id, collect, compare


def test_asked_course_id_reads_the_question_line_only() -> None:
    user = "User question: What is ECE 408 about?\n\nRetrieved evidence:\n- [CS 433 · x] ..."
    assert asked_course_id(user) == "ECE 408"
    assert asked_course_id("no question here") is None


def _row(i, answer, cid="ECE 408"):
    return {"index": i, "answer": answer, "course_id": cid}


def test_compare_scores_identical_and_divergent_answers() -> None:
    ref = [_row(0, "ECE 408 teaches CUDA."), _row(1, "ECE 408 covers GPUs.")]
    cand = [_row(0, "ECE 408 teaches CUDA."), _row(1, "It covers parallel stuff.")]
    report = compare(ref, cand)
    assert report["pairs"] == 2
    assert report["exact_match_rate"] == 0.5
    assert 0 < report["min_similarity"] < 1
    assert report["reference_citation_rate"] == 1.0
    assert report["candidate_citation_rate"] == 0.5


def test_compare_requires_overlap() -> None:
    with pytest.raises(ValueError):
        compare([_row(0, "a")], [_row(5, "a")])


@pytest.mark.anyio
async def test_collect_sends_greedy_requests_and_keeps_order() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        body = json.loads(request.content)
        seen.append(body)
        user = body["messages"][1]["content"]
        return httpx.Response(200, json={
            "choices": [{"message": {"content": f"answer to {user[-7:]}"}}],
            "usage": {"completion_tokens": 3},
        })

    prompts = [{"system": "s", "user": f"User question: What is ECE {n}?"} for n in (391, 408)]
    rows = await collect("http://x", prompts, max_tokens=32, concurrency=2,
                         transport=httpx.MockTransport(handler))

    assert [r["course_id"] for r in rows] == ["ECE 391", "ECE 408"]
    assert all(b["temperature"] == 0.0 and b["max_tokens"] == 32 for b in seen)
    assert rows[0]["completion_tokens"] == 3
