import json

import httpx
import pytest

from scripts.agent_quality import collect, compare, main, parse_answer


def _tool(name, arguments):
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_arguments_are_compared_as_values_not_as_text():
    a = parse_answer(_tool("gpa", '{"course": "ECE 408", "year": 2024}'))
    b = parse_answer(_tool("gpa", '{"year":2024,"course":"ECE 408"}'))
    c = parse_answer(_tool("gpa", '{"course": "ECE 411"}'))
    assert compare([a, a], [b, c]) | {"same_tool_pct": 100.0, "same_arguments_pct": 50.0} == compare([a, a], [b, c])


def test_tool_instead_of_text_counts_as_a_different_decision():
    result = compare([parse_answer({"content": "hi"})], [parse_answer(_tool("gpa", "{}"))])
    assert result["same_tool_pct"] == 0 and result["texts"] == 0 and result["same_text_pct"] is None


def test_truncated_arguments_do_not_crash():
    assert parse_answer(_tool("gpa", '{"course": "EC'))["tools"] == [["gpa", {"not json": '{"course": "EC'}]]


def test_different_lengths_are_refused():
    with pytest.raises(ValueError):
        compare([parse_answer({})], [])


@pytest.mark.anyio
async def test_collect_keeps_order_and_reports_errors():
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        body = json.loads(request.content)
        assert body["temperature"] == 0 and body["stream"] is False and body["model"] == "m"
        n = body["messages"][0]["content"]
        return httpx.Response(500) if n == "1" else httpx.Response(200, json={"choices": [{"message": {"content": n}}]})

    calls = [{"request": {"messages": [{"role": "user", "content": str(n)}]}} for n in range(3)]
    answers = await collect([{"id": "a", "turns": [calls]}], "http://x", 2, httpx.MockTransport(handler))
    assert [a.get("text") for a in answers] == ["0", None, "2"]
    assert compare(answers, answers)["errors"] == 1


def test_files_with_the_same_name_in_different_runs_get_their_own_row(tmp_path, monkeypatch, capsys) -> None:
    paths = []
    for run, text in (("old", "a"), ("new", "b")):
        path = tmp_path / run / "answers_1.jsonl"
        path.parent.mkdir()
        path.write_text(json.dumps({"tools": [], "text": text}) + "\n")
        paths.append(str(path))
    monkeypatch.setattr("sys.argv", ["agent_quality", "compare", paths[0], *paths])
    main()
    output = capsys.readouterr().out
    assert "| old/answers_1 |" in output and "| new/answers_1 |" in output
