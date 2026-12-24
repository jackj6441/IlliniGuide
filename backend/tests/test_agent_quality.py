import gzip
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


def test_a_change_in_required_calls_is_separated_from_auto_and_stops_an_upgrade(tmp_path, monkeypatch, capsys) -> None:
    trace = [{"turns": [[{"request": {"messages": [], "tool_choice": choice}} for choice in ("required", "auto")]]}]
    with gzip.open(tmp_path / "trace.json.gz", "wt") as fh:
        json.dump(trace, fh)
    files = {}
    for run, tool in (("old", "a"), ("new", "b")):
        files[run] = tmp_path / f"{run}.jsonl"
        files[run].write_text("".join(json.dumps(a) + "\n" for a in ({"tools": [[tool, {}]], "text": ""}, {"tools": [], "text": "x"})))
    command = ["agent_quality", "compare", str(files["old"]), str(files["new"]), "--trace", str(tmp_path / "trace.json.gz"), "--min-same-tool", "95"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit, match="not the same decisions"):
        main()
    rows = [line.split(" | ") for line in capsys.readouterr().out.splitlines()]
    required, auto = (next(r for r in rows if r[0].endswith(f", {name}")) for name in ("required", "auto"))
    assert required[4] == "0.0" and auto[7] == "100.0"

    monkeypatch.setattr("sys.argv", [*command[:3], str(files["old"]), *command[4:]])
    main()


@pytest.mark.parametrize("reference, candidate, passes", [
    ([{"error": "timeout"}], [{"tools": [["a", {}]], "text": ""}], False),
    ([{"tools": [], "text": "x"}], [{"tools": [], "text": "x"}], False),  # nothing that shows a decision
    ([{"tools": [["a", {}]], "text": ""}], [{"tools": [["a", {}]], "text": ""}], True),
])
def test_the_gate_does_not_pass_without_evidence(tmp_path, monkeypatch, reference, candidate, passes) -> None:
    for name, answers in (("reference", reference), ("candidate", candidate)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    monkeypatch.setattr("sys.argv", ["agent_quality", "compare", str(tmp_path / "reference.jsonl"), str(tmp_path / "candidate.jsonl"), "--min-same-tool", "95"])
    if passes:
        main()
    else:
        with pytest.raises(SystemExit):
            main()
