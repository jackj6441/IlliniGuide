import json
from pathlib import Path

from router.policy import prefix_hashes, prompt_text
from scripts.agent_bench import tagged
from scripts.router_sim import simulate
from scripts.trace_shape import expand, load, shape
from scripts.vllm_sim import Settings

SYSTEM = {"role": "system", "content": "Secret instructions “ü”\n" * 60}
TOOLS = [{"type": "function", "function": {"name": "get_course", "description": "é" * 700}}]


def call(messages, **extra):
    size = len(prompt_text({"messages": messages, **extra}))
    return {"request": {"messages": messages, **extra}, "before_s": 0.1, "prompt_tokens": size // 4, "completion_tokens": 40}


def recorded():
    sessions = []
    for n in range(6):
        ask = {"role": "user", "content": f"Question {n} about private matters " * 20}
        first = [SYSTEM, ask | {"content": ask["content"] + "Material: " + "x" * 900}]
        used = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "get_course", "arguments": f'{{"id": {n}}}'}}]}
        result = {"role": "tool", "tool_call_id": "1", "content": "A result\n" * 90}
        sessions.append({"id": f"s{n}", "turns": [
            [call(first, tools=TOOLS, tool_choice="required"), call([*first, used, result], tools=TOOLS, tool_choice="auto")],
            [call([SYSTEM, ask, {"role": "assistant", "content": "An answer. " * 30}, {"role": "user", "content": "And then?"}], tools=TOOLS)],
        ]})
    return sessions


def bodies(trace):
    return [c["request"] | {"messages": tagged(c["request"]["messages"], "tag")} for s in trace for t in s["turns"] for c in t]


def test_the_shape_has_no_text():
    text = json.dumps(shape(recorded()))
    for secret in ("Secret", "private", "Question", "get_course", "Material", "s0"):
        assert secret not in text


def test_the_same_prompts_begin_the_same_way():
    old, new = bodies(recorded()), bodies(expand(json.loads(json.dumps(shape(recorded())))))
    assert [len(prompt_text(b)) for b in old] == [len(prompt_text(b)) for b in new]
    for size in (64, 512):
        before, after = ([prefix_hashes(b, size) for b in side] for side in (old, new))
        for i in range(len(old)):
            for j in range(i):
                same = [sum(a == b for a, b in zip(side[i], side[j], strict=False)) for side in (before, after)]
                assert same[0] == same[1]


def test_the_simulation_gives_the_same_result():
    runs = [simulate(t, "prefix", 2, 0.4, 120, 0, Settings(kv_tokens=12000)) for t in (recorded(), expand(shape(recorded())))]
    assert runs[0] == runs[1]
    assert runs[0]["turns"] > 10


def test_the_published_shape_can_be_replayed():
    trace = load(Path(__file__).parents[2] / "artifacts/agent_serving/trace_shape.json")
    assert sum(len(s["turns"]) for s in trace) == 126
    hits = {policy: simulate(trace, policy, 4, 0.8, 120, 200, Settings())["hit"] for policy in ("prefix", "least_loaded")}
    assert hits["prefix"] > hits["least_loaded"] + 3
