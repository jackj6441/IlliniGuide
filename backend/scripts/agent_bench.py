"""Record the LLM calls of real agent conversations, then replay them as load.

    python -m scripts.agent_bench record questions.json trace.json.gz --parallel 4
    python -m scripts.agent_bench replay trace.json.gz --session-rate 0.1,0.2 --policy turn

Why not ``vllm_bench``: an agent turn is a chain of calls. Each call repeats the
whole conversation plus a little more, and the student waits for the last one.
So the number that matters is the latency of a *turn*, and the server settings
that matter are the ones that keep a conversation's KV cache alive between calls.

Recording runs the real service (router, tools, prompts, grounding check) once.
Replaying sends the same requests in the same order with the same tool time in
between, so every server setting gets identical work. The replay keeps the
recorded assistant messages even if the server now answers differently.

New sessions arrive as a Poisson process. A session waits for an answer, then
"reads" it for an exponential time before its next turn. Each replayed session
starts its first user message with its own tag: system prompt and tool list stay
shared, as in production, but a session never hits the cache of an earlier replay.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import random
import sys
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from scripts.vllm_bench import (
    MetricsSampler,
    ServerSnapshot,
    _dist_ms,
    _git_sha,
    _parse_event,
    detect_model,
    mean_and_ci,
    percentile,
    poisson_arrivals,
)

Trace = list[dict[str, Any]]  # [{"id", "turns": [[{"request", "before_s", ...}]]}]
POLICIES = ("none", "turn")
SHED = "refused: no capacity"


# --------------------------------------------------------------------------
# Record
# --------------------------------------------------------------------------


async def record(questions: Path, parallel: int) -> Trace:
    from app.db.session import create_db_engine
    from app.services.llm.vllm_backend import VLLMRemoteClient
    from scripts.ask_conversations import run_one

    calls: dict[tuple[str, int], list[dict[str, Any]]] = {}
    # A context variable follows each conversation's task, so parallel
    # conversations don't mix.
    place: ContextVar[tuple[str, int]] = ContextVar("place")
    ready_at: dict[tuple[str, int], float] = {}
    post = VLLMRemoteClient._post_with_retry

    def before_turn(conversation: str, turn: int) -> None:
        place.set((conversation, turn))
        ready_at[place.get()] = perf_counter()

    async def recording_post(self: Any, payload: dict[str, Any]) -> dict[str, Any]:
        key, started = place.get(), perf_counter()
        raw = await post(self, payload)
        usage = raw.get("usage") or {}
        calls.setdefault(key, []).append({
            # The agent keeps appending to its message list: copy it now.
            "request": json.loads(json.dumps({k: v for k, v in payload.items() if k != "model"})),
            "before_s": round(started - ready_at[key], 4),
            "seconds": round(perf_counter() - started, 4),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        })
        ready_at[key] = perf_counter()
        return raw

    conversations = json.loads(questions.read_text())
    engine, slots = create_db_engine(), asyncio.Semaphore(parallel)
    VLLMRemoteClient._post_with_retry = recording_post  # type: ignore[method-assign]
    try:
        await asyncio.gather(*(run_one(item, engine, slots, before_turn) for item in conversations))
    finally:
        VLLMRemoteClient._post_with_retry = post  # type: ignore[method-assign]
    # Turns the rules engine answered alone put no load on the server.
    trace = [
        {"id": c["id"], "turns": [calls[c["id"], n] for n in range(len(c["turns"])) if (c["id"], n) in calls]}
        for c in conversations
    ]
    return [session for session in trace if session["turns"]]


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


@dataclass
class CallRecord:
    ttft_s: float | None = None
    seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None


@dataclass
class TurnRecord:
    session: int
    turn: int
    arrived_s: float
    seconds: float = 0.0
    calls: list[CallRecord] = field(default_factory=list)
    measured: bool = True

    @property
    def ok(self) -> bool:
        return all(call.error is None for call in self.calls)


def tagged(messages: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    """Put a unique tag at the start of the first user message."""
    done = False
    out = []
    for message in messages:
        if message["role"] == "user" and not done:
            message, done = message | {"content": f"[{tag}]\n{message['content']}"}, True
        out.append(message)
    return out


async def send_call(
    client: httpx.AsyncClient, model: str, call: dict[str, Any], tag: str, priority: int | None, natural: bool = False, first: bool = False
) -> CallRecord:
    request = call["request"]
    # Same work for every configuration: as many output tokens as recorded. A
    # required tool call ends with its grammar, so it can only be capped.
    tokens = call.get("completion_tokens")
    length: dict[str, Any] = {"max_tokens": tokens} if tokens else {}
    if tokens and request.get("tool_choice") != "required":
        length |= {"min_tokens": tokens, "ignore_eos": True}
    if natural:
        length = {}
    payload = request | length | {
        "model": model, "messages": tagged(request["messages"], tag), "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if priority is not None:
        payload["priority"] = priority
    result, started = CallRecord(), perf_counter()
    try:
        async with client.stream("POST", "/v1/chat/completions", json=payload, headers={"X-Sheddable": "1"} if first else {}) as response:
            if response.status_code == 429:  # the router is full; the app would use its rules engine
                result.error = SHED
                return result
            if response.status_code != 200:
                result.error = f"HTTP {response.status_code}: {(await response.aread())[:200]!r}"
                return result
            async for line in response.aiter_lines():
                event = _parse_event(line) or {}
                if event.get("error"):
                    result.error = f"error event: {str(event['error'])[:200]}"
                    return result
                if usage := event.get("usage"):
                    result.prompt_tokens = usage.get("prompt_tokens")
                    result.completion_tokens = usage.get("completion_tokens")
                delta = (event.get("choices") or [{}])[0].get("delta") or {}
                if result.ttft_s is None and (delta.get("content") or delta.get("tool_calls")):
                    result.ttft_s = perf_counter() - started
    except httpx.HTTPError as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    result.seconds = perf_counter() - started
    if result.completion_tokens is None:
        result.error = "stream ended without usage"
    return result


@dataclass
class ReplayConfig:
    base_url: str
    session_rates: list[float]
    duration_s: float
    ramp_s: float
    think_s: float
    policy: str
    repeats: int
    seed: int
    slo_s: float
    label: str
    server_args: str
    # Behind a router: the vLLM servers themselves, to read their metrics.
    metrics_urls: list[str] = field(default_factory=list)
    # Let the model stop by itself. A check for speculative decoding: text forced
    # on after its natural end may repeat itself, which is easy to predict.
    natural_length: bool = False
    # Longest silence a client accepts. The app uses 30.
    timeout_s: float = 600


def combine(snapshots: list[ServerSnapshot]) -> ServerSnapshot:
    """One view of several servers: add counters and requests, keep the fullest KV cache."""
    total = ServerSnapshot(samples=min(s.samples for s in snapshots))
    # A sum with one server missing would look like a real, smaller number.
    everywhere = set.intersection(*(set(s.counters_delta) for s in snapshots))
    total.counters_delta = {name: sum(s.counters_delta[name] for s in snapshots) for name in everywhere}
    for snapshot in snapshots:
        for name, value in snapshot.gauges_max.items():
            before = total.gauges_max.get(name, 0.0)
            total.gauges_max[name] = max(before, value) if name == "kv_cache_usage" else before + value
    return total


def session_plan(sessions: int, config: ReplayConfig, rate: float, repeat: int) -> tuple[list[float], list[int], str]:
    """Arrival times, which recorded session each one plays, and a prompt tag.

    Depends on neither the policy nor the label: compared configurations get the
    same arrivals and the same prompts. Give each one a fresh server, or the
    second finds the first one's prompts in the prefix cache.
    """
    rng = random.Random(f"{config.seed}-{rate}-{repeat}")
    arrivals = poisson_arrivals(rate, config.duration_s, rng)
    order = [rng.sample(range(sessions), sessions) for _ in range(len(arrivals) // sessions + 1)]
    return arrivals, [index for block in order for index in block][: len(arrivals)], f"{rng.randrange(2**32):08x}"


async def replay_level(
    client: httpx.AsyncClient, watched: list[httpx.AsyncClient], model: str, trace: Trace, config: ReplayConfig, rate: float, repeat: int
) -> tuple[list[TurnRecord], ServerSnapshot]:
    arrivals, chosen, run = session_plan(len(trace), config, rate, repeat)
    started = perf_counter()
    turns: list[TurnRecord] = []

    async def session(number: int, at: float) -> None:
        pauses = random.Random(f"{config.seed}-{rate}-{repeat}-{number}")
        await asyncio.sleep(at)
        for place, calls in enumerate(trace[chosen[number]]["turns"]):
            arrived = perf_counter() - started
            if arrived >= config.duration_s:
                return
            turn = TurnRecord(number, place, arrived)
            turn.measured = config.ramp_s <= arrived < config.duration_s - config.ramp_s
            for call in calls:
                await asyncio.sleep(call["before_s"])
                # Lower runs first. The arrival of the turn, not of the call:
                # later rounds of an old turn go ahead of newer turns.
                priority = int(arrived * 1000) if config.policy == "turn" else None
                result = await send_call(client, model, call, f"{run}-{number}", priority, config.natural_length, first=not turn.calls)
                turn.calls.append(result)
                if result.error:
                    break
            turn.seconds = perf_counter() - started - arrived
            turns.append(turn)
            await asyncio.sleep(pauses.expovariate(1 / config.think_s) if config.think_s else 0)

    samplers = [MetricsSampler(server, 0.5) for server in watched]
    await asyncio.gather(*(sampler.start() for sampler in samplers))
    await asyncio.gather(*(session(number, at) for number, at in enumerate(arrivals)))
    return sorted(turns, key=lambda t: t.arrived_s), combine([await sampler.stop() for sampler in samplers])


def summarize(turns: list[TurnRecord], server: ServerSnapshot, config: ReplayConfig, rate: float, repeat: int) -> dict[str, Any]:
    measured = [t for t in turns if t.measured]
    ok = [t for t in measured if t.ok]
    shed = sum(any(c.error == SHED for c in t.calls) for t in measured)
    window = config.duration_s - 2 * config.ramp_s
    calls = [c for t in ok for c in t.calls]
    counters = server.counters_delta

    def share(part: str, whole: str) -> float | None:
        return counters.get(part, 0.0) / counters[whole] if counters.get(whole) else None

    all_calls = sum(len(t.calls) for t in turns) or 1

    def per_call(name: str) -> float | None:
        return counters[name] / all_calls if name in counters else None

    return {
        "session_rate": rate, "repeat": repeat, "turns": len(measured), "errors": len(measured) - len(ok) - shed, "shed": shed,
        "turn_s": {k: v / 1000 if v is not None and k != "count" else v for k, v in _dist_ms([t.seconds for t in ok]).items()}
        | {"p95": percentile([t.seconds for t in ok], 95)},
        "ttft_first_ms": _dist_ms([t.calls[0].ttft_s for t in ok if t.calls and t.calls[0].ttft_s is not None]),
        "ttft_later_ms": _dist_ms([c.ttft_s for t in ok for c in t.calls[1:] if c.ttft_s is not None]),
        "slo_attainment": sum(t.seconds <= config.slo_s for t in ok) / len(measured) if measured else None,
        "goodput_turns_per_min": 60 * sum(t.seconds <= config.slo_s for t in ok) / window,
        "calls_per_turn": len(calls) / len(ok) if ok else None,
        "mean_prompt_tokens": sum(c.prompt_tokens or 0 for c in calls) / len(calls) if calls else None,
        "mean_completion_tokens": sum(c.completion_tokens or 0 for c in calls) / len(calls) if calls else None,
        "server": {
            "prefix_hit": share("prefix_cache_hits", "prefix_cache_queries"),
            "cached": share("prompt_tokens_cached", "prompt_tokens"),
            "external_hit": share("external_cache_hits", "external_cache_queries"),
            "preemptions": counters.get("preemptions"),
            "spec_acceptance": share("spec_decode_accepted", "spec_decode_drafts"),
            "max_kv": server.gauges_max.get("kv_cache_usage"),
            "max_running": server.gauges_max.get("num_running"),
            "max_waiting": server.gauges_max.get("num_waiting"),
            # Mean seconds per call, over the whole level.
            **{f"{phase}_s": per_call(f"{phase}_seconds") for phase in ("queue", "prefill", "decode")},
            "counters": counters,
        },
    }


async def replay(trace: Trace, config: ReplayConfig, transport: httpx.AsyncBaseTransport | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=256)
    levels, raw = [], []
    async with httpx.AsyncClient(base_url=config.base_url, timeout=config.timeout_s, limits=limits, transport=transport) as client:
        model = await detect_model(client)
        watched = [httpx.AsyncClient(base_url=url) for url in config.metrics_urls] or [client]
        # Compile, and cache the system prompt and tools, before measuring.
        for server in watched:
            for number in range(3):
                await send_call(server, model, trace[0]["turns"][0][0], f"warmup-{number}", None)
        for repeat in range(config.repeats):
            for rate in config.session_rates:
                turns, server = await replay_level(client, watched, model, trace, config, rate, repeat)
                level = summarize(turns, server, config, rate, repeat)
                levels.append(level)
                raw += [{"session_rate": rate, "repeat": repeat} | asdict(t) for t in turns]
                print(_line(level), file=sys.stderr, flush=True)
        for server in watched:
            await server.aclose()
    return {
        "label": config.label, "model": model, "created_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(), "trace_sha": hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()[:12], "config": asdict(config), "levels": levels,
    }, raw


def _line(level: dict[str, Any]) -> str:
    turn, server = level["turn_s"], level["server"]
    show = lambda value, digits=1: "-" if value is None else f"{value:.{digits}f}"  # noqa: E731
    return (
        f"rate={level['session_rate']:g} turns={level['turns']} err={level['errors']} shed={level['shed']} turn p50={show(turn['p50'])}s "
        f"p95={show(turn['p95'])}s p99={show(turn['p99'])}s slo={show((level['slo_attainment'] or 0) * 100, 0)}% "
        f"per call queue={show(server['queue_s'], 2)} prefill={show(server['prefill_s'], 2)} decode={show(server['decode_s'], 2)}s "
        f"cached={show((server['cached'] or 0) * 100, 0)}% hit={show((server['prefix_hit'] or 0) * 100, 0)}% ext={show((server['external_hit'] or 0) * 100, 0)}% "
        f"preempt={show(server['preemptions'], 0)} running={show(server['max_running'], 0)} waiting={show(server['max_waiting'], 0)}"
    )


def table(result: dict[str, Any]) -> str:
    """Mean and 95% interval over repeats, one row per session rate."""
    columns = {
        "errors": lambda lv: lv["errors"], "tokens/call": lambda lv: lv["mean_completion_tokens"],
        "turn p50 s": lambda lv: lv["turn_s"]["p50"], "turn p95 s": lambda lv: lv["turn_s"]["p95"],
        "SLO %": lambda lv: lv["slo_attainment"] and lv["slo_attainment"] * 100,
        "good turns/min": lambda lv: lv["goodput_turns_per_min"],
        "TTFT later calls p90 ms": lambda lv: lv["ttft_later_ms"]["p90"],
        "queue s/call": lambda lv: lv["server"]["queue_s"], "prefill s/call": lambda lv: lv["server"]["prefill_s"],
        "decode s/call": lambda lv: lv["server"]["decode_s"],
        "prefix hit %": lambda lv: lv["server"]["prefix_hit"] and lv["server"]["prefix_hit"] * 100,
        "preemptions": lambda lv: lv["server"]["preemptions"],
    }
    rows = [f"**{result['label']}** (`{result['model']}`, SLO: turn <= {result['config']['slo_s']:g} s)", "",
            f"| sessions/s | turns | {' | '.join(columns)} |", "|---:" * (len(columns) + 2) + "|"]
    for rate in dict.fromkeys(lv["session_rate"] for lv in result["levels"]):
        same = [lv for lv in result["levels"] if lv["session_rate"] == rate]
        cells = []
        for read in columns.values():
            values = [v for lv in same if (v := read(lv)) is not None]
            if not values:
                cells.append("–")
                continue
            mean, ci = mean_and_ci(values)
            digits = 2 if abs(mean) < 10 else 0
            cells.append(f"{mean:.{digits}f}" + ("" if ci is None else f" ± {ci:.{digits}f}"))
        rows.append(f"| {rate:g} | {sum(lv['turns'] for lv in same)} | {' | '.join(cells)} |")
    return "\n".join(rows)


def _read_trace(path: Path) -> Trace:
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record")
    rec.add_argument("questions", type=Path)
    rec.add_argument("trace", type=Path)
    rec.add_argument("--parallel", type=int, default=4)
    rep = commands.add_parser("replay")
    rep.add_argument("trace", type=Path)
    rep.add_argument("--base-url", default="http://localhost:8000")
    rep.add_argument("--metrics-url", default="", help="comma-separated vLLM servers to read metrics from, when --base-url is a router")
    rep.add_argument("--session-rate", default="0.1", help="comma-separated new sessions per second")
    rep.add_argument("--duration", type=float, default=120)
    rep.add_argument("--ramp", type=float, default=20)
    rep.add_argument("--think", type=float, default=10, help="mean seconds between an answer and the next question")
    rep.add_argument("--policy", choices=POLICIES, default="none",
                     help="'turn' sends the turn's arrival time as vLLM priority (needs --scheduling-policy priority)")
    rep.add_argument("--repeats", type=int, default=1)
    rep.add_argument("--seed", type=int, default=0)
    rep.add_argument("--slo", type=float, default=15, help="seconds a turn may take")
    rep.add_argument("--natural-length", action="store_true", help="don't pin the output to its recorded length")
    rep.add_argument("--timeout", type=float, default=600, help="longest silence in seconds before the client gives up")
    rep.add_argument("--label", default="run")
    rep.add_argument("--server-args", default="")
    rep.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.command == "record":
        trace = asyncio.run(record(args.questions, args.parallel))
        with gzip.open(args.trace, "wt") as fh:
            json.dump(trace, fh, ensure_ascii=False)
        turns = [turn for session in trace for turn in session["turns"]]
        print(f"{len(trace)} sessions, {len(turns)} turns, {sum(map(len, turns))} calls -> {args.trace}")
        return
    if args.duration <= 2 * args.ramp:
        parser.error("--duration must be longer than two ramps")
    config = ReplayConfig(
        args.base_url.rstrip("/"), [float(r) for r in args.session_rate.split(",")], args.duration, args.ramp,
        args.think, args.policy, args.repeats, args.seed, args.slo, args.label, args.server_args,
        [url.rstrip("/") for url in args.metrics_url.split(",") if url], args.natural_length, args.timeout,
    )
    result, raw = asyncio.run(replay(_read_trace(args.trace), config))
    print(table(result))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        (args.output_dir / "table.md").write_text(table(result) + "\n")
        with gzip.open(args.output_dir / "turns.jsonl.gz", "wt") as fh:
            fh.writelines(json.dumps(row) + "\n" for row in raw)


if __name__ == "__main__":
    main()
