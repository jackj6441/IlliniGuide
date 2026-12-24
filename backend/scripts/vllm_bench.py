"""Engine-level load generator for an OpenAI-compatible vLLM server.

``scripts.benchmark`` measures the whole IlliniGuide request path (router,
tools, Postgres, prompt, LLM). This script isolates the inference engine so
serving configurations (dtype, FP8, prefix caching, chunked prefill,
speculative decoding, model size) can be compared under an identical,
controlled workload.

Per request it records, from the client's point of view:

- TTFT: send -> first content token (dominated by queueing + prefill).
- ITL: gaps between consecutive streamed chunks (decode step latency).
- TPOT: (e2e - TTFT) / (output_tokens - 1), the per-request decode speed.
- E2E latency, prompt/completion tokens (exact, from ``include_usage``).

Per concurrency level it reports throughput (req/s, output tok/s, total
tok/s), latency percentiles, goodput under a TTFT/TPOT SLO, and a sampled
view of the server's own ``/metrics`` (KV-cache usage, queue depth,
preemptions, prefix-cache hit rate).

Workload shape: every request = shared system prefix + unique user suffix,
and ``ignore_eos`` forces exactly ``--output-tokens`` generated tokens so
configurations are compared on identical prefill/decode work. The shared
prefix mirrors IlliniGuide, where every request carries the same advising
system prompt; ``--shared-prefix-words 0`` disables it. The prefix depends on
``--seed`` only, so warmup really warms it and every load level reuses it.

Two ways to load the server:

- closed loop (``--concurrency``): a fixed number of requests in flight. Good
  for peak throughput; it hides queueing, because a slow server gets less load.
- open loop (``--request-rate``): Poisson arrivals that do not wait for the
  server, like real users. Use it for latency tails and SLO limits. Requests
  that arrive during the first and last ``--ramp`` seconds load the server but
  are left out of the statistics, so the ramp-up does not decide the p99.

Example (on the H200, vLLM on :8000)::

    python -m scripts.vllm_bench --concurrency 1,8,32,64 \\
        --input-words 600 --output-tokens 256 --label qwen7b-fp16 \\
        --output-dir artifacts/inference_bench/qwen7b-fp16
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import math
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import httpx


SCHEMA_VERSION = 2

# Words used to synthesize deterministic prompt text. Using real words (not
# random characters) keeps tokens-per-word close to natural English (~1.3).
_VOCAB = (
    "course student prerequisite semester credit lecture lab project exam "
    "computer engineering systems architecture memory cache processor "
    "parallel programming gpu kernel thread compiler operating network "
    "signal circuit algorithm data structure machine learning model "
    "inference training research advisor schedule workload difficulty "
    "grade average instructor section policy requirement elective core"
).split()

_SYSTEM_HEADER = (
    "You are IlliniGuide, an academic advisor for UIUC ECE and CS students. "
    "Answer only from the provided evidence and cite course IDs. "
)


# --------------------------------------------------------------------------
# Workload
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptSpec:
    system: str
    user: str


def build_workload(
    *,
    num_prompts: int,
    shared_prefix_words: int,
    input_words: int,
    seed: int,
    prefix_seed: int = 0,
) -> list[PromptSpec]:
    """Return deterministic prompts: shared system prefix + unique user part.

    ``prefix_seed`` alone decides the prefix: calls with different ``seed``
    share it, which is what makes it a *shared* prefix across load levels.

    Each user part starts with a unique request tag so no two requests share
    anything beyond the system prefix (otherwise prefix caching would get
    accidental extra hits and flatter the result).
    """
    if num_prompts < 1:
        raise ValueError("num_prompts must be >= 1")
    if input_words < 1 or shared_prefix_words < 0:
        raise ValueError("input_words must be >= 1 and shared_prefix_words >= 0")

    prefix_rng = random.Random(f"prefix-{prefix_seed}")
    shared = " ".join(prefix_rng.choice(_VOCAB) for _ in range(shared_prefix_words))
    rng = random.Random(seed)
    system = _SYSTEM_HEADER + shared
    prompts = []
    for i in range(num_prompts):
        body = " ".join(rng.choice(_VOCAB) for _ in range(input_words))
        prompts.append(PromptSpec(system=system, user=f"[request {seed}-{i}] {body}"))
    return prompts


def poisson_arrivals(rate: float, duration_s: float, rng: random.Random) -> list[float]:
    """Arrival times in [0, duration): exponential gaps with mean 1/rate."""
    if rate <= 0 or duration_s <= 0:
        raise ValueError("rate and duration must be positive")
    times, now = [], rng.expovariate(rate)
    while now < duration_s:
        times.append(now)
        now += rng.expovariate(rate)
    return times


def output_lengths(n: int, mean: int, spread: float, rng: random.Random) -> list[int]:
    """Output lengths, uniform in mean x (1 +/- spread); spread 0 keeps them equal."""
    if not 0 <= spread < 1:
        raise ValueError("spread must be in [0, 1)")
    low, high = max(1, round(mean * (1 - spread))), max(1, round(mean * (1 + spread)))
    return [rng.randint(low, high) for _ in range(n)]


def load_workload_file(path: Path, *, num_prompts: int, offset: int) -> list[PromptSpec]:
    """Load {system, user} JSONL prompts, cycling from ``offset`` to fill ``num_prompts``."""
    specs = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            specs.append(PromptSpec(system=row["system"], user=row["user"]))
    if not specs:
        raise ValueError(f"workload file {path} has no prompts")
    return [specs[(offset + i) % len(specs)] for i in range(num_prompts)]


# --------------------------------------------------------------------------
# Single request
# --------------------------------------------------------------------------


@dataclass
class RequestRecord:
    index: int
    ok: bool = False
    error: str | None = None
    ttft_s: float | None = None
    e2e_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    itl_s: list[float] = field(default_factory=list)
    arrived_s: float | None = None  # open loop only: since the level started
    measured: bool = True  # False for requests inside the ramp

    @property
    def tpot_s(self) -> float | None:
        if (
            self.e2e_s is None
            or self.ttft_s is None
            or not self.completion_tokens
            or self.completion_tokens < 2
        ):
            return None
        return (self.e2e_s - self.ttft_s) / (self.completion_tokens - 1)


async def run_one_request(
    client: httpx.AsyncClient,
    *,
    index: int,
    model: str,
    prompt: PromptSpec,
    output_tokens: int,
    temperature: float,
    ignore_eos: bool,
) -> RequestRecord:
    record = RequestRecord(index=index)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ],
        "max_tokens": output_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        # vLLM extension: generate exactly max_tokens so every config does
        # the same amount of decode work.
        payload["ignore_eos"] = True

    started = perf_counter()
    last_token_at: float | None = None
    try:
        async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")
                record.error = f"HTTP {resp.status_code}: {body[:200]}"
                return record
            async for line in resp.aiter_lines():
                event = _parse_event(line)
                if event is None:
                    continue
                # vLLM reports a failure after the headers as an event, with status 200.
                if event.get("error"):
                    record.error = f"error event: {str(event['error'])[:200]}"
                    return record
                usage = event.get("usage")
                if isinstance(usage, dict) and not event.get("choices"):
                    record.prompt_tokens = usage.get("prompt_tokens")
                    record.completion_tokens = usage.get("completion_tokens")
                    continue
                if not _has_content(event):
                    continue
                now = perf_counter()
                if last_token_at is None:
                    record.ttft_s = now - started
                else:
                    record.itl_s.append(now - last_token_at)
                last_token_at = now
    except httpx.HTTPError as exc:
        record.error = f"{type(exc).__name__}: {exc}"
        return record

    record.e2e_s = perf_counter() - started
    if record.ttft_s is None:
        record.error = "stream finished without any content token"
        return record
    if record.completion_tokens is None:
        record.error = "stream ended without usage"
        return record
    record.ok = True
    return record


def _parse_event(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if not data or data == "[DONE]":
        return None
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _has_content(event: dict[str, Any]) -> bool:
    try:
        delta = event["choices"][0].get("delta") or {}
    except (KeyError, IndexError, TypeError, AttributeError):
        return False
    content = delta.get("content")
    return isinstance(content, str) and content != ""


# --------------------------------------------------------------------------
# Server metrics sampling
# --------------------------------------------------------------------------

# vLLM renamed several metrics between v0 and v1; each logical metric lists
# the names to try in order.
GAUGES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "num_running": ("vllm:num_requests_running",),
    "num_waiting": ("vllm:num_requests_waiting",),
}
COUNTERS: dict[str, tuple[str, ...]] = {
    "prefix_cache_queries": (
        "vllm:prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_queries_total",
    ),
    "prefix_cache_hits": (
        "vllm:prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits_total",
    ),
    "preemptions": ("vllm:num_preemptions_total",),
    "prompt_tokens": ("vllm:prompt_tokens_total",),
    # Once per request. The prefix_cache_* pair counts a waiting request again
    # at every scheduling attempt, so it is biased as soon as there is a queue.
    "prompt_tokens_cached": ("vllm:prompt_tokens_cached_total",),
    "generation_tokens": ("vllm:generation_tokens_total",),
    # Histogram sums: seconds that requests spent in each phase on the server.
    "queue_seconds": ("vllm:request_queue_time_seconds_sum",),
    "prefill_seconds": ("vllm:request_prefill_time_seconds_sum",),
    "decode_seconds": ("vllm:request_decode_time_seconds_sum",),
    # KV blocks that came back from a connector, such as CPU offload.
    "external_cache_queries": ("vllm:external_prefix_cache_queries_total",),
    "external_cache_hits": ("vllm:external_prefix_cache_hits_total",),
    "spec_decode_drafts": ("vllm:spec_decode_num_draft_tokens_total",),
    "spec_decode_accepted": ("vllm:spec_decode_num_accepted_tokens_total",),
}

_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every sample of each metric name across label sets."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line)
        if not match:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        name = match.group(1)
        totals[name] = totals.get(name, 0.0) + value
    return totals


def _pick(metrics: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


@dataclass
class ServerSnapshot:
    gauges_max: dict[str, float] = field(default_factory=dict)
    counters_delta: dict[str, float] = field(default_factory=dict)
    samples: int = 0


async def _fetch_metrics(client: httpx.AsyncClient) -> dict[str, float] | None:
    try:
        resp = await client.get("/metrics", timeout=5.0)
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    return parse_prometheus(resp.text)


class MetricsSampler:
    """Poll ``/metrics`` while a level runs; keep gauge maxima + counter deltas."""

    def __init__(self, client: httpx.AsyncClient, interval_s: float) -> None:
        self._client = client
        self._interval_s = interval_s
        self._start: dict[str, float] | None = None
        self._snapshot = ServerSnapshot()
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._start = await _fetch_metrics(self._client)
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while not self._stop.is_set():
            metrics = await _fetch_metrics(self._client)
            if metrics is not None:
                self._observe_gauges(metrics)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval_s)
            except TimeoutError:
                pass

    def _observe_gauges(self, metrics: dict[str, float]) -> None:
        self._snapshot.samples += 1
        for key, names in GAUGES.items():
            value = _pick(metrics, names)
            if value is None:
                continue
            previous = self._snapshot.gauges_max.get(key)
            self._snapshot.gauges_max[key] = (
                value if previous is None else max(previous, value)
            )

    async def stop(self) -> ServerSnapshot:
        self._stop.set()
        if self._task is not None:
            await self._task
        end = await _fetch_metrics(self._client)
        if self._start is not None and end is not None:
            self._observe_gauges(end)
            for key, names in COUNTERS.items():
                before, after = _pick(self._start, names), _pick(end, names)
                if before is not None and after is not None:
                    self._snapshot.counters_delta[key] = after - before
        return self._snapshot


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    if not weight:  # infinity (a failed turn) times 0 is not a number
        return ordered[lower]
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _dist_ms(values: Sequence[float]) -> dict[str, float | None]:
    ms = [v * 1000 for v in values]
    return {
        "mean": (sum(ms) / len(ms)) if ms else None,
        "p50": percentile(ms, 50),
        "p90": percentile(ms, 90),
        "p99": percentile(ms, 99),
        "count": len(ms),
    }


def summarize_level(
    records: Sequence[RequestRecord],
    *,
    concurrency: int | None,
    duration_s: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    server: ServerSnapshot | None = None,
    finished: Sequence[RequestRecord] | None = None,
) -> dict[str, Any]:
    """``finished``: requests that ended in the window, when that differs from
    ``records``. In open loop, counting arrivals would report the offered load
    as throughput even for an overloaded server."""
    ok = [r for r in records if r.ok]
    out_tokens = sum(r.completion_tokens or 0 for r in ok)
    in_tokens = sum(r.prompt_tokens or 0 for r in ok)
    done = ok if finished is None else [r for r in finished if r.ok]
    done_out = sum(r.completion_tokens or 0 for r in done)
    done_in = sum(r.prompt_tokens or 0 for r in done)
    itls = [gap for r in ok for gap in r.itl_s]
    tpots = [t for r in ok if (t := r.tpot_s) is not None]

    def meets_slo(r: RequestRecord) -> bool:
        tpot = r.tpot_s
        return (
            r.ttft_s is not None
            and r.ttft_s * 1000 <= slo_ttft_ms
            and (tpot is None or tpot * 1000 <= slo_tpot_ms)
        )

    good = [r for r in ok if meets_slo(r)]
    summary: dict[str, Any] = {
        "concurrency": concurrency,
        "requests": len(records),
        "successful": len(ok),
        "errors": len(records) - len(ok),
        "error_rate": (len(records) - len(ok)) / len(records) if records else None,
        "duration_s": duration_s,
        "request_throughput_rps": len(done) / duration_s if duration_s > 0 else None,
        "output_throughput_tok_s": done_out / duration_s if duration_s > 0 else None,
        "total_throughput_tok_s": (
            (done_in + done_out) / duration_s if duration_s > 0 else None
        ),
        "mean_prompt_tokens": in_tokens / len(ok) if ok else None,
        "mean_completion_tokens": out_tokens / len(ok) if ok else None,
        "ttft_ms": _dist_ms([r.ttft_s for r in ok if r.ttft_s is not None]),
        "tpot_ms": _dist_ms(tpots),
        "itl_ms": _dist_ms(itls),
        "e2e_ms": _dist_ms([r.e2e_s for r in ok if r.e2e_s is not None]),
        "slo": {"ttft_ms": slo_ttft_ms, "tpot_ms": slo_tpot_ms},
        "goodput_rps": len(good) / duration_s if duration_s > 0 else None,
        "slo_attainment": len(good) / len(records) if records else None,
    }
    if server is not None:
        hits = server.counters_delta.get("prefix_cache_hits")
        queries = server.counters_delta.get("prefix_cache_queries")
        drafts = server.counters_delta.get("spec_decode_drafts")
        accepted = server.counters_delta.get("spec_decode_accepted")
        summary["server"] = {
            "metric_samples": server.samples,
            "max_kv_cache_usage": server.gauges_max.get("kv_cache_usage"),
            "max_running": server.gauges_max.get("num_running"),
            "max_waiting": server.gauges_max.get("num_waiting"),
            "preemptions": server.counters_delta.get("preemptions"),
            "prefix_cache_hit_rate": (hits / queries) if hits is not None and queries else None,
            "spec_decode_acceptance_rate": (
                (accepted / drafts) if accepted is not None and drafts else None
            ),
            "counters_delta": server.counters_delta,
        }
    return summary


# --------------------------------------------------------------------------
# Level runner
# --------------------------------------------------------------------------


@dataclass
class BenchConfig:
    base_url: str
    model: str | None
    concurrency_levels: list[int]
    num_prompts: int | None
    prompts_per_concurrency: int
    min_prompts: int
    input_words: int
    shared_prefix_words: int
    output_tokens: int
    temperature: float
    ignore_eos: bool
    warmup: int
    seed: int
    timeout_s: float
    slo_ttft_ms: float
    slo_tpot_ms: float
    metrics_interval_s: float
    label: str
    server_args: str
    output_dir: Path | None
    workload_file: Path | None = None
    request_rates: list[float] = field(default_factory=list)
    duration_s: float = 60.0
    ramp_s: float = 10.0
    output_spread: float = 0.0
    repeats: int = 1


def prompts_for_level(config: BenchConfig, concurrency: int) -> int:
    if config.num_prompts is not None:
        return config.num_prompts
    return max(config.min_prompts, config.prompts_per_concurrency * concurrency)


async def run_level(
    client: httpx.AsyncClient,
    config: BenchConfig,
    model: str,
    concurrency: int | None = None,
    *,
    rate: float | None = None,
    repeat: int = 0,
) -> tuple[dict[str, Any], list[RequestRecord]]:
    """One load level: ``concurrency`` in flight, or Poisson arrivals at ``rate``."""
    if (concurrency is None) == (rate is None):
        raise ValueError("give exactly one of concurrency and rate")
    # Unique suffixes must not repeat across levels or repeats, or the prefix
    # cache would answer them. The shared prefix has its own seed.
    level = f"{config.seed}-{concurrency or f'r{rate}'}-{repeat}"
    rng = random.Random(level)
    arrivals = poisson_arrivals(rate, config.duration_s, rng) if rate is not None else None
    n = prompts_for_level(config, concurrency) if concurrency is not None else len(arrivals or [])
    if config.workload_file is not None:
        prompts = load_workload_file(config.workload_file, num_prompts=n, offset=rng.randrange(10_000)) if n else []
        # The file is short, so levels reuse its prompts. The tag keeps the
        # prefix cache from answering them; the system prompt stays shared.
        prompts = [PromptSpec(p.system, f"[{level}-{i}]\n{p.user}") for i, p in enumerate(prompts)]
    else:
        prompts = build_workload(
            num_prompts=n,
            shared_prefix_words=config.shared_prefix_words,
            input_words=config.input_words,
            seed=rng.randrange(2**31),
            prefix_seed=config.seed,
        ) if n else []
    lengths = output_lengths(n, config.output_tokens, config.output_spread, rng)

    async def one(i: int) -> RequestRecord:
        return await run_one_request(
            client, index=i, model=model, prompt=prompts[i], output_tokens=lengths[i],
            temperature=config.temperature, ignore_eos=config.ignore_eos,
        )

    sampler = MetricsSampler(client, config.metrics_interval_s)
    await sampler.start()
    started = perf_counter()
    if arrivals is None:
        records = await _closed_loop(one, n, concurrency or 1)
        duration = perf_counter() - started
    else:
        records = await _open_loop(one, arrivals, config.duration_s, config.ramp_s)
        duration = config.duration_s - 2 * config.ramp_s
    server = await sampler.stop()

    records.sort(key=lambda r: r.index)
    window = (config.ramp_s, config.duration_s - config.ramp_s)
    summary = summarize_level(
        [r for r in records if r.measured],
        concurrency=concurrency,
        duration_s=duration,
        slo_ttft_ms=config.slo_ttft_ms,
        slo_tpot_ms=config.slo_tpot_ms,
        server=server,
        finished=None if arrivals is None else [
            r for r in records if r.e2e_s is not None and window[0] <= (r.arrived_s or 0.0) + r.e2e_s < window[1]
        ],
    )
    return summary | {"request_rate": rate, "repeat": repeat, "sent": len(records)}, records


async def _closed_loop(
    one: Callable[[int], Awaitable[RequestRecord]], n: int, concurrency: int
) -> list[RequestRecord]:
    """Exactly ``concurrency`` in flight; a worker takes the next when one ends."""
    waiting = iter(range(n))
    records: list[RequestRecord] = []

    async def worker() -> None:
        for i in waiting:
            records.append(await one(i))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return records


async def _open_loop(
    one: Callable[[int], Awaitable[RequestRecord]], arrivals: list[float], duration_s: float, ramp_s: float
) -> list[RequestRecord]:
    """Send each request at its arrival time, however slow the server is."""
    started = perf_counter()

    async def send(i: int, at: float) -> RequestRecord:
        await asyncio.sleep(max(0.0, at - (perf_counter() - started)))
        record = await one(i)
        record.arrived_s = at
        record.measured = ramp_s <= at < duration_s - ramp_s
        return record

    return list(await asyncio.gather(*(send(i, at) for i, at in enumerate(arrivals))))


# Two-sided 95% Student t quantiles for 1..9 degrees of freedom.
_T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26)


def mean_and_ci(values: Sequence[float]) -> tuple[float, float | None]:
    """Mean and the half width of its 95% t interval (None for one value)."""
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    t = _T95[min(len(values) - 1, len(_T95)) - 1]
    return mean, t * sd / math.sqrt(len(values))


async def detect_model(client: httpx.AsyncClient) -> str:
    resp = await client.get("/v1/models", timeout=10.0)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    if not data:
        raise RuntimeError("vLLM /v1/models returned no models")
    return data[0]["id"]


async def run_benchmark(
    config: BenchConfig,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    limits = httpx.Limits(
        # Open loop has no upper bound on requests in flight.
        max_connections=None if config.request_rates else max(config.concurrency_levels) + 8,
        max_keepalive_connections=max([64, *config.concurrency_levels]) + 8,
    )
    async with httpx.AsyncClient(
        base_url=config.base_url,
        timeout=config.timeout_s,
        limits=limits,
        transport=transport,
    ) as client:
        model = config.model or await detect_model(client)
        print(f"[vllm_bench] model={model} label={config.label}", file=sys.stderr)

        if config.warmup:
            warm = build_workload(
                num_prompts=config.warmup,
                shared_prefix_words=config.shared_prefix_words,
                input_words=config.input_words,
                seed=config.seed * 1000 + 999,
                prefix_seed=config.seed,
            )
            await asyncio.gather(
                *(
                    run_one_request(
                        client, index=i, model=model, prompt=p,
                        output_tokens=min(16, config.output_tokens),
                        temperature=config.temperature, ignore_eos=config.ignore_eos,
                    )
                    for i, p in enumerate(warm)
                )
            )

        levels = []
        raw: list[tuple[dict[str, Any], list[RequestRecord]]] = []
        # Repeats outside, levels inside: slow drift of the machine then hits
        # every level equally instead of the last one.
        for repeat in range(config.repeats):
            loads = [{"concurrency": c} for c in config.concurrency_levels]
            loads += [{"rate": r} for r in config.request_rates]
            for load in loads:
                summary, records = await run_level(client, config, model, repeat=repeat, **load)
                levels.append(summary)
                raw.append((summary, records))
                _print_level(summary)
                for reason, times in Counter(r.error for r in records if r.error).most_common(5):
                    print(f"[vllm_bench]   {times}x {reason}", file=sys.stderr)

    result = {
        "schema_version": SCHEMA_VERSION,
        "label": config.label,
        "model": model,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(config).items()
        },
        "levels": levels,
    }
    if config.output_dir is not None:
        write_artifacts(config.output_dir, result, raw)
    return result


def write_artifacts(
    output_dir: Path,
    result: dict[str, Any],
    raw: list[tuple[dict[str, Any], list[RequestRecord]]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    # Small enough to commit, so a reader can recompute any percentile.
    with gzip.open(output_dir / "requests.jsonl.gz", "wt") as fh:
        for level, records in raw:
            for r in records:
                row = {k: round(v, 5) if isinstance(v, float) else v for k, v in asdict(r).items() if k != "itl_s"}
                row |= {k: level[k] for k in ("concurrency", "request_rate", "repeat")}
                row["tpot_s"] = None if r.tpot_s is None else round(r.tpot_s, 6)
                row["max_itl_s"] = round(max(r.itl_s), 5) if r.itl_s else None
                fh.write(json.dumps(row) + "\n")
    (output_dir / "table.md").write_text(render_table(result) + "\n")


def render_table(result: dict[str, Any]) -> str:
    header = (
        "| load | ok/err | req/s | out tok/s | TTFT p50/p99 ms | TPOT p50/p99 ms "
        "| E2E p50/p99 ms | goodput req/s | max KV % | max wait | prefix hit |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [f"**{result['label']}** — `{result['model']}`", "", header]
    for lv in result["levels"]:
        server = lv.get("server") or {}
        rows.append(
            "| {c} | {ok}/{err} | {rps} | {otps} | {t50}/{t99} | {p50}/{p99} "
            "| {e50}/{e99} | {gp} | {kv} | {wait} | {hit} |".format(
                c=load_name(lv),
                ok=lv["successful"],
                err=lv["errors"],
                rps=_fmt(lv["request_throughput_rps"], 2),
                otps=_fmt(lv["output_throughput_tok_s"], 0),
                t50=_fmt(lv["ttft_ms"]["p50"], 0),
                t99=_fmt(lv["ttft_ms"]["p99"], 0),
                p50=_fmt(lv["tpot_ms"]["p50"], 1),
                p99=_fmt(lv["tpot_ms"]["p99"], 1),
                e50=_fmt(lv["e2e_ms"]["p50"], 0),
                e99=_fmt(lv["e2e_ms"]["p99"], 0),
                gp=_fmt(lv["goodput_rps"], 2),
                kv=_fmt(_pct(server.get("max_kv_cache_usage")), 1),
                wait=_fmt(server.get("max_waiting"), 0),
                hit=_fmt(_pct(server.get("prefix_cache_hit_rate")), 1),
            )
        )
    if len({lv.get("repeat", 0) for lv in result["levels"]}) > 1:
        rows += ["", *_repeat_table(result["levels"])]
    return "\n".join(rows)


def load_name(level: dict[str, Any]) -> str:
    rate = level.get("request_rate")
    return f"{rate:g}/s" if rate is not None else str(level["concurrency"])


def _repeat_table(levels: Sequence[dict[str, Any]]) -> list[str]:
    """Mean and 95% interval over the repeats of each load."""
    columns: dict[str, Callable[[dict[str, Any]], float | None]] = {
        "out tok/s": lambda lv: lv["output_throughput_tok_s"],
        "TTFT p50 ms": lambda lv: lv["ttft_ms"]["p50"],
        "TTFT p99 ms": lambda lv: lv["ttft_ms"]["p99"],
        "TPOT p50 ms": lambda lv: lv["tpot_ms"]["p50"],
        "goodput req/s": lambda lv: lv["goodput_rps"],
        "SLO %": lambda lv: _pct(lv["slo_attainment"]),
    }
    rows = [f"| load | repeats | {' | '.join(columns)} |", "|---:" * (len(columns) + 2) + "|"]
    for name in dict.fromkeys(load_name(lv) for lv in levels):
        same = [lv for lv in levels if load_name(lv) == name]
        cells = []
        for read in columns.values():
            values = [v for lv in same if (v := read(lv)) is not None]
            mean, ci = mean_and_ci(values) if values else (None, None)
            digits = 2 if mean is not None and mean < 20 else 0
            cells.append(_fmt(mean, digits) + ("" if ci is None else f" ± {ci:.{digits}f}"))
        rows.append(f"| {name} | {len(same)} | {' | '.join(cells)} |")
    return rows


def _pct(value: float | None) -> float | None:
    return None if value is None else value * 100


def _fmt(value: float | None, digits: int) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _print_level(summary: dict[str, Any]) -> None:
    print(
        f"[vllm_bench] load={load_name(summary):>5} "
        f"ok={summary['successful']} err={summary['errors']} "
        f"out_tok/s={_fmt(summary['output_throughput_tok_s'], 0)} "
        f"ttft_p50={_fmt(summary['ttft_ms']['p50'], 0)}ms "
        f"tpot_p50={_fmt(summary['tpot_ms']['p50'], 1)}ms",
        file=sys.stderr,
    )


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def parse_args(argv: Sequence[str] | None = None) -> BenchConfig:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default=None, help="Defaults to the first /v1/models id.")
    p.add_argument("--concurrency", default="1,8,32",
                   help="Comma-separated closed-loop concurrency levels.")
    p.add_argument("--request-rate", default="",
                   help="Comma-separated open-loop rates in requests/s (Poisson arrivals); "
                        "runs instead of --concurrency.")
    p.add_argument("--duration", type=float, default=60.0, help="Seconds of arrivals per rate.")
    p.add_argument("--ramp", type=float, default=10.0,
                   help="Seconds at each end of a rate level that load the server but are not measured.")
    p.add_argument("--output-spread", type=float, default=0.0,
                   help="Vary output length uniformly by this fraction, e.g. 0.75.")
    p.add_argument("--repeats", type=int, default=1, help="Repeat every level with new prompts and arrivals.")
    p.add_argument("--num-prompts", type=int, default=None,
                   help="Fixed request count per level (overrides the scaling rule).")
    p.add_argument("--prompts-per-concurrency", type=int, default=4)
    p.add_argument("--min-prompts", type=int, default=16)
    p.add_argument("--input-words", type=int, default=600)
    p.add_argument("--shared-prefix-words", type=int, default=300)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--no-ignore-eos", action="store_true",
                   help="Let the model stop at EOS (output length then varies).")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--slo-ttft-ms", type=float, default=1000.0)
    p.add_argument("--slo-tpot-ms", type=float, default=50.0)
    p.add_argument("--metrics-interval", type=float, default=0.5)
    p.add_argument("--label", default="run")
    p.add_argument("--server-args", default="",
                   help="vLLM launch flags, recorded verbatim in the artifact.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--workload-file", type=Path, default=None,
                   help="JSONL of {system, user} prompts (e.g. from build_rag_workload); "
                        "replaces the synthetic workload. Usually paired with --no-ignore-eos.")
    a = p.parse_args(argv)
    levels = [int(x) for x in a.concurrency.split(",") if x.strip()]
    rates = [float(x) for x in a.request_rate.split(",") if x.strip()]
    if not levels or min(levels) < 1:
        p.error("--concurrency needs positive integers")
    if rates and (min(rates) <= 0 or a.duration <= 2 * a.ramp):
        p.error("--request-rate needs positive rates and --duration longer than two ramps")
    if a.repeats < 1 or not 0 <= a.output_spread < 1:
        p.error("--repeats must be >= 1 and --output-spread in [0, 1)")
    return BenchConfig(
        base_url=a.base_url.rstrip("/"),
        model=a.model,
        concurrency_levels=[] if rates else levels,
        num_prompts=a.num_prompts,
        prompts_per_concurrency=a.prompts_per_concurrency,
        min_prompts=a.min_prompts,
        input_words=a.input_words,
        shared_prefix_words=a.shared_prefix_words,
        output_tokens=a.output_tokens,
        temperature=a.temperature,
        ignore_eos=not a.no_ignore_eos,
        warmup=a.warmup,
        seed=a.seed,
        timeout_s=a.timeout,
        slo_ttft_ms=a.slo_ttft_ms,
        slo_tpot_ms=a.slo_tpot_ms,
        metrics_interval_s=a.metrics_interval,
        label=a.label,
        server_args=a.server_args,
        output_dir=a.output_dir,
        workload_file=a.workload_file,
        request_rates=rates,
        duration_s=a.duration,
        ramp_s=a.ramp,
        output_spread=a.output_spread,
        repeats=a.repeats,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    result = asyncio.run(run_benchmark(config))
    print(render_table(result))
    failed = sum(lv["errors"] for lv in result["levels"])
    return 1 if failed and failed == sum(lv["requests"] for lv in result["levels"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
