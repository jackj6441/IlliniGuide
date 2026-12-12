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
system prompt; ``--shared-prefix-words 0`` disables it.

Example (on the H200, vLLM on :8000)::

    python -m scripts.vllm_bench --concurrency 1,8,32,64 \\
        --input-words 600 --output-tokens 256 --label qwen7b-fp16 \\
        --output-dir artifacts/inference_bench/qwen7b-fp16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import httpx


SCHEMA_VERSION = 1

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
) -> list[PromptSpec]:
    """Return deterministic prompts: shared system prefix + unique user part.

    Each user part starts with a unique request tag so no two requests share
    anything beyond the system prefix (otherwise prefix caching would get
    accidental extra hits and flatter the result).
    """
    if num_prompts < 1:
        raise ValueError("num_prompts must be >= 1")
    if input_words < 1 or shared_prefix_words < 0:
        raise ValueError("input_words must be >= 1 and shared_prefix_words >= 0")

    rng = random.Random(seed)
    shared = " ".join(rng.choice(_VOCAB) for _ in range(shared_prefix_words))
    system = _SYSTEM_HEADER + shared
    prompts = []
    for i in range(num_prompts):
        body = " ".join(rng.choice(_VOCAB) for _ in range(input_words))
        prompts.append(PromptSpec(system=system, user=f"[request {seed}-{i}] {body}"))
    return prompts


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
    "generation_tokens": ("vllm:generation_tokens_total",),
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
    concurrency: int,
    duration_s: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    server: ServerSnapshot | None = None,
) -> dict[str, Any]:
    ok = [r for r in records if r.ok]
    out_tokens = sum(r.completion_tokens or 0 for r in ok)
    in_tokens = sum(r.prompt_tokens or 0 for r in ok)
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
        "request_throughput_rps": len(ok) / duration_s if duration_s > 0 else None,
        "output_throughput_tok_s": out_tokens / duration_s if duration_s > 0 else None,
        "total_throughput_tok_s": (
            (in_tokens + out_tokens) / duration_s if duration_s > 0 else None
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


def prompts_for_level(config: BenchConfig, concurrency: int) -> int:
    if config.num_prompts is not None:
        return config.num_prompts
    return max(config.min_prompts, config.prompts_per_concurrency * concurrency)


async def run_level(
    client: httpx.AsyncClient,
    config: BenchConfig,
    model: str,
    concurrency: int,
) -> tuple[dict[str, Any], list[RequestRecord]]:
    n = prompts_for_level(config, concurrency)
    # Different seed per level so the unique suffixes never repeat across
    # levels (the shared prefix is identical because it is generated first).
    if config.workload_file is not None:
        prompts = load_workload_file(
            config.workload_file, num_prompts=n, offset=concurrency * 7
        )
    else:
        prompts = build_workload(
            num_prompts=n,
            shared_prefix_words=config.shared_prefix_words,
            input_words=config.input_words,
            seed=config.seed * 1000 + concurrency,
        )

    async def one(i: int, prompt: PromptSpec) -> RequestRecord:
        return await run_one_request(
            client,
            index=i,
            model=model,
            prompt=prompt,
            output_tokens=config.output_tokens,
            temperature=config.temperature,
            ignore_eos=config.ignore_eos,
        )

    # Closed-loop load: exactly `concurrency` requests in flight; a worker
    # picks the next prompt as soon as its previous request finishes.
    queue: asyncio.Queue[tuple[int, PromptSpec]] = asyncio.Queue()
    for item in enumerate(prompts):
        queue.put_nowait(item)
    records: list[RequestRecord] = []

    async def worker() -> None:
        while True:
            try:
                i, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            records.append(await one(i, prompt))

    sampler = MetricsSampler(client, config.metrics_interval_s)
    await sampler.start()
    started = perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    duration = perf_counter() - started
    server = await sampler.stop()

    records.sort(key=lambda r: r.index)
    summary = summarize_level(
        records,
        concurrency=concurrency,
        duration_s=duration,
        slo_ttft_ms=config.slo_ttft_ms,
        slo_tpot_ms=config.slo_tpot_ms,
        server=server,
    )
    return summary, records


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
        max_connections=max(config.concurrency_levels) + 8,
        max_keepalive_connections=max(config.concurrency_levels) + 8,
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
        raw: dict[int, list[RequestRecord]] = {}
        for concurrency in config.concurrency_levels:
            summary, records = await run_level(client, config, model, concurrency)
            levels.append(summary)
            raw[concurrency] = records
            _print_level(summary)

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
    raw: dict[int, list[RequestRecord]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output_dir / "requests.jsonl").open("w") as fh:
        for concurrency, records in raw.items():
            for r in records:
                row = asdict(r)
                row["concurrency"] = concurrency
                row["tpot_s"] = r.tpot_s
                fh.write(json.dumps(row) + "\n")
    (output_dir / "table.md").write_text(render_table(result) + "\n")


def render_table(result: dict[str, Any]) -> str:
    header = (
        "| conc | ok/err | req/s | out tok/s | TTFT p50/p99 ms | TPOT p50/p99 ms "
        "| E2E p50/p99 ms | goodput req/s | max KV % | max wait | prefix hit |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [f"**{result['label']}** — `{result['model']}`", "", header]
    for lv in result["levels"]:
        server = lv.get("server") or {}
        rows.append(
            "| {c} | {ok}/{err} | {rps} | {otps} | {t50}/{t99} | {p50}/{p99} "
            "| {e50}/{e99} | {gp} | {kv} | {wait} | {hit} |".format(
                c=lv["concurrency"],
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
    return "\n".join(rows)


def _pct(value: float | None) -> float | None:
    return None if value is None else value * 100


def _fmt(value: float | None, digits: int) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _print_level(summary: dict[str, Any]) -> None:
    print(
        f"[vllm_bench] c={summary['concurrency']:>3} "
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
    if not levels or min(levels) < 1:
        p.error("--concurrency needs positive integers")
    return BenchConfig(
        base_url=a.base_url.rstrip("/"),
        model=a.model,
        concurrency_levels=levels,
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
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    result = asyncio.run(run_benchmark(config))
    print(render_table(result))
    failed = sum(lv["errors"] for lv in result["levels"])
    return 1 if failed and failed == sum(lv["requests"] for lv in result["levels"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
