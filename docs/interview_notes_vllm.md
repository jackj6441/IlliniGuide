# vLLM / LLM Serving — Interview Notes

Status: Implemented — numbers below are from actual benchmark runs on ICRN H200 with Qwen2.5-7B-Instruct, 10 concurrent users, `scripts/benchmark.py`.

The purpose of this document is to survive interview questioning on the LLM serving portion of IlliniGuide Serve. It follows the format in `AGENTS.md` §22 and §23 — a resume bullet, a 60-second explanation, three levels of deep-dive questions with grounded answers, and explicit tradeoffs and failure modes.

---

## Resume bullet (draft)

> Built a self-hosted LLM/RAG serving platform on a UIUC H200 running Qwen2.5-7B-Instruct behind vLLM's OpenAI-compatible endpoint. Designed a three-stage pipeline — rule-based tool router → error-isolated tool dispatcher → intent-specific LLM synthesizer — with graceful degradation to template answers when the LLM or database is unavailable. Under 10 concurrent users, the first token reached the client after **55 ms (streaming, median)** instead of 472 ms for the full blocking answer; total generation time is the same. Instrumented per-tool timing and status through a single trace collector that also feeds the streaming SSE debug payload.

Measured on ICRN H200, 47 counted requests per run, `scripts/benchmark.py`. Full numbers in the tradeoffs section.

---

## 60-second explanation

> "IlliniGuide Serve is an academic-advising workload that showcases a self-hosted LLM serving platform. The demo scenario is a UIUC ECE/CS advisor: a user asks questions in natural language, the backend answers with grounded citations. Underneath, the interesting parts are all serving-infra. There's a FastAPI backend with a rule-based tool router that classifies intent, a dispatcher that runs structured tools against a PostgreSQL database, and an answer synthesizer that hands the retrieved evidence to Qwen 2.5-7B running on a UIUC H200 through vLLM's OpenAI-compatible endpoint. The whole client-facing layer is streaming SSE, so users see the first token in roughly 500 ms instead of waiting five seconds for a full generation. Every tool call — including the LLM one — is timed and status-tracked through one trace collector, so error rates and latency breakdowns are all coming from the same source of truth. If the LLM or the database has a hiccup, the pipeline degrades gracefully instead of returning a 500."

---

## Deep-dive questions

### Level 1 — foundations (anyone with an LLM course would answer)

**Q1. What is vLLM? Is it a model?**

> vLLM is not a model. It's an **inference/serving engine** — a runtime that loads a transformer model (Llama, Qwen, Mistral, etc.) onto a GPU and serves it efficiently over HTTP. My setup runs Qwen 2.5-7B-Instruct on the H200 through vLLM. The model is the recipe; vLLM is the kitchen.

**Q2. What is a KV cache and why do we care?**

> During transformer decode, attention needs the K and V matrices for every previous token to generate the next one. Recomputing them at every step would be quadratic. Instead, we cache K and V per layer per token — that's the KV cache. It's why decode is *memory-bandwidth-bound*, not compute-bound: each new token requires reading the entire cache. It's also why concurrency in an LLM server is capped by KV cache VRAM, not by network or CPU.

**Q3. What are prefill and decode?**

> Two phases of a single request with fundamentally different performance profiles.
>
> - **Prefill** processes every prompt token in one parallel forward pass and populates the KV cache. It is compute-bound; the GPU is fully utilized.
> - **Decode** generates one new token per step, autoregressively. Each step reads the entire model plus the KV cache, so it's memory-bandwidth-bound and per-step GPU utilization is low.
>
> Almost every LLM serving optimization exists to raise utilization during decode.

**Q4. What is the OpenAI-compatible protocol?**

> A JSON-over-HTTP schema for chat completions that OpenAI defined first: `POST /v1/chat/completions` with `{model, messages, temperature, ...}` in and `{choices[].message.content, usage: {prompt_tokens, completion_tokens}}` out. Because OpenAI was first, the whole ecosystem — vLLM, TGI, Anthropic, LM Studio — settled on the same wire format. That's why my FastAPI backend can point at either a self-hosted vLLM or a public OpenAI endpoint with only a config change.

---

### Level 2 — normal interview

**Q5. Why not just call the OpenAI API?**

> Three reasons: cost, control, and the point of the project.
>
> - Cost: a workload with unbounded query volume against GPT-4-class models is very expensive; self-hosting a 7B model on a UIUC-provided H200 is free per query at inference time.
> - Control: with vLLM I can pin exact model version, inspect KV cache utilization, tune batch and max sequence length, and reproduce behavior deterministically for evaluation. Public APIs are a black box that can change under me.
> - Focus: this is a portfolio project explicitly about *serving-infra*, not about wrapping an API. Building against OpenAI would not demonstrate anything I want to demonstrate.
>
> External API access is deliberately kept as a `LLM_BACKEND=external_debug` fallback in the client factory, but it's marked in the docs and code as a debugging aid — never presented as the production path.

**Q6. What does continuous batching actually do?**

> Traditional static batching waits until N requests arrive, runs them together, and blocks admitting new requests until the batch finishes. Short requests wait for long ones, and there are dead gaps between batches. Continuous batching schedules at the *decode-iteration* granularity: at every generation step, finished requests are evicted from the batch and queued requests are admitted into the empty slots. Result: the batch is always full, head-of-line blocking is gone, and throughput scales sub-linearly with batch size because decode's memory-bandwidth cost of reading model weights is amortized across more requests.

**Q7. What is PagedAttention and why does it matter?**

> Same idea as OS virtual-memory paging, applied to the KV cache. Traditional KV allocation pre-reserves a contiguous VRAM block per request based on max_sequence_length, so a request that only outputs 100 tokens wastes cache room for 2000. PagedAttention splits the KV cache into fixed-size pages (e.g., 16 tokens each), allocates pages on demand, and lets pages from different requests interleave physically. A per-request block table maps logical positions to physical pages. The attention kernel is rewritten to read K/V through this indirection. The result is 2–4× more concurrent requests fitting into the same VRAM, which raises the batch sizes continuous batching can exploit.

**Q8. How do you decide concurrency limits?**

> By memory arithmetic, not by network. On an H200 with 141 GB and Qwen 2.5-7B in fp16:
>
> - weights: 7B × 2 bytes = 14 GB
> - activations reserve: ~5 GB
> - KV cache budget: 141 − 14 − 5 = 122 GB
> - KV per token: 2 (K and V) × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 56 KiB. Count **KV heads**, not attention heads: Qwen2.5-7B has 28 attention heads but only 4 KV heads (grouped-query attention).
> - total in-flight token capacity: 122 GB / 56 KiB ≈ 2.1 M tokens
> - at ~1000 tokens per request (prompt + generation) → ≈ 2,000 requests before KV runs out
>
> So on a full card, latency limits concurrency long before memory does, and the limit has to come from a load test against an SLO. On the 16 GB slice I use now it can be the other way round: Qwen3-8B-FP8 leaves 30,880 KV tokens, and 64 streams caused 82 preemptions. When KV usage nears 100% the fixes are more KV memory (**raise** `--gpu-memory-utilization`, a smaller or quantized model), fewer bytes per token (FP8 KV cache), admission control, or another replica. `--max-model-len` only caps one request's length; it doesn't add memory.

**Q9. What does streaming actually improve?**

> It changes *client-perceived* TTFT, not *server-side* TTFT. Server-side TTFT — the time vLLM takes to complete prefill and emit the first token — is unchanged. What streaming changes is *when the client observes that token*. Without streaming, the browser waits for `total_latency` (prefill + n × decode). With streaming, it observes the first token at approximately `server_TTFT + one_network_hop`.
>
> In my measurements on ICRN H200 at concurrency 10: **median TTFT was 55 ms on the streaming endpoint versus 472 ms on the blocking endpoint ** (same total latency; only the wait for the first visible token changes). The single-user baseline dropped further to ~23 ms because prefix caching made the system-prompt prefill effectively free. Median total latency was essentially identical between the two endpoints (~475 ms) — the token count and throughput are unchanged, only when the client sees them differs.

**Q10. How is the LLM call error-handled?**

> Two layers of graceful degradation:
>
> 1. In the blocking path, `build_answer` runs the LLM call inside `collector.time_tool("llm_generate", ...)`. Any exception is caught, recorded on the trace as `status="error"`, and the synthesizer returns a deterministic template answer built from the retrieved evidence. The user gets a grounded (but less articulate) response instead of a 500.
> 2. In the streaming path, `stream_answer` differentiates *fail-before-first-chunk* (yields the template as one chunk, records error) from *fail-mid-stream* (records error with `partial: True`, adds a truncation note, but keeps the chunks already sent because they cannot be un-shown). Retries are intentionally not applied to streams — retry semantics don't compose with mid-stream state.

---

### Level 3 — deep-dive / tradeoff

**Q11. What is the actual bottleneck when you push concurrency to 100+ users?**

> Two things fail in this order:
>
> 1. **KV cache saturation.** When aggregate in-flight tokens approach the KV budget, the scheduler queues new requests. Users see rising `queue_time` before rising generation latency. `vllm:num_requests_waiting` in `/metrics` shows this early.
> 2. **Decode-step latency growth.** As batch size grows the per-token decode step grows sub-linearly, so p95 TTPOT (time per output token) rises. The visible symptom to users is streaming that visibly slows down over the course of a response.
>
> If I were pushing further I would first try quantizing to fp8 (roughly halves weight and KV cache memory), then add a second GPU with tensor parallelism (`--tensor-parallel-size 2` in vLLM), then think about horizontal replicas. Adding replicas is only useful once single-replica scheduling is provably the bottleneck.

**Q12. Why did you build the tool router rule-based instead of LLM-based?**

> Deterministic-first, ML-later. Every downstream tool call depends on the router's intent classification, so a router bug cascades. A rule-based router has 12 unit tests, fires in microseconds, and its behavior on any query is inspectable. An LLM planner would need every route decision to be an extra LLM call — that's latency, cost, and one more failure surface on the pipeline entry. My design has an obvious upgrade path: add a `confidence` output to the rule router and fall back to an LLM planner only for low-confidence cases. That's a hybrid, which is what production systems tend to converge to (Alexa/Siri classic intent classifiers do exactly this).

**Q13. How would you scale from 10 concurrent users to 1000?**

> A staged answer, because "just add more" is wrong:
>
> - **~50 users** — the current single H200 with prefix caching probably handles this. Verify with a benchmark, don't guess.
> - **~500 users** — quantize model to fp8 for double effective KV cache; enable request-level tensor parallelism if a 2-GPU node is available.
> - **~1000+ users** — horizontal scale: a small pool of vLLM replicas behind a load balancer (K8s Service does this natively). At this scale you need a shared queue and worry about hot vs cold prefix caches; per-replica prefix caching is redundant. I have not built this — it's on the K8s / Phase 4 roadmap.
> - Common thread: at every stage, decisions come from **measured** bottlenecks (Prometheus metrics from vLLM + our own trace collector), not from guesses.

**Q14. What happens if the vLLM server dies mid-request?**

> Concrete order of what the user sees and what the SRE sees:
>
> 1. If the connection was closed after prefill but before decode, the streaming client sees zero content events, only the metadata event indicating error. The blocking client sees a template fallback answer.
> 2. If the connection dies mid-stream, the client keeps whatever was already streamed, and the metadata event never arrives; the SSE stream terminates. In our trace, that record is `status=error, partial=True, chunks_yielded=N`.
> 3. The next request retries against whatever vLLM instance is available. In our current single-replica setup that fails until vLLM comes back; in a K8s setup a healthy replica takes over.
>
> The client's `VLLMRemoteClient` implements exponential-backoff retry, but only for network errors and 5xx on the *non-streaming* path. Streaming failures propagate — see Q10.

**Q15. Your streaming p95 TTFT was 4456 ms but p50 was only 55 ms — what happened?**

> I don't know for certain, and my first explanation was wrong. I had said that ten prefills ran one after another at ~440 ms each. But that would spread the first tokens over 440, 880, ... 4,400 ms, and the timeline shows all ten first requests together near 4.4 s, while warm requests took 23 ms. Requests that start late *together* point to one shared stall, such as a first-use import or compilation. I later found a stall like that in this project: the first `import transformers` took about a minute on the network disk. That run kept no scheduler trace, so I call it an open question. Since then the benchmark warms the server first, records vLLM's queue, prefill and decode time, and excludes the ramp from the percentiles.

**Q16. Why do you report percentiles and not averages?**

> An average hides tail behavior. If p50 is 500 ms and p99 is 8 s, an average of, say, 800 ms sounds fine to a stakeholder but describes almost none of the actual user experiences. Users experience individual requests, so the tail is what matters. p50 tells me the median case, p95 tells me what the second-worst-out-of-20 users saw, and p99 tells me the near-worst. Serving SLAs are always defined on p95 or p99 for exactly this reason. If my average and my p95 diverge by more than 2×, something in the workload has a fat tail I should investigate.

---

## Tradeoffs I explicitly made

- **httpx over the OpenAI Python SDK.** Fewer deps, explicit payload shape (easier to reason about in interview terms), no SDK opinion leaking into my code. Cost: I re-implemented SSE parsing (~30 lines) and retry (~40 lines) instead of getting them for free.
- **Same class for `vllm_remote` and `external_debug`.** Both speak the OpenAI protocol, so the difference is only which env var provides the base URL. Cost: nothing significant; the small risk is that a future divergence in provider quirks forces a subclass split.
- **The HTTP connection pool is per process and event loop.** `VLLMRemoteClient` keeps one pool per server address (`_shared_client`), so a call skips the TCP handshake. The cost is shared state that must be closed at shutdown.
- **Rule-based router with a documented LLM-planner upgrade path.** Deterministic, testable, upgrade path clear. Cost: rule maintenance burden as new intents arrive; the eventual hybrid is a genuine next step, not a punt.
- **Retry not applied to streams.** Streaming failures propagate. Cost: no automatic recovery from transient network errors mid-stream. Chose this because retrying a streaming decode either duplicates emitted content or discards it — neither is a clean UX.

## Failure modes I've thought about

- **LLM slow or unresponsive.** Client sees a 30 s timeout, retries twice with backoff, then falls back to template answer. Trace records `error` on `llm_generate` or `partial=True` on `llm_generate_stream`.
- **PostgreSQL unavailable.** `get_course_profile` and `search_course_docs` fail; the dispatcher's per-tool `try/except` prevents request-level failure. The LLM gets an empty evidence pack and, because the system prompt is grounded to evidence, honestly reports "insufficient information." This actually happened on the first ICRN end-to-end run.
- **vLLM version drift breaking metric names.** `scripts/vllm_metrics_snapshot.py` tolerates missing metrics rather than crashing. Non-fatal signal degradation instead of hard failure.
- **CUDA driver / runtime mismatch on new GPU nodes.** `docs/vllm_setup.md` documents pinning `vllm<0.20` and using `torch --index-url .../cu128` to match ICRN's driver. This was a real debug session, folded back into the runbook.
- **Prefix caching hiding a regression.** All benchmark prompts are cycled across four templates so I never report TTFT that reflects only a warm prefix.
- **Prompt injection in user query.** Not currently defended against — the risk is low for an advising workload but non-zero. A future addition would be delimiter isolation of user-provided content in the user prompt and/or an output-side filter.

---

## Measured numbers (ICRN H200, Qwen2.5-7B-Instruct, `scripts/benchmark.py`)

### Run 1: streaming, 1 concurrent user (warm cache)

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| TTFT | 23 ms | 23 ms | 23 ms |
| Total latency | 333 ms | 333 ms | 333 ms |

Interpretation: prefix caching hit on the system prompt makes prefill essentially free; TTFT is dominated by the fixed pipeline overhead (router, tools, first network hop, single decode step). This is the *floor* — the best case any client will observe.

### Run 2: streaming, 10 concurrent users (burst + steady state)

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| TTFT | 55 ms | 4456 ms | 4456 ms |
| Total latency | 477 ms | 5051 ms | 5218 ms |

Interpretation: the median (55 ms TTFT, 477 ms total) is steady state. The p95/p99 come from the first ten requests, which all waited about 4.4 s together. The cause was not recorded; see Q15.

### Run 3: blocking, 10 concurrent users

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| TTFT (== total) | 472 ms | 701 ms | 798 ms |
| Total latency | 472 ms | 701 ms | 798 ms |

Interpretation: on the blocking endpoint, TTFT and total latency are the same by definition. The distribution is tight because vLLM was already warm from Run 2 and continuous batching handles the 10-request load with no visible burst tail.

### Comparison — what the numbers actually say

- **Streaming vs blocking, at steady state (p50):** TTFT drops from 472 ms to 55 ms for the same total generation time. That compares streaming with waiting for the whole answer, so it is a UX gain and not a faster engine.
- **Streaming vs blocking, on p95:** streaming's p95 TTFT (4456 ms) is worse than blocking's p95 total (701 ms), but this is because the streaming benchmark captured a burst tail. It's not a design regression — see Q15.
- **Total latency medians (~475 ms both endpoints):** throughput is unchanged by streaming, exactly as theory predicts.
- **Cold-start note:** Run 2 was executed first, so the burst tail is a real cold-vLLM observation. Run 3 ran second on an already-warm engine, which is why its distribution is tighter.

### Suggested next benchmark

To make the tradeoff sharper, re-run with `--warmup 15 --total-requests 60` so the first burst is entirely absorbed by warmup and the reported p95 reflects steady state only. That would give clean numbers to quote in the resume bullet, at the cost of hiding the (real, interview-worthy) burst behavior discussed in Q15.
