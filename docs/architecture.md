# Architecture

Status: Implemented (v1); open items are listed at the end

## Request Path

```text
browser
  -> nginx: static UI, rate limit, security headers
  -> FastAPI route (`api/`): validation, admission slot
  -> advising service
       -> rule-based router (uses the last questions for follow-ups)
       -> dispatcher -> structured tools + pgvector retrieval -> PostgreSQL
       -> database connection returned
       -> LLM through the unified client, behind a circuit breaker
          (or the evidence answer, if there is no working LLM)
  -> JSON or SSE; `answer_mode` says how the text was produced
```

The route layer owns HTTP parsing and response types. Business orchestration stays in `services/`; database models and sessions stay in `db/`; source ingestion stays in `ingestion/`. This separation lets tool, retrieval, and synthesis behavior be tested without putting business logic inside FastAPI handlers.

## Current Status

The status table lives in the [README](../README.md#current-status) so that there is only one copy. Evidence: [launch_v1_report.md](launch_v1_report.md).

## Failure Behaviour

| Failure | What the user gets | Mechanism |
|---|---|---|
| LLM down or slow | Cited answer from course data, labelled | Fallback; circuit breaker after repeated failures; timeouts are not retried |
| LLM dies mid-stream | Text so far, marked as cut off | `answer_mode: llm_truncated`; no retry, which would duplicate text |
| Too many chats | Fast 503 with `Retry-After` | Admission control |
| Database down | 503 before any stream byte; the pod leaves the Service but is not restarted | Tools run before the response starts; `/ready` checks the database, `/health` does not |
| New pod with an empty or outdated database | Waits until the corpus is loaded | `scripts.bootstrap` under an advisory lock, in one transaction |
| Wrong production settings | The process refuses to start | `app/config.py` |

## Implemented Components

### API and service layer

- `backend/app/api/`: thin FastAPI route handlers.
- `backend/app/services/advising_service.py`: coordinates routing, tool execution, synthesis, tracing, and streaming.
- `backend/app/services/tools/router.py`: deterministic intent detection and `ToolPlan` creation.
- `backend/app/services/tools/dispatcher.py`: explicit tool execution with per-tool failure isolation.
- `backend/app/services/tools/trace.py`: per-tool arguments, latency, status, and result summaries for debug responses.
- `backend/app/services/answer_synthesis.py`: prompt-driven LLM synthesis with deterministic fallback when generation fails before output begins.

### Data and retrieval layer

- SQLAlchemy models for `courses`, `instructors`, `gpa_stats`, `course_chunks`, `eval_runs`, and `eval_results`.
- A versioned corpus snapshot (`data/corpus.v1.json`) loaded by `scripts.bootstrap`; hand-written career tags in `ingestion/career_tags.py`.
- Section-aware course chunking and embedding persistence.
- Semantic pgvector search with course filters, keyword fallback, and citation-oriented retrieval results.

### LLM serving and streaming

- `LLMClient` abstraction with deterministic mock, self-hosted `vllm_remote`, and isolated `external_debug` configurations.
- OpenAI-compatible `/v1/chat/completions` integration with retries only for non-streaming connection and 5xx failures; reasoning (`<think>`) text is disabled and filtered.
- Streaming deliberately avoids automatic retry because retrying after partial output could duplicate or corrupt the response.
- `POST /api/chat/stream` emits content events, one metadata event containing citations and trace data, then `[DONE]`.
- The React application consumes this POST-based SSE stream through `fetch`, not browser `EventSource`, because the request includes a JSON body.

## Not Claimed

Qwen3-32B serving, any answer-relevance percentage, GPU compute utilization, and public or multi-node Kubernetes operation. None has an artifact.

## Next

1. Run this version against vLLM on ICRN and record the LLM and vLLM dashboard panels.
2. Label retrieval questions without looking at results first (v3), then evaluate generated answers.
3. Host it publicly with managed PostgreSQL; scale vLLM on queue depth.
