# IlliniGuide Serve — MLOps / ML Infrastructure Interview Handbook

Status: Living interview-preparation document  
Scope: Public repository + saved benchmark artifacts + explicitly labeled analytic estimates  
Last reviewed: 2026-12-12

## 0. How to use this document

This handbook has two goals:

1. Build a correct mental model of IlliniGuide from browser request to GPU token generation.
2. Make every interview claim defensible from code, tests, or a saved artifact.

### 0.1 Evidence labels

Every important claim belongs to one of these categories:

| Label | Meaning | Interview use |
|---|---|---|
| **Publicly verified** | Supported by repository code, tests, configuration, Git history, or saved artifacts | May be stated directly and demonstrated from the public repository |
| **Public measured baseline** | A saved public benchmark/evaluation result | Quote only with its exact model, workload, sample count, and endpoint |
| **Analytic / exercise** | A number derived from a formula or public model config (e.g., Qwen3-32B KV bytes/token) for practice | Use to show reasoning; never call it a measured result |
| **Proposed** | A production design or next implementation step | Introduce with “I would,” not “I built” |
| **Unknown** | Evidence was not retained or cannot be disclosed | Say what evidence would be required; do not invent it |

### 0.2 Evidence policy (revised 2026-12-12)

Earlier drafts of this handbook described a "confidential / user-attested" Qwen3-32B BF16 deployment with 65–70% GPU utilization. No code, log, or artifact in this repository supports that claim, and the GPU now available (an H200 **MIG 1g.18gb slice**: 16 GiB, 16 SMs) cannot reproduce it — Qwen3-32B needs ~61 GiB in BF16 and ~19 GiB even in AWQ-int4. Those statements were therefore removed. Everything below is either public and verifiable or explicitly labeled as analytic.

> “Everything I say about performance is backed by a saved artifact in the repo. Where I reason about a bigger model, like Qwen3-32B, I say it is arithmetic from the public config, not something I ran.”

### 0.3 Serving evidence—do not mix their numbers

| Evidence | Model and hardware | What it supports |
|---|---|---|
| Historical gateway benchmark (2026-07 notes) | Qwen2.5-7B-Instruct FP16 via vLLM on an ICRN H200 allocation; end-to-end through FastAPI; concurrency 10 | Client-observed TTFT/latency through the full app (see `docs/llm_serving_design.md`) |
| **Engine benchmark (2026-12, measured)** | vLLM 0.19.1 on an H200 MIG 1g.18gb slice; Qwen2.5-3B (BF16/block-FP8/FP8-KV), Qwen2.5-7B (block-FP8/AWQ), Qwen3-8B-FP8; concurrency 1–64 | Throughput/latency/goodput curves, quantization and prefix-caching A/Bs, a quality gate (which rejected vLLM's online FP8 as garbage-producing), KV capacity, preemptions, MBU — `docs/inference_optimization_report.md` |
| Analytic exercises | Qwen3-32B and other public configs | KV bytes/token, weight memory, capacity math (`backend/scripts/capacity_model.py`) — never results |

---

## 1. What is IlliniGuide?

IlliniGuide Serve is a self-hosted academic-advising application for UIUC ECE/CS students. It combines deterministic course tools, PostgreSQL/pgvector retrieval, citation-aware answer synthesis, and an OpenAI-compatible vLLM serving boundary. The frontend supports chat, comparison, and recommendation flows; the backend routes each request to explicit tools before asking the model to synthesize a natural-language answer.

It is not merely a ChatGPT wrapper because the LLM does not own course facts or recommendation scoring. Structured facts come from PostgreSQL, document evidence comes from retrieval, routing is deterministic, and tool results can be inspected in a debug trace. The model’s primary job is language synthesis over evidence.

### 1.1 User problem and capabilities

- Intended users: UIUC ECE/CS students exploring courses, prerequisites, GPA history, comparisons, and career-oriented recommendations.
- Deterministic capabilities: course normalization and lookup, GPA aggregation, prerequisite checks, comparison, recommendation scoring, and tool routing.
- Retrieval capability: section-based course chunks are embedded, stored in pgvector, retrieved with optional course filters, and converted into citations.
- LLM capability: intent-specific answer synthesis and streaming generation through a unified client abstraction.
- Safety behavior: low-confidence or missing evidence can produce an abstention/note; LLM failures can fall back to deterministic templates.

### 1.2 30-second interview answer

> “IlliniGuide is a self-hosted academic-advising system for UIUC ECE and CS students. A React client calls a layered FastAPI backend that deterministically routes requests to six structured tools for course facts, prerequisites, GPA data, comparison, recommendation, and document search. PostgreSQL and pgvector provide structured and semantic evidence, and a Qwen model served through vLLM synthesizes a streaming answer. The key design choice is that the LLM explains retrieved or computed facts rather than inventing them.”

### 1.3 90-second interview answer

> “I built IlliniGuide as an academic-advising workload, but the engineering focus is online LLM serving. The browser sends a chat request to FastAPI, where a rule-based router selects an intent and a dispatcher invokes explicit tools. Structured course and GPA facts come from PostgreSQL; free-form course questions use a handwritten RAG path with section-based chunks, 384-dimensional MiniLM embeddings, metadata filters, and a pgvector HNSW index. The resulting evidence is passed to an intent-specific prompt, and a unified LLM client calls a self-hosted vLLM OpenAI-compatible endpoint. The streaming path uses SSE so the client sees tokens before generation finishes. I also instrumented HTTP latency, per-tool latency, LLM latency, retrieval latency, and TTFT, and designed deterministic fallbacks for LLM failures. I then benchmarked the inference engine on its own: on a 16 GB H200 MIG slice, a quality gate caught vLLM's online FP8 producing garbage, so I quantized offline to block FP8, which gave 1.33× decode speed at batch 1 and 1.16× throughput at 64 concurrent streams, and prefix caching for the shared system prompt gave 5.3× throughput under load. Every number has a saved artifact.”

### 1.4 Three-minute technical answer

> “The system has four critical planes. First is the client/API plane: React uses JSON endpoints for comparison and recommendation and an SSE endpoint for streaming chat. FastAPI handlers remain thin and delegate to an advising service. Second is orchestration: a deterministic regex-based router assigns one of four intents, and a sequential dispatcher calls six typed tool functions. I chose deterministic routing because the intent set is small and errors are inspectable; an LLM router would add latency, cost, and another failure mode.
>
> “Third is the evidence plane. SQLAlchemy models represent courses, instructors, GPA aggregates, vector chunks, and evaluation runs/results. Structured tools query normalized tables. The RAG path creates semantic course sections rather than arbitrary fixed-token windows, generates normalized 384-dimensional embeddings, then performs cosine search through pgvector with course metadata filtering and a low-confidence fallback. That keeps retrieval and generation independently testable.
>
> “Fourth is serving. All generation goes through an `LLMClient` abstraction with mock, self-hosted vLLM, and external-debug modes. vLLM performs continuous batching: active sequences enter and leave the decode batch dynamically. PagedAttention stores KV cache in blocks instead of requiring one contiguous worst-case reservation per sequence. On our 16 GiB H200 MIG slice, memory decides everything: Qwen2.5-7B in BF16 is 14.2 GiB of weights and leaves no room for KV cache, so 7B/8B models only serve when quantized. Qwen3-8B-FP8 has 8 KV heads, 144 KiB of KV per token, and only 30,880 KV tokens after weights — at 64 concurrent requests the pool hit 100% and vLLM preempted 82 times. Calibrated FP8 KV cache took it to 70,944 tokens: zero preemptions, TTFT p50 3.8 → 0.93 s, +32% throughput, but TPOT then rose past the SLO, so the next limit is admission control. Safe concurrency depends on total live tokens, not HTTP connections.
>
> “At the application boundary, I distinguish failures before the first streamed token from failures after partial output. Before the first token, the service can return a grounded template fallback. After partial output, it cannot safely retry without duplicate or contradictory tokens, so it marks the trace as partial and terminates. I already moved blocking database/embedding work off the event loop (with a regression test) and added gateway admission control that sheds load with 503 + Retry-After; for production I would drive that limit from vLLM queue depth and KV utilization, verify HNSW query plans, deploy independent CPU and GPU pools, and define separate availability, TTFT, total-latency, and grounding-quality SLOs.”

---

## 2. Repository map

### 2.1 Runtime map

| Path | Responsibility | Important symbols | Called by / calls | Critical path |
|---|---|---|---|---|
| `frontend/src/pages/ChatPage.tsx` | Chat UI state and cancellation lifecycle | `ChatPage` | User → `lib/api.ts` | Yes |
| `frontend/src/lib/api.ts` | HTTP/SSE client and event parser | chat/compare/recommend helpers | Pages → FastAPI | Yes |
| `backend/app/main.py` | FastAPI application and router registration | `app` | Uvicorn → API routers | Yes |
| `backend/app/api/chat.py` | Blocking and streaming chat endpoints | `chat`, `chat_stream` | HTTP → advising service | Yes |
| `backend/app/api/compare.py` | Structured comparison endpoint | `compare` | HTTP → advising service | Yes |
| `backend/app/api/recommend.py` | Structured recommendation endpoint | `recommend` | HTTP → advising service | Yes |
| `backend/app/services/advising_service.py` | End-to-end orchestration and response shaping | `build_chat_response`, `build_chat_response_stream` | API → router/dispatcher/synthesis | Yes |
| `backend/app/services/tools/router.py` | Deterministic intent classification | router function and patterns | Advising service → route decision | Yes |
| `backend/app/services/tools/dispatcher.py` | Sequential tool execution and trace capture | dispatcher and result container | Router → tools | Yes |
| `backend/app/services/tools/*.py` | Six independent domain tools | profile, GPA, prereq, compare, recommend, search | Dispatcher → DB/RAG | Yes |
| `backend/app/services/tools/schemas.py` | Internal typed tool input/output dataclasses | tool result schemas | Tools/dispatcher | Yes |
| `backend/app/services/answer_synthesis.py` | LLM synthesis, streaming, deterministic fallback | `build_answer`, `stream_answer` | Advising service → LLM | Yes |
| `backend/app/services/llm/client.py` | Unified backend selection | `LLMClient`, `create_llm_client` | Synthesis → selected backend | Yes |
| `backend/app/services/llm/vllm_backend.py` | OpenAI-compatible HTTP/SSE transport | `VLLMRemoteClient` | Client abstraction → vLLM | Yes |
| `backend/app/services/rag/chunker.py` | Section-based course chunk construction | `chunk_course` | Ingestion → chunks | Offline |
| `backend/app/services/rag/embeddings.py` | Mock and MiniLM embedding adapters | `EmbeddingClient` | Ingestion/retriever | Yes for RAG |
| `backend/app/services/rag/pgvector_retriever.py` | Cosine ANN query and filters | pgvector retrieval function | Search tool → PostgreSQL | Yes for RAG |
| `backend/app/db/models.py` | ORM schema and vector index declaration | SQLAlchemy models | Tools/retriever/ingestion | Yes |
| `backend/app/db/session.py` | Engine, session, and pool configuration | session dependency | API → DB | Yes |
| `backend/app/observability/metrics.py` | Prometheus metric definitions/observation | HTTP/tool/LLM/TTFT metrics | Middleware/services → `/metrics` | Operational |
| `backend/app/services/rag/eval.py` | Retrieval-only evaluation runner | evaluation cases/report | Offline evaluation | Offline |
| `infra/prometheus/prometheus.yml` | Backend/vLLM scrape targets | Prometheus jobs | Prometheus | Operational, unverified live |
| `infra/grafana/**` | Provisioned dashboard assets | panels/datasource | Grafana | Operational, unverified live |
| `docker-compose.yml` | Local PostgreSQL only | Postgres service | Developer environment | Not full runtime |

### 2.2 The files to know before an interview

| Priority | File | Why |
|---|---|---|
| P0 | `backend/app/services/advising_service.py` | Owns the complete request pipeline and streaming response shape |
| P0 | `backend/app/services/tools/router.py` | Explains deterministic routing and intent priority |
| P0 | `backend/app/services/tools/dispatcher.py` | Explains tool isolation, ordering, errors, and trace data |
| P0 | `backend/app/services/answer_synthesis.py` | Explains evidence-to-answer boundary and fallback semantics |
| P0 | `backend/app/services/llm/vllm_backend.py` | Explains HTTP/SSE, retries, timeouts, and vLLM boundary |
| P0 | `backend/app/services/rag/pgvector_retriever.py` | Explains vector search, filters, distance conversion, and abstention |
| P0 | `backend/app/db/models.py` | Explains schema, relationships, vector dimension, and HNSW index |
| P0 | `backend/app/services/tools/recommend_tools.py` | Contains the largest current query-scaling risk |
| P1 | `backend/app/services/rag/chunker.py` | Shows domain-aware chunking rather than blind token slicing |
| P1 | `backend/app/services/rag/embeddings.py` | Shows embedding parity risk and mock/real separation |
| P1 | `backend/app/services/llm/prompt_templates.py` | Shows how structured evidence is constrained in prompts |
| P1 | `backend/app/observability/metrics.py` | Defines application metrics and label boundaries |
| P1 | `frontend/src/lib/api.ts` | Shows SSE parsing and client-side abort behavior |
| P1 | `backend/app/db/session.py` | Shows synchronous connection management |
| P1 | `backend/app/services/rag/eval.py` | Separates retrieval evaluation from answer evaluation |
| P2 | `docs/benchmark_report.md` | Public benchmark provenance and limitations |
| P2 | `docs/rag_design.md` | RAG design rationale and status |
| P2 | `infra/grafana/dashboards/illiniguideserve.json` | Intended operational dashboard—not proof of a live dashboard |

---

## 3. End-to-end architecture

### 3.1 Detailed current-state diagram

```mermaid
flowchart LR
  subgraph Client[Client process]
    UI[React pages]
    APIClient[Fetch + SSE parser]
    UI --> APIClient
  end

  subgraph Backend[FastAPI process]
    Routes[Thin API routes]
    Advising[Advising service]
    Router[Deterministic router]
    Dispatcher[Sequential dispatcher]
    Tools[Six structured tools]
    Synth[Answer synthesizer]
    Metrics[Prometheus instrumentation]
    Routes --> Advising --> Router --> Dispatcher --> Tools
    Dispatcher --> Synth
    Routes -. observations .-> Metrics
    Tools -. observations .-> Metrics
    Synth -. observations .-> Metrics
  end

  subgraph Data[PostgreSQL storage boundary]
    Tables[(Course/GPA/prerequisite data)]
    Chunks[(course_chunks Vector 384)]
    HNSW[HNSW cosine index]
    Chunks --- HNSW
  end

  subgraph Model[GPU inference process]
    VAPI[vLLM OpenAI-compatible API]
    Scheduler[Continuous-batching scheduler]
    GPU[Qwen model + KV cache on H200]
    VAPI --> Scheduler --> GPU
  end

  APIClient -->|JSON or HTTP SSE| Routes
  Tools -->|SQLAlchemy sync queries| Tables
  Tools -->|query embedding + cosine search| HNSW
  Synth -->|OpenAI-compatible HTTP/SSE| VAPI
  GPU -->|tokens| Synth
  Synth -->|SSE content, metadata, done| APIClient
  Metrics -->|/metrics| Prom[(Prometheus, config present)]
  Prom --> Graf[Grafana assets, live status unverified]
```

Boundaries:

- Browser ↔ FastAPI is a network boundary.
- FastAPI ↔ PostgreSQL is a storage/network boundary.
- FastAPI ↔ vLLM is an independent HTTP process boundary.
- vLLM ↔ H200 is the GPU runtime boundary.
- The current Compose file launches PostgreSQL only; it is not a full-system deployment.

### 3.2 Thirty-second whiteboard diagram

```text
React
  │ HTTP/SSE
FastAPI route
  │
router → dispatcher → tools → PostgreSQL/pgvector
                         │ evidence
                         ▼
                answer synthesizer
                         │ OpenAI-compatible API
                    vLLM → H200
                         │ streamed tokens
                         └──────────────→ browser
```

---

## 4. Request lifecycle

### 4.1 Common lifecycle

1. React creates a typed request and optionally an `AbortController`.
2. `frontend/src/lib/api.ts` sends JSON to FastAPI. Streaming chat reads the response body and parses SSE frames.
3. Pydantic API schemas validate HTTP shape. Invalid requests fail before business logic.
4. A thin route obtains a synchronous SQLAlchemy session and calls `advising_service`.
5. The rule router normalizes the query and applies intent patterns in priority order: prerequisite → recommendation → comparison → course QA.
6. The dispatcher executes the intent’s tool plan sequentially and records tool status/latency.
7. Tools return typed internal dataclasses. Validation is explicit/manual; calling them “generic Pydantic schema-validated tools” would overstate the implementation.
8. The answer synthesizer converts tool evidence into intent-specific messages and calls the unified LLM client.
9. The selected client is `mock`, `vllm_remote`, or `external_debug`.
10. Blocking chat returns a `ChatResponse`. Streaming chat emits `content`, then `metadata`, then `done` SSE events.

### 4.2 Request categories

| Request | Route/intent | Tool/data path | Output | Important errors/latency |
|---|---|---|---|---|
| “Tell me about ECE 391” | Chat → course QA | Search-docs → query embedding → pgvector, then LLM | Answer + retrieved citations | Embedding parity, vector query, LLM queue/prefill/decode |
| “Can I take CS 225?” | Chat → prerequisite | Prerequisite tool → structured course facts, then LLM | Eligibility explanation | Missing/ambiguous prerequisite data; no guarantee of RAG citations |
| “Compare ECE 391 and CS 341” | Chat or `/compare` | Comparison tool composes profile/GPA lookups | Structured comparison; chat may synthesize prose | Repeated queries; current implementation can issue about ten queries for two courses |
| “Recommend systems courses” | Chat or `/recommend` | Full course scan → per-candidate prereq/GPA signals → scoring | Ranked courses and explanations | Current N+1 pattern can reach roughly `1 + 2N` queries; major scale risk |
| “Find course documents about CUDA” | Course QA/search tool | Metadata-aware semantic search with keyword fallback | Ranked chunks + notes/citations | Wrong embedding backend, ANN miss, low-confidence abstention |
| Any LLM-synthesized answer | All chat intents | Tool evidence → prompt → LLM client → vLLM | Blocking text or streamed chunks | Non-stream retries transport/5xx; stream does not retry after output begins |

### 4.3 Inputs, outputs, and transformations at each arrow

| Arrow | Input | Transformation | Output | Failure behavior |
|---|---|---|---|---|
| Browser → API | User string, debug flag, optional endpoint fields | JSON serialization | HTTP request | Abort/network error is surfaced client-side |
| API → service | Pydantic request + DB session | Thin delegation | Service response/iterator | Pydantic 4xx or mapped server error |
| Service → router | Raw query | Normalization + ordered regex signals | Intent and extracted IDs | Wrong route is possible; no learned confidence score |
| Router → dispatcher | Intent + query + IDs | Build fixed tool plan | `DispatchedResults` | Per-tool errors are traced; behavior depends on tool |
| Dispatcher → DB/RAG | Typed arguments | SQL/embedding/vector search | Structured facts or retrieved docs | Missing data becomes empty/notes; DB errors can propagate |
| Evidence → prompt | Results + original query | Intent-specific serialization and constraints | LLM messages | Prompt can grow; no independent entailment checker |
| Prompt → vLLM | OpenAI-compatible payload | Queue → prefill → iterative decode | Text/token deltas + usage | Timeout, 4xx, 5xx, OOM, process failure |
| Service → browser | Answer, citations, debug metadata | JSON or SSE framing | UI state | Mid-stream failure may leave partial text |

### 4.4 Cancellation caveat

**Publicly verified:** The frontend can abort its fetch.  
**Unknown:** The repository does not prove end-to-end cancellation propagation from browser disconnect through FastAPI/httpx to vLLM scheduler removal. A production verification requires correlating one request ID across client, backend, vLLM metrics/logs, and GPU queue state.

---

## 5. Router, dispatcher, and tools

### 5.1 Why the split exists

- Router answers: “Which intent and tool plan applies?”
- Dispatcher answers: “How are tool calls executed, timed, and isolated?”
- Tools answer: “How is one domain operation performed?”
- Synthesizer answers: “How are verified results presented in natural language?”

This separation keeps the HTTP layer thin, makes tools independently testable, and prevents the model from obtaining arbitrary database access.

### 5.2 Current properties

| Property | Current behavior |
|---|---|
| Routing | Deterministic, ordered regex/pattern matching |
| Tool count | Six domain tools |
| Registration | Explicit code, not a dynamic plugin registry |
| Schemas | API Pydantic models; internal frozen dataclasses/manual checks |
| Invocation | Synchronous and sequential for current DB/tool operations |
| State | Tools are function-like; DB session is request-scoped state |
| Concurrency | Tools in one plan are not run concurrently |
| Malformed LLM tool call | Not applicable: current LLM does not generate executable tool calls |
| Debugging | Per-tool name, status, and latency can be exposed in debug trace |

### 5.3 Design-defense answers

**Why not let the LLM decide everything?**  
The intent set is small and deterministic. An LLM router would add latency, nondeterminism, cost, and prompt-injection risk. More importantly, course facts and prerequisite rules should come from typed data, not parametric memory.

**Why separate router and dispatcher?**  
Classification policy changes independently from execution mechanics. The dispatcher centralizes timing, error capture, and result assembly, so those concerns do not leak into every router branch.

**Why not expose SQL directly to the LLM?**  
Generated SQL expands the security surface and makes correctness hard to bound. Explicit tools create least-privilege query paths with testable inputs and outputs.

**Why six tools instead of one generic tool?**  
Each operation has different validation, data dependencies, and failure semantics. A generic tool would hide those differences and become a shallow module. The cost is more interfaces and some duplicated queries.

**What if routing is wrong?**  
The result can be irrelevant even if every component succeeds. Detect it through a labeled router test set, per-intent confusion matrix, user correction signals, and a fallback route when confidence is ambiguous.

**How would this evolve to 100 tools?**  
Do not add 100 regex branches. Introduce hierarchical routing: deterministic top-level domains, then a constrained classifier over a small candidate set. Store tool metadata in a registry, validate arguments with JSON Schema/Pydantic, enforce per-tool permissions/timeouts, and evaluate routing offline before deployment.

---

## 6. Data layer

### 6.1 Schema and storage

The public implementation uses PostgreSQL, SQLAlchemy, and pgvector.

| Table | Purpose | Important fields/relationships |
|---|---|---|
| `courses` | Canonical course facts | Course identifier, title, description, prerequisites, credits, career tags |
| `instructors` | Instructor records | Course-associated instructor data |
| `gpa_stats` | Aggregated GPA evidence | Course identifier, aggregate GPA/sample fields; no repository proof of all desirable lookup indexes |
| `course_chunks` | RAG units | Course ID, section type, text, metadata, `Vector(384)` embedding |
| `eval_runs` | Evaluation-run metadata | Run identity/configuration |
| `eval_results` | Per-case result | Foreign key to `eval_runs`; repository has limited cross-table FK enforcement elsewhere |

`course_chunks.embedding` declares an HNSW cosine index with `m=16` and `ef_construction=64`. The schema declaration proves intended index creation, not that every live query actually selects it.

### 6.2 Connection and transaction model

- SQLAlchemy sessions are request-scoped through FastAPI dependency injection.
- The current engine/session path is synchronous.
- Tool reads generally execute within the request transaction/session lifetime.
- There is no public reproduction of connection-pool exhaustion, lock contention, or failover.
- Connection pool sizing, overflow, timeout, and pre-ping must be measured/configured for a real deployment; defaults are not an SLO.

### 6.3 Important query patterns and risks

| Path | Pattern | Current/potential risk | Improvement |
|---|---|---|---|
| Course profile | Lookup by normalized course ID | Low if indexed/primary key | Preserve stable normalized key |
| GPA lookup | Filter/aggregate by course ID | Missing-index risk if table grows | Add/verify B-tree index and `EXPLAIN (ANALYZE, BUFFERS)` |
| Compare | Reuses profile/GPA lookup per course | Repeated round trips; roughly ten queries for two courses in current composition | Bulk fetch both IDs and aggregate once |
| Recommend | Full course scan plus per-candidate prereq/GPA work | N+1; roughly `1 + 2N`, around 735 queries for 367 courses | Set-based SQL, precomputed features, shortlist before enrichment |
| RAG | `ORDER BY embedding <=> query LIMIT k` with optional course filter | ANN plan/filter interaction; index use unproven live | Capture query plans, tune `ef_search`, add metadata indexes |

### 6.4 How to prove the HNSW index is used

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, course_id, text,
       embedding <=> :query_vector AS distance
FROM course_chunks
WHERE embedding IS NOT NULL
ORDER BY embedding <=> :query_vector
LIMIT 5;
```

Look for an HNSW index scan, actual vs estimated rows, heap fetches, buffers, and execution time. Repeat with realistic metadata filters and table size. A declared index is not proof of planner selection.

### 6.5 Database mental model

Connection pools are bounded-resource queues. When all connections are checked out, requests wait before SQL execution; adding API workers can worsen the queue by multiplying pool demand. This is the same queueing principle seen at the vLLM scheduler: concurrency is useful only until a bounded downstream resource saturates.

---

## 7. RAG and retrieval

### 7.1 Actual pipeline

```mermaid
flowchart LR
  Course[Structured course record] --> Chunk[Section-based chunker]
  Chunk --> Sections[overview / prerequisites / career / GPA context]
  Sections --> Embed[MiniLM embedding, 384-d, normalized]
  Embed --> Store[(course_chunks)]
  Store --> Index[pgvector HNSW cosine index]
  Query[User query] --> Guard[Catalog-scope guard + course-ID extraction]
  Guard --> QEmbed[Query embedding]
  QEmbed --> Search[ANN cosine search + optional metadata filter]
  Index --> Search
  Search --> Rank[Top-k + similarity + dedupe]
  Rank --> Confidence[low-confidence / empty-result policy]
  Confidence --> Context[Prompt evidence + citations]
  Context --> LLM[Answer synthesis]
```

### 7.2 Parameters and tradeoffs

| Parameter | Current value | What it controls | Too low | Too high |
|---|---:|---|---|---|
| Embedding dimension | 384 | Vector representation size fixed by MiniLM model | Different model may lose signal | More storage/compute; schema mismatch if changed |
| Chunking | Semantic sections, up to several chunks/course | Evidence granularity | Mixed facts and imprecise citations | Fragmented context and lost cross-section relations |
| Overlap | No blind sliding-window overlap | Duplicate boundary context | Boundary facts can separate | Repeated evidence and wasted context |
| Application `top_k` | 5 | Evidence candidates for answering | Missed evidence | Prompt dilution, latency, token cost |
| Evaluation `top_k` | 3 | Recall@3 target | Hides lower-ranked useful evidence | Less strict precision signal |
| Low-confidence threshold | 0.35 | Abstention/note threshold | Too many unsupported answers | Excessive refusal on valid queries |
| HNSW `m` | 16 | Graph connectivity/memory/build/query quality | Lower recall/connectivity | More memory and build cost |
| `ef_construction` | 64 | Candidate exploration while building index | Weaker graph/recall | Slower build and more resources |
| `ef_search` | Not explicitly configured | Query-time exploration | Faster but lower recall | Higher recall but higher latency |

### 7.3 Embedding parity—the operational trap

The saved corpus uses MiniLM embeddings, but the runtime default can be the deterministic mock backend unless `EMBEDDING_BACKEND` is explicitly configured. Comparing vectors from different embedding functions is mathematically meaningless even if both have dimension 384.

Production invariant:

```text
corpus.embedding_model_id
== runtime.query_embedding_model_id
== expected vector dimension and normalization policy
```

Fail startup or disable semantic search when the invariant is false. Do not silently return plausible-looking wrong neighbors.

### 7.4 Retrieval evaluation

**Public measured artifact:** 367 courses, 1,057 chunks, MiniLM corpus, HNSW present; 20/22 Recall@3 overall, with reported subsets including unfiltered 8/10, section 6/8, and unsupported-query safety 4/4. This measures retrieval behavior, not generated-answer correctness or citation entailment.

Independent evaluation layers:

1. Router accuracy: expected intent vs selected intent.
2. Retrieval: Recall@K, MRR/nDCG, section accuracy, filter correctness.
3. Grounding: every factual sentence supported by cited evidence.
4. Answer quality: factual correctness, completeness, usefulness, abstention quality.
5. Serving: TTFT, TPOT, end-to-end latency, throughput, and errors.

### 7.5 Design-defense answers

**Why pgvector rather than Pinecone/Milvus?**  
The corpus is small and joins structured course metadata frequently. Keeping vectors in PostgreSQL reduces operational systems and makes metadata filters transactional. At much larger scale or stricter vector-latency requirements, a dedicated vector system may provide better sharding and ANN operations.

**Why HNSW?**  
It offers strong query recall/latency without training a quantizer and performs well for online reads. Its costs are memory and expensive updates/builds.

**HNSW vs IVFFlat?**  
HNSW navigates a multilayer proximity graph. IVFFlat probes selected inverted lists around trained centroids. IVFFlat is often cheaper in memory and build cost but needs representative training and careful probe tuning; HNSW commonly gives stronger recall at low latency for this small, read-heavy corpus.

**Does RAG prevent hallucination?**  
No. It supplies evidence; the model can still ignore, misread, or overgeneralize it. Grounding needs citation checks, abstention policy, and answer-level evaluation.

**What changes at 100× corpus size?**  
First validate filtered HNSW plans, index memory, ingestion/update time, and recall/latency curves. Partition by stable metadata if queries are naturally scoped, bulk-ingest offline, and consider a dedicated vector tier only when measured PostgreSQL limits justify the operational cost.

---

## 8. LLM serving and vLLM

### 8.1 Serving request path

```text
tool evidence
→ intent-specific chat messages
→ VLLMRemoteClient
→ POST /v1/chat/completions
→ vLLM request queue
→ scheduler admission
→ prompt prefill
→ KV-cache allocation
→ iterative decode in a continuous batch
→ OpenAI-compatible token deltas
→ backend SSE framing
→ browser
```

### 8.2 Measured startup configurations (16 GiB H200 MIG slice)

```bash
# Block-FP8 Qwen2.5-3B — best quality-gated throughput on this slice.
# Convert offline first: vLLM 0.19.1's online `--quantization fp8` produced garbage text here.
python -m scripts.fp8_block_quantize --model Qwen/Qwen2.5-3B-Instruct --out /tmp/ig/fp8/q3b
vllm serve /tmp/ig/fp8/q3b --max-model-len 4096 --gpu-memory-utilization 0.90
# 7B only fits quantized
python -m scripts.fp8_block_quantize --model Qwen/Qwen2.5-7B-Instruct --out /tmp/ig/fp8/q7b
vllm serve /tmp/ig/fp8/q7b --max-model-len 4096 --gpu-memory-utilization 0.90
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --max-model-len 4096 --gpu-memory-utilization 0.90
vllm serve Qwen/Qwen3-8B-FP8 --max-model-len 4096 --gpu-memory-utilization 0.90
```

Evidence: **Publicly verified** — `scripts/run_vllm_config.sh` saves each server log and the capacity lines (`Model loading took … GiB`, `Available KV cache memory`, `GPU KV cache size`) in `artifacts/inference_bench/<label>/server_facts.txt`. vLLM 0.19.1 enables prefix caching and chunked prefill (2,048-token step budget) by default.

- `--gpu-memory-utilization=0.90` is a memory budget (14.4 GiB of 16), not SM utilization.
- `--max-num-seqs` is a scheduler cap; measured effect at 64 concurrent requests: TPOT 24.7 → 12.7 ms but TTFT p50 0.33 → 10.5 s and half the throughput.

### 8.3 Continuous batching

Autoregressive requests have different prompt and output lengths. Static batching waits to form a batch and keeps completed sequences’ slots until the slowest sequence finishes. Continuous batching schedules at token-step granularity: finished sequences leave, waiting sequences enter, and the active batch changes over time.

Benefits:

- Better GPU occupancy across heterogeneous request lengths.
- Higher aggregate throughput than one-request-at-a-time serving.
- Less padding/wasted batch capacity than static request-level batches.

Tradeoff:

- Larger active batches improve throughput but can increase per-token latency and queueing.
- Prefill-heavy arrivals can delay decode unless scheduling/chunked prefill balances them.
- The scheduler optimizes a fleet objective; it cannot make overloaded capacity disappear.

Connection to OS scheduling: requests are jobs, token steps are scheduling quanta, KV blocks are resident working sets, and queue/admission policy determines tail latency and fairness.

### 8.4 Prefill vs decode

| Phase | Work | Typical bottleneck | User metric |
|---|---|---|---|
| Prefill | Process all prompt tokens in parallel and build initial KV cache | Compute throughput; prompt length; burst scheduling | TTFT |
| Decode | Generate one next token per active sequence per iteration | Memory bandwidth/KV reads at small batches; compute at large batches | TPOT/inter-token latency and output tok/s |

Long prompts primarily increase prefill and KV occupancy. Long outputs multiply decode iterations and hold KV blocks longer, increasing queueing for later requests.

### 8.5 KV cache

Self-attention needs keys and values for all earlier tokens at each layer. Recomputing them for every new token would waste work, so the serving engine stores them. Cache memory scales linearly with layers, KV heads, head dimension, bytes per element, and live tokens:

```text
KV bytes/token = 2 × layers × KV_heads × head_dim × bytes/element
```

For Qwen3-32B’s published configuration—64 layers, 8 KV heads, head dimension 128, BF16:

```text
2 × 64 × 8 × 128 × 2 = 262,144 bytes ≈ 256 KiB/token
```

Consequences:

- One fully occupied 8,192-token sequence ≈ 2 GiB KV cache.
- Thirty-two fully occupied 8,192-token sequences ≈ 64 GiB.
- Thirty-two sequences averaging 1,280 live tokens ≈ 10 GiB.
- Safe concurrency is a distribution over live tokens, not a single universal number.

### 8.6 PagedAttention

PagedAttention divides KV memory into fixed-size physical blocks. Each sequence has a logical block table mapping token positions to physical blocks, like a process page table mapping virtual pages to physical frames.

- Blocks are allocated as tokens arrive rather than reserving each sequence’s maximum context.
- Physical blocks from different sequences can be interleaved.
- The last block still has some internal fragmentation, but large contiguous external fragmentation is reduced.
- Shared prefix blocks can be referenced without copying when the serving engine safely supports it.

It improves memory utilization and enables larger dynamic batches; it does not increase physical VRAM or eliminate capacity planning.

### 8.7 Prefix caching is not response caching

Prefix caching reuses KV blocks only when tokenized prompt prefixes are exactly reusable under compatible model/runtime state. Semantic similarity is insufficient. It skips repeated prefix prefill; the model still decodes a new answer.

Response caching stores a completed answer and bypasses inference. A safe semantic response cache requires:

- A normalized query/user-context embedding or exact cache key.
- Tenant, authorization, locale, model revision, prompt revision, corpus version, and tool-data version in the key.
- Similarity threshold plus false-hit evaluation.
- TTL/invalidation when course data or prompts change.
- Privacy controls preventing one user’s sensitive context from leaking to another.
- An audit field proving a cache hit and its source version.

### 8.8 LLM transport and failure semantics

- Blocking path: transport and retriable 5xx failures may be retried with backoff; 4xx errors are not retried.
- Streaming path: automatic replay is unsafe after emitted content. Failure before the first chunk can use a deterministic template fallback; failure midstream leaves partial output and records a partial error.
- Mock and external-debug modes are clearly separate from the self-hosted production path.
- An OpenAI-compatible API is a wire contract; it does not mean OpenAI hosts or executes the model.

---

## 9. GPU capacity and performance

### 9.1 Memory model (measured on the 16 GiB slice)

| Model / precision | Weights (vLLM log) | KV left at 0.90 util | KV tokens | KV per token |
|---|---:|---:|---:|---:|
| Qwen2.5-3B BF16 | 5.79 GiB | 7.89 GiB | 229,920 | 36 KiB |
| Qwen2.5-3B block FP8 W8A8 | 3.23 GiB | 10.46 GiB | 304,608 | 36 KiB |
| Qwen2.5-3B block FP8 W + FP8 KV | 3.23 GiB | 10.46 GiB | 609,216 | 18 KiB |
| Qwen2.5-7B block FP8 | 8.14 GiB | 5.54 GiB | 103,760 | 56 KiB |
| Qwen2.5-7B AWQ-int4 | 5.29 GiB | 7.91 GiB | 148,128 | 56 KiB |
| Qwen3-8B FP8 | 8.80 GiB | 4.24 GiB | 30,880 | 144 KiB |
| Qwen2.5-7B BF16 | 14.19 GiB (*analytic*) | ≈0 | does not fit | 56 KiB |

`backend/scripts/capacity_model.py` predicts every weight figure above within 0.07 GiB (block FP8 adds per-tile scales) from `config.json` alone.

**Analytic exercise — Qwen3-32B (not run):** 32.8 B params × 2 bytes ≈ 61 GiB BF16; 64 layers × 8 KV heads × 128 dim × 2 (K,V) × 2 bytes = 256 KiB per token. It would need a full 80–141 GB GPU; it does not fit this slice even as AWQ-int4 (~19 GiB).

### 9.2 Capacity formula

```text
safe_live_sequences
≈ floor(available_KV_bytes / p95_live_tokens_per_sequence / KV_bytes_per_token)
```

Then apply headroom for burst variance, scheduling, failures, and an SLO-driven queue threshold. Maximum allocatable concurrency is not the same as maximum useful or safe concurrency.

### 9.3 Measured load scenario (engine benchmark)

Closed-loop streaming load directly against vLLM, ≈1.2k-token prompts with a shared system prefix, 256 output tokens, concurrency 1/4/16/64 (`backend/scripts/vllm_bench.py`). Headline results (full tables in `docs/inference_optimization_report.md`):

- Qwen2.5-3B BF16: 72 → 1,914 output tok/s from 1 to 64 streams while TPOT only grows 13.7 → 31.2 ms — continuous batching amortizes weight reads.
- Offline block FP8 W8A8: 1.33× at batch 1, 1.16× at 64; goodput 6.13 → 7.10 req/s at a TTFT ≤ 1 s / TPOT ≤ 50 ms SLO. Passed the quality gate (0.76 similarity to BF16; every answer names the right course, which only rules out garbage).
- vLLM's online FP8 (`--quantization fp8`) measured faster (1.46×) but produced garbage text (0.025 similarity, 0% of answers name the course) and was rejected. Root cause, proven with a patch: vLLM 0.19.1 overwrites the loaded biases when it materializes the layer (fixed upstream in 0.21.0).
- Prefix caching off vs on (2.6k-token shared prompt, 64 streams): 347 vs 1,825 tok/s, TPOT 167 vs 28 ms, goodput 0 vs 28.5 req/s.
- A repeat of an FP8 64-stream level reproduced throughput within 0.5% (2,445 vs 2,432 tok/s; online-FP8 runs, valid as a timing repeat).

### 9.4 Why "GPU utilization %" is the wrong headline metric here

On a MIG slice `nvidia-smi` reports `[Insufficient Permissions]` for utilization, so the number is not even available. More importantly, decode is memory-bandwidth bound, and SM-active % says little about it. The project reports **model-bandwidth utilization (MBU)** instead: bytes a decode step must read ÷ measured TPOT ÷ peak bandwidth. A two-point fit (3B BF16 vs per-tensor FP8) gives ≈645 GB/s effective bandwidth (≈1/8 of a 4.8 TB/s H200 NVL) plus ≈4.1 ms fixed per-step cost, and predicts block-FP8 3B/7B and Qwen3-8B FP8 TPOT within 10–17%. MBU at batch 1: 69–76% for 7B/8B FP8 and 3B BF16, 55% for 3B block FP8 (short steps, fixed cost dominates), 46% for AWQ (kernel-limited).

Interview line:

> “I didn’t quote GPU utilization because on a MIG slice it isn’t measurable and for decode it’s the wrong question. I measured TPOT and converted it to bandwidth utilization — about 69% for the block-FP8 7B model — and checked that a simple roofline predicted other models within 17%.”

### 9.5 Diagnostic ladder

1. Reproduce with fixed prompt/output token distributions and record seeds/model revision.
2. Separate application-endpoint and direct-vLLM load tests.
3. Capture vLLM running/waiting requests, prompt/generation throughput, TTFT, TPOT, preemptions, and KV-cache utilization.
4. Capture DCGM SM utilization, memory used, power, temperature, and memory activity at one-second or finer intervals.
5. Correlate all time series with a run ID and wall-clock timestamps.
6. Compare concurrency 1/8/16/32/64 and plot throughput vs p95 TTFT/TPOT.
7. If host starvation is suspected, profile tokenizer CPU, event-loop lag, network, and database time.
8. If GPU gaps remain, use Nsight Systems to inspect kernel timelines and CPU launch gaps.
9. Change one variable at a time: batch-token cap, max sequences, chunked prefill, prompt length, output length, or cache state.

Diagnosis statement:

> “I would not optimize for a higher utilization percentage in isolation. I would optimize the throughput/latency frontier under an SLO, then use scheduler, CPU, KV-cache, and GPU timelines to identify unused capacity.”

---

## 10. Concurrency model

### 10.1 Layer-by-layer bounded resources

| Layer | Concurrency mechanism | Likely bound | Saturation symptom |
|---|---|---|---|
| Browser/load balancer | Connections and client arrival rate | Socket/edge limits | Connect failures or upstream queueing |
| Uvicorn/FastAPI | Worker processes and event loops | Blocking code/event-loop lag | All requests slow despite idle GPU |
| SQLAlchemy/PostgreSQL | Connection pool and DB workers | Pool size, CPU, I/O | Pool wait, query tail latency, timeouts |
| RAG embedding | CPU/model singleton | CPU cores, batching, GIL/native runtime | Retrieval latency grows |
| pgvector | DB CPU/index/cache | ANN plan, buffer cache, filters | Query latency/CPU grows |
| vLLM ingress | Waiting queue | Admission policy/timeouts | Waiting requests rise |
| vLLM scheduler | Active sequences/batched tokens | Max sequences, compute | TTFT/TPOT rises |
| GPU KV cache | Live token blocks | VRAM | Preemption/recompute/rejection/OOM risk |
| GPU execution | Compute and memory bandwidth | Prefill/decode workload | Throughput plateaus |

### 10.2 Current application bottleneck to mention first

The public backend calls synchronous SQLAlchemy and synchronous query embedding from async route/service code. Blocking work can stall an event loop. The recommendation path also performs an N+1 query pattern. Therefore the application/DB tier may saturate before the H200 when testing the full RAG endpoint.

### 10.3 Traffic-level reasoning—not benchmark claims

| Concurrent users | Expected reasoning |
|---:|---|
| 10 | Public benchmark exists. It does not prove production safety, but it exercises SSE, routing, tools, DB, and vLLM. |
| 100 | Likely queues at one or more of DB pool, synchronous event loop, vLLM waiting queue, or KV budget. Must test token distributions. |
| 1,000 | Requires admission control and multiple API/inference replicas; a single H200 is not a credible availability/capacity design. |
| 10,000 | Requires arrival-rate planning, quotas, global traffic distribution, queue shedding, multiple GPU pools, and degraded modes. |

### 10.4 Proper load-test matrix

| Run | Purpose | Variables held/changed | Required outputs |
|---|---|---|---|
| Direct vLLM, C=1 | Service-time floor | Fixed prompt/output | TTFT, TPOT, output tok/s |
| Direct vLLM, C=8/16/32/64 | Saturation curve | Same token distribution | Aggregate tok/s, p50/p95/p99, queue, KV, GPU |
| Full endpoint, same matrix | Application overhead | Same dataset/model config | Route/DB/retrieval/LLM decomposition |
| Burst | Queue response | Near-simultaneous arrivals | Cohort TTFT, waiting queue, preemption |
| Open-loop | Production arrival process | Requests/sec | Stability, drops, queue growth |
| Long-context | KV pressure | p95/p99 prompt/output | KV utilization, preemption/OOM |
| Failure injection | Recovery | Kill/restart/timeout one component | Error rate, fallback correctness, recovery time |

Each saved artifact needs commit SHA, model/revision, vLLM/container version, command line, GPU/driver, dataset hash, warm-up, request counts, token distributions, raw per-request CSV, GPU CSV, and summary script version.

---

## 11. Latency model

### 11.1 Decomposition

For a streaming RAG request:

```text
T_client_first_token =
  T_client_network
  + T_api_queue
  + T_validate
  + T_route
  + T_tool_queue
  + T_db
  + T_query_embedding
  + T_vector_search
  + T_prompt_build
  + T_vllm_network
  + T_vllm_queue
  + T_prefill
  + T_first_decode_step
  + T_first_SSE_delivery

T_total = T_client_first_token
          + Σ remaining decode-step time
          + remaining stream/network overhead
```

Metrics:

- TTFT: request start to first generated token observed at a specified boundary.
- TPOT: mean time per output token after the first token.
- Inter-token latency: distribution of gaps between streamed tokens; catches stalls hidden by an average TPOT.
- End-to-end latency: request start to final response completion.
- p50: median experience; p95/p99: tail behavior and queue/burst sensitivity.

Always name the observation boundary. Client-observed TTFT includes application and network time; vLLM TTFT does not.

### 11.2 Metrics by request type

| Request | Primary metrics | Why |
|---|---|---|
| Deterministic course lookup | p95 end-to-end, DB query/pool wait, error rate | No token stream; database dominates |
| RAG request | retrieval p95, Recall@K, client TTFT, total latency | Retrieval quality and serving both matter |
| LLM recommendation | tool/query p95, TTFT, TPOT, total latency, grounded correctness | N+1 tool path and generation can both dominate |

### 11.3 Public saved serving results

**Public measured baseline only: Qwen2.5-7B-Instruct FP16, one H200, 47 counted requests/run, concurrency 10.**

| Mode | p50 TTFT | p95 TTFT | p50 total | p95 total |
|---|---:|---:|---:|---:|
| Streaming | 55 ms | 4,456 ms | 477 ms | 5,051 ms |
| Blocking | 472 ms | 701 ms | 472 ms | 701 ms |

The public artifact supports these client-observed numbers but does not save resume-grade output tok/s, serving error rate, GPU utilization, or scheduler traces. The cold-burst explanation is a hypothesis consistent with the distribution, not a proven scheduler root cause.

Correct interpretation:

- Streaming improves perceived median TTFT; it does not reduce model work or necessarily improve total latency.
- Streaming p95 includes a severe first-cohort tail. It must not be hidden by quoting p50 alone.
- Compare endpoints, warm-up policy, prompt/output distributions, and cache state before claiming a speedup.

---

## 12. Caching

### 12.1 Current cache inventory

| Cache | Public state | Key/value | TTL/invalidation | Important limitation |
|---|---|---|---|---|
| Mock embedding token cache | Implemented for deterministic local/test embedding | Token → deterministic vector | Process lifetime | Not a production semantic cache |
| Embedding client singleton | Implemented | Process → model/client instance | Process restart/test reset | Avoids reload; can hide config drift |
| Frontend static assets | Normal web build/cache behavior | Asset hash → file | Build/version dependent | Unrelated to inference cost |
| vLLM prefix cache | On by default in vLLM 0.19; measured A/B: 5.3× throughput at 64 concurrent with a 2.6k-token shared prompt | Exact reusable token prefix → KV blocks | Engine-managed; model/runtime lifetime | Still performs new decode |
| Redis cache | Not implemented | N/A | N/A | Proposed only |
| Retrieval cache | Not in public implementation | N/A | N/A | Must include corpus/embedding versions |
| Exact/semantic answer cache | Not in public implementation | N/A | N/A | Privacy and stale-fact risks |

### 12.2 Cache taxonomy

1. DB buffer/query caching reuses data pages or query results near the database.
2. Application caching stores derived objects in the API process.
3. Redis provides a shared cross-replica cache/coordination tier.
4. Embedding caching avoids recomputing identical text vectors.
5. Retrieval caching stores top-k evidence for a normalized query/filter/version tuple.
6. KV cache stores per-layer attention K/V for live sequences.
7. Prefix cache shares reusable KV blocks for exact prompt prefixes.
8. Exact response cache returns a prior answer for an identical safe key.
9. Semantic response cache returns a prior answer for a sufficiently similar query—highest false-hit risk.

### 12.3 “Reduce inference cost by 50%—what would you cache?”

Strong answer:

> “I would first measure repeated-work frequency. For IlliniGuide, stable system instructions and policy text make prefix caching low risk, but it only removes prefill. For a larger cost reduction, I would consider exact response caching for public, non-personalized, versioned FAQ queries. The key must include normalized query, course-data version, prompt/model revision, locale, and authorization scope. I would not begin with semantic answer caching because a false hit can return a confident but wrong prerequisite answer. I would add retrieval/embedding caches only if profiling shows they are material. The success metric is GPU tokens avoided under unchanged correctness and freshness—not cache hit rate alone.”

---

## 13. Reliability and failure modes

| Component | Failure | User impact | Detection | Current handling | Better production handling |
|---|---|---|---|---|---|
| Frontend | User disconnect/abort | Stream stops locally | Browser/client logs | Fetch can abort; upstream cancellation unproven | Propagate cancellation; correlate request ID to vLLM cancellation |
| FastAPI | Process crash | In-flight requests fail | Health check, 5xx, process metrics | Process manager-dependent | Multiple replicas, readiness, graceful shutdown, disruption budget |
| API schema | Malformed request | 4xx | HTTP status/validation logs | Pydantic rejects shape | Stable error schema; no sensitive echo |
| Router | Wrong intent | Plausible but irrelevant answer | Router eval/confusion matrix | Deterministic fallback to course QA | Ambiguity detection, correction UI, hierarchical router |
| Tool | Exception | Missing or failed evidence | Per-tool trace/status metric | Error can be recorded; behavior varies | Typed failure, deadline, bulkhead, partial-result policy |
| PostgreSQL | Timeout/unavailable | Tool/RAG failure | Query/pool/connect metrics | No full HA proof | Short timeouts, bounded retry for safe reads, replicas/failover, fallback |
| DB pool | Exhaustion | Queueing and timeouts | Checkout wait/in-use count | Not reproduced publicly | Pool metrics, admission limit, PgBouncer, worker/pool budget |
| pgvector | Query failure | No semantic evidence | Retrieval error metric | Can affect tool response | Keyword/structured fallback, circuit breaker, repair/reindex runbook |
| Retrieval | Empty result | “I don’t know” or limited answer | Empty/low-confidence rate | Notes/fallback behavior exists | Separate legitimate abstention from system failure |
| Retrieval | Wrong evidence | Grounded-looking wrong answer | Labeled eval, citation audit | No answer-level entailment proof | Reranking, calibrated threshold, metadata validation, human review |
| LLM transport | Timeout/5xx before output | Slower response/fallback | LLM error/latency trace | Blocking retries retriable failures; template fallback | Deadline budget, jitter, circuit breaker, capacity-based routing |
| LLM stream | Fails midstream | Truncated answer | Partial-stream trace/client disconnect | No unsafe replay; partial marker | Explicit truncation event, resume UX or safe regenerate action |
| vLLM | Process crash | Generation unavailable | Readiness, `/metrics`, connection errors | Client fallback path | Warm standby, restart, model readiness gate, load-balancer removal |
| CUDA | OOM | Worker may crash/reject | CUDA logs, restart, VRAM/KV metrics | No public live recovery proof | Admission control, token budgets, lower caps, canary load test |
| KV cache | Exhaustion/preemption | Queue/TTFT/TPOT spike | KV usage, waiting, preemption count | Measured on engine: Qwen3-8B at 64 streams, 82 preemptions; calibrated FP8 KV → 0 | Reject/queue by token budget; SLO-based load shedding |
| GPU | Hardware/driver fault | Model replica unavailable | DCGM/Xid/node events | No public recovery proof | Cordon/drain, replace node, spare capacity, tested failover |
| Host/VM | Loss | All colocated services fail | Cloud/host health | Historical benchmark was single-node | Separate tiers, multi-AZ CPU/data plane, GPU replica capacity |
| K8s pod | Crash/restart | Temporary capacity drop | Pod events/probes | Proposed, not public implementation | Startup/readiness/liveness probes, PDB, rolling policy |
| Model startup | Download/compile/load failure | Replica never ready | Startup logs/readiness | Exact historical logs unavailable | Pre-baked weights/cache, checksum, startup probe, rollback image |
| Monitoring | Metrics pipeline fails | Blind operations | Dead-man alert/scrape health | Config/assets exist; live proof absent | HA monitoring, scrape alerts, logs retained independently |

### 13.1 Retry rules

Retry only when all are true:

- Operation is idempotent or deduplicated.
- Failure is plausibly transient.
- Remaining deadline can accommodate another attempt.
- Retry does not amplify an overloaded dependency.
- No streamed content has already become user-visible.

Use exponential backoff with jitter and a small maximum. Circuit breakers and admission control often protect an overloaded model better than retries.

### 13.2 Degraded modes

| Failed dependency | Safe degraded behavior |
|---|---|
| LLM | Return deterministic facts/template with a clear limitation |
| Vector retrieval | Answer only structured facts; do not fabricate document evidence |
| GPA data | Omit GPA risk signal and state evidence unavailable |
| Recommendation enrichment | Return a smaller validated shortlist or fail explicitly |
| GPU fleet overloaded | Queue within deadline, reduce max output, or reject with `Retry-After` |

---

## 14. Observability

### 14.1 Public implementation status

| Signal | Status |
|---|---|
| HTTP request count/status/latency | Metrics implemented and unit-tested |
| Per-tool status and latency | Implemented through trace/metrics |
| Retrieval latency | Metric path present |
| LLM latency | Metric path present |
| Streaming TTFT | Metric path present |
| Prometheus scrape config | Present; live scrape not publicly verified |
| Grafana dashboard JSON/provisioning | Present; working live dashboard not publicly verified |
| vLLM metric scrape target | Configured; live historical series not retained publicly |
| GPU sampler | Script/tests present; not equivalent to a saved historical run |
| Structured logging/request IDs | Incomplete |
| Distributed tracing/OpenTelemetry | Not implemented publicly |
| Alerts/on-call runbooks | Proposed |

### 14.2 Production dashboard

**Golden row:** request rate, success/error rate, p50/p95/p99 total latency, saturation, and SLO/error-budget burn.

**Application:**

- RPS by endpoint/intent/status.
- HTTP and event-loop latency.
- Active SSE streams and disconnects.
- Per-tool latency/error count.
- Fallback and partial-stream rates.

**LLM/vLLM:**

- Client and server TTFT.
- TPOT/inter-token gaps.
- Prompt/generation tokens per second.
- Running/waiting requests and queue time.
- Active batched tokens/sequences.
- KV-cache utilization and preemption/recompute count.
- Prefix-cache hit queries/tokens if supported by the pinned version.

**GPU:**

- SM utilization, VRAM used/free, memory activity/bandwidth proxy.
- Power, temperature, throttling, Xid/ECC errors.
- Per-GPU process/replica identity.

**Database/RAG:**

- Query latency by operation, pool checked-out/wait time, connections, locks, slow queries.
- Retrieval latency, candidate count, empty/low-confidence rate, filter use.
- Offline Recall@K/grounding quality by evaluation dataset version—never as a high-cardinality online metric label.

### 14.3 Correlation design

Every request should carry:

```text
request_id
trace_id
conversation_id (if real conversation state is later implemented)
intent
model_revision
prompt_template_revision
corpus_version
benchmark_run_id (for test traffic)
```

Do not put user text, course IDs with unbounded combinations, or request IDs in Prometheus labels. Put high-cardinality detail in logs/traces and link by exemplars or IDs.

### 14.4 Cold-burst diagnosis

To prove rather than speculate about a burst tail, align:

1. Client per-request submission/first-token timestamps.
2. Backend route/tool/LLM spans.
3. vLLM arrival, scheduled, prefill, first-token, and finish timestamps.
4. Waiting/running request counts and batched-token series.
5. GPU/DCGM utilization timeline.

Evidence of queued prefills would be rising scheduler wait followed by prefill execution and first-token emission. A p95 value alone cannot prove scheduler causality.

---

## 15. SLI, SLO, SLA, and error budget

- SLI: the measured indicator, such as successful requests / valid requests.
- SLO: the internal target for an SLI over a window.
- SLA: an external commitment with business consequences.
- Error budget: `1 − SLO`; the allowed unreliability consumed by failures or excessive latency.

### 15.1 Proposed SLOs

| Objective | Proposed SLI | Proposed target | Notes |
|---|---|---:|---|
| API availability | Valid requests not ending in unhandled 5xx | 99.9% monthly | Exclude explicit client cancellation; include fallback separately |
| Deterministic lookup latency | p95 end-to-end | < 500 ms | Separate from LLM routes |
| Streaming responsiveness | p95 client-observed TTFT | < 2.0 s | Track warm steady state and cold/startup separately |
| Streaming completion | p95 total for bounded token class | < 12 s | Define prompt/output class |
| Inference success | Requests completed without LLM transport/engine failure | ≥ 99.5% | A template fallback is available but not an inference success |
| Retrieval availability | Retrieval calls returning a valid result or legitimate abstention | ≥ 99.9% | System failure differs from no evidence |
| Grounding quality | Human/judge-validated factual claims entailed by citations | ≥ 95% on versioned eval set | Offline/continuous eval, not infrastructure availability |

At 99.9% availability, a 30-day month permits about 43.2 minutes of downtime; an average Gregorian month permits about 43.8 minutes.

If latency violates its SLO while errors remain low, inspect queue time first, then DB-pool wait, retrieval/embedding time, vLLM waiting depth, prefill prompt length, TPOT, and network delivery. A successful but excessively slow response still consumes the latency error budget.

Semantic quality can be an SLI, but it is sampled/offline, delayed, and subject to label/judge uncertainty. Keep it separate from real-time availability so a monitoring outage or judge drift does not masquerade as serving downtime.

---

## 16. Deployment: historical, public, and proposed

### 16.1 What exists

- **Publicly verified:** Engine experiments run on one H200 MIG 1g.18gb slice (ICRN) through `scripts/run_vllm_config.sh`, one configuration at a time.
- **Publicly verified:** Dockerfiles/work-in-progress assets exist, but `docker-compose.yml` launches PostgreSQL only.
- **Publicly verified:** Prometheus and Grafana configuration assets exist.
- **Publicly verified:** No complete Kubernetes Deployments, Services, Ingress, GPU scheduling, probes, or recovery demonstration exist in the public repository.
- **Proposed:** AWS/Kubernetes production topology below.

### 16.2 Proposed AWS/Kubernetes topology

```mermaid
flowchart TB
  Users[Users] --> CDN[CloudFront/WAF]
  CDN --> ALB[ALB / Ingress]
  ALB --> API[FastAPI Deployment, CPU nodes]
  API --> Cache[(Redis: rate limit/versioned safe caches)]
  API --> PG[(RDS PostgreSQL + pgvector, Multi-AZ)]
  API --> Router[Inference gateway/admission control]
  Router --> GPU1[vLLM replica, GPU node]
  Router --> GPU2[vLLM replica, GPU node]
  GPU1 --> Obj[(S3/model artifact or pre-baked image cache)]
  GPU2 --> Obj
  API --> OTel[Metrics/logs/traces]
  GPU1 --> OTel
  GPU2 --> OTel
```

### 16.3 Kubernetes objects and purpose

| Object | API tier | GPU inference tier |
|---|---|---|
| Deployment | Multiple stateless FastAPI replicas | Usually one GPU per pod; slow rolling startup |
| Service | Stable internal virtual IP/load balancing | Stable inference endpoint or gateway target |
| Ingress/ALB | TLS, edge routing, limits | Keep GPU pods private |
| ConfigMap | Non-secret endpoint/feature configuration | Model name and safe tunables |
| Secret | DB credentials/API tokens | Registry credentials/private model token |
| Readiness probe | App dependencies/config ready | Model loaded and a lightweight readiness check succeeds |
| Liveness probe | Process/event loop irrecoverably stuck | Engine process unhealthy; avoid aggressive restart during load |
| Startup probe | Usually short | Long model load/compile window without false liveness failures |
| Resource requests/limits | CPU/memory | `nvidia.com/gpu: 1`, CPU/memory, node selectors/taints |
| PDB/rolling policy | Maintain API availability | Preserve serving capacity; `maxUnavailable: 0` if spare GPU exists |

Readiness prevents new traffic; liveness restarts a broken process. A model can be alive but not ready while weights load. Conflating the probes causes restart loops during slow GPU initialization.

### 16.4 Secrets and network policy

- Store secrets in a managed secret system or encrypted Kubernetes Secret integration, not Git or ConfigMaps.
- Restrict inference and DB services to private networks/namespaces.
- Authenticate users, authorize administrative/debug traces, and rate-limit by tenant/user.
- Do not expose raw prompts, citations, or infrastructure identifiers in metrics labels.

---

## 17. Scaling toward 100,000 users

“100,000 users” is not a capacity number. Convert it to peak requests/sec, concurrency, token distributions, think time, geographic distribution, and SLOs.

### 17.1 Evolution by measured trigger

| Stage | Trigger | Change | Why now |
|---|---|---|---|
| 1. Single-node prototype | Functional validation | One API, DB, vLLM | Lowest operational complexity |
| 2. Fix application bottlenecks | Event-loop lag/N+1/pool wait | Bulk recommendation queries; isolate or async DB/embedding | Prevent CPU/DB from hiding GPU capacity |
| 3. Stateless API scale | API CPU or connection saturation | Multiple FastAPI replicas behind LB; shared auth/rate limit | API can scale independently from GPU |
| 4. Protect one GPU | vLLM queue/KV approaches SLO limit | Token-aware admission control, bounded queue, output caps | Stable tail latency and no retry storm |
| 5. Add GPU replicas | Sustained throughput demand exceeds one replica | Inference gateway + multiple vLLM replicas | Horizontal data-parallel inference capacity |
| 6. Improve cache locality | Repeated prefixes/FAQ traffic | Prefix-aware routing; safe versioned exact cache | Avoid duplicated prefill/decoding where valid |
| 7. Scale data tier | DB CPU/storage/connection pressure | PgBouncer, indexes, read replicas, partitioning | Prevent API replica count from exhausting DB |
| 8. Scale retrieval | ANN recall/latency/index memory fails SLO | Partition/shard or dedicated vector tier | Only after pgvector limit is measured |
| 9. Multi-region | Latency/availability/business requirement | Regional API/data strategy and GPU pools | Adds consistency and failover complexity |

### 17.2 Parallelism vocabulary

- Data-parallel inference: replicate the whole model on multiple GPUs/nodes and route different requests to each replica. Best first step for throughput and fault isolation when one model fits one GPU.
- Tensor parallelism: shard individual matrix operations/model weights across GPUs. Needed when one model cannot fit or single-request latency needs more compute; introduces collective communication.
- Pipeline parallelism: place layer stages on different GPUs. Helps very large models but introduces pipeline bubbles and scheduling complexity.
- Expert parallelism: relevant to MoE models, sharding experts; the dense Qwen models used here do not require it.

For a model that fits one H200, replicate before sharding unless measurement shows a single-request latency need. Replicas provide failure isolation and linear-ish request throughput without per-token cross-GPU communication.

### 17.3 Admission control

Admission should estimate token cost:

```text
request_cost ≈ prompt_tokens + allowed_output_tokens
```

Use per-tenant quotas, bounded waiting queues, deadlines, and a load-shedding response with `Retry-After`. Autoscaling GPU replicas is slow because provisioning and model loading can take minutes, so scale on leading signals such as queue age, waiting requests, and sustained token rate—not CPU utilization alone.

---

## 18. Major design tradeoffs

| Decision | Why chosen | Alternative | Benefit | Cost / breaking point | Larger-scale direction |
|---|---|---|---|---|---|
| FastAPI | Typed async-capable API/SSE ecosystem | Flask/Django | Clear schemas and lightweight routes | Sync dependencies can still block | Isolate blocking work; profile before full async rewrite |
| PostgreSQL for facts | Relational course data and transactions | Document DB | Constraints, joins, familiar ops | Schema evolution and connection limits | PgBouncer/read replicas/set-based queries |
| pgvector colocated with facts | Small corpus and metadata filters | Pinecone/Milvus | One operational datastore | ANN scaling competes with OLTP | Split only after measured threshold |
| HNSW | Strong online recall/latency | Exact/IVFFlat | No query-time training; good small-corpus fit | Memory/build/update cost; approximate | Tune/search or shard by metadata |
| Section chunking | Course pages have semantic sections | Blind token windows | Better citations and filters | Needs domain logic | Versioned parser with boundary eval |
| MiniLM 384-d | Lightweight local embeddings | Larger embedding model/API | Cheap, understandable, self-hosted | Lower semantic ceiling | Compare models on versioned retrieval eval |
| Deterministic routing | Small stable intent set | LLM classifier | Low latency, debuggable | Brittle language coverage | Hierarchical constrained classifier |
| Six explicit tools | Bounded typed capabilities | Generic DB/agent tool | Least privilege and independent tests | More interfaces/duplicate queries | Registry, bulk APIs, permission metadata |
| Sequential dispatch | Simplicity and deterministic trace | Parallel DAG | Easy error/order reasoning | Adds latency for independent tools | Parallelize only independent, bounded calls |
| Handwritten RAG | Learning, explicit control | LangChain framework | Inspectable pipeline | More code to maintain | Keep deep interface; add adapters selectively |
| Self-hosted Qwen/vLLM | Infra control, privacy, serving study | Hosted LLM API | GPU/runtime observability and data control | Capacity/on-call/model-quality burden | Hybrid fallback only if policy allows |
| Offline block-FP8 W8A8 on a 16 GiB slice | 1.16–1.43× faster and +32% KV tokens vs BF16, quality-gated (measured) | BF16; AWQ-int4; vLLM online FP8 (rejected: garbage output) | Native Hopper FP8 GEMMs, per-tile scales contain outliers | Extra offline conversion step; per-tile scale overhead | Keep the quality gate on every precision/kernel change |
| TP=1 | Model fits one H200 | Tensor parallel | No collective overhead; fault isolation | One-GPU latency ceiling | Replicate first; TP only for fit/latency |
| vLLM | Continuous batching/PagedAttention/OpenAI API | HF `generate`, TGI | Higher concurrent serving efficiency | Version/metrics/runtime complexity | Pin images, canary, capacity tests |
| SSE | Server-to-client token stream | WebSocket/polling | Simple one-way HTTP semantics | Resume/replay and midstream errors are awkward | Keep SSE unless bidirectional need appears |
| Streaming | Better perceived responsiveness | Blocking response | Lower client-perceived TTFT | Partial responses and cancellation complexity | Explicit event schema and end-to-end cancellation |
| Synchronous DB today | Simple SQLAlchemy learning path | Async driver/session | Easy tests/debugging | Event-loop blocking under concurrency | Threadpool isolation or measured async migration |
| Template fallback | Availability when generation fails | Hard 5xx | Returns structured known facts | Quality/style degradation can hide outage | Surface degraded status and metric separately |

---

## 19. Ownership boundaries

### 19.1 What the repository proves

- Public Git history shows one configured author, `jackjiang`, across the inspected commits.
- That supports “I implemented the public repository” more strongly than “I independently invented every design and operated every private system.”
- Git author metadata is not identity verification and cannot prove the absence of collaborators, reviewers, copied scaffolding, or AI assistance.

### 19.2 Safe ownership language

> “I owned the public reference implementation end to end: the FastAPI service layering, deterministic tool orchestration, RAG path, vLLM client boundary, streaming behavior, tests, and observability assets. I also ran and measured the inference-engine experiments on the ICRN H200 slice. I distinguish what I personally implemented from infrastructure or resources provided by the environment.”

Do not say:

- “I built Kubernetes recovery” when the repository has no manifests or recovery test.
- “I operated a production SLA” when there was no production traffic or contractual SLA.
- “My team built…” solely to imply organizational scale that Git cannot establish.
- “I personally built the H200 platform” when the GPU/host was provided infrastructure.

### 19.3 Ownership answer framework

For every feature, answer in four parts:

1. What interface or decision you personally owned.
2. What existing platform/dependency you used.
3. What you measured or tested.
4. What remained proposed or belonged to another owner.

---

## 20. Resume claim audit

### 20.1 Clause-by-clause audit

| Claim | Evidence | Confidence | Interview-safe wording |
|---|---|---|---|
| Built a self-hosted academic-advising platform | Full public React/FastAPI/DB/RAG/vLLM client architecture; vLLM runs on an ICRN H200 slice with saved artifacts | Strongly supported | “Built a self-hosted academic-advising reference implementation with a FastAPI/RAG application and a vLLM serving boundary.” |
| Unified course search, prerequisites, comparison, and recommendations | Routes, router, dispatcher, six tools, tests | Strongly supported | Keep; explain which path is structured vs retrieval-based |
| Layered FastAPI pipeline | Thin routes, advising service, router, dispatcher, tools, synthesis | Strongly supported | “Implemented a layered FastAPI pipeline separating HTTP, orchestration, domain tools, retrieval, and generation.” |
| Deterministic routing and dispatch | Router/dispatcher code and tests | Strongly supported | Keep; state ordered rules and sequential dispatch |
| Six schema-validated tools | Six tools exist; internal schemas are dataclasses/manual validation, not a general schema-validation runtime | Partially supported | “Implemented six typed, independently tested domain tools with explicit input validation.” |
| Deployed Qwen3-32B BF16 on one H200 | No artifact; does not fit the available 16 GiB slice | **Do not claim** | “Served Qwen2.5-3B/7B and Qwen3-8B-FP8 on a 16 GB H200 MIG slice” (measured). |
| Exact vLLM version and startup config | vLLM 0.19.1, torch 2.10.0+cu128, flags and capacity lines saved per run | Strongly supported | Quote from `server_facts.txt`. |
| Enabled continuous batching | Concurrency sweep: 72 → 1,914 tok/s (1 → 64 streams) with TPOT 13.7 → 31.2 ms | Measured scaling curve | “Used vLLM’s continuous-batching engine”; do not claim a percentage improvement without A/B data |
| Enabled prefix caching | On/off A/B: 5.3× throughput, 6.5× faster TTFT at batch 1 | Measured | “Enabled exact-prefix KV reuse”; do not call it answer caching |
| Stress-tested more than 10 concurrent requests | Engine benchmark at 1/4/16/64 concurrent streams, 0 errors in every saved level | Measured | “Load-tested the vLLM engine up to 64 concurrent streams.” |
| Observed 65–70% GPU utilization | No artifact; MIG slice cannot report utilization | **Do not claim** | Use measured MBU (70–76% for dense kernels at batch 1) with its definition. |
| Resume-grade output tokens/sec | Saved per-level summaries (e.g., 2,214 tok/s block-FP8 3B at 64 streams) | Measured (single run per config; repeat within 0.5%) | Quote with model, slice, and concurrency. |
| Saved serving error rate | Engine runs: 0 errors / every counted request | Measured at engine level | Gateway-level error rate under load not yet measured. |
| Exact KV allocation/max safe concurrency | Startup KV tokens saved per config; Qwen3-8B saturates (100% KV, 82 preemptions) at 64; calibrated FP8 KV removes all preemptions | Measured | Show arithmetic and say startup-reported blocks + workload distribution determine the limit |
| Prefix-cache hit rate/benefit | 88.6–94.0% hit rate; on/off A/B saved | Measured |
| Cold-burst scheduler root cause | Latency distribution exists; no scheduler trace | Hypothesis only | “Consistent with queue/prefill effects; I would verify with aligned vLLM traces/metrics.” |
| Generated-answer correctness/citation entailment | Retrieval Recall@3 exists; no answer-level evaluation | Unsupported | “Evaluated retrieval separately; answer/entailment evaluation is the next quality gate.” |
| Production traffic/SLA/SLO | No production evidence | Unsupported; SLO is proposed | “Designed proposed SLOs for a production version.” |
| Redis/application response caching | Not in public code | Unsupported/currently proposed | Do not claim; discuss safe design |
| AWS/Kubernetes production deployment | No complete public topology/manifests/recovery test | Proposed | “Designed a production AWS/Kubernetes evolution”; not “deployed” |
| Live Prometheus/Grafana | Metrics/config/assets exist; live scrape/dashboard unverified | Partial | “Implemented metrics and dashboard configuration”; not “operated live monitoring” |
| Auth/rate limiting/secrets management | Not implemented publicly | Unsupported/proposed | Call out as a current production blocker |
| HNSW selected in live query plan | Index declaration exists; no saved `EXPLAIN` | Partial | “Declared HNSW; would verify planner selection with `EXPLAIN ANALYZE`.” |
| Frontend abort cancels vLLM work | Frontend abort exists; upstream propagation unverified | Partial | “Implemented client abort; end-to-end scheduler cancellation needs verification.” |
| Embedding config matches corpus | Saved corpus model known; runtime can default to mock | Conditional/risky | “Production must enforce embedding model/version parity at startup.” |

### 20.2 Recommended resume bullet

Public-only version:

> Built a self-hosted academic-advising reference platform with React, layered FastAPI services, six typed course tools, PostgreSQL/pgvector retrieval, citation-aware SSE responses, and a vLLM-compatible inference boundary; evaluated retrieval on 22 labeled cases and benchmarked client behavior at 10-way concurrency.

Inference-optimization version (all numbers measured, artifacts in repo):

> Benchmarked and optimized vLLM serving on a 16 GB H200 MIG slice: built a load harness (TTFT/TPOT/goodput, KV-cache and preemption telemetry) and a quality gate that caught vLLM's online FP8 path emitting garbage; traced it to the loader overwriting layer biases and shipped an offline block-FP8 converter (1.33× decode speed, 1.16× 64-stream throughput). Prefix caching for the shared system prompt raised throughput 5.3×; a roofline model predicted decode latency within 17% across models.

Do not add Qwen3-32B, “65–70% GPU utilization”, or any number without its model, hardware, and concurrency.

---

## 21. Skeptical-interviewer attack tree

The sequence below intentionally escalates from architecture to proof. Practice answering aloud and expect interruption whenever you use “faster,” “scalable,” “optimized,” or “reliable.”

### Architecture and backend

1. Tell me about IlliniGuide without using the words AI platform or scalable.
2. What makes it more than a wrapper around a chat-completions endpoint?
3. Trace one course question from a browser click to the first rendered token.
4. Where exactly does the HTTP layer end and business logic begin?
5. Why is the router deterministic? What language patterns does it miss?
6. What is the router’s priority order, and can one query match two intents?
7. Why have a dispatcher instead of calling a tool directly from each route?
8. Are your six tools actually schema-validated? Show me where.
9. Which tool calls can run in parallel, and why are they currently sequential?
10. What happens if the model returns malformed tool arguments?
11. Your route is `async`; which operations inside it still block the event loop?
12. Does aborting the browser fetch stop GPU generation? How did you prove it?

### Database and retrieval

13. Draw your database schema and identify every enforced foreign key.
14. How many database queries does a two-course comparison execute?
15. Why can recommendation execute hundreds of queries, and how would you remove the N+1 pattern?
16. How is your SQLAlchemy connection pool configured? What waits when it is exhausted?
17. How do you know PostgreSQL selects the HNSW index rather than a sequential scan?
18. Why store structured facts and vector chunks separately?
19. Why section-based chunking? Give an example where fixed token windows fail.
20. Which embedding model generated the stored corpus, and how do you enforce query/corpus parity?
21. What does a 384-dimensional vector mean? Is each dimension interpretable?
22. Why cosine distance, and how do you convert it into your displayed similarity?
23. Explain `m`, `ef_construction`, and `ef_search` without saying “accuracy parameter.”
24. Why HNSW rather than exact search for only 1,057 chunks?
25. What does Recall@3=20/22 prove, and what does it not prove?
26. Can an answer have a correct citation that does not entail the claim?
27. What happens when the retriever returns a semantically similar chunk for the wrong course?

### LLM and vLLM

28. Why self-host instead of using a hosted model API?
29. What does OpenAI-compatible mean? Who actually runs the model?
30. Why Qwen3-32B, and what model-quality comparison did you run?
31. Why BF16 rather than FP16, FP8, or AWQ?
32. What exactly does vLLM optimize compared with a naive Transformers server?
33. Explain continuous batching at one decode iteration.
34. Why is static batching inefficient for autoregressive generation?
35. What is prefill? What is decode? Which controls TTFT and TPOT?
36. Derive Qwen3-32B KV-cache bytes per token from the model config.
37. Why does grouped-query attention reduce KV-cache memory?
38. Explain PagedAttention using virtual memory, and tell me where the analogy breaks.
39. What happens when KV-cache blocks are exhausted?
40. Is `--max-num-seqs=64` your maximum concurrency? Why not?
41. What does `--gpu-memory-utilization=0.90` control?
42. Prefix caching reuses what exact object? Does it reuse an answer?
43. What must match for two requests to share a prefix?
44. How would you measure prefix-cache benefit without confounding warm-up?

### Performance and concurrency

45. Better performance in what metric: TTFT, TPOT, throughput, or total latency?
46. Why can streaming reduce perceived TTFT without changing total generation time?
47. Why was public streaming p95 TTFT much worse than p50?
48. What evidence proves your cold-burst explanation rather than merely correlating with it?
49. How was GPU utilization sampled and aggregated?
50. Why might 67% SM utilization be acceptable or even preferable to 95%?
51. Derive a safe-concurrency estimate from KV capacity and p95 live tokens.
52. What resource saturates first at 100 users: event loop, DB, vector search, KV cache, or compute?
53. Why is closed-loop load testing insufficient for production arrival bursts?
54. How would you prevent retries from causing an overload spiral?
55. Which metrics must be captured in the same run to make a benchmark resume-grade?

### Reliability, observability, Kubernetes, and scale

56. What happens if vLLM fails before the first token? After the 20th token?
57. Which failures are safe to retry, and what deadline budget do you reserve?
58. Is a template fallback a successful request for availability and quality SLOs?
59. What would be on the first row of your Grafana dashboard?
60. Why are request IDs dangerous Prometheus labels?
61. Define SLI, SLO, SLA, and error budget using this system.
62. At 99.9% availability, how much monthly downtime is allowed?
63. What is the difference between readiness, liveness, and startup probes for vLLM?
64. How does Kubernetes schedule a GPU pod, and what happens when no matching GPU node is free?
65. Why does an HPA based on CPU fail for GPU inference?
66. How do you roll out a 64 GB model without dropping all serving capacity?
67. If the model fits on one H200, why not use tensor parallelism anyway?
68. How would you route traffic across replicas while preserving prefix-cache locality?
69. What does “100,000 users” translate into for capacity planning?
70. Which current production blocker would you fix first, and why?

---

## 22. Interview answer bank

### Q1. Tell me about IlliniGuide.

**Weak answer:** “It is a scalable AI chatbot that uses RAG, Kubernetes, and vLLM.”

**Strong answer:** Use the 90-second answer in §1.3. Start with the user problem, then name the deterministic evidence path, the generation boundary, one measured result with its baseline, and one honest limitation.

**Follow-up trap:** “Which part is actually distributed or deployed on Kubernetes?”  
**What I must understand:** Current vs proposed architecture and evidence labels.

### Q2. Why is it not a ChatGPT wrapper?

**Weak answer:** “Because it has a database and tools.”

**Strong answer:** “The model does not own domain truth. A deterministic router chooses explicit operations; structured tools query PostgreSQL or calculate recommendation signals; the RAG path retrieves course evidence and citations. The LLM receives those results only for synthesis. I can test routing, retrieval, tool correctness, and generation independently, and I can fall back to structured output when inference fails.”

**Follow-up trap:** “Show one path where the model can still hallucinate.”  
**What I must understand:** Evidence supply is not entailment enforcement.

### Q3. Why deterministic routing?

**Weak answer:** “Rules are faster.”

**Strong answer:** “With four intents and recognizable course language, ordered rules are cheaper, deterministic, and easy to regression-test. The tradeoff is brittle coverage and ambiguous multi-intent queries. I would track a confusion matrix and move to hierarchical constrained classification only when the rule set becomes unmanageable—not introduce an LLM router by default.”

**Follow-up trap:** “What is the current priority order and a failure example?”  
**What I must understand:** Prerequisite → recommendation → comparison → course QA.

### Q4. Why separate router and dispatcher?

**Weak answer:** “For clean code.”

**Strong answer:** “They encapsulate different change axes. Routing is classification policy; dispatch is execution policy—argument preparation, ordering, timing, error capture, and result assembly. Keeping them separate lets me change classification without duplicating instrumentation and lets me test tools without HTTP or routing.”

**Follow-up trap:** “What complexity would justify a DAG executor?”  
**What I must understand:** Deep modules and independent responsibilities.

### Q5. Are the tools schema-validated?

**Weak answer:** “Yes, all six use schemas.”

**Strong answer:** “The HTTP boundary uses Pydantic. Internal tool results use explicit typed dataclasses and manual validation; there is not a generic JSON-Schema tool runtime. So I describe them as typed and independently tested, not universally schema-validated LLM tools.”

**Follow-up trap:** “How would you safely accept model-generated arguments?”  
**What I must understand:** Parse/validate/authorize before execution.

### Q6. Where can async FastAPI still block?

**Weak answer:** “FastAPI is async, so it handles concurrency automatically.”

**Strong answer:** “`async def` only cooperates when inner work yields. The current synchronous SQLAlchemy calls and synchronous query embedding can occupy the event-loop thread. Under load, unrelated requests then wait. I would measure event-loop lag, DB time, and CPU profiles, then isolate blocking work in a bounded pool or migrate the hot path to async APIs.”

**Follow-up trap:** “Why not just add more Uvicorn workers?”  
**What I must understand:** Workers add capacity but also multiply DB pools/model copies and do not remove N+1 work.

### Q7. What is the largest database bottleneck?

**Weak answer:** “Vector search might be slow.”

**Strong answer:** “The clearest code-supported risk is recommendation: it scans courses and enriches candidates with repeated prerequisite and GPA calls, roughly `1 + 2N` queries—around 735 at 367 courses. That can exhaust pool/DB capacity before vector search matters. I would replace it with set-based bulk queries or precomputed recommendation features.”

**Follow-up trap:** “How do you prove the improvement?”  
**What I must understand:** Query count, `EXPLAIN ANALYZE`, latency under concurrency.

### Q8. Why PostgreSQL plus pgvector?

**Weak answer:** “It is simpler and open source.”

**Strong answer:** “The corpus is small and course metadata is relational. pgvector keeps semantic chunks and structured facts in one transactional system, so metadata filters and joins avoid another networked datastore. The tradeoff is shared DB CPU/memory and less specialized vector sharding. I would split only after recall/latency/index-memory measurements show PostgreSQL is the bottleneck.”

**Follow-up trap:** “At what corpus/QPS would you split?”  
**What I must understand:** No universal threshold; capacity test against SLO.

### Q9. Why section-based chunking?

**Weak answer:** “It improves retrieval accuracy.”

**Strong answer:** “Course documents have stable semantic units—overview, prerequisites, career relevance, and GPA context. Keeping those units intact creates precise metadata and citations. A fixed token window can split a prerequisite expression or mix unrelated fields. The cost is domain-specific parsing and possible lost context across sections, which I evaluate by section-level retrieval cases.”

**Follow-up trap:** “Why no overlap?”  
**What I must understand:** Boundary recall vs duplication/context cost.

### Q10. What does Recall@3=20/22 prove?

**Weak answer:** “The RAG system is 91% accurate.”

**Strong answer:** “It proves that, on 22 versioned retrieval cases, expected evidence appeared in the top three for 20 cases under that corpus and embedding configuration. It does not prove generalization, answer correctness, citation entailment, or production latency. The small dataset also gives a wide uncertainty interval, so I use failures diagnostically rather than as a universal quality claim.”

**Follow-up trap:** “Why not use generated-answer accuracy?”  
**What I must understand:** Component evaluation before end-to-end evaluation.

### Q11. How do you enforce embedding compatibility?

**Weak answer:** “Both vectors are 384 dimensions, so they match.”

**Strong answer:** “Dimension equality is necessary but insufficient. Query and corpus vectors must come from the same model revision, preprocessing, pooling, and normalization. The public runtime can default to a mock embedder while the saved corpus uses MiniLM, so production should persist an embedding manifest and fail startup or disable semantic retrieval when its fingerprint differs.”

**Follow-up trap:** “Why might wrong-model search still look plausible?”  
**What I must understand:** Coordinate spaces have meaning only under the same embedding function.

### Q12. How do you know HNSW is used?

**Weak answer:** “The model declares an HNSW index.”

**Strong answer:** “A schema declaration proves intent, not planner choice. I would run `EXPLAIN (ANALYZE, BUFFERS)` on representative filtered and unfiltered cosine queries at realistic table size, verify the HNSW index scan, and compare actual rows, buffers, and latency. A small table may rationally use a sequential scan.”

**Follow-up trap:** “Why could a metadata filter change the plan?”  
**What I must understand:** Selectivity, cost estimates, post-filtering, and composite access paths.

### Q13. Why self-host the model?

**Weak answer:** “It is cheaper and more private.”

**Strong answer:** “Self-hosting provides control over data residency, model/runtime versions, batching policy, token limits, and GPU telemetry. It also creates responsibility for capacity, patching, quality evaluation, and availability. For this project the primary reason is to study and control the serving path; a hosted API may still be economically better for low or bursty volume.”

**Follow-up trap:** “Show the break-even cost.”  
**What I must understand:** Utilization-dependent GPU cost versus per-token pricing; do not claim without workload data.

### Q14. What does OpenAI-compatible mean?

**Weak answer:** “It uses OpenAI under the hood.”

**Strong answer:** “It means the HTTP request and response schema resembles endpoints such as `/v1/chat/completions`, including streaming delta frames. vLLM still loads and executes Qwen on our GPU. Compatibility lets the application switch backends behind one client interface, but provider-specific fields and error behavior still require tests.”

**Follow-up trap:** “Can you swap any provider with no changes?”  
**What I must understand:** Protocol compatibility is not semantic/runtime equivalence.

### Q15. What does continuous batching do?

**Weak answer:** “It combines requests to make the GPU faster.”

**Strong answer:** “At each scheduling iteration, vLLM forms work from active sequences. Completed requests leave and waiting requests can enter without waiting for an entire static batch to finish. This reduces idle/padded capacity across variable output lengths and raises aggregate throughput. The tradeoff is that larger active batches and queued prefills can increase per-request TTFT or TPOT.”

**Follow-up trap:** “What determines the batch?”  
**What I must understand:** Ready sequences, token budgets, max sequences, KV availability, scheduler policy.

### Q16. Prefill versus decode?

**Weak answer:** “Prefill reads the prompt and decode writes the response.”

**Strong answer:** “Prefill processes all prompt tokens, computes layer states, and creates initial KV entries; it is highly parallel and often compute-bound. Decode adds one token per active sequence per iteration while repeatedly reading weights and prior KV; at smaller batches it is commonly memory-bandwidth-bound. Prompt length drives prefill/TTFT, while output length and batch scheduling drive TPOT and total latency.”

**Follow-up trap:** “How can chunked prefill protect decode?”  
**What I must understand:** Break a large prefill into scheduler-sized chunks so it does not monopolize an iteration.

### Q17. What is KV cache?

**Weak answer:** “It caches the model’s previous answers.”

**Strong answer:** “For every layer and prior token, self-attention needs key and value vectors. The engine caches those tensors so the next decode step does not recompute the entire prefix. It stores intermediate attention state, not text answers. Its memory grows linearly with live tokens and often constrains concurrent long sequences.”

**Follow-up trap:** “Derive bytes per token for Qwen3-32B.”  
**What I must understand:** `2 × 64 × 8 × 128 × 2 = 256 KiB/token` for BF16.

### Q18. Explain PagedAttention.

**Weak answer:** “It is virtual memory for GPUs.”

**Strong answer:** “The analogy is allocation and indirection: per-sequence logical KV blocks map through a block table to non-contiguous physical GPU blocks, so allocation grows with actual tokens and reduces external fragmentation. The attention kernel follows that mapping. Unlike CPU virtual memory, the main path is not demand paging arbitrary data to disk; latency-sensitive KV normally remains in GPU memory.”

**Follow-up trap:** “What fragmentation remains?”  
**What I must understand:** Internal waste in the last partially filled block and metadata/indirection cost.

### Q19. How much memory does Qwen3-32B need?

**Weak answer:** “About 64 GB, so an H200 has 77 GB left for users.”

**Strong answer:** “BF16 weights are approximately 32B × 2 bytes, about 64 GB decimal. That is only the weight estimate. CUDA context, allocator fragmentation, temporary activations, CUDA graphs, and runtime buffers also consume VRAM. vLLM then uses the remaining configured budget for KV blocks. I trust the pinned runtime’s startup capacity report and validate with long-context load, not simple subtraction alone.”

**Follow-up trap:** “Why GB versus GiB matters?”  
**What I must understand:** Decimal hardware units and binary allocator reporting differ.

### Q20. What limits maximum concurrency?

**Weak answer:** “`max-num-seqs` is 64.”

**Strong answer:** “There are several ceilings: scheduler sequence/token caps, KV-cache blocks, compute/TPOT SLO, waiting-queue deadline, and upstream DB/API capacity. KV demand depends on each request’s live prompt plus generated tokens. I estimate with p95 live-token distributions, leave headroom, and confirm the throughput/latency knee experimentally.”

**Follow-up trap:** “What happens when KV fills?”  
**What I must understand:** Queueing, preemption/recompute or rejection depending on engine policy/config, and possible OOM if unbounded elsewhere.

### Q21. Prefix cache versus response cache?

**Weak answer:** “Both avoid running the model for repeated questions.”

**Strong answer:** “Prefix caching reuses exact token-prefix KV state and still performs a fresh decode. Response caching returns stored final text and can bypass inference. A semantic response cache additionally decides that different queries are equivalent, so it needs versioned keys, authorization scope, freshness/invalidation, and false-hit evaluation.”

**Follow-up trap:** “Can two semantically similar prompts share KV?”  
**What I must understand:** No; token prefix equality/compatibility is required.

### Q22. Why can streaming improve TTFT but not throughput?

**Weak answer:** “It makes the model generate faster.”

**Strong answer:** “Streaming changes delivery timing. The server sends the first decoded token immediately instead of buffering the full completion, so client-perceived TTFT falls. The model still performs the same prefill and decode work; total latency and output tokens per second can remain unchanged. Streaming also adds partial-failure and cancellation semantics.”

**Follow-up trap:** “What was your exact comparison boundary?”  
**What I must understand:** Client-observed TTFT versus server TTFT and warm/burst comparability.

### Q23. Explain the public p95 TTFT tail.

**Weak answer:** “Continuous batching was cold.”

**Strong answer:** “The streaming run had p50 TTFT 55 ms but p95 4.456 s, suggesting a small first cohort experienced severe queue or prefill delay while later requests were fast. That pattern is consistent with a burst, cache, or warm-up effect, but the public artifact lacks scheduler traces, so I call it a hypothesis. I would prove it by aligning arrival, scheduled, prefill, first-token, waiting-queue, and GPU timelines.”

**Follow-up trap:** “Why is blocking p95 lower?”  
**What I must understand:** The runs may have different warm/cache state; endpoint labels alone do not establish causality.

### Q24. What was your GPU utilization?

**Weak answer:** “About 65–70%.”

**Strong answer:** “On a MIG slice `nvidia-smi` cannot report utilization, and for decode it’s the wrong metric anyway because decode is bandwidth-bound. I report model-bandwidth utilization: bytes each decode step must read divided by measured TPOT. For Qwen2.5-7B FP8 at batch 1 that is about 72% of the slice’s ~600 GB/s; AWQ is only 46% because its dequant kernel, not memory, is the limit.”

**Follow-up trap:** “Then how do you know the 600 GB/s?”  
**What I must understand:** MIG 1g gets 1/8 of the memory slices of a 4.8 TB/s H200 NVL; independently, a two-point fit of TPOT vs bytes/step gives ≈645 GB/s, consistent with it.

### Q25. How do you load-test an LLM service?

**Weak answer:** “I send many concurrent requests with Locust.”

**Strong answer:** “I define prompt/output token distributions, warm-up/cache state, closed- versus open-loop arrivals, concurrency/rate steps, duration, and deadlines. I test direct vLLM and the full application separately. Each run captures raw per-request TTFT/TPOT/total/errors plus vLLM queue/KV/token throughput and GPU telemetry under a run ID. I stop increasing load when throughput plateaus or tail SLO/error budget fails.”

**Follow-up trap:** “Why can fixed concurrency hide instability?”  
**What I must understand:** Closed-loop clients slow arrivals when service slows; open-loop exposes unbounded queue growth.

### Q26. What happens when vLLM fails?

**Weak answer:** “Kubernetes restarts it and retries.”

**Strong answer:** “In the public application, a blocking call can retry bounded transport/5xx failures and then synthesize a deterministic fallback. In streaming, a failure before the first chunk can fall back, but after content is visible automatic replay can duplicate or contradict text, so the stream is marked partial and ends. Kubernetes recovery is proposed; a restart also has a long model warm-up, so readiness and spare capacity matter.”

**Follow-up trap:** “Does fallback count as success?”  
**What I must understand:** Availability may count a useful fallback separately; inference/quality SLI must record degradation.

### Q27. How would you define SLOs?

**Weak answer:** “99.9% uptime and low latency.”

**Strong answer:** “I define per-class indicators: valid-request availability, deterministic lookup p95, streaming client TTFT p95, bounded-token completion p95, inference success, and offline grounding quality. I specify windows and exclusions, then derive error-budget alerts. A template fallback can preserve API availability while still failing the inference-success or quality SLI.”

**Follow-up trap:** “How much downtime does 99.9% allow?”  
**What I must understand:** Roughly 43 minutes per 30-day month.

### Q28. How would Kubernetes help—and not help?

**Weak answer:** “It automatically scales and recovers the GPU.”

**Strong answer:** “Kubernetes provides desired-state reconciliation, service discovery, rollout control, probes, and GPU resource scheduling. It cannot create unavailable GPU capacity, fix an OOM configuration, choose a correct autoscaling signal, or guarantee model quality. GPU pods need startup/readiness gates, node selectors/taints, spare rollout capacity, and queue-based scaling because model startup is slow.”

**Follow-up trap:** “Why not CPU-based HPA?”  
**What I must understand:** GPU queue age/token rate/KV pressure lead demand; CPU may be uncorrelated.

### Q29. How would you scale to 100,000 users?

**Weak answer:** “Add Kubernetes, Redis, and more GPUs.”

**Strong answer:** “First translate registered users into peak arrival rate, token distributions, and SLOs. Fix the current N+1 and blocking backend path, then scale stateless API replicas independently. Protect inference with token-aware admission control. Replicate the whole model across GPUs before tensor-sharding because it fits one H200. Add DB pooling/read scaling and safe caching only at measured bottlenecks. Multi-region and a dedicated vector tier come later when latency, availability, or index measurements justify them.”

**Follow-up trap:** “How many GPUs?”  
**What I must understand:** `required replicas ≈ peak offered token rate / sustainable per-replica token rate`, divided by target utilization and plus failure headroom.

### Q30. What would you improve next?

**Weak answer:** “Add Kubernetes and optimize performance.”

**Strong answer:** “My first milestone is evidence quality: run the same engine benchmark through the full FastAPI gateway to measure gateway overhead, and confirm the engine-level limit (`CHAT_MAX_INFLIGHT=8` per Qwen3-8B replica) end to end. In parallel I would bulkify recommendation queries and enforce embedding-manifest parity. Those changes close the largest honesty and bottleneck gaps before adding orchestration complexity. Then I would add answer-grounding evaluation and one controlled failure-recovery experiment.”

**Follow-up trap:** “Why not a reranker?”  
**What I must understand:** Fix reproducibility and known system bottlenecks before adding quality complexity.

---

## 23. Red flags: statements not to say

| Do not say | Why it is wrong | Say instead |
|---|---|---|
| “Prefix caching reused previous answers.” | It reuses KV state for exact token prefixes and still decodes | “Prefix caching removes repeated prefix prefill.” |
| “The model fit in 64 GB, leaving 77 GB for KV.” | Ignores decimal/binary units and runtime overhead | “Weights are ~64 GB; runtime reports remaining KV capacity.” |
| “`gpu-memory-utilization=0.90` means 90% GPU utilization.” | It is a memory-budget ratio, not SM activity | Name VRAM budget and compute utilization separately |
| “We were 9× faster.” | Public result is specifically median client TTFT, not total latency/throughput | “Streaming reduced median client-perceived TTFT from 472 to 55 ms in that run.” |
| “p95 was caused by serial prefill.” | No saved scheduler traces prove this | “The distribution is consistent with burst/prefill queueing; I would verify…” |
| “RAG prevents hallucination.” | Retrieval does not force entailment | “RAG supplies evidence; evaluation and abstention reduce risk.” |
| “Recall@3 means 91% answer accuracy.” | It is a small retrieval metric | State dataset, K, numerator/denominator, and exclusions |
| “HNSW gives exact nearest neighbors.” | It is approximate | Discuss recall/latency tuning |
| “The HNSW index is used.” | Declaration is not a live query plan | “The schema declares it; `EXPLAIN` must verify selection.” |
| “Async FastAPI makes DB work nonblocking.” | Sync SQL/embedding can block | Explain yielding and event-loop lag |
| “Kubernetes makes it production-grade.” | No capacity, security, SLO, or recovery guarantee | Name the specific operational property it supplies |
| “HPA automatically scales GPUs.” | CPU metric and slow provisioning are poor fits | Queue/token/KV signals plus pre-warmed capacity |
| “We support 64 concurrent users.” | `max-num-seqs` is not safe concurrency | State tested concurrency or capacity formula |
| “GPU utilization proves throughput.” | Utilization lacks useful-work and SLO context | Pair output tok/s with latency and errors |
| “We have production monitoring.” | Public assets exist but live operation is unverified | “Implemented metrics/dashboard configuration.” |
| “Client abort cancels inference.” | Only frontend cancellation is verified | “Cancellation propagation is a test gap.” |
| “All six tools are Pydantic-validated.” | Internal tools use dataclasses/manual validation | “Six typed and independently tested tools.” |
| “We used Redis.” | Not implemented | Discuss it only as proposed |
| “The system is distributed.” | Public prototype can run mostly on one host | Name actual process/network boundaries; reserve the term for replicated deployment |
| “Self-hosting is cheaper.” | Depends on demand/utilization/ops cost | “It gives control; cost needs a break-even model.” |

---

## 24. Project weaknesses—senior review

| Perspective | Weakness | Severity | Mention proactively? | Defensible explanation | Improvement |
|---|---|---:|---|---|---|
| Backend | Synchronous DB/embedding work inside async request flow | High under concurrency | Yes when discussing scale | Prototype prioritized explicit service boundaries; async label is not claimed as nonblocking | Measure event-loop lag; bounded worker isolation or async migration |
| Backend | Recommendation N+1 queries | High | Yes | Simple scoring implementation exposed correct signals first | Bulk fetch/precompute features and add query-count regression test |
| Backend | `conversation_id` does not implement memory | Medium | If asked | Current requests are stateless | Remove misleading field or implement versioned conversation storage |
| Backend | Cancellation propagation unverified | Medium/high for GPU cost | Yes for streaming deep dive | Client abort exists; upstream cancellation needs correlated test | Cancel httpx stream/task and verify scheduler removal |
| Distributed systems | Mostly single-node experiment; no replicated data/control plane | High for “distributed” claim | Yes | It has process/network boundaries, not a proven distributed production system | Two replicas, bounded queue, one failover experiment |
| Distributed systems | Admission limit is tuned at the engine level only | Medium | Yes | Sweep shows `CHAT_MAX_INFLIGHT=8` per Qwen3-8B replica keeps 100% of requests in SLO (TTFT tail binds before TPOT) | Re-measure through the full FastAPI gateway; token-aware budgets later |
| ML infrastructure | Engine benchmark is single-run per config, on a MIG slice | Medium | If claiming precision | One repeat agreed within 0.5% | Repeat each config 3×; report spread; rerun on a full GPU if one becomes available |
| ML infrastructure | Gateway overhead under load not measured | Medium | If claiming end-to-end numbers | Engine A/Bs are isolated from FastAPI by design | Run `scripts.benchmark` through the gateway against the same vLLM config |
| ML infrastructure | Potential embedding-model mismatch | Critical for RAG correctness | Yes | Public dev default can differ from saved corpus model | Manifest/fingerprint and startup fail-fast |
| ML engineer | Only retrieval evaluation, small 22-case set | High | Yes | Useful component test, not end-to-end quality | 30–50+ answer/entailment cases, stratified error analysis |
| ML engineer | No reranking/cross-encoder | Low/medium at current scale | Not first | Basic retrieval must be evaluated before complexity | Add only if top-k precision is measured bottleneck |
| SRE | Metrics assets lack public live proof | High | Yes | Instrumentation is implemented; operations are not claimed | Save scrape health, dashboard screenshot/export, alerts, runbook |
| SRE | No request IDs/traces | High for diagnosis | Yes | Per-tool trace is local, not distributed tracing | Structured logs + trace context across API/DB/vLLM |
| SRE | No tested recovery/Kubernetes | Critical for production claim | Yes | Explicitly proposed | Add minimal manifests and one pod/GPU process recovery test |
| Security | No auth, authorization, rate limit, secrets workflow | Critical for public exposure | Yes | Current scope is local/portfolio | Add threat model, OIDC, RBAC, quotas, managed secrets |
| Database | HNSW plan/index and pool behavior not verified live | Medium/high | Yes if asked | Schema intent exists, runtime evidence absent | Save `EXPLAIN ANALYZE` and pool-saturation run |

Best proactive weakness answer:

> “The largest current gap is not another model feature; it is reproducible operational evidence. The public system has good component boundaries, and the engine has measured A/Bs, but answer-level grounding evaluation, an end-to-end gateway benchmark under load, and recovery tests are still missing. I would close those before describing it as production-ready.”

---

## 25. If I had another month

### 25.1 Small improvements: 1–3 days

1. Add an embedding manifest table/file and fail-fast query/corpus parity check.
2. Capture `EXPLAIN (ANALYZE, BUFFERS)` for filtered/unfiltered HNSW queries and add missing lookup indexes where justified.
3. Add request IDs and structured logs without high-cardinality Prometheus labels.
4. Add query-count assertions for compare/recommend and bulkify the worst N+1 path.
5. Pin the model revision and container image digest in each benchmark manifest (flags, vLLM version and startup KV capacity are already saved).

### 25.2 Medium improvements: 1–2 weeks

1. Run a reproducible direct-vLLM and full-pipeline load matrix at concurrency 1/8/16/32/64 with raw request, vLLM, and DCGM artifacts.
2. Add 30–50 advisor-style answer cases with correctness, citation entailment, abstention, and latency scoring.
3. Implement token-aware admission control, bounded deadlines, explicit degraded-mode headers/events, and retry-budget tests.
4. Verify browser-to-vLLM cancellation with correlated traces.
5. Stand up Prometheus/Grafana, validate all panels, and add multi-window burn-rate alerts for one SLO.

### 25.3 Major redesign: one month or more

1. Separate CPU API/tool replicas from a multi-replica GPU inference pool behind an inference gateway.
2. Deploy a minimal Kubernetes environment with GPU scheduling, startup/readiness/liveness probes, spare rollout capacity, and tested pod/node failure recovery.
3. Use managed Multi-AZ PostgreSQL, PgBouncer, authorization/rate limiting, and managed secrets.
4. Build a versioned model/prompt/corpus release pipeline with canary traffic and automatic quality/performance gates.
5. Add safe exact-response caching for public non-personalized FAQs only after freshness/privacy design and offline false-hit tests.

Priority rationale: reproducibility and known bottlenecks create stronger MLOps evidence than adding a larger architecture diagram or an unmeasured reranker.

---

## 26. TikTok-style MLOps interview angle

### 26.1 Strong evidence

| Skill | Evidence |
|---|---|
| Online inference integration | Unified LLM client, OpenAI-compatible vLLM transport, blocking and SSE paths |
| Inference failure semantics | Retriable non-stream failures, deterministic fallback, partial-stream handling |
| Serving mental model | Measured vLLM A/Bs on an H200 slice (FP8, FP8 KV, AWQ, prefix caching, max-num-seqs) plus a capacity/roofline model validated against them |
| Layered diagnostics | HTTP/tool/retrieval/LLM/TTFT metrics and debug trace architecture |
| Retrieval infrastructure | Explicit chunking, embeddings, pgvector/HNSW, filters, evaluation |
| Performance honesty | Every number tied to an artifact; analytic exercises labeled; unsupported claims removed |
| Capacity planning | Weight/KV formula, live-token distribution, queue/SLO-based concurrency model |
| Degraded operation | Structured/template answer can preserve utility during LLM failure |

### 26.2 Do not oversell

- No Qwen3-32B or full-GPU results; engine numbers are from a 16 GiB MIG slice with one run per configuration.
- No production traffic, uptime, SLA, error budget operation, or on-call history.
- No complete Docker Compose application or tested Kubernetes/AWS deployment.
- No live Prometheus/Grafana proof, alerts, distributed tracing, authentication, authorization, or rate limiting.
- No answer-level correctness/citation-entailment evaluation.
- A single GPU VM experiment is not a fault-tolerant distributed serving fleet.

### 26.3 Ten likely MLOps follow-ups

1. How did you calculate KV-cache memory for Qwen3-32B, and what does GQA change?
2. What is the throughput/TTFT/TPOT tradeoff as continuous-batch size grows?
3. How did you distinguish GPU compute underutilization from memory-bandwidth saturation?
4. What exact evidence makes a benchmark reproducible by someone else?
5. How would you build token-aware admission control and choose its thresholds?
6. How would you deploy and roll back a new model revision without losing all GPU capacity?
7. Which SLIs separate infrastructure availability from semantic answer quality?
8. How would you detect and respond to KV-cache preemption or a growing vLLM queue?
9. Why replicate the model before using tensor parallelism when one copy fits an H200?
10. How would you verify that client cancellation actually releases GPU work?

### 26.4 Sixty-second MLOps framing

> “I use IlliniGuide as an online inference case study rather than presenting it as only a chatbot. The application separates deterministic tools and retrieval from model serving, so I can measure each stage independently. The serving boundary uses vLLM and SSE, with explicit handling for pre-token versus midstream failures. On a 16 GB H200 MIG slice I benchmarked the engine directly: quality-gated block-FP8 weights gave 1.16–1.43× speed (after the gate rejected vLLM's garbage-producing online FP8), prefix caching for the shared system prompt 5.3× throughput under load, and a Qwen3-8B run showed what KV exhaustion looks like — 100% cache and 82 preemptions. The important lesson was that capacity depends on live KV tokens, continuous-batch scheduling, and prefill budget, not on GPU utilization %.”

---

## 27. Top concepts to master before the interview

1. The exact browser → FastAPI → router → dispatcher → tool → LLM → SSE path.
2. Which facts are structured, which are retrieved, and which are generated.
3. Deterministic routing priority and its ambiguity/failure modes.
4. The recommendation N+1 query pattern and a set-based fix.
5. Section-based chunking and why metadata filters protect course identity.
6. Embedding-model parity; vector dimension alone is not compatibility.
7. HNSW `m`, `ef_construction`, `ef_search`, and `EXPLAIN ANALYZE` proof.
8. Retrieval Recall@K versus answer correctness and citation entailment.
9. vLLM’s role versus the Qwen model and the OpenAI-compatible protocol.
10. Continuous batching, prefill, decode, TTFT, TPOT, and throughput tradeoffs.
11. KV-cache formula: Qwen2.5-7B 56 KiB vs Qwen3-8B 144 KiB per token (and the Qwen3-32B 256 KiB analytic exercise).
12. PagedAttention’s block-table analogy to virtual memory—and its limits.
13. Prefix caching versus exact/semantic response caching.
14. Queueing and saturation across event loop, DB pool, vLLM queue, and GPU.
15. Evidence boundaries: measured (artifact), analytic, proposed.

### Twenty highest-probability follow-ups

1. Why vLLM rather than Hugging Face `generate`?
2. What is continuous batching?
3. Derive KV-cache memory.
4. What happens when KV cache is full?
5. Explain prefill versus decode.
6. What is PagedAttention?
7. Prefix cache versus response cache?
8. What was your GPU/bandwidth utilization, and how did you measure it?
9. How did you measure throughput and latency?
10. What does streaming actually improve?
11. Why did p95 TTFT spike?
12. Which bottleneck appears first under 100 users?
13. Why deterministic routing rather than an LLM agent?
14. How do you prevent hallucination?
15. Why pgvector and HNSW?
16. How do you prove retrieval quality?
17. How does the system behave when vLLM fails midstream?
18. What would be on the Grafana dashboard?
19. How would you deploy and scale it on Kubernetes?
20. What claim in your resume is least well supported?

---

## 28. Evidence collection checklist

To turn any new performance claim into a reproducible measured claim, retain:

### Serving manifest

- Git commit and dirty-state hash.
- Container image digest and vLLM/PyTorch/CUDA versions.
- GPU type/count, driver, topology, power mode.
- Exact model/tokenizer revision and dtype/quantization.
- Full startup command and environment allowlist.
- vLLM startup log with KV blocks/token capacity.

### Workload manifest

- Benchmark tool/version/command.
- Direct-vLLM versus full-pipeline target.
- Closed/open-loop mode, concurrency or requests/sec, duration, warm-up.
- Prompt/output token distributions and dataset hash.
- Streaming/blocking, timeout, retry, cache-state policy.

### Raw artifacts

- Per-request status, prompt tokens, completion tokens, TTFT, TPOT, total latency.
- vLLM running/waiting, queue time, KV usage, preemption, prompt/generation throughput.
- DCGM or `nvidia-smi` timestamped GPU utilization, memory, power, temperature.
- Application route/tool/DB/retrieval/LLM spans.
- Summary script and output with p50/p95/p99, aggregate tokens/sec, error rate.

### Quality artifacts

- Versioned QA cases and expected sources.
- Retrieval Recall@K/MRR/section results.
- Answer correctness, citation entailment, abstention, and regression thresholds.
- Model/prompt/corpus revisions attached to each result.

---

## 29. Interactive mock-interview protocol

When using this document for practice:

1. Begin with: **“Tell me about IlliniGuide.”**
2. Answer without reading for 60–90 seconds.
3. The interviewer evaluates technical correctness, vague words, unsupported claims, terminology, and omitted tradeoffs.
4. Any phrase such as “faster,” “optimized,” “scalable,” or “reliable” must trigger: “Which metric, compared with what baseline, measured how, and at what cost?”
5. Follow the attack tree one question at a time until the answer reaches code, formula, metric, failure mode, and production tradeoff.

Self-scoring rubric, 0–2 each:

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Correctness | Incorrect concept | Mostly right but vague | Precise mechanism |
| Evidence | Unsupported claim | Names evidence class | Names exact code/artifact/boundary |
| Measurement | No metric | Metric without workload | Metric + workload + baseline + caveat |
| Tradeoff | “Better” only | One downside | Benefit, cost, breaking point |
| Ownership | Inflated/unclear | General role | Exact personal boundary |
| Failure thinking | Happy path only | Names failure | Detection, handling, and next control |

---

## 30. Review questions with answers

1. **Why is `max-num-seqs=64` not proof of 64-user capacity?**  
   It is one scheduler ceiling. KV blocks, live-token distribution, compute/TPOT SLO, queue deadlines, and upstream capacity can impose lower limits.

2. **How much BF16 KV cache does Qwen3-32B need per token?**  
   About 256 KiB: `2 × 64 layers × 8 KV heads × 128 head_dim × 2 bytes`.

3. **What is the most dangerous public runtime configuration mismatch?**  
   Query embeddings can use the mock backend while stored vectors use MiniLM; equal dimension does not make the spaces compatible.

4. **What is the clearest code-level scale bottleneck?**  
   Recommendation’s N+1 pattern, roughly `1 + 2N` queries.

5. **What does the public 20/22 result measure?**  
   Recall@3 on a small retrieval set, not generated-answer correctness.

6. **Why is a midstream retry unsafe?**  
   Already-visible tokens cannot be retracted; replay may duplicate or contradict output.

7. **Which Qwen3 statements are measured?**  
   Only Qwen3-8B-FP8 on the 16 GiB slice (8.80 GiB weights, 30,880 KV tokens, TPOT 20.0 ms at batch 1, KV exhaustion at 64 streams, fixed by calibrated FP8 KV). Qwen3-32B figures are analytic exercises.

8. **What is the first production gate?**  
   Reproducible, version-pinned evidence plus embedding parity and removal of known application bottlenecks—not Kubernetes by itself.

---

## 31. Source and evidence index

Public code/documents to inspect alongside this handbook:

- `backend/app/services/advising_service.py`
- `backend/app/services/tools/router.py`
- `backend/app/services/tools/dispatcher.py`
- `backend/app/services/answer_synthesis.py`
- `backend/app/services/llm/vllm_backend.py`
- `backend/app/services/rag/pgvector_retriever.py`
- `backend/app/services/rag/embeddings.py`
- `backend/app/services/tools/recommend_tools.py`
- `backend/app/db/models.py`
- `backend/app/observability/metrics.py`
- `docs/benchmark_report.md`
- `docs/rag_design.md`
- `docs/archive/roadmap_2026-07.md`
- `infra/prometheus/prometheus.yml`
- `infra/grafana/dashboards/illiniguideserve.json`

External primary references:

- [Qwen3-32B official configuration](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)—layers, attention/KV heads, head dimension, maximum positions, and BF16 dtype.
- [vLLM documentation](https://docs.vllm.ai/)—version-sensitive CLI, scheduler, caching, observability, and serving behavior. Always consult the documentation matching the pinned runtime version.

---

Repository analysis complete. Send `START INTERVIEW` when you want to begin the deep-dive mock interview.
