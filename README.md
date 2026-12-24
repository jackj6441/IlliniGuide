# IlliniGuide Serve

A self-hosted LLM serving stack for an agent workload, built around a real application: course advising for UIUC ECE/CS students. Code decides the facts, the language model explains them, and every serving change is measured before it is kept.

**[Try the public site](https://rl6dz4kylnox52kgguxylalz6e0jwzrh.lambda-url.us-east-2.on.aws/)**. It runs on AWS Lambda *without* a language model and says so; the vLLM path runs on a university GPU and is not behind this link.

```mermaid
flowchart LR
  U[Browser] --> G["FastAPI gateway<br/>admission control, SSE"]
  G --> E["Rules engine<br/>plans, eligibility, filters"]
  G --> A["Agent loop<br/>tool calls, grounding check"]
  A --> T["Typed tools"] --> D[("PostgreSQL<br/>+ pgvector")]
  E --> D
  A --> R["Router<br/>prefix-aware"]
  R --> V1["vLLM replica 1"]
  R --> V2["vLLM replica n"]
  K["KEDA + Prometheus"] -. scales .-> V2
```

## Results

GPU numbers come from vLLM 0.19.1 on a 16 GB MIG slice (1/7) of an H200.

| Question | Result | Where |
|---|---|---|
| Which vLLM settings help an agent workload? | Recorded agent turns replayed against 7 configurations: n-gram speculation cut the median turn from 8.8 to 6.1 s (−2.7 ± 1.1) and at higher load raised turns within 15 s from 56% to 76%. EAGLE-3 decoded faster but halved the KV cache; KV offloading and priority scheduling showed no effect | [agent_serving.md](docs/agent_serving.md) |
| Which routing policy for several replicas? | **Simulated engines**, 8 replicas: turns within 15 s go from 42% (round-robin) and 62% (least-loaded) to 82% (prefix-aware, bounded load). The simulator predicts held-out GPU replays of one replica within 6% | [router.md](docs/router.md) |
| What to do when the KV cache is full? | Qwen3-8B, 64 streams: calibrated FP8 KV cache removed 82 preemptions, +32% throughput, median time to first token 3.8 → 0.93 s | [inference report](docs/inference_optimization_report.md) |
| Why did online FP8 produce garbage? | Traced to vLLM overwriting loaded biases (36 of 36 layers), proven with a one-condition patch. Already fixed upstream in 0.21.0 | [§3.2](docs/inference_optimization_report.md) |
| Can a custom CUDA kernel help? | Fused SwiGLU + FP8 quantization as a vLLM plugin: 2.2–2.4× over the two kernels, but only 4% of prefill end to end | [fused_ops.md](docs/fused_ops.md) |
| Does the LLM improve answers? | Blind scores on 63 unseen questions: 2.44 (rules) → 2.71 of 5 (rules + LLM, difference 0.04–0.53) | [llm_agent.md](docs/llm_agent.md) |

## Quick start

Needs only Docker, no GPU. The course data is included. Set `POSTGRES_PASSWORD` in the copied file.

```bash
cp .env.production.example .env.production
```

```bash
docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build --wait frontend
```

Open http://127.0.0.1:8080. For a self-hosted model, HTTPS, monitoring and Kubernetes, see [docs/deployment.md](docs/deployment.md).

## Documents

| Topic | Documents |
|---|---|
| Serving | [router and Kubernetes](docs/router.md), [agent load study](docs/agent_serving.md), [inference report](docs/inference_optimization_report.md), [fused CUDA operator](docs/fused_ops.md), [serving design](docs/llm_serving_design.md) |
| Application | [architecture](docs/architecture.md), [LLM agent](docs/llm_agent.md), [rules engine](docs/advisor_engine.md), [RAG](docs/rag_design.md), [tools](docs/tool_calling_design.md), [data sources](docs/data_sources.md) |
| Operation | [Compose and Kubernetes](docs/deployment.md), [AWS](docs/deployment_aws.md), [vLLM on ICRN](docs/vllm_setup.md), [PostgreSQL on ICRN](docs/postgres_icrn_setup.md) |
| Project | [v2 requirements](docs/prd_v2.md), [v1 evidence](docs/launch_v1_report.md), [roadmap](docs/todo_roadmap.md), [SOP](PROJECT_SOP.md), [agent rules](AGENTS.md) |
| Interview preparation | [vLLM internals, from the source](docs/vllm_internals.md), [vLLM notes](docs/interview_notes_vllm.md), [job requirements](docs/ai_infra_jd_research.md), [demo script](docs/demo_script.md) |

## Technology Stack

- Frontend: React, TypeScript, Vite
- Backend: FastAPI, Python 3.11+, Pydantic, SQLAlchemy
- Database: PostgreSQL with pgvector
- LLM serving: vLLM OpenAI-compatible endpoint
- Observability: Prometheus and Grafana
- Deployment: Docker Compose, Kubernetes manifests, and AWS Lambda with Terraform

## Current Status

| Feature | Status | Notes |
|---|---|---|
| FastAPI and service layering | Implemented | Thin routes call services; tool work runs off the event loop and gives its database connection back before the model starts. Admission control sheds load with 503. More than 750 backend tests, 5 of them against a real PostgreSQL. |
| Conversation engine (public site) | Implemented | No LLM: a trained intent classifier picks a deterministic function; the browser holds the conversation state. Seven rounds of blind tests by LLM testers scored it from 2.27 to 3.06 out of 5, and a later unseen set scored 2.44, where 5 means as good as ChatGPT with the same data. It is **not** at ChatGPT level. See [docs/advisor_engine.md](docs/advisor_engine.md). |
| Structured academic tools | Implemented | Course profile, GPA, prerequisites (AND/OR parser), comparison, recommendation over the whole corpus, and document search. |
| PostgreSQL + pgvector schema | Implemented | Structured course/GPA tables, vector chunks, and evaluation tables are initialized by the database layer. |
| Course data | Implemented | Versioned snapshot `backend/data/corpus.v1.json`: 366 ECE/CS courses (Fall 2026) from the official Course Explorer API and GPA rows since 2021. `scripts.bootstrap` loads it idempotently. |
| Semantic RAG | Implemented | Section chunking, MiniLM embeddings, pgvector cosine search, course filtering, scope guard, keyword fallback. Its quality is only partly evaluated; see Evaluation. |
| LLM with tools (self-hosted) | Implemented | Off by default and **not** on the public site. Qwen3-14B-AWQ on vLLM explains, compares and translates using catalog tools; plans and lists stay with the engine. On 63 unseen questions, blind LLM judges scored 2.71 of 5 against 2.44 for the engine alone (95% interval of the gain: 0.04 to 0.53). See [docs/llm_agent.md](docs/llm_agent.md). |
| Self-hosted vLLM | Implemented | vLLM 0.19.1 on ICRN. ICRN now provides an H200 **MIG 1g.18gb slice** (16 GiB, 16 SMs), on which Qwen2.5-3B (BF16/block-FP8), Qwen2.5-7B (block-FP8/AWQ) and Qwen3-8B-FP8 are served and measured. The July notes describe Qwen2.5-7B FP16 on a larger allocation. Qwen3-32B does not fit the slice and is not claimed. |
| Streaming | Implemented | `POST /api/chat/stream` emits SSE content and metadata; the React client parses the stream, renders incrementally, and supports cancellation. The frontend production build previously passed. |
| Inference optimization | Implemented | Engine benchmark (`backend/scripts/vllm_bench.py`) plus a quality gate (`quality_probe.py`) with saved artifacts. The gate rejected vLLM 0.19.1's online FP8 (garbage text; root cause proven: the loader overwrites layer biases); the offline block-FP8 converter (`fp8_block_quantize.py`) gives 1.33× decode speed at batch 1 and 1.16× throughput at 64 streams, with answers close to BF16 (0.76 similarity); prefix caching 5.3× throughput with a 2.6k-token shared prompt; Qwen3-8B-FP8 KV exhaustion (82 preemptions) at 64 streams, removed by calibrated FP8 KV scales (`kv_scale_calibrate.py`: 0 preemptions, +32% throughput, TTFT p50 3.8 → 0.93 s). See the report. |
| Fused GPU operator | Implemented | CUDA kernel plus a vLLM graph pass (`kernels/`): 2.2–2.4× faster than the two kernels it replaces, 4% less prefill time end to end, under 1% for decode. Outputs are identical. Measured on one model and one GPU slice; not used by the public site. |
| Agent load study | Implemented | Recorded agent turns replayed against vLLM on the GPU slice with identical arrivals for every configuration, compared per repeat with 95% intervals. See [docs/agent_serving.md](docs/agent_serving.md). |
| Router for several vLLM replicas | Implemented; benefit measured in simulation | Prefix-aware with bounded load, retries before the first byte, DNS discovery. See [docs/router.md](docs/router.md). |
| vLLM on Kubernetes | Partial | Manifests, KEDA scaling on requests in flight, alerts. Tested in `kind` with **simulated** engines: scaling up and back, a killed pod (only the 5 requests it was streaming failed, of 266), and lost metrics without a scale-down. No GPU node was available. |
| Gateway load test | Partial | 50 concurrent streams (DB pool: 15): 0/900 failed, against a fake upstream that measures the gateway only. No new end-to-end run with vLLM. Older notes: streaming p50 TTFT 55 ms at concurrency 10. |
| Observability | Partial | Application metrics, JSON request and failure logs, and live Prometheus scraping into a provisioned Grafana dashboard were verified. Each agent turn writes one log line with the time of every step, and its request id reaches the vLLM logs. The LLM, router and vLLM panels have not been seen with vLLM data; a test checks that their metric names exist. |
| Evaluation | Partial | Advising set 36/36 (after correcting labels; first run 26/36). Retrieval Recall@3 on the original labels fell from 20/22 to 16/22 when the corpus grew; new labels give 22/22 but are not blind. Safety 4/4. Generated answers were scored by blind LLM judges, not by students or advisors. |
| Public site on AWS | Implemented | Lambda, read-only SQLite vectors, int8 ONNX embeddings, `evidence_only` mode. Rate limit and an automatic kill switch, both tested. |
| Docker | Implemented | `docker-compose.prod.yml`: empty volume to ready in 32 s with built images, then 10/10 smoke checks. |
| Kubernetes | Implemented (tested in `kind` only) | Under 20 requests/s: rolling update 0/1100 failed, backend pod kill 0/500, database pod delete 43/600 (503 for about 2 s). Scaling the backend itself and GPU scheduling are Planned. |
| CI | Implemented | Tests with a real PostgreSQL, frontend build, full-stack smoke test, Terraform validation and Lambda package check. Deployment is manual. |

Resume and status claims are evidence-gated. Qwen3-32B, 92% relevance, and “65–70% GPU utilization” are **not** claimed: none has an artifact, and the available GPU slice cannot produce the first or measure the last. See [the roadmap](docs/todo_roadmap.md).

## Resume Bullets

Every number has a document and an artifact behind it. Keep the words "simulated" and "slice": an interviewer will ask.

**LLM serving / ML platform**

- Built an agent-workload benchmark for vLLM that records real multi-call agent turns and replays them as open-loop traffic with paired comparisons; found decode, not prefill, to be the bottleneck and cut median turn latency 31% (8.8 → 6.1 s) with n-gram speculative decoding on a 16 GB H200 slice.
- Wrote a prefix-aware router for multiple vLLM replicas (bounded load, retry before the first byte, stall detection); raised turns within the 15 s target from 62% to 82% against least-loaded routing on 8 simulated replicas, with cache hit rates within 2 points of two real replicas.
- Deployed the serving stack on Kubernetes (kind, simulated engines) with KEDA scaling on in-flight requests; fault injection exposed a scale-down during metric loss, fixed and re-tested.
- Diagnosed garbage output from vLLM's online FP8 quantization to layer biases overwritten during weight loading and proved it with a one-condition patch; calibrated an FP8 KV cache that removed all preemptions at 64 streams (+32% throughput).
- Wrote a fused SwiGLU + FP8-quantization CUDA kernel and a vLLM graph pass that inserts it: 2.2–2.4× over the separate kernels, 4% less prefill time end to end.

**Agent / AI engineer**

- Built a tool-calling course advisor on self-hosted Qwen3-14B with a grounding check and a rules-engine fallback; blind LLM judges scored it 2.71 against 2.44 of 5 for the rules engine on 63 unseen questions.
- Found in recorded traffic that the model invents search filters which silently hide courses; prompt changes did not help, so I added a check against the user's own words and removed all 5 cases in a 60-case tool-call test without losing a requested filter.

**Not to claim:** production traffic, multi-GPU or disaggregated serving, GPU scheduling on Kubernetes, an upstream vLLM contribution, or the 8-replica result without the word "simulated".

## Running the Serving Stack on ICRN (One Command)

After the one-time setup in `docs/postgres_icrn_setup.md` and `docs/vllm_setup.md`:

```bash
cd ~/IlliniGuide
bash scripts/dev_up.sh
```

That script starts PostgreSQL, vLLM (Qwen3-14B-AWQ by default), and the FastAPI backend in the right order, waits for each to be ready before starting the next, and streams each service's logs to `/tmp/*.log`. All three run in the background from a single terminal.

The React frontend is started separately; this command covers the serving stack, not the browser development server.

Stop everything with:

```bash
bash scripts/dev_down.sh
```

Logs live at `/tmp/vllm.log`, `/tmp/backend.log`, and `$PGDATA/server.log`. `tail -f` each to watch a specific service.

## Local Development

Start PostgreSQL with pgvector:

```bash
cp .env.example .env && docker compose up -d postgres
```

Install the backend:

```bash
cd backend && python -m venv .venv && .venv/bin/python -m pip install -c constraints.txt -e '.[dev,embeddings]'
```

Load the course data. This **replaces** the course tables of the database in `DATABASE_URL`:

```bash
cd backend && EMBEDDING_BACKEND=sentence_transformer .venv/bin/python -m scripts.bootstrap
```

Start the backend. Without `LLM_BACKEND` it uses a mock model:

```bash
cd backend && EMBEDDING_BACKEND=sentence_transformer LLM_BACKEND=evidence_only .venv/bin/python -m uvicorn app.main:app --reload --port 8001
```

Start the frontend:

```bash
cd frontend && npm install && npm run dev
```

Run the tests:

```bash
cd backend && .venv/bin/python -m pytest
```

```bash
cd frontend && npm test && npm run build
```

## Core Design Rule

The LLM should act as the intent understanding, planning, and explanation layer. Reliable facts, prerequisite checks, GPA lookup, retrieval, and recommendation scores should come from structured tools.
