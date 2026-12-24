# IlliniGuide Serve

IlliniGuide Serve is a self-hosted LLM/RAG serving platform for UIUC ECE/CS academic advising workloads.

It is an AI serving project, not a simple chatbot: structured tools decide the facts, retrieval supplies cited evidence, and the language model only explains them. When the model is unavailable, users still get a correct, cited answer that is labelled as such.

**Try it:** https://rl6dz4kylnox52kgguxylalz6e0jwzrh.lambda-url.us-east-2.on.aws/

The public site runs on AWS Lambda without a language model: answers are written directly from course data and say so. The self-hosted vLLM path runs on a university GPU and is not behind this link. The first visit after a quiet period takes about 4 seconds.

**Status:** v2 in progress ([docs/prd_v2.md](docs/prd_v2.md)). v1 evidence: [docs/launch_v1_report.md](docs/launch_v1_report.md).

## Quick start

Needs only Docker, no GPU. The course data is included.

```bash
cp .env.production.example .env.production
```

Set `POSTGRES_PASSWORD` in that file, then:

```bash
docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build --wait frontend
```

Open http://127.0.0.1:8080. For a self-hosted model, HTTPS, monitoring and Kubernetes, see [docs/deployment.md](docs/deployment.md).

## Project Documents

- [PROJECT_SOP.md](PROJECT_SOP.md): full project SOP, roadmap, architecture, API design, data model, evaluation plan, and execution plan.
- [AGENTS.md](AGENTS.md): collaboration rules for tutor-first implementation, testing, documentation, and interview readiness.
- [docs/prd_v1_launch.md](docs/prd_v1_launch.md): v1 launch requirements and their status.
- [docs/launch_v1_report.md](docs/launch_v1_report.md): v1 evidence, learning summary, and interview notes.
- [docs/prd_v2.md](docs/prd_v2.md): v2 requirements, to-do list, user-testing findings and skill gaps.
- [docs/deployment_aws.md](docs/deployment_aws.md): AWS Lambda deployment, cost protection, and incidents.
- [docs/ai_infra_jd_research.md](docs/ai_infra_jd_research.md): skills asked for in 55 AI infrastructure job descriptions.
- [docs/deployment.md](docs/deployment.md): Compose, Kubernetes, and operations guide.
- [docs/architecture.md](docs/architecture.md): current architecture, implemented boundaries, and remaining gaps.
- [docs/data_sources.md](docs/data_sources.md): current real-data sources and ingestion boundaries.
- [docs/rag_design.md](docs/rag_design.md): section chunking, embeddings, pgvector retrieval, fallback behavior, and the remaining evaluation gap.
- [docs/tool_calling_design.md](docs/tool_calling_design.md): current structured tool design and planned tool router.
- [docs/llm_serving_design.md](docs/llm_serving_design.md): LLM client abstraction, self-hosted vLLM design, and serving tradeoffs.
- [docs/llm_agent.md](docs/llm_agent.md): tool calling, grounding check, routing, and the blind A/B on unseen questions.
- [docs/vllm_setup.md](docs/vllm_setup.md): step-by-step manual for launching vLLM on the ICRN H200 and wiring the backend to it.
- [docs/postgres_icrn_setup.md](docs/postgres_icrn_setup.md): step-by-step manual for installing PostgreSQL + pgvector on ICRN via conda (no docker, no sudo), initializing tables, and ingesting real UIUC data.
- [docs/inference_optimization_report.md](docs/inference_optimization_report.md): measured vLLM A/Bs on a 16 GB H200 MIG slice — FP8 weights/KV, AWQ, prefix caching, scheduler caps, speculative decoding, a quality gate that caught a broken FP8 path, and a roofline/capacity model checked against the measurements.
- [docs/fused_ops.md](docs/fused_ops.md): a CUDA kernel and vLLM plugin that fuse SwiGLU with FP8 quantization, and why its first version was wrong.
- [docs/interview_notes_vllm.md](docs/interview_notes_vllm.md): resume bullet, 60-second pitch, and three-level Q&A for the LLM serving portion. Numbers filled from `scripts/benchmark.py`.
- [docs/demo_script.md](docs/demo_script.md): demo flow, with implementation status tracked honestly.
- [docs/todo_roadmap.md](docs/todo_roadmap.md): evidence-gated roadmap for RAG evaluation, observability, reproducible benchmarking, Docker, and Kubernetes.
- [docs/multi_agent_delivery_plan.md](docs/multi_agent_delivery_plan.md): dependency-aware multi-agent ownership and delivery sequence for that roadmap.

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
| FastAPI and service layering | Implemented | Thin routes call services; tool work runs off the event loop and gives its database connection back before the model starts. Admission control sheds load with 503. 671 backend tests, 5 of them against a real PostgreSQL. |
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
| Gateway load test | Partial | 50 concurrent streams (DB pool: 15): 0/900 failed, against a fake upstream that measures the gateway only. No new end-to-end run with vLLM. Older notes: streaming p50 TTFT 55 ms at concurrency 10. |
| Observability | Partial | Application metrics, JSON request and failure logs, and live Prometheus scraping into a provisioned Grafana dashboard were verified. The LLM and vLLM panels have not been seen with vLLM data. |
| Evaluation | Partial | Advising set 36/36 (after correcting labels; first run 26/36). Retrieval Recall@3 on the original labels fell from 20/22 to 16/22 when the corpus grew; new labels give 22/22 but are not blind. Safety 4/4. Generated-answer quality is not evaluated. |
| Public site on AWS | Implemented | Lambda, read-only SQLite vectors, int8 ONNX embeddings, `evidence_only` mode. Rate limit and an automatic kill switch, both tested. |
| Docker | Implemented | `docker-compose.prod.yml`: empty volume to ready in 32 s with built images, then 10/10 smoke checks. |
| Kubernetes | Implemented (tested in `kind` only) | Under 20 requests/s: rolling update 0/1100 failed, backend pod kill 0/500, database pod delete 43/600 (503 for about 2 s). HPA and GPU scheduling are Planned. |
| CI | Implemented | Tests with a real PostgreSQL, frontend build, full-stack smoke test, Terraform validation and Lambda package check. Deployment is manual. |

Resume and status claims are evidence-gated. Qwen3-32B, 92% relevance, and “65–70% GPU utilization” are **not** claimed: none has an artifact, and the available GPU slice cannot produce the first or measure the last. See [the roadmap](docs/todo_roadmap.md).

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
