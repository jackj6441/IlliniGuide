# IlliniGuide Serve

IlliniGuide Serve is a self-hosted LLM/RAG serving platform for UIUC ECE/CS academic advising workloads.

The project is framed as an AI infrastructure and LLM serving system, not a simple chatbot. The advising workflow is the demo workload; the core technical focus is structured retrieval, tool orchestration, citation grounding, observability, evaluation, and eventually Kubernetes reliability experiments.

## Project Documents

- [PROJECT_SOP.md](PROJECT_SOP.md): full project SOP, roadmap, architecture, API design, data model, evaluation plan, and execution plan.
- [AGENTS.md](AGENTS.md): collaboration rules for tutor-first implementation, testing, documentation, and interview readiness.
- [docs/architecture.md](docs/architecture.md): current architecture, implemented boundaries, and remaining gaps.
- [docs/data_sources.md](docs/data_sources.md): current real-data sources and ingestion boundaries.
- [docs/rag_design.md](docs/rag_design.md): section chunking, embeddings, pgvector retrieval, fallback behavior, and the remaining evaluation gap.
- [docs/tool_calling_design.md](docs/tool_calling_design.md): current structured tool design and planned tool router.
- [docs/llm_serving_design.md](docs/llm_serving_design.md): LLM client abstraction, self-hosted vLLM design, and serving tradeoffs.
- [docs/vllm_setup.md](docs/vllm_setup.md): step-by-step manual for launching vLLM on the ICRN H200 and wiring the backend to it.
- [docs/postgres_icrn_setup.md](docs/postgres_icrn_setup.md): step-by-step manual for installing PostgreSQL + pgvector on ICRN via conda (no docker, no sudo), initializing tables, and ingesting real UIUC data.
- [docs/inference_optimization_report.md](docs/inference_optimization_report.md): measured vLLM A/Bs on a 16 GB H200 MIG slice — FP8 weights/KV, AWQ, prefix caching, scheduler caps, speculative decoding, a quality gate that caught a broken FP8 path, and a roofline/capacity model checked against the measurements.
- [docs/interview_notes_vllm.md](docs/interview_notes_vllm.md): resume bullet, 60-second pitch, and three-level Q&A for the LLM serving portion. Numbers filled from `scripts/benchmark.py`.
- [docs/demo_script.md](docs/demo_script.md): demo flow, with implementation status tracked honestly.
- [docs/todo_roadmap.md](docs/todo_roadmap.md): evidence-gated roadmap for RAG evaluation, observability, reproducible benchmarking, Docker, and Kubernetes.
- [docs/multi_agent_delivery_plan.md](docs/multi_agent_delivery_plan.md): dependency-aware multi-agent ownership and delivery sequence for that roadmap.

## Technology Stack

- Frontend: React, TypeScript, Vite
- Backend: FastAPI, Python 3.11+, Pydantic, SQLAlchemy
- Database: PostgreSQL with pgvector
- LLM serving: vLLM OpenAI-compatible endpoint
- Observability target: application metrics plus Prometheus and Grafana
- Deployment path: Docker Compose verification first, Kubernetes later

## Delivery History

The project started as a local MVP and has progressed into a demonstrable AI-serving prototype:

1. Initialize repository structure. Status: Implemented.
2. Build the FastAPI route/service boundary and API schemas. Status: Implemented.
3. Add `/health`, `/api/chat`, `/api/chat/stream`, `/api/compare`, and `/api/recommend`. Status: Implemented.
4. Add PostgreSQL and pgvector setup. Status: Implemented.
5. Implement database models. Status: Implemented.
6. Add structured tools and route chat through router, dispatcher, and answer synthesis. Status: Implemented.
7. Add semantic pgvector retrieval and embedding ingestion. Status: Partial; code and a local labeled retrieval report exist, while ICRN validation and answer-quality evaluation remain pending.
8. Serve Qwen2.5-7B-Instruct through vLLM on ICRN H200 and add SSE streaming. Status: Implemented.
9. Build the React chat, comparison, and recommendation UI. Status: Implemented; the production build has passed.

## Current Status

| Feature | Status | Notes |
|---|---|---|
| FastAPI and service layering | Implemented | Thin routes call advising services, which coordinate the manual router, error-isolated dispatcher, structured tools, and LLM answer synthesis. Tool work runs off the event loop, the vLLM client uses a pooled keep-alive connection, and admission control can shed load with 503. Backend suite passes `345 tests`. |
| Structured academic tools | Implemented | Course profile, GPA, prerequisites, comparison, recommendation, and document search have explicit implementations and tests. |
| PostgreSQL + pgvector schema | Implemented | Structured course/GPA tables, vector chunks, and evaluation tables are initialized by the database layer. |
| Data ingestion | Partial | The local catalog snapshot contains 367 ECE/CS courses and 20 GPA rows; career taxonomy is seeded for 12 selected core courses, while GPA breadth remains bounded. |
| Semantic RAG | Partial | Section chunking, MiniLM embeddings, pgvector cosine search, course filtering, scope guard, keyword fallback, and low-confidence notes are implemented. The current local report is retrieval evidence only, not answer quality or an ICRN/H200 benchmark. |
| Self-hosted vLLM | Implemented | vLLM 0.19.1 on ICRN. ICRN now provides an H200 **MIG 1g.18gb slice** (16 GiB, 16 SMs), on which Qwen2.5-3B (BF16/block-FP8), Qwen2.5-7B (block-FP8/AWQ) and Qwen3-8B-FP8 are served and measured. The July notes describe Qwen2.5-7B FP16 on a larger allocation. Qwen3-32B does not fit the slice and is not claimed. |
| Streaming | Implemented | `POST /api/chat/stream` emits SSE content and metadata; the React client parses the stream, renders incrementally, and supports cancellation. The frontend production build previously passed. |
| Inference optimization | Implemented | Engine benchmark (`backend/scripts/vllm_bench.py`) plus a quality gate (`quality_probe.py`) with saved artifacts. The gate rejected vLLM 0.19.1's online FP8 (garbage text); the offline block-FP8 converter (`fp8_block_quantize.py`) gives 1.33× decode speed at batch 1 and 1.16× throughput at 64 streams with 100% citations; prefix caching 5.3× throughput with a 2.6k-token shared prompt; Qwen3-8B-FP8 KV exhaustion (82 preemptions) at 64 streams, removed by calibrated FP8 KV scales (`kv_scale_calibrate.py`: 0 preemptions, +32% throughput, TTFT p50 3.8 → 0.93 s). See the report. |
| Gateway benchmark | Partial | The harness now persists per-request JSON, summary percentiles, and a run manifest with `--output-dir`; historical notes record streaming p50 TTFT 55 ms and blocking p50 latency 472 ms at concurrency 10, but no new H200 artifact yet establishes resume-grade tokens/sec, error rate, or GPU utilization. |
| Observability | Partial | Application metrics (incl. admission in-flight/rejections), Prometheus/Grafana assets, and per-run vLLM `/metrics` sampling (KV usage, queue, preemptions, prefix hits) exist. `nvidia-smi` cannot read utilization inside a MIG slice, so GPU efficiency is reported as model-bandwidth utilization (MBU) from measured TPOT. Live Prometheus/Grafana scrape is unverified. |
| Evaluation | Partial | A frozen 34-case set is evaluated as 22 RAG evidence cases plus four safety cases; current semantic Recall@3 is 20/22 (90.9%), unfiltered discovery is 8/10 (80.0%), and unsupported safety is 4/4. No 92% answer-relevance claim is supported. |
| Docker | Partial | Backend/frontend image files are WIP in the working tree; a clean Compose smoke test has not been recorded. |
| Kubernetes | Planned | `infra/k8s/` has no manifests or rollout/recovery evidence. |

Resume and status claims are evidence-gated. Qwen3-32B, 92% relevance, and “65–70% GPU utilization” are **not** claimed: none has an artifact, and the available GPU slice cannot produce the first or measure the last. See [the roadmap](docs/todo_roadmap.md).

## Running the Serving Stack on ICRN (One Command)

After the one-time setup in `docs/postgres_icrn_setup.md` and `docs/vllm_setup.md`:

```bash
cd ~/IlliniGuide
bash scripts/dev_up.sh
```

That script starts PostgreSQL, vLLM (Qwen2.5-7B-Instruct), and the FastAPI backend in the right order, waits for each to be ready before starting the next, and streams each service's logs to `/tmp/*.log`. All three run in the background from a single terminal.

The React frontend is started separately; this command covers the serving stack, not the browser development server.

Stop everything with:

```bash
bash scripts/dev_down.sh
```

Logs live at `/tmp/vllm.log`, `/tmp/backend.log`, and `$PGDATA/server.log`. `tail -f` each to watch a specific service.

## Building Docker Images

The backend and frontend both ship as multi-stage Docker images. The backend image runs uvicorn as a non-root user (`app`, uid 1000); the frontend image serves the Vite build through `nginxinc/nginx-unprivileged` (listens on 8080, uid 101) and proxies `/api/*` to the backend, so both same-origin cookies and the SSE stream at `/api/chat/stream` keep working out of the box.

Build both images locally:

```bash
docker build -t illiniguide-backend:local  ./backend
docker build -t illiniguide-frontend:local ./frontend
```

Smoke-test the backend image against an existing Postgres:

```bash
docker run --rm -p 8001:8001 \
  -e DATABASE_URL='postgresql+psycopg://illiniguideserve:illiniguideserve@host.docker.internal:5432/illiniguideserve' \
  illiniguide-backend:local
curl -s localhost:8001/health
```

Smoke-test the frontend image (pointing `/api/*` at a backend on the host):

```bash
docker run --rm -p 8080:8080 -e BACKEND_HOST='host.docker.internal:8001' \
  illiniguide-frontend:local
open http://localhost:8080
```

`BACKEND_HOST` is substituted into the nginx template at container start, so the same image can be pointed at a compose service (`backend:8001`), a K8s Service (`backend.default.svc:8001`), or an external URL without a rebuild.

## Local Development

Create a local environment file from the template:

```bash
cp .env.example .env
```

Start the database:

```bash
docker compose up postgres
```

Initialize database tables:

```bash
cd backend
.venv/bin/python -m scripts.init_db
```

Ingest 20 GPA/instructor rows from the WAF Grade Disparities source:

```bash
cd backend
.venv/bin/python -m scripts.ingest_gpa --limit 20
```

Ingest 20 ECE course prerequisite rows from the official ECE courses page:

```bash
cd backend
.venv/bin/python -m scripts.ingest_ece_prereqs --limit 20
```

Seed manual career tags for already-ingested core courses:

```bash
cd backend
.venv/bin/python -m scripts.seed_career_tags
```

The initial 20-row ECE ingestion may not include upper-level tagged courses such as `ECE 408`. Expand the ECE ingestion limit before seeding tags when you are ready to broaden the dataset.

The current local development database has 367 ECE/CS catalog rows and career
tags were seeded for 12/12 configured core courses. See
`docs/benchmark_report.md` for the current retrieval artifacts.

The backend and React frontend are implemented. Local development can use the deterministic mock LLM, while the evidenced self-hosted path points the backend at the ICRN vLLM endpoint.

Run backend tests:

```bash
cd backend
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

Start the backend (the default local configuration uses the mock LLM unless `LLM_BACKEND` is overridden):

```bash
cd backend
.venv/bin/python -m uvicorn app.main:app --reload
```

The same route/service pipeline is used for mock and self-hosted inference. Select `LLM_BACKEND=vllm_remote` and follow `docs/vllm_setup.md` to use the verified Qwen2.5-7B-Instruct endpoint. Semantic retrieval requires persisted embeddings; follow `docs/rag_design.md` and keep its quality status Partial until a live evaluation artifact exists.

## Core Design Rule

The LLM should act as the intent understanding, planning, and explanation layer. Reliable facts, prerequisite checks, GPA lookup, retrieval, and recommendation scores should come from structured tools.
