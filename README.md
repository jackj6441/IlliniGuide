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
| Which vLLM settings help an agent workload? | Recorded agent turns replayed against 7 configurations: n-gram speculation cut the median turn from 8.8 to 6.1 s (−2.7 ± 1.1 s, 3 paired repeats) and at higher load raised turns within 15 s from 56% to 76%. EAGLE-3 decoded faster but halved the KV cache; KV offloading and priority scheduling had no detectable effect | [agent_serving.md](docs/agent_serving.md) |
| Which routing policy for several replicas? | **Simulated engines**, 8 replicas: turns within 15 s go from 42% (round-robin) and 62% (least-loaded) to 82% (prefix-aware, bounded load). **Two real replicas** on one GPU: the cache hit rates match the simulation, but prefix-aware and least-loaded latency cannot be told apart (p50 −0.6 ± 0.8 s) | [router.md](docs/router.md) |
| Is a new vLLM version safe to deploy? | 0.19.1 → 0.35.0, same flags: 43% less KV cache, and forced tool calls chose a different tool in 26% of cases, traced to a changed output constraint (one switch restores 99% agreement). Quality on 60 labelled questions was the same | [vllm_upgrade.md](docs/vllm_upgrade.md) |
| What to do when the KV cache is full? | Qwen3-8B, 64 streams: an FP8 KV cache (2.3× the tokens) removed 82 preemptions, +32% throughput, median time to first token 3.8 → 0.93 s; time per token got worse (45 → 58 ms). Calibrating the scales made no speed difference and little quality difference on this model | [inference report](docs/inference_optimization_report.md) |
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
| Serving | [router and Kubernetes](docs/router.md), [agent load study](docs/agent_serving.md), [vLLM upgrade study](docs/vllm_upgrade.md), [scheduler plugin](docs/scheduler_overtaking.md), [inference report](docs/inference_optimization_report.md), [fused CUDA operator](docs/fused_ops.md), [serving design](docs/llm_serving_design.md) |
| Application | [architecture](docs/architecture.md), [LLM agent](docs/llm_agent.md), [rules engine](docs/advisor_engine.md), [RAG](docs/rag_design.md), [tools](docs/tool_calling_design.md), [data sources](docs/data_sources.md) |
| Operation | [Compose and Kubernetes](docs/deployment.md), [AWS](docs/deployment_aws.md), [vLLM on ICRN](docs/vllm_setup.md), [PostgreSQL on ICRN](docs/postgres_icrn_setup.md) |
| Project | [v2 requirements](docs/prd_v2.md), [v1 evidence](docs/launch_v1_report.md), [roadmap](docs/todo_roadmap.md), [SOP](PROJECT_SOP.md), [agent rules](AGENTS.md) |
| Interview preparation | [vLLM internals, from the source](docs/vllm_internals.md), [vLLM notes](docs/interview_notes_vllm.md), [job requirements](docs/ai_infra_jd_research.md), [resume bullets](docs/resume_bullets.md), [demo script](docs/demo_script.md) |

## Technology Stack

- Frontend: React, TypeScript, Vite
- Backend: FastAPI, Python 3.11+, Pydantic, SQLAlchemy
- Database: PostgreSQL with pgvector
- LLM serving: vLLM OpenAI-compatible endpoint
- Observability: Prometheus and Grafana
- Deployment: Docker Compose, Kubernetes manifests, and AWS Lambda with Terraform

## Current Status

| Feature | Status | In one line |
|---|---|---|
| Backend (FastAPI, services, admission control) | Implemented | 780+ tests; overload answers 503 instead of queueing |
| Rules engine, tools, PostgreSQL + pgvector RAG | Implemented | 366 courses from the official API; what the public site runs |
| LLM agent on self-hosted vLLM | Implemented | Off by default, not on the public site; tool calls with a grounding check |
| Agent load benchmark | Implemented | Paired open-arrival replays of recorded turns |
| Quantization, KV cache and speculation study | Implemented | Speed results must pass a quality gate |
| Fused CUDA operator | Implemented | A vLLM graph pass inserts it; 4% less prefill time end to end |
| Router for several vLLM replicas | Implemented | Its latency gain is shown in simulation only |
| vLLM on Kubernetes | Partial | Autoscaling and failures tested in `kind` with simulated engines, no GPU node |
| Observability | Partial | Dashboards work; the vLLM panels have not been seen with vLLM data |
| Answer evaluation | Partial | Blind LLM judges, no students or advisors |
| Deployment | Implemented | Docker Compose, Kubernetes (`kind`), AWS Lambda; CI runs the full stack |

Every row with its evidence and limits: [docs/status.md](docs/status.md).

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
