# IlliniGuide Serve

An LLM serving stack for agent traffic on vLLM: a cache-aware router, overload protection, autoscaling, and checks that decide whether a new version or setting may go live. The workload is a real application, course advising for UIUC ECE/CS students, and every serving change is measured before it is kept.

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

The diagram is the design. The real engine ran on one 16 GB slice of an NVIDIA H200; more replicas and Kubernetes ran with simulated engines.

## Results

**In short:**

1. Decoding, not prefill, limits this agent traffic. N-gram speculation cut the median turn from 9.9 to 6.7 s on a real GPU.
2. Multiplying the INT4 weights with 8-bit instead of 16-bit inputs raises the turns answered within 15 s from 28% to 92% at a load the deployed setup cannot hold. Measured, not deployed: it needs a vLLM fix that is not released yet.
3. Under overload, refusing 21% of the turns raised those the model answered in time from 25% to 72%, also on the GPU.
4. The cache-aware router helps clearly only in simulation. In production I would run the official one, with a liveness probe that generates a token.

### Measured on the GPU

vLLM 0.19.1 on the slice, unless a row says otherwise. A *turn* is one student question, which takes two or more LLM calls.

| Question | Result | Details |
|---|---|---|
| Which vLLM settings help agent traffic? | N-gram speculative decoding cut the median turn from 9.9 to 6.7 s; turns within 15 s rose from 85% to 99% | [agent_serving.md](docs/agent_serving.md) |
| What if more students come than one replica can serve? | Refusing 21% of the turns, which then get the rules engine, lets the model answer 72% of all turns within 15 s instead of 25%; a simulation had predicted 75% | [router.md](docs/router.md) |
| Can the same model run faster on this GPU? | Yes: FP8 inputs for the INT4 model, on vLLM 0.35.0. 28% → 92% of turns within 15 s at 0.3 sessions/s, against the deployed setup. At half that load the default kernel is in time too, and the median turn takes 4.3 instead of 6.7 s. At 0.35 it breaks down as well. 1,319 math questions: +0.2 ± 0.7 points, so no loss found | [linear_kernels.md](docs/linear_kernels.md) |
| Is vLLM 0.35.0 safe to deploy as it is? | No. With default settings it answers 18 ± 14 points fewer turns in time near capacity, keeps 21–40% less KV cache, and chooses another tool in 26% of forced tool calls | [vllm_upgrade.md](docs/vllm_upgrade.md) |
| What if the KV cache is full? | Storing it in 8 bits gave 32% more throughput at 64 streams (Qwen3-8B). That load is past the latency target either way: for the target the limit is 8 streams | [inference report](docs/inference_optimization_report.md) |
| What do users notice when a replica hangs? | Of about 110 turns per run, the router here loses 1–2, the official one 4–5: it watches for tokens, not `/health`. When a replica dies outright, both lose 2–4 (two real vLLM replicas on one GPU, 2–3 runs each) | [router.md](docs/router.md) |
| Does the canary judge real vLLM versions correctly? | Mostly. It passed 0.35.0 in 4 of 4 runs and stopped a slow setup within a minute in 2 of 2. A setting with a known vLLM bug, where 1% of the calls fail, was called "passed" twice. The rule now has a third verdict, "doubtful". It caught the bug in one of two new runs and passed it again in the other: errors this rare need about 1,000 requests to the new version, not 300 | [results](artifacts/router/real_canary.md) |
| Can a custom CUDA kernel help? | 2.2–2.4× faster than the two kernels it fuses, but only 4% of prefill time | [fused_ops.md](docs/fused_ops.md) |

### Simulated

Real router code, engines that follow vLLM's scheduler step by step. For the engine without n-gram speculation, step times fitted to one GPU replay were checked against nine others. The n-gram engine, used for the first router result below, was fitted to all nine of its replays, so that shows a fit; its later prediction for overload held (75% predicted, 72% measured).

| Question | Result | Details |
|---|---|---|
| Which replica should get a request? | Following the prefix cache lets 8 replicas carry about a third more sessions with 85% of turns within 15 s. Two real replicas showed no clear latency difference | [router.md](docs/router.md) ([reproduce it](docs/router.md#reproduce)) |
| Does that hold on other people's traffic? | Only partly. On two public traces with prompts of up to 126k tokens, counting uncached tokens instead of requests carries 12% and 5% more load, the same as llm-d's default rule. The GPU here is a whole H200, assumed and not measured; with twice its prefill speed the gain disappears in the noise | [results](artifacts/router/public_traces_simulated/README.md) |
| What if an engine hangs but its health check passes? | Taken out after 23 s and restarted, 1 of 261 requests lost (one run, Kubernetes in `kind`) | [router.md](docs/router.md) |
| Is the official vLLM router better? | For production, yes. With its default threshold only 46% of turns finish within 15 s here, against 95% for mine; with a lower one it is 2–7 points behind a router tuned for this traffic. It is in Rust and never fell behind at 23,000 tokens/s, where one process of mine stops at about 5,000. Add a liveness probe that generates a token: it kept using a hung engine, also with real vLLM | [router.md](docs/router.md) |
| When does a rollout stop by itself? | A new version that fails 10% of its requests is stopped after about 48 of them (old version: 1%; the new one gets 5% of the traffic). An equally good one is stopped in 0–1% of simulated rollouts | [router.md](docs/router.md) |
| What if two things fail at once? | Three bugs that every test had missed, for example: one dead replica switched the overload limit off for the other. All fixed | [results](artifacts/router/double_faults_simulated/README.md) |

The application itself: with the LLM, blind scores on 63 unseen questions rose from 2.44 to 2.71 of 5 ([llm_agent.md](docs/llm_agent.md)).

The documents open with a summary in English; the study notes below it are mostly in Chinese.

**[Try the public site](https://rl6dz4kylnox52kgguxylalz6e0jwzrh.lambda-url.us-east-2.on.aws/)**. It runs on AWS Lambda *without* a language model and says so; the vLLM path runs on a university GPU and is not behind this link.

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
| Serving | [router and Kubernetes](docs/router.md), [agent load study](docs/agent_serving.md), [vLLM upgrade study](docs/vllm_upgrade.md), [scheduler plugin](docs/scheduler_overtaking.md), [inference report](docs/inference_optimization_report.md), [fused CUDA operator](docs/fused_ops.md), [serving design](docs/llm_serving_design.md), [vLLM internals](docs/vllm_internals.md) |
| Application | [architecture](docs/architecture.md), [LLM agent](docs/llm_agent.md), [rules engine](docs/advisor_engine.md), [RAG](docs/rag_design.md), [tools](docs/tool_calling_design.md), [data sources](docs/data_sources.md) |
| Operation | [Compose and Kubernetes](docs/deployment.md), [runbook](docs/runbook.md), [tracing](docs/tracing.md), [AWS](docs/deployment_aws.md), [vLLM on ICRN](docs/vllm_setup.md), [PostgreSQL on ICRN](docs/postgres_icrn_setup.md) |
| Project | [status with evidence](docs/status.md), [roadmap](docs/todo_roadmap.md), [v2 requirements](docs/prd_v2.md), [v1 evidence](docs/launch_v1_report.md), [demo script](docs/demo_script.md) |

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
| Backend (FastAPI, services, admission control) | Implemented | 820+ tests; overload answers 503 instead of queueing |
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

## With a Real Model

The model ran on ICRN, the university's GPU notebooks: [setup](docs/vllm_setup.md), then [one command](docs/vllm_setup.md#start-everything-with-one-command) starts PostgreSQL, vLLM and the backend.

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
