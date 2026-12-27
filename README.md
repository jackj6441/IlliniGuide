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

**In short** (one 16 GB slice of an H200; a *turn* is one student question, usually two or more LLM calls; the target is 15 s):

1. **Overload:** at 0.3 sessions/s, refusing 21% of the turns raised those the model answered in time from 25% to 72%. The simulation had predicted 75%.
2. **Hung engine:** with two real vLLM replicas, the router here lost 2–3 of about 110 turns per run and the official one 4–5 (3 runs each, taken in turn). It watches for tokens, not `/health`. A review later found that one client leaving at the wrong moment could switch this off: [postmortem](docs/postmortem_router_checks.md).
3. **Speculation:** n-gram speculative decoding cut the median turn from 9.9 to 6.7 s at 0.2 sessions/s.
4. **FP8 inputs for the INT4 model:** 28% to 92% of turns in time at 0.3 sessions/s. Not deployed: it needs a vLLM fix that is not released yet and that I did not write.
5. **Prefix routing:** on two real replicas near capacity, 45% to 53% of turns in time (+8.6 ± 3.4 points, 8 pairs), with the prediction committed before the run. The simulator had promised about twice as much, largely because it did not know that the two engines slow each other down on one GPU. In production I would still use the official router, with a liveness probe that generates a token.

All results, with what did not work and what was only simulated: **[docs/results.md](docs/results.md)**. How the router works, in two pages: **[docs/router_design.md](docs/router_design.md)**. The other documents open with an English summary; the notes below it are mostly in Chinese.

The application itself: with the LLM, blind scores on 63 unseen questions rose from 2.44 to 2.71 of 5 ([llm_agent.md](docs/llm_agent.md)).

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
| Serving | [all results](docs/results.md), [router design](docs/router_design.md), [router and Kubernetes, in detail](docs/router.md), [agent load study](docs/agent_serving.md), [vLLM upgrade study](docs/vllm_upgrade.md), [scheduler plugin](docs/scheduler_overtaking.md), [inference report](docs/inference_optimization_report.md), [fused CUDA operator](docs/fused_ops.md), [drafting from the grammar](docs/grammar_draft.md), [serving design](docs/llm_serving_design.md), [vLLM internals](docs/vllm_internals.md) |
| Application | [architecture](docs/architecture.md), [LLM agent](docs/llm_agent.md), [rules engine](docs/advisor_engine.md), [RAG](docs/rag_design.md), [tools](docs/tool_calling_design.md), [data sources](docs/data_sources.md) |
| Operation | [Compose and Kubernetes](docs/deployment.md), [runbook](docs/runbook.md), [tracing](docs/tracing.md), [AWS](docs/deployment_aws.md), [vLLM on ICRN](docs/vllm_setup.md), [PostgreSQL on ICRN](docs/postgres_icrn_setup.md) |
| Project | [status with evidence](docs/status.md), [roadmap](docs/todo_roadmap.md), [v2 requirements](docs/prd_v2.md), [v1 evidence](docs/launch_v1_report.md), [demo script](docs/demo_script.md) |

## Current Status

| Feature | Status | In one line |
|---|---|---|
| Backend (FastAPI, services, admission control) | Implemented | 1,100+ tests; overload answers 503 instead of queueing |
| Rules engine, tools, PostgreSQL + pgvector RAG | Implemented | 366 courses from the official API; what the public site runs |
| LLM agent on self-hosted vLLM | Implemented | Off by default, not on the public site; tool calls with a grounding check |
| Agent load benchmark | Implemented | Paired open-arrival replays of recorded turns |
| Quantization, KV cache and speculation study | Implemented | Speed results must pass a quality gate |
| Fused CUDA operator | Implemented | A vLLM graph pass inserts it; 4% less prefill time end to end |
| Router for several vLLM replicas | Implemented | Measured on two replicas that share one GPU; more replicas only in simulation |
| vLLM on Kubernetes | Partial | Autoscaling and failures tested in `kind` with simulated engines, no GPU node |
| Observability | Partial | Dashboards work; the vLLM panels have not been seen with vLLM data |
| Answer evaluation | Partial | Blind LLM judges, no students or advisors |
| Deployment | Implemented | Docker Compose, Kubernetes (`kind`), AWS Lambda; CI runs the full stack |

Every row with its evidence and limits: [docs/status.md](docs/status.md).

## With a Real Model

The model ran on ICRN, the university's GPU notebooks: [setup](docs/vllm_setup.md), then [one command](docs/vllm_setup.md#start-everything-with-one-command) starts PostgreSQL, vLLM and the backend.

To work on the code: [docs/development.md](docs/development.md).
