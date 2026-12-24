# Deployment Guide

| Path | Status | Evidence |
|---|---|---|
| Docker Compose, single host | Implemented | Empty volume to ready in 32 s with images already built; 10/10 smoke checks |
| Kubernetes manifests | Implemented, tested in a local `kind` cluster only | Rolling update, pod kill and database drills in `artifacts/launch_v1/k8s_drills/` |
| CI (GitHub Actions) | Implemented | Runs on every pull request: tests with PostgreSQL, the full Compose stack, the Lambda package. Deployment is manual |
| HTTPS through Caddy (`--profile tls`) | Partial | Pages, streaming and per-client rate limits checked on `https://localhost` with a self-signed certificate; a real domain and certificate have not been tried |
| Public hosting | Implemented on AWS Lambda, without an LLM | [deployment_aws.md](deployment_aws.md) |
| vLLM on Kubernetes with autoscaling | Partial: `kind` with simulated engines | [router.md](router.md) |
| Autoscaling of the backend itself, GPU pods | Planned | Needs a cluster with a GPU |

## 1. Docker Compose

Needs Docker with about 6 GB of free disk and 3 GB of memory.

```bash
cp .env.production.example .env.production
```

Set `POSTGRES_PASSWORD`, and choose `LLM_BACKEND`:

- `evidence_only`: no GPU needed. Answers are built from the course data and labelled as such.
- `vllm_remote`: also set `VLLM_BASE_URL` and `MODEL_NAME`. A server on the same machine is
  `http://host.docker.internal:8000`.

```bash
docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build --wait frontend
```

```bash
./scripts/smoke_test.sh http://127.0.0.1:8080
```

Start order: database → `bootstrap` (creates tables, loads `backend/data/corpus.v1.json`,
embeds it) → backend, once `/ready` passes → frontend. Bootstrap does nothing when the
stored corpus already matches the snapshot.

The site listens on loopback only. To publish it, either put your own TLS proxy in front or set
`DOMAIN` and add `--profile tls`. Add `--profile observability` for Prometheus and Grafana, also
on loopback.

**Warning:** bootstrap *replaces* the course tables of whatever database it is given. The
production project has its own volume (`illiniguide-prod_db_data`), separate from development.

### Choosing `CHAT_MAX_INFLIGHT`

It must match the LLM server, so take it from a measurement. 8 is the measured value for
Qwen3-8B-FP8 on a 16 GB H200 slice
([inference_optimization_report.md](inference_optimization_report.md)). `evidence_only` can use 64.

### Update and roll back

Set a new `IMAGE_TAG`, build, and run the same `up` command; go back by restoring the old tag.
Compose replaces the single backend container, so expect a few seconds of 502. Use Kubernetes if
that matters.

### Refresh the course data

```bash
cd backend && .venv/bin/python -m scripts.build_corpus_snapshot --help
```

Review the diff of `corpus.v1.json`, commit it, and redeploy. If the load fails, the previous
corpus stays in place.

## 2. Kubernetes

Push both images to your registry and set them in `infra/k8s/kustomization.yaml`. Create the
secret by hand so that it never enters git:

```bash
kubectl create namespace illiniguide
```

```bash
PW=$(openssl rand -hex 16); kubectl -n illiniguide create secret generic backend-secret --from-literal=POSTGRES_PASSWORD="$PW" --from-literal=DATABASE_URL="postgresql+psycopg://illiniguide:$PW@db:5432/illiniguide"
```

```bash
kubectl apply -k infra/k8s
```

With one vLLM server and no router, set `CHAT_MAX_INFLIGHT` per pod: two pods × 4 = the 8 the GPU can take.

Behind the router (`infra/k8s-vllm`), leave the limit to the router and set the gateway's much higher, for
example 32 per pod. A turn has at most one LLM call at a time, so 2 × 4 turns can never show the autoscaler
more than 8 requests in flight, which is its target for *one* replica: it would never add a second one, and
students would get 503 instead of the rules engine's answer.

`infra/k8s/ingress.example.yaml` shows an Ingress; it is not applied by default and is untested.

## 3. Operating it

| Symptom | Look at | Meaning |
|---|---|---|
| Every answer is labelled "Written directly from course data" | `illiniguideserve_answers_total{mode="evidence_only"}`; `"failure": "llm"` log lines | The model server is down or slow. The site still works; fix vLLM |
| 503 "chat capacity exhausted" | `illiniguideserve_chat_admission_rejections_total` | Load is above `CHAT_MAX_INFLIGHT`. Add GPU capacity before raising it |
| 503 "Course data is temporarily unavailable" | `"failure"` log lines name the database error | Database down or pool exhausted |
| 429 | nginx log | One client passed 20 chat requests per minute |
| `/ready` is 503 | Its JSON body | `database`, or `corpus` (bootstrap missing, or a different embedding model) |

`/health` answers "is the process alive?" and never touches the database. `/ready` answers "can this
pod serve?". An LLM outage deliberately does not fail `/ready`: removing every pod would turn
degraded answers into a full outage.

Logs hold one JSON line per request and never contain the question text.
