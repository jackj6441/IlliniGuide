# syntax=docker/dockerfile:1.7
#
# IlliniGuide backend image: API server and `python -m scripts.bootstrap`.
#
# The embedding model is baked in, so a container never needs the internet to
# start and always embeds queries with the model that embedded the corpus.

# ---------- Stage 1: dependencies and model ----------
FROM python:3.13-slim AS builder

ARG TORCH_VERSION=2.13.0
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG EMBEDDING_REVISION=1110a243fdf4706b3f48f1d95db1a4f5529b4d41

WORKDIR /build

# CPU-only wheel: the default Linux wheel pulls in several GB of CUDA libraries
# that this service never uses (the GPU belongs to vLLM).
RUN pip install --no-cache-dir --prefix=/install \
      --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}"

# Install dependencies against a stub package, so editing app code does not
# invalidate this slow layer.
COPY pyproject.toml constraints.txt ./
RUN mkdir app && touch app/__init__.py \
 && PYTHONPATH=/install/lib/python3.13/site-packages \
    pip install --no-cache-dir --prefix=/install -c constraints.txt ".[embeddings,tracing]" \
 && rm -rf /install/lib/python3.13/site-packages/app \
           /install/lib/python3.13/site-packages/illiniguideserve_backend-*

# Pinning a revision leaves no "main" ref in the cache; add it so offline
# lookups by model name resolve to the pinned files.
RUN PYTHONPATH=/install/lib/python3.13/site-packages HF_HOME=/models python -c "\
from pathlib import Path; \
from huggingface_hub import snapshot_download; \
path = Path(snapshot_download('${EMBEDDING_MODEL}', revision='${EMBEDDING_REVISION}', \
    allow_patterns=['*.json', '*.txt', 'model.safetensors', '1_Pooling/*'])); \
refs = path.parents[1] / 'refs'; refs.mkdir(exist_ok=True); \
(refs / 'main').write_text('${EMBEDDING_REVISION}')" \
 && chmod -R a+rX /models

# ---------- Stage 2: runtime ----------
FROM python:3.13-slim AS runtime

RUN groupadd --gid 1000 app \
 && useradd --uid 1000 --gid app --no-create-home app

COPY --from=builder /install /usr/local
COPY --from=builder /models /models

WORKDIR /app
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/ ./data/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    EMBEDDING_BACKEND=sentence_transformer

USER app
EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request as r; r.urlopen('http://localhost:8001/health', timeout=2)"

# One worker per container: admission control and the circuit breaker are
# per-process, so replicas must be visible to the orchestrator.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", \
     "--no-access-log", "--timeout-graceful-shutdown", "30"]
