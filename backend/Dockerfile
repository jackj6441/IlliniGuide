# syntax=docker/dockerfile:1.7
#
# IlliniGuide backend image.
#
# Multi-stage:
#   1) builder — install python deps + package into an isolated prefix
#   2) runtime — python:slim + non-root user + only what's needed to run

# ---------- Stage 1: builder ----------
FROM python:3.13-slim AS builder

WORKDIR /build

# psycopg[binary] and pgvector both ship wheels for linux/amd64 and
# linux/arm64, so we don't need build-essential. If a target arch ever
# lacks a wheel, uncomment:
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     build-essential libpq-dev \
#  && rm -rf /var/lib/apt/lists/*

# Copy only what pip needs to resolve + install. `app/` is included
# because pyproject.toml uses setuptools auto-discovery, which requires
# the package source to exist at install time.
COPY pyproject.toml ./
COPY app/ ./app/

RUN pip install --no-cache-dir --prefix=/install .

# ---------- Stage 2: runtime ----------
FROM python:3.13-slim AS runtime

RUN groupadd --gid 1000 app \
 && useradd --uid 1000 --gid app --shell /bin/bash --create-home app

# Copy installed site-packages + console scripts from the builder prefix.
COPY --from=builder /install /usr/local

WORKDIR /app

# `app/` is already in site-packages via the builder install, so we only
# need scripts/ at runtime for `python -m scripts.init_db` etc.
COPY --chown=app:app scripts/ ./scripts/

USER app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8001/health',timeout=2).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
