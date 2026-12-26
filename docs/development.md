# Local Development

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
