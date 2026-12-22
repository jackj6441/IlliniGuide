from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError
from starlette.concurrency import run_in_threadpool

from app.api import chat, compare, health, meta, metrics, recommend
from app.config import validate_runtime_config
from app.observability.metrics import observe_http_request
from app.observability.request_log import (
    REQUEST_ID_HEADER,
    configure_logging,
    log_failure,
    log_request,
    request_id_from,
)
from app.services.admission import OverloadedError, admission_from_env
from app.services.llm.vllm_backend import close_shared_clients
from app.services.rag.embeddings import get_default_embedding_client
from app.services.tools.dispatcher import ToolsUnavailableError


UNAVAILABLE_DETAIL = "Course data is temporarily unavailable. Please try again shortly."
UNMATCHED_ROUTE = "unmatched"
# Probed every few seconds by the orchestrator; they would drown the log.
_UNLOGGED_ROUTES = frozenset({"/health", "/ready", "/metrics"})


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    validate_runtime_config()
    # Load the embedding model before readiness, not during a user's request.
    await run_in_threadpool(get_default_embedding_client().embed, ["warm up"])
    yield
    await close_shared_clients()


def create_app() -> FastAPI:
    app = FastAPI(
        title="IlliniGuide Serve API",
        version="1.0.0",
        description="Self-hosted LLM/RAG serving gateway for UIUC ECE/CS advising.",
        lifespan=lifespan,
    )
    app.state.admission = admission_from_env()

    @app.exception_handler(OverloadedError)
    async def overloaded(_request: Request, exc: OverloadedError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc)},
            headers={"Retry-After": str(exc.retry_after_s)},
        )

    @app.exception_handler(ToolsUnavailableError)
    @app.exception_handler(OperationalError)
    async def data_unavailable(request: Request, exc: Exception) -> JSONResponse:
        log_failure(request.url.path, exc)
        return JSONResponse(
            status_code=503,
            content={"detail": UNAVAILABLE_DETAIL},
            headers={"Retry-After": "5"},
        )

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        started_at = perf_counter()
        request_id = request_id_from(request.headers.get(REQUEST_ID_HEADER))
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers[REQUEST_ID_HEADER] = request_id
            return response
        finally:
            # For a stream this is time to response headers, not to the last
            # token; TTFT and LLM latency have their own histograms.
            duration = perf_counter() - started_at
            route = _route_template(request)
            observe_http_request(
                method=request.method,
                path=route,
                status_code=status_code,
                duration_seconds=duration,
            )
            if route not in _UNLOGGED_ROUTES:
                log_request(
                    request_id=request_id,
                    method=request.method,
                    route=route,
                    status=status_code,
                    duration_s=duration,
                )

    for module in (health, meta, chat, compare, recommend, metrics):
        app.include_router(module.router)
    return app


def _route_template(request: Request) -> str:
    """Bounded label: raw paths would let a scanner create endless series."""
    return getattr(request.scope.get("route"), "path", UNMATCHED_ROUTE)


app = create_app()
