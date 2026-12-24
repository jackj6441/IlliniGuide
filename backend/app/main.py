import json
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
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
    current_request_id,
    request_id_from,
)
from app.observability.tracing import configure_tracing, stop_tracing
from app.services.admission import OverloadedError, admission_from_env
from app.services.llm.vllm_backend import close_shared_clients
from app.services.rate_limit import RateLimiter
from app.services.rag.embeddings import get_default_embedding_client
from app.services.tools.dispatcher import ToolsUnavailableError
from app.web import mount_frontend


UNAVAILABLE_DETAIL = "Course data is temporarily unavailable. Please try again shortly."
UNMATCHED_ROUTE = "unmatched"
# Probed every few seconds by the orchestrator; they would drown the log.
_UNLOGGED_ROUTES = frozenset({"/health", "/ready", "/metrics"})


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    configure_tracing("illiniguide-gateway")
    validate_runtime_config()
    # Load the embedding model before readiness, not during a user's request.
    await run_in_threadpool(get_default_embedding_client().embed, ["warm up"])
    yield
    await close_shared_clients()
    await stop_tracing()


def create_app() -> FastAPI:
    frontend_dist = os.getenv("FRONTEND_DIST")
    # With the frontend in this process there is no proxy to hide the internal
    # endpoints, so they are not registered at all.
    internal = {"docs_url": None, "redoc_url": None, "openapi_url": None} if frontend_dist else {}
    app = FastAPI(
        title="IlliniGuide Serve API",
        version="1.0.0",
        description="Self-hosted LLM/RAG serving gateway for UIUC ECE/CS advising.",
        lifespan=lifespan,
        **internal,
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
        current_request_id.set(request_id)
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

    for module in (health, meta, chat, compare, recommend):
        app.include_router(module.router)
    if not frontend_dist:
        app.include_router(metrics.router)
    if per_minute := os.getenv("RATE_LIMIT_PER_MINUTE"):
        _limit_api_requests(app, RateLimiter(per_minute=float(per_minute), burst=20))
    if frontend_dist:
        mount_frontend(app, Path(frontend_dist))
    return app


def _limit_api_requests(app: FastAPI, limiter: RateLimiter) -> None:
    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            wait_s = limiter.retry_after(_client_address(request))
            if wait_s:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please slow down."},
                    headers={"Retry-After": str(math.ceil(wait_s))},
                )
        return await call_next(request)


def _client_address(request: Request) -> str:
    """The address to limit. It must come from a proxy we run, never from the
    client, or anyone could avoid the limit with a made-up header."""
    if os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        # A function URL passes the client's own X-Forwarded-For through. The
        # web adapter sets this header itself, from what AWS observed.
        context = json.loads(request.headers.get("x-amzn-request-context", "{}"))
        return context.get("http", {}).get("sourceIp", "unknown")
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.rsplit(",", 1)[-1].strip()  # nginx appends the peer it saw
    return request.client.host if request.client else "unknown"


def _route_template(request: Request) -> str:
    """Bounded label: raw paths would let a scanner create endless series."""
    return getattr(request.scope.get("route"), "path", UNMATCHED_ROUTE)


app = create_app()
