from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import chat, compare, health, metrics, recommend
from app.observability.metrics import observe_http_request
from app.services.admission import OverloadedError, admission_from_env
from app.services.llm.vllm_backend import close_shared_clients


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    await close_shared_clients()


def create_app() -> FastAPI:
    app = FastAPI(
        title="IlliniGuide Serve API",
        version="0.1.0",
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

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(compare.router)
    app.include_router(recommend.router)

    @app.middleware("http")
    async def record_http_metrics(request: Request, call_next):
        started_at = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            observe_http_request(
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                duration_seconds=perf_counter() - started_at,
            )

    app.include_router(metrics.router)
    return app


app = create_app()
