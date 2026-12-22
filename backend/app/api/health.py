from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.schemas import HealthResponse, ReadinessResponse
from app.services.system_status import check_readiness

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness: the process answers. Never checks dependencies, because
    restarting this process cannot repair a database."""
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadinessResponse)
def ready(db_session: Session = Depends(get_db_session)) -> JSONResponse:
    """Readiness: this replica can answer questions with real data."""
    result = check_readiness(db_session)
    return JSONResponse(
        status_code=200 if result.status == "ready" else 503,
        content=result.model_dump(),
    )
