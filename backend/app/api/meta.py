from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.schemas import MetaResponse
from app.services.system_status import build_meta

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/meta", response_model=MetaResponse)
def meta(db_session: Session = Depends(get_db_session)) -> MetaResponse:
    return build_meta(db_session)
