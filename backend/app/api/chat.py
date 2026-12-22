from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.schemas import ChatRequest, ChatResponse
from app.services.advising_service import build_chat_response, open_chat_stream

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    http_request: Request,
    db_session: Session = Depends(get_db_session),
) -> ChatResponse:
    async with http_request.app.state.admission.slot():
        return await build_chat_response(request, db_session)


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    http_request: Request,
    db_session: Session = Depends(get_db_session),
) -> StreamingResponse:
    admission = http_request.app.state.admission
    # Acquire before the response starts so overload can still be a 503;
    # the slot is held until the stream ends or the client disconnects.
    await admission.acquire()
    try:
        # Tools also run before the first byte, for the same reason: once a
        # 200 is on the wire, a database outage can no longer be a 503.
        events = await open_chat_stream(request, db_session)
    except BaseException:
        admission.release()
        raise

    async def guarded() -> AsyncIterator[str]:
        try:
            async for event in events:
                yield event
        finally:
            admission.release()

    return StreamingResponse(
        guarded(),
        media_type="text/event-stream",
        headers={
            # Disable buffering at proxies/CDN so the client sees tokens as
            # they are generated. nginx honours X-Accel-Buffering=no.
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
