"""Serve the built frontend from the API process (single-origin deployments).

With Compose or Kubernetes, nginx does this job. A serverless deployment has
one process and one URL, so the API also returns the static files, with the
same security headers and cache rules as ``frontend/nginx.conf.template``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}


class _HashedAssets(StaticFiles):
    """Vite puts a content hash in these names, so they never change."""

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=2592000, immutable"
        return response


def mount_frontend(app: FastAPI, dist: Path) -> None:
    """Add static files and the SPA fallback. Call after the API routers."""
    index = dist / "index.html"
    if not index.is_file():
        raise RuntimeError(f"FRONTEND_DIST has no index.html: {dist}")

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    assets = GZipMiddleware(_HashedAssets(directory=dist / "assets"))
    app.mount("/assets", assets, name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(status_code=404)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
