"""Container entrypoint: serves Web + API (8202/5202) and optional Admin (5203).

- Local Docker Compose (`PUBLIC_WEB_ONLY` unset): exposes Web on 5202, Admin on 5203,
  and API/OpenAPI on 8202 sharing a single in-process FastAPI + AgentRunner instance.
- Online Web-Only Preview (`PUBLIC_WEB_ONLY=1`): binds only `HOST:PORT` (default `0.0.0.0:8202`)
  serving the Companion Chat Web SPA and chat runtime APIs; Admin is not bound or exposed.
"""

from __future__ import annotations

import asyncio
import mimetypes
import os
from pathlib import Path
from typing import Any

import uvicorn
from starlette.responses import FileResponse, Response

from companion_app.main import ROOT_DIR, create_app


class _AdminSpaOverlay:
    """Serves `dist/admin` static files while delegating `/api` and `/media` to `api_app`."""

    def __init__(self, api_app: Any, admin_dist: Path) -> None:
        self.api_app = api_app
        self.admin_dist = admin_dist.resolve()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "websocket":
            await self.api_app(scope, receive, send)
            return
        if scope.get("type") != "http":
            await self.api_app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")
        if path.startswith(("/api/", "/media/", "/docs", "/openapi.json", "/redoc", "/healthz")):
            await self.api_app(scope, receive, send)
            return

        rel = path.lstrip("/") or "index.html"
        candidate = (self.admin_dist / rel).resolve()
        if (
            candidate.is_file()
            and (candidate == self.admin_dist or self.admin_dist in candidate.parents)
        ):
            media_type, _ = mimetypes.guess_type(str(candidate))
            resp = FileResponse(candidate, media_type=media_type)
            await resp(scope, receive, send)
            return

        index_file = self.admin_dist / "index.html"
        if index_file.is_file():
            resp = FileResponse(index_file, media_type="text/html")
            await resp(scope, receive, send)
            return

        not_found = Response("Admin bundle not built", status_code=404)
        await not_found(scope, receive, send)


async def _serve_multi(host: str, api_port: int, web_port: int, admin_port: int) -> None:
    app = create_app()
    admin_app = _AdminSpaOverlay(app, ROOT_DIR / "dist" / "admin")

    servers = [
        uvicorn.Server(uvicorn.Config(app, host=host, port=api_port, log_level="info")),
    ]
    if web_port and web_port != api_port:
        servers.append(
            uvicorn.Server(uvicorn.Config(app, host=host, port=web_port, log_level="warning"))
        )
    if admin_port:
        servers.append(
            uvicorn.Server(
                uvicorn.Config(admin_app, host=host, port=admin_port, log_level="warning")
            )
        )

    await asyncio.gather(*(srv.serve() for srv in servers))


def main() -> None:
    host = (os.getenv("HOST") or "0.0.0.0").strip()
    port = int(os.getenv("PORT") or "8202")
    public_web_only = (os.getenv("PUBLIC_WEB_ONLY") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    if public_web_only:
        app = create_app()
        uvicorn.run(app, host=host, port=port, log_level="info")
        return

    web_port = int(os.getenv("WEB_PORT") or "5202")
    admin_port = int(os.getenv("ADMIN_PORT") or "5203")
    asyncio.run(_serve_multi(host, port, web_port, admin_port))


if __name__ == "__main__":
    main()
