from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import auth, config, db
from .job_queue import JobManager, WebSocketHub
from .routes import assets, astra, auth as auth_routes, campaigns, characters, chunks, director_chat, dojo, drift, feedback, frontier as frontier_routes, jobs, media_stream, merges, nle, profiles, projects, series_v2, vfx
from .watch_folder import watch_service

logger = logging.getLogger("videepo.security")

ws_hub = WebSocketHub()
job_manager = JobManager(ws_hub)

ALLOWED_CORS_ORIGINS = [
    config.FRONTEND_ORIGIN.rstrip("/"),
    "http://127.0.0.1:5178",
    "http://localhost:5178",
    "http://127.0.0.1:8788",
    "http://localhost:8788",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if config.BACKEND_HOST not in ("127.0.0.1", "::1", "localhost"):
        with db.db_conn() as conn:
            adm = conn.execute("SELECT password_hash FROM users WHERE id = 'usr_admin'").fetchone()
            has_pw = bool(adm and (adm["password_hash"] or "").strip())
        if not has_pw and not os.environ.get("VIDEEPO_API_TOKEN", "").strip():
            logger.warning(
                "Videepo is bound to non-loopback host %s without an admin password set. "
                "Remote logins will remain blocked (401) until VIDEEPO_ADMIN_PASSWORD or an admin password is set.",
                config.BACKEND_HOST,
            )
    watch_service.ensure_dirs()
    app.state.ws_hub = ws_hub
    app.state.job_manager = job_manager
    ws_hub.start_listener(on_remote_event=job_manager.handle_remote_ws_event)
    job_manager.start()
    try:
        yield
    finally:
        watch_service.stop()
        await job_manager.drain_and_stop()
        await ws_hub.stop_listener()
        db.close_pg_pool()


app = FastAPI(title="Videepo Directorial Workbench API", version="0.9.21", lifespan=lifespan)


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        sec_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        host = (request.headers.get("host") or "").strip()
        allowed = set(ALLOWED_CORS_ORIGINS)
        if host:
            allowed.add(f"http://{host}")
            allowed.add(f"https://{host}")
        if origin and origin not in allowed:
            return JSONResponse({"detail": "Cross-origin state-mutating request blocked"}, status_code=403)
        if not origin and sec_site == "cross-site":
            return JSONResponse({"detail": "Cross-site state-mutating request blocked"}, status_code=403)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_require_user = [Depends(auth.get_current_user)]

app.include_router(auth_routes.router)
app.include_router(projects.router)
app.include_router(chunks.router, dependencies=_require_user)
app.include_router(assets.router, dependencies=_require_user)
app.include_router(astra.router, dependencies=_require_user)
app.include_router(frontier_routes.router, dependencies=_require_user)
app.include_router(dojo.router, dependencies=_require_user)
app.include_router(characters.router, dependencies=_require_user)
app.include_router(jobs.router, dependencies=_require_user)
app.include_router(merges.router, dependencies=_require_user)
app.include_router(media_stream.router, dependencies=_require_user)
app.include_router(vfx.router, dependencies=_require_user)
app.include_router(series_v2.router, dependencies=_require_user)
app.include_router(drift.router, dependencies=_require_user)
app.include_router(feedback.router, dependencies=_require_user)
app.include_router(profiles.router, dependencies=_require_user)
app.include_router(director_chat.router, dependencies=_require_user)
app.include_router(campaigns.router, dependencies=_require_user)
app.include_router(nle.router, dependencies=_require_user)


@app.websocket("/api/v1/ws")
async def websocket_endpoint(ws: WebSocket):
    if not auth.resolve_ws_user(ws):
        await ws.close(code=1008)
        return
    await ws_hub.connect(ws)
    try:
        while True:
            # Keep connection alive; ignore client pings/messages
            await ws.receive_text()
    except WebSocketDisconnect:
        await ws_hub.disconnect(ws)
    except Exception:
        await ws_hub.disconnect(ws)


# Serve built frontend bundle when available
dist_dir = config.VIDEEPO_ROOT / "frontend" / "dist"
if dist_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")
