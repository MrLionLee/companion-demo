"""FastAPI backend entry point for the AI Companion Digital Human System.

Unifies:
- Layer 1: Session Conversation Continuity + Native Harness Context Compaction
- Layer 2: Personal Wiki Memory (.data/wiki/) with Dynamic Hotwords & Media Links
- Layer 3: Girlfriend Brain Preset QA + Meta Knowledge Base (Photo / Video / Audio)
- Native JSONL RunItemJournal & RunObserver Evidence APIs
- 5 Configurable AI Service Adapters (LLM / ASR / TTS / Image Gen / Video Gen)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import websockets
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_harness.llm.client import bind_model

from .compaction import resolve_compact_threshold
from .database import CompanionDatabase
from .identity import (
    ExternalIdentityVerifier,
    IdentityProblem,
    build_session_cookie,
    extract_session_token,
    load_public_gate_config,
    render_login_html,
)
from .media_gen import (
    MediaGenInvocationError,
    MediaGenNotConfiguredError,
    generate_image,
    generate_video,
)
from .observability import RunEvidenceStore
from .pipeline import CompanionPipeline, LLMNotConfiguredError, build_model_spec
from .seed_media import ensure_seed_media
from .settings_store import SettingsStore
from .volc_voice import (
    VoiceServiceInvocationError,
    VoiceServiceNotConfiguredError,
    build_asr_audio_frame,
    build_asr_init_frame,
    ensure_openai_asr_configured,
    parse_sauc_server_frame,
    resolve_asr_target,
    volc_asr_diagnostic,
    volc_connection_error,
    synthesize_speech,
    test_asr_connectivity,
    transcribe_pcm_via_volc,
)
from .wiki_memory import PersonalWikiMemory

def _resolve_app_root() -> Path:
    env_root = (os.getenv("COMPANION_APP_ROOT") or "").strip()
    if env_root:
        return Path(env_root).resolve()
    pkg_parent = Path(__file__).resolve().parents[2]
    if (pkg_parent / "assets" / "seed_media").is_dir() or (pkg_parent / "dist").is_dir():
        return pkg_parent
    return Path.cwd().resolve()


ROOT_DIR = _resolve_app_root()
MAX_MEDIA_UPLOAD_BYTES = 35 * 1024 * 1024  # 35 MB

ALLOWED_PHOTO_MIMES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
ALLOWED_VIDEO_MIMES = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov"}
ALLOWED_AUDIO_MIMES = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
}


class ChatSendRequest(BaseModel):
    text: str = Field(default="", max_length=4000)
    input_mode: Literal["text", "voice"] = "text"
    uploaded_media_id: str = ""


class PersonaPatchRequest(BaseModel):
    name: str | None = None
    age: str | None = None
    occupation: str | None = None
    city: str | None = None
    personality: str | None = None
    speaking_style: str | None = None
    avatar_emoji: str | None = None
    receive_mode: Literal["text", "voice", "both"] | None = None
    simulated_now: str | None = None


class WikiNodeUpsertRequest(BaseModel):
    slug: str = Field(min_length=1, max_length=96)
    title: str = Field(min_length=1, max_length=80)
    category: Literal["preferences", "profile", "events", "moments"] = "profile"
    summary: str = Field(min_length=1, max_length=300)
    content: str = ""
    hotwords: list[str] = Field(default_factory=list)
    media_links: list[str] = Field(default_factory=list)
    event_date: str = ""
    replace_media_links: bool = False


class KbQaUpsertRequest(BaseModel):
    qa_id: str | None = None
    topic: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=300)
    answer: str = Field(min_length=1, max_length=2000)
    hotwords: list[str] = Field(default_factory=list)
    media_ids: list[str] = Field(default_factory=list)
    proactive_enabled: bool = True
    cooldown_turns: int = 3


class KbQaPatchRequest(BaseModel):
    topic: str | None = None
    question: str | None = None
    answer: str | None = None
    hotwords: list[str] | None = None
    media_ids: list[str] | None = None
    proactive_enabled: bool | None = None
    cooldown_turns: int | None = None


class LegacyMemoryCreateRequest(BaseModel):
    fact_key: str = Field(min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=1000)
    category: Literal["preference", "profile", "schedule", "story"] = "preference"
    event_date: str = ""
    hotwords: list[str] = Field(default_factory=list)


class TtsPreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    emotion: str = "gentle"
    message_id: str | None = None


class AuthLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class _StripBasePathMiddleware:
    """Outermost ASGI wrapper stripping PUBLIC_BASE_PATH (e.g. /companion) for HTTP & WS."""

    def __init__(self, app: Any, *, base_path: str) -> None:
        self.app = app
        self.base_path = base_path.rstrip("/")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if self.base_path and scope.get("type") in {"http", "websocket"}:
            path = str(scope.get("path") or "")
            if path == self.base_path:
                scope = {**scope, "path": "/", "root_path": self.base_path}
            elif path.startswith(self.base_path + "/"):
                scope = {
                    **scope,
                    "path": path[len(self.base_path) :] or "/",
                    "root_path": self.base_path,
                }
        await self.app(scope, receive, send)


def _classify_uploaded_media(filename: str, content_type: str) -> tuple[str, str, str]:
    ctype = (content_type or "").lower().strip()
    ext_lower = Path(filename or "upload").suffix.lower()

    if ctype in ALLOWED_PHOTO_MIMES or ext_lower in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ALLOWED_PHOTO_MIMES.get(ctype) or (".jpg" if ext_lower == ".jpeg" else ext_lower)
        mime = ctype if ctype in ALLOWED_PHOTO_MIMES else f"image/{ext.lstrip('.')}"
        if mime == "image/jpg":
            mime = "image/jpeg"
        return "photo", ext, mime

    if ctype in ALLOWED_VIDEO_MIMES or ext_lower in {".mp4", ".webm", ".mov"}:
        ext = ALLOWED_VIDEO_MIMES.get(ctype) or ext_lower
        mime = ctype if ctype in ALLOWED_VIDEO_MIMES else "video/mp4"
        return "video", ext, mime

    if ctype in ALLOWED_AUDIO_MIMES or ext_lower in {".mp3", ".wav", ".ogg", ".m4a"}:
        ext = ALLOWED_AUDIO_MIMES.get(ctype) or ext_lower
        mime = ctype if ctype in ALLOWED_AUDIO_MIMES else "audio/mpeg"
        return "audio", ext, mime

    raise HTTPException(
        status_code=422,
        detail="仅支持上传 PNG/JPG/WebP 照片、MP4/WebM/MOV 短视频或 MP3/WAV/OGG/M4A 音频。",
    )


def _migrate_legacy_sqlite_memories_to_wiki(db: CompanionDatabase, wiki: PersonalWikiMemory) -> None:
    """One-time upgrade helper: migrate any legacy SQLite `memories` rows into `.data/wiki/`."""
    if wiki.list_nodes():
        return
    with db._connect() as conn:
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()
        if tbl is None:
            return
        rows = conn.execute("SELECT * FROM memories").fetchall()
    cat_map = {
        "preference": "preferences",
        "profile": "profile",
        "schedule": "events",
        "story": "moments",
    }
    for r in rows:
        d = dict(r)
        cat = cat_map.get(str(d.get("category") or ""), "profile")
        fk = str(d.get("fact_key") or "note")
        content = str(d.get("content") or "")
        tokens = [w for w in re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z0-9]{2,16}", content) if w][:5]
        wiki.upsert_node(
            slug=f"{cat}/{fk.replace('_', '-')}",
            title=fk,
            category=cat,
            summary=content,
            content=content,
            hotwords=tokens,
            event_date=str(d.get("event_date") or ""),
            now_iso=str(d.get("updated_at") or db.now_iso()),
        )


def create_app(data_dir: Path | None = None, *, auth_transport: Any = None) -> FastAPI:
    gate = load_public_gate_config()
    identity_verifier = (
        ExternalIdentityVerifier(gate, transport=auth_transport) if gate.auth_enabled else None
    )
    active_data_dir = data_dir or Path(os.getenv("COMPANION_DATA_DIR") or (ROOT_DIR / ".data"))
    active_data_dir.mkdir(parents=True, exist_ok=True)
    media_dir = active_data_dir / "media"
    audio_dir = media_dir / "audio"
    wiki_dir = active_data_dir / "wiki"
    trash_dir = active_data_dir / "trash" / "wiki"
    runs_dir = active_data_dir / "runs"
    media_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    settings_store = SettingsStore(active_data_dir / "settings.json")
    db = CompanionDatabase(active_data_dir / "companion.sqlite3")
    wiki = PersonalWikiMemory(wiki_dir, trash_dir)
    obs = RunEvidenceStore(runs_dir)
    pipeline = CompanionPipeline(
        db=db,
        wiki=wiki,
        obs=obs,
        audio_dir=audio_dir,
        media_dir=media_dir,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        ensure_seed_media(db, media_dir)
        _migrate_legacy_sqlite_memories_to_wiki(db, wiki)
        yield

    app = FastAPI(
        title="AI Companion Digital Human API",
        version="0.2.0",
        lifespan=lifespan,
        docs_url=None if gate.public_web_only else "/docs",
        redoc_url=None if gate.public_web_only else "/redoc",
        openapi_url=None if gate.public_web_only else "/openapi.json",
    )
    app.state.db = db
    app.state.wiki = wiki
    app.state.obs = obs
    app.state.settings_store = settings_store
    app.state.pipeline = pipeline
    app.state.media_dir = media_dir
    app.state.audio_dir = audio_dir
    app.state.gate = gate

    @app.middleware("http")
    async def enforce_public_gate_and_auth(request: Request, call_next: Any):
        path = request.url.path or "/"

        if gate.public_web_only:
            blocked_prefixes = (
                "/api/settings",
                "/api/admin",
                "/api/wiki",
                "/api/kb",
                "/api/session",
                "/api/media",
                "/docs",
                "/redoc",
                "/openapi.json",
            )
            if any(path == p or path.startswith(p + "/") for p in blocked_prefixes):
                return JSONResponse(status_code=404, content={"detail": "Not found"})
            if request.method in {"POST", "PATCH"} and (
                path == "/api/memories" or path.startswith("/api/memories/")
            ):
                return JSONResponse(status_code=404, content={"detail": "Not found"})

        if identity_verifier is not None and path not in {
            "/login",
            "/api/auth/login",
            "/api/health",
            "/healthz",
        }:
            token = extract_session_token(
                request.headers.get("cookie", ""),
                gate.cookie_secure,
                gate.base_path,
            )
            try:
                request.state.auth_user = await identity_verifier.verify(token)
            except IdentityProblem as exc:
                if path.startswith(("/api/", "/media/")):
                    return JSONResponse(
                        status_code=exc.status,
                        content={"code": exc.code, "message": exc.message},
                    )
                login_target = f"{gate.base_path}/login" if gate.base_path else "/login"
                return RedirectResponse(url=login_target, status_code=302)

        return await call_next(request)

    if gate.base_path:
        app.add_middleware(_StripBasePathMiddleware, base_path=gate.base_path)

    app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")

    @app.get("/api/health")
    @app.get("/healthz", include_in_schema=False)
    def health() -> dict[str, Any]:
        if gate.public_web_only:
            return {
                "ok": True,
                "public_web_only": True,
                "auth_enabled": gate.auth_enabled,
            }
        return {
            "ok": True,
            "clock": db.now_iso(),
            "status": settings_store.status_summary(),
        }

    if identity_verifier is not None:

        @app.get("/login", include_in_schema=False)
        async def login_page(request: Request):
            token = extract_session_token(
                request.headers.get("cookie", ""),
                gate.cookie_secure,
                gate.base_path,
            )
            if token:
                try:
                    await identity_verifier.verify(token)
                    home_target = f"{gate.base_path}/" if gate.base_path else "/"
                    return RedirectResponse(url=home_target, status_code=302)
                except IdentityProblem:
                    pass
            return HTMLResponse(content=render_login_html(gate.base_path))

        @app.post("/api/auth/login", include_in_schema=False)
        async def auth_login(body: AuthLoginRequest) -> JSONResponse:
            try:
                token, ttl = await identity_verifier.login(body.username, body.password)
            except IdentityProblem as exc:
                return JSONResponse(
                    status_code=exc.status,
                    content={"code": exc.code, "message": exc.message},
                )
            resp = JSONResponse(content={"ok": True})
            resp.headers["Set-Cookie"] = build_session_cookie(
                secure=gate.cookie_secure,
                token=token,
                ttl=ttl,
                base_path=gate.base_path,
            )
            return resp

        @app.post("/api/auth/logout", include_in_schema=False)
        async def auth_logout(request: Request) -> JSONResponse:
            token = extract_session_token(
                request.headers.get("cookie", ""),
                gate.cookie_secure,
                gate.base_path,
            )
            try:
                await identity_verifier.logout(token)
            except IdentityProblem:
                pass
            resp = JSONResponse(content={"ok": True})
            resp.headers["Set-Cookie"] = build_session_cookie(
                secure=gate.cookie_secure,
                token="",
                ttl=0,
                base_path=gate.base_path,
            )
            return resp

    @app.get("/api/bootstrap")
    def bootstrap(request: Request) -> dict[str, Any]:
        pub = settings_store.public_view()
        auth_user = getattr(request.state, "auth_user", None)
        if gate.public_web_only:
            asr_provider = pub["settings"]["asr"].get("provider") or "volcengine"
            return {
                "persona": db.get_persona(),
                "clock": db.now_iso(),
                "messages": db.list_messages(limit=120),
                "memories": pipeline._legacy_memories_projection(),
                "media_assets": [],
                "settings": {
                    "llm": {"api_key": "", "base_url": "", "model": ""},
                    "asr": {
                        "provider": asr_provider,
                        "auth_mode": "app_token",
                        "app_id": "",
                        "access_token": "",
                        "api_key": "",
                        "ws_url": "",
                        "flash_url": "",
                        "resource_id": "",
                    },
                    "tts": {
                        "auth_mode": "app_token",
                        "app_id": "",
                        "access_token": "",
                        "api_key": "",
                        "endpoint_url": "",
                        "resource_id": "",
                        "voice_type": "",
                        "speed_ratio": 1.0,
                    },
                },
                "service_status": pub["status"],
                "voice_presets": [],
                "public_web_only": True,
                "auth_user": auth_user,
            }
        return {
            "persona": db.get_persona(),
            "clock": db.now_iso(),
            "messages": db.list_messages(limit=120),
            "memories": pipeline._legacy_memories_projection(),
            "wiki_nodes": pipeline._enriched_wiki_nodes(),
            "kb_qa_entries": db.list_kb_qa(),
            "media_assets": db.list_media_assets(),
            "session": db.session_public_snapshot(resolve_compact_threshold()),
            "settings": pub["settings"],
            "service_status": pub["status"],
            "voice_presets": pub["voice_presets"],
            "edge_voices": pub["edge_voices"],
            "public_web_only": False,
            "auth_user": auth_user,
        }

    # ---------------- Settings & 5-Service Diagnostics ----------------
    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return settings_store.public_view()

    @app.put("/api/settings")
    def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
        settings_store.save_patch(patch)
        return settings_store.public_view()

    @app.post("/api/settings/test/{service}")
    async def test_service(
        service: Literal["llm", "asr", "tts", "image_gen", "video_gen"],
        override: dict[str, Any] | None = None,
    ) -> Any:
        cfg = settings_store.load()
        if isinstance(override, dict):
            for sec in ("llm", "asr", "tts", "image_gen", "video_gen"):
                if isinstance(override.get(sec), dict):
                    for k, v in override[sec].items():
                        if isinstance(v, str) and v.strip() and not v.strip().startswith("****"):
                            cfg[sec][k] = v.strip()
                        elif isinstance(v, (int, float)):
                            cfg[sec][k] = v

        if service == "llm":
            try:
                spec = build_model_spec(cfg["llm"])
                bound = bind_model(spec)
                resp = await asyncio.to_thread(
                    bound,
                    [{"role": "user", "content": "请只回复两个字：连接成功"}],
                    None,
                    32,
                    None,
                )
                preview = (resp.message.content or "").strip()[:40]
                return {"ok": True, "message": f"大模型响应正常：「{preview or 'OK'}」"}
            except LLMNotConfiguredError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
            except Exception as exc:
                return JSONResponse(
                    status_code=502,
                    content={"ok": False, "message": f"大模型调用失败，请检查接口地址、Key 或模型名：{exc}"},
                )

        if service == "asr":
            try:
                return await test_asr_connectivity(cfg["asr"])
            except VoiceServiceNotConfiguredError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
            except VoiceServiceInvocationError as exc:
                return JSONResponse(status_code=502, content={"ok": False, "message": str(exc)})

        if service == "tts":
            try:
                res = await synthesize_speech(
                    text="你好呀，听到我的声音了吗？",
                    emotion="gentle",
                    tts_cfg=cfg["tts"],
                    audio_dir=audio_dir,
                )
                return {
                    "ok": True,
                    "message": f"语音合成成功（音色：{res.get('voice_type', 'default')}）",
                    "audio_url": res["audio_url"],
                }
            except VoiceServiceNotConfiguredError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
            except VoiceServiceInvocationError as exc:
                return JSONResponse(status_code=502, content={"ok": False, "message": str(exc)})

        if service == "image_gen":
            try:
                res = await generate_image(
                    prompt="温暖阳光下的木质书桌，一杯热拿铁与水彩画本，治愈日常插画风格",
                    title="图像生成连通性验证",
                    image_cfg=cfg["image_gen"],
                    media_dir=media_dir,
                    db=db,
                    save_to_db=False,
                )
                return {
                    "ok": True,
                    "message": f"图像生成成功（{cfg['image_gen'].get('model')}）",
                    "media_url": res["url"],
                }
            except MediaGenNotConfiguredError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
            except MediaGenInvocationError as exc:
                return JSONResponse(status_code=502, content={"ok": False, "message": str(exc)})

        if service == "video_gen":
            try:
                res = await generate_video(
                    prompt="傍晚微风吹动窗帘，温暖柔和的橘色落日光影轻轻摇曳",
                    title="视频生成连通性验证",
                    video_cfg=cfg["video_gen"],
                    media_dir=media_dir,
                    db=db,
                    save_to_db=False,
                )
                return {
                    "ok": True,
                    "message": f"视频生成成功（{cfg['video_gen'].get('model')}）",
                    "media_url": res["url"],
                }
            except MediaGenNotConfiguredError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
            except MediaGenInvocationError as exc:
                return JSONResponse(status_code=502, content={"ok": False, "message": str(exc)})

        raise HTTPException(status_code=404, detail="未知服务类型")

    # ---------------- Persona & Time Simulation ----------------
    @app.patch("/api/persona")
    def patch_persona(body: PersonaPatchRequest) -> dict[str, Any]:
        payload = body.model_dump(exclude_none=True)
        if gate.public_web_only:
            payload = {k: v for k, v in payload.items() if k == "receive_mode"}
        updated = db.update_persona(payload)
        return {"persona": updated, "clock": db.now_iso()}

    # ---------------- Layer 1: Session Continuity & Compaction (/compact) ----------------
    @app.get("/api/session")
    def get_session() -> dict[str, Any]:
        return db.session_public_snapshot(resolve_compact_threshold())

    @app.post("/api/session/compact")
    async def compact_session() -> JSONResponse:
        cfg = settings_store.load()
        try:
            snap = await pipeline.compact_session_now(cfg)
            return JSONResponse(content={"ok": True, "session": snap})
        except (LLMNotConfiguredError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
        except Exception as exc:
            return JSONResponse(status_code=502, content={"ok": False, "message": f"上下文压缩失败：{exc}"})

    # ---------------- Chat, User Attachment Upload & Proactive Follow-up ----------------
    @app.post("/api/chat/upload")
    async def upload_chat_attachment(
        file: UploadFile = File(...),
        title: str = Form(""),
        description: str = Form(""),
    ) -> dict[str, Any]:
        mtype, ext, mime = _classify_uploaded_media(file.filename or "chat_media", file.content_type or "")
        data = await file.read()
        if not data or len(data) > MAX_MEDIA_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件为空或超过 35MB 大小限制。")
        safe_filename = f"user_{uuid4().hex[:12]}{ext}"
        (media_dir / safe_filename).write_bytes(data)
        clean_title = (title or Path(file.filename or "").stem or "用户分享的画面").strip()[:60]
        item = db.create_media_asset(
            media_type=mtype,
            source_kind="user_upload",
            title=clean_title,
            filename=safe_filename,
            mime_type=mime,
            byte_size=len(data),
            scene_description=(description or clean_title).strip()[:240],
            is_builtin=False,
        )
        return {"item": item}

    @app.post("/api/chat/send")
    async def send_chat(body: ChatSendRequest) -> JSONResponse:
        cfg = settings_store.load()
        try:
            result = await pipeline.process_user_turn(
                user_text=body.text,
                input_mode=body.input_mode,
                settings=cfg,
                uploaded_media_id=body.uploaded_media_id,
            )
            return JSONResponse(content=result)
        except LLMNotConfiguredError as exc:
            return JSONResponse(
                status_code=400,
                content={"code": "llm_not_configured", "message": str(exc)},
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"code": "invalid_input", "message": str(exc)},
            )
        except Exception as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "code": "llm_invocation_failed",
                    "message": f"大模型服务调用失败，请检查设置中的 API Key、接口地址和模型名（详情：{exc}）",
                },
            )

    @app.post("/api/chat/proactive-check")
    async def proactive_check() -> dict[str, Any]:
        cfg = settings_store.load()
        return await pipeline.check_and_generate_proactive_followup(cfg)

    @app.post("/api/chat/clear")
    def clear_chat() -> dict[str, Any]:
        db.clear_messages()
        return {
            "ok": True,
            "memories_preserved": len(wiki.list_nodes()),
            "session": db.session_public_snapshot(resolve_compact_threshold()),
        }

    # ---------------- Layer 2: Personal Wiki Memory (.data/wiki/) ----------------
    @app.get("/api/wiki")
    def get_wiki_workspace(q: str = "") -> dict[str, Any]:
        return {
            "overview": wiki.overview_files(),
            "nodes": pipeline._enriched_wiki_nodes(query=q),
        }

    @app.get("/api/wiki/node")
    def get_single_wiki_node(slug: str = Query(...)) -> dict[str, Any]:
        node = wiki.get_node(slug)
        if node is None:
            raise HTTPException(status_code=404, detail="未找到该 Wiki 记忆节点")
        media_items = db.get_media_assets_by_ids(node["media_links"])
        return {"node": {**node, "media_items": media_items}}

    @app.post("/api/wiki/nodes")
    def upsert_wiki_node(body: WikiNodeUpsertRequest) -> dict[str, Any]:
        saved = wiki.upsert_node(
            slug=body.slug,
            title=body.title,
            category=body.category,
            summary=body.summary,
            content=body.content or body.summary,
            hotwords=body.hotwords,
            media_links=body.media_links,
            event_date=body.event_date,
            now_iso=db.now_iso(),
            replace_media_links=body.replace_media_links,
        )
        media_items = db.get_media_assets_by_ids(saved["media_links"])
        return {
            "node": {**saved, "media_items": media_items},
            "overview": wiki.overview_files(),
            "nodes": pipeline._enriched_wiki_nodes(),
        }

    @app.delete("/api/wiki/nodes")
    def delete_wiki_node(slug: str = Query(...)) -> dict[str, Any]:
        if not wiki.forget_node(slug, now_iso=db.now_iso()):
            raise HTTPException(status_code=404, detail="未找到该 Wiki 记忆节点")
        return {
            "deleted": True,
            "overview": wiki.overview_files(),
            "nodes": pipeline._enriched_wiki_nodes(),
        }

    # Compatibility endpoints for Web Little Notebook
    @app.get("/api/memories")
    def get_memories_compat(q: str = "") -> dict[str, Any]:
        return {"items": pipeline._legacy_memories_projection(query=q)}

    @app.post("/api/memories")
    def add_memory_compat(body: LegacyMemoryCreateRequest) -> dict[str, Any]:
        cat_map = {
            "preference": "preferences",
            "profile": "profile",
            "schedule": "events",
            "story": "moments",
        }
        wcat = cat_map.get(body.category, "profile")
        wiki.upsert_node(
            slug=f"{wcat}/{body.fact_key}",
            title=body.fact_key,
            category=wcat,
            summary=body.content,
            content=body.content,
            hotwords=body.hotwords,
            event_date=body.event_date,
            now_iso=db.now_iso(),
        )
        items = pipeline._legacy_memories_projection()
        return {"item": items[0] if items else None, "items": items}

    @app.delete("/api/memories/{slug:path}")
    def remove_memory_compat(slug: str) -> dict[str, Any]:
        if not wiki.forget_node(slug, now_iso=db.now_iso()):
            raise HTTPException(status_code=404, detail="未找到该记忆条目")
        return {"deleted": True, "items": pipeline._legacy_memories_projection()}

    # ---------------- Layer 3: Girlfriend Brain Preset QA + Meta KB ----------------
    @app.get("/api/kb/qa")
    def list_kb_qa(q: str = "", media_type: str | None = None) -> dict[str, Any]:
        return {"items": db.list_kb_qa(query=q, media_type=media_type)}

    @app.post("/api/kb/qa")
    def upsert_kb_qa(body: KbQaUpsertRequest) -> dict[str, Any]:
        item = db.upsert_kb_qa(
            qa_id=body.qa_id,
            topic=body.topic,
            question=body.question,
            answer=body.answer,
            hotwords=body.hotwords,
            media_ids=body.media_ids,
            proactive_enabled=body.proactive_enabled,
            cooldown_turns=body.cooldown_turns,
            is_builtin=False,
        )
        return {"item": item, "items": db.list_kb_qa()}

    @app.patch("/api/kb/qa/{qa_id}")
    def patch_kb_qa(qa_id: str, body: KbQaPatchRequest) -> dict[str, Any]:
        updated = db.update_kb_qa(
            qa_id,
            topic=body.topic,
            question=body.question,
            answer=body.answer,
            hotwords=body.hotwords,
            media_ids=body.media_ids,
            proactive_enabled=body.proactive_enabled,
            cooldown_turns=body.cooldown_turns,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="未找到该预设知识库 QA 条目")
        return {"item": updated, "items": db.list_kb_qa()}

    @app.delete("/api/kb/qa/{qa_id}")
    def remove_kb_qa(qa_id: str) -> dict[str, Any]:
        if not db.delete_kb_qa(qa_id):
            raise HTTPException(status_code=404, detail="未找到该预设知识库 QA 条目")
        return {"deleted": True, "items": db.list_kb_qa()}

    # Unified Media Library upload (supports Photo / Short Video / Audio, optionally creating a QA entry)
    @app.get("/api/media")
    def list_media(media_type: str | None = None) -> dict[str, Any]:
        return {"items": db.list_media_assets(media_type=media_type)}

    @app.post("/api/media")
    async def upload_media(
        file: UploadFile = File(...),
        title: str = Form(...),
        scene_description: str = Form(""),
        trigger_keywords: str = Form("[]"),
        question: str = Form(""),
        answer: str = Form(""),
        proactive_enabled: bool = Form(True),
        cooldown_turns: int = Form(3),
        create_qa: bool = Form(True),
    ) -> dict[str, Any]:
        media_type, ext, mime = _classify_uploaded_media(
            file.filename or "upload", file.content_type or ""
        )
        data = await file.read()
        if not data or len(data) > MAX_MEDIA_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件为空或超过 35MB 大小限制。")

        try:
            parsed_kws = json.loads(trigger_keywords)
            if not isinstance(parsed_kws, list):
                parsed_kws = [k.strip() for k in re.split(r"[,，\s]+", trigger_keywords) if k.strip()]
        except json.JSONDecodeError:
            parsed_kws = [k.strip() for k in re.split(r"[,，\s]+", trigger_keywords) if k.strip()]

        safe_filename = f"upload_{uuid4().hex[:12]}{ext}"
        (media_dir / safe_filename).write_bytes(data)

        media_item = db.create_media_asset(
            media_type=media_type,
            source_kind="kb_preset",
            title=title,
            filename=safe_filename,
            mime_type=mime,
            byte_size=len(data),
            scene_description=scene_description or title,
            is_builtin=False,
        )

        qa_item = None
        if create_qa:
            qa_item = db.upsert_kb_qa(
                topic=title,
                question=question.strip() or f"关于《{title}》的日常记忆与分享",
                answer=answer.strip() or scene_description.strip() or f"这是我拍的《{title}》。",
                hotwords=[str(k) for k in parsed_kws],
                media_ids=[media_item["id"]],
                proactive_enabled=proactive_enabled,
                cooldown_turns=cooldown_turns,
                is_builtin=False,
            )

        return {
            "item": media_item,
            "qa_item": qa_item,
            "items": db.list_media_assets(),
            "qa_items": db.list_kb_qa(),
        }

    @app.delete("/api/media/{asset_id}")
    def delete_media(asset_id: str) -> dict[str, Any]:
        removed = db.delete_media_asset(asset_id)
        if removed is None:
            raise HTTPException(status_code=404, detail="未找到该媒体文件")
        if not removed.get("is_builtin"):
            f = media_dir / removed["filename"]
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
        return {"deleted": True, "items": db.list_media_assets()}

    # ---------------- Voice Endpoints (TTS & ASR) ----------------
    @app.post("/api/voice/tts")
    async def synthesize_message_tts(body: TtsPreviewRequest) -> JSONResponse:
        cfg = settings_store.load()
        try:
            res = await synthesize_speech(
                text=body.text,
                emotion=body.emotion,
                tts_cfg=cfg["tts"],
                audio_dir=audio_dir,
            )
            if body.message_id:
                db.update_message_audio(body.message_id, res["audio_url"])
            return JSONResponse(content=res)
        except VoiceServiceNotConfiguredError as exc:
            return JSONResponse(status_code=400, content={"code": "tts_not_configured", "message": str(exc)})
        except VoiceServiceInvocationError as exc:
            return JSONResponse(status_code=502, content={"code": "tts_failed", "message": str(exc)})

    @app.post("/api/voice/asr/recognize")
    async def recognize_pcm(request: Request) -> JSONResponse:
        pcm_bytes = await request.body()
        cfg = settings_store.load()
        try:
            transcript = await transcribe_pcm_via_volc(pcm_bytes, cfg["asr"])
            return JSONResponse(content={"text": transcript})
        except VoiceServiceNotConfiguredError as exc:
            return JSONResponse(status_code=400, content={"code": "asr_not_configured", "message": str(exc)})
        except VoiceServiceInvocationError as exc:
            return JSONResponse(status_code=502, content={"code": "asr_failed", "message": str(exc)})

    @app.websocket("/api/voice/asr/ws")
    async def asr_streaming_ws(client_ws: WebSocket) -> None:
        if identity_verifier is not None:
            token = extract_session_token(
                client_ws.headers.get("cookie", ""),
                gate.cookie_secure,
                gate.base_path,
            )
            try:
                await identity_verifier.verify(token)
            except IdentityProblem as exc:
                await client_ws.accept()
                await client_ws.send_json(
                    {"type": "error", "code": exc.code, "message": exc.message}
                )
                await client_ws.close(code=4401)
                return

        await client_ws.accept()
        cfg = settings_store.load()
        asr_provider = str(cfg["asr"].get("provider") or "volcengine").strip()

        if asr_provider == "openai_compatible":
            try:
                ensure_openai_asr_configured(cfg["asr"])
            except VoiceServiceNotConfiguredError as exc:
                await client_ws.send_json({"type": "error", "code": "asr_not_configured", "message": str(exc)})
                await client_ws.close(code=1008)
                return

            pcm_buffer = bytearray()
            try:
                await client_ws.send_json({"type": "ready"})
                while True:
                    msg = await client_ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    if "bytes" in msg and msg["bytes"] is not None:
                        pcm_buffer.extend(msg["bytes"])
                    elif "text" in msg and msg["text"]:
                        ctrl = json.loads(msg["text"])
                        if ctrl.get("type") == "finish":
                            text = await transcribe_pcm_via_volc(bytes(pcm_buffer), cfg["asr"])
                            await client_ws.send_json({"type": "transcript", "text": text, "is_final": True})
                            break
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                try:
                    await client_ws.send_json({"type": "error", "code": "asr_failed", "message": str(exc)})
                except Exception:
                    pass
            finally:
                try:
                    await client_ws.close()
                except Exception:
                    pass
            return

        try:
            ws_url, headers = await resolve_asr_target(cfg["asr"])
        except VoiceServiceNotConfiguredError as exc:
            await client_ws.send_json({"type": "error", "code": "asr_not_configured", "message": str(exc)})
            await client_ws.close(code=1008)
            return

        uid = f"live_{uuid4().hex[:10]}"
        confirmed_parts: list[str] = []
        seen_ends: set[int] = set()

        try:
            async with websockets.connect(
                ws_url,
                additional_headers=headers,
                open_timeout=10,
                close_timeout=5,
                max_size=4 * 1024 * 1024,
            ) as upstream:
                await upstream.send(build_asr_init_frame(uid))
                await client_ws.send_json({"type": "ready"})

                async def client_to_upstream() -> bool:
                    try:
                        while True:
                            msg = await client_ws.receive()
                            if msg.get("type") == "websocket.disconnect":
                                break
                            if "bytes" in msg and msg["bytes"] is not None:
                                await upstream.send(build_asr_audio_frame(msg["bytes"], is_last=False))
                            elif "text" in msg and msg["text"]:
                                ctrl = json.loads(msg["text"])
                                if ctrl.get("type") == "finish":
                                    await upstream.send(build_asr_audio_frame(b"", is_last=True))
                                    return True
                    except WebSocketDisconnect:
                        pass
                    return False

                async def upstream_to_client() -> None:
                    latest = ""
                    async for raw in upstream:
                        if not isinstance(raw, bytes):
                            continue
                        parsed = parse_sauc_server_frame(raw)
                        if parsed["kind"] == "error":
                            await client_ws.send_json({
                                "type": "error",
                                "code": "volc_asr_error",
                                "message": volc_asr_diagnostic(parsed.get("code"), parsed["message"]),
                            })
                            return
                        if parsed["kind"] == "result":
                            utterances = parsed.get("utterances") or []
                            pending_tail: list[str] = []
                            for utt in utterances:
                                if not isinstance(utt, dict):
                                    continue
                                utext = str(utt.get("text") or "")
                                if utt.get("definite"):
                                    end_t = int(utt.get("end_time") or -1)
                                    if end_t not in seen_ends:
                                        if end_t >= 0:
                                            seen_ends.add(end_t)
                                        confirmed_parts.append(utext)
                                elif utext:
                                    pending_tail.append(utext)
                            if confirmed_parts or pending_tail:
                                latest = "".join(confirmed_parts) + "".join(pending_tail)
                            elif parsed.get("text"):
                                latest = str(parsed["text"])
                            await client_ws.send_json({
                                "type": "transcript",
                                "text": latest,
                                "is_final": bool(parsed.get("is_last")),
                            })
                            if parsed.get("is_last"):
                                return

                sender_task = asyncio.create_task(client_to_upstream())
                receiver_task = asyncio.create_task(upstream_to_client())
                tasks = (sender_task, receiver_task)
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    if receiver_task in done:
                        await receiver_task
                    elif await sender_task:  # Only finish needs a final upstream transcript.
                        await asyncio.wait_for(receiver_task, timeout=30)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await client_ws.send_json({
                    "type": "error",
                    "code": "asr_connection_failed",
                    "message": volc_connection_error(exc),
                })
            except Exception:
                pass
        finally:
            try:
                await client_ws.close()
            except Exception:
                pass

    # ---------------- Harness Observability & Admin Console APIs ----------------
    @app.get("/api/admin/overview")
    def admin_overview() -> dict[str, Any]:
        pub = settings_store.public_view()
        wiki_count = len(wiki.list_nodes())
        kb_count = len(db.list_kb_qa())
        msg_count = len(db.list_messages(limit=1000))
        return {
            "stats": obs.overview_stats(
                wiki_count=wiki_count,
                kb_qa_count=kb_count,
                message_count=msg_count,
            ),
            "session": db.session_public_snapshot(resolve_compact_threshold()),
            "service_status": pub["status"],
            "active_model": pub["settings"]["llm"].get("model") or "",
            "clock": db.now_iso(),
            "persona": db.get_persona(),
        }

    @app.get("/api/admin/runs")
    def admin_list_runs(limit: int = 80, q: str = "", status: str = "") -> dict[str, Any]:
        return {"items": obs.list_runs(limit=min(200, max(1, limit)), query=q, status=status)}

    @app.get("/api/admin/runs/{turn_id}")
    def admin_get_run(turn_id: str) -> dict[str, Any]:
        detail = obs.get_run_detail(turn_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="未找到该轮运行观测记录")
        return detail

    @app.delete("/api/admin/runs")
    def admin_clear_runs() -> dict[str, Any]:
        obs.clear_all()
        return {"ok": True}

    # ---------------- Production Built SPA Fallback ----------------
    web_dist_dir = ROOT_DIR / "dist" / "web"
    if (web_dist_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(web_dist_dir / "assets")), name="web_spa_assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith(("api/", "media/")):
            raise HTTPException(status_code=404, detail="Not found")
        index_html = web_dist_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return JSONResponse(
            content={
                "service": "companion-demo-api",
                "web_dev_url": "http://127.0.0.1:5202",
                "admin_dev_url": "http://127.0.0.1:5203",
                "hint": "开发模式请访问陪伴端 http://127.0.0.1:5202 与后台观测端 http://127.0.0.1:5203。",
            }
        )

    return app


app = create_app()
