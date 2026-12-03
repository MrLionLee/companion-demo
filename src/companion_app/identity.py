"""Optional external session authentication and public web-only boundary helpers.

Local development and standalone Docker leave `AUTH_ORIGIN` empty (zero-login mode).
Controlled online preview environments may set `AUTH_ORIGIN`, `PUBLIC_ORIGIN`,
`PUBLIC_BASE_PATH`, and `PUBLIC_WEB_ONLY=1` to gate access with HttpOnly session cookies
verified online against an external identity service while hiding all admin/settings routes.
"""

from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{64}$")
ACTOR_RE = re.compile(r"^[a-f0-9]{32}$")
BASE_PATH_RE = re.compile(r"^/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$")
WEEK_SECONDS = 7 * 24 * 60 * 60
VERIFY_CACHE_TTL_SECONDS = 20.0


class IdentityProblem(Exception):
    def __init__(self, status: int, message: str, code: str = "auth_error") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


@dataclass(frozen=True)
class PublicGateConfig:
    public_origin: str
    base_path: str
    public_web_only: bool
    auth_origin: str
    auth_context_header: str
    auth_login_context: str
    auth_permission: str
    client_label: str

    @property
    def auth_enabled(self) -> bool:
        return bool(self.auth_origin)

    @property
    def cookie_secure(self) -> bool:
        return self.public_origin.startswith("https://")


def load_public_gate_config() -> PublicGateConfig:
    raw_public_origin = (os.getenv("PUBLIC_ORIGIN") or "").strip()
    public_origin = ""
    if raw_public_origin:
        parsed = urlsplit(raw_public_origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("PUBLIC_ORIGIN must be a valid HTTP(S) origin")
        public_origin = f"{parsed.scheme}://{parsed.netloc}"

    raw_base_path = (os.getenv("PUBLIC_BASE_PATH") or "").strip().rstrip("/")
    if raw_base_path and not BASE_PATH_RE.fullmatch(raw_base_path):
        raise ValueError("PUBLIC_BASE_PATH must look like /companion")

    raw_auth_origin = (os.getenv("AUTH_ORIGIN") or "").strip()
    auth_origin = ""
    if raw_auth_origin:
        parsed_auth = urlsplit(raw_auth_origin)
        if parsed_auth.scheme not in {"http", "https"} or not parsed_auth.netloc:
            raise ValueError("AUTH_ORIGIN must be a valid HTTP(S) origin")
        auth_origin = f"{parsed_auth.scheme}://{parsed_auth.netloc}"

    public_web_only = (os.getenv("PUBLIC_WEB_ONLY") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    return PublicGateConfig(
        public_origin=public_origin,
        base_path=raw_base_path,
        public_web_only=public_web_only,
        auth_origin=auth_origin,
        auth_context_header=(os.getenv("AUTH_CONTEXT_HEADER") or "X-Auth-Login-Context").strip(),
        auth_login_context=(os.getenv("AUTH_LOGIN_CONTEXT") or "builder").strip(),
        auth_permission=(os.getenv("AUTH_PERMISSION") or "builder.product").strip(),
        client_label=(os.getenv("AUTH_CLIENT_LABEL") or "Companion Demo").strip(),
    )


def cookie_name(secure: bool, base_path: str = "") -> str:
    if not secure:
        return "companion-session-dev"
    return "__Secure-companion-session" if base_path else "__Host-companion-session"


def extract_session_token(cookie_header: str, secure: bool, base_path: str = "") -> str:
    target = cookie_name(secure, base_path)
    for part in (cookie_header or "").split(";"):
        piece = part.strip()
        if not piece or "=" not in piece:
            continue
        k, v = piece.split("=", 1)
        if k.strip() == target:
            candidate = v.strip()
            return candidate if SESSION_RE.fullmatch(candidate) else ""
    return ""


def build_session_cookie(
    *,
    secure: bool,
    token: str = "",
    ttl: int = 0,
    base_path: str = "",
) -> str:
    name = cookie_name(secure, base_path)
    cookie_path = f"{base_path}/" if base_path else "/"
    sec_flag = "; Secure" if secure else ""
    return f"{name}={token}; Path={cookie_path}; HttpOnly; SameSite=Lax; Max-Age={max(0, int(ttl))}{sec_flag}"


class ExternalIdentityVerifier:
    def __init__(
        self,
        cfg: PublicGateConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self._transport = transport
        self._cache: dict[str, tuple[float, dict[str, str]]] = {}

    async def _call(
        self,
        path: str,
        *,
        token: str = "",
        body: dict[str, Any] | None = None,
        is_login: bool = False,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if is_login and self.cfg.auth_context_header and self.cfg.auth_login_context:
            headers[self.cfg.auth_context_header] = self.cfg.auth_login_context

        try:
            async with httpx.AsyncClient(
                timeout=8.0,
                follow_redirects=False,
                trust_env=False,
                transport=self._transport,
            ) as client:
                resp = await client.request(
                    "POST" if body is not None else "GET",
                    f"{self.cfg.auth_origin}{path}",
                    headers=headers,
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise IdentityProblem(503, "身份认证服务暂时无法连接，请稍后重试。", "auth_unavailable") from exc

        if resp.status_code == 200:
            try:
                data = resp.json()
                if isinstance(data, dict):
                    return data
            except ValueError:
                pass
            raise IdentityProblem(503, "身份认证服务返回了无效响应。", "auth_invalid_payload")

        if resp.status_code == 429:
            raise IdentityProblem(429, "登录尝试过于频繁，请稍后重试。", "auth_rate_limited")
        if resp.status_code in {400, 401, 422}:
            raise IdentityProblem(
                401,
                "账号或密码有误。" if is_login else "登录状态已失效，请重新登录。",
                "auth_required",
            )
        if resp.status_code == 403:
            raise IdentityProblem(403, "当前账号暂无访问权限。", "auth_forbidden")
        raise IdentityProblem(503, "身份认证服务暂时不可用。", "auth_unavailable")

    async def login(self, username: str, password: str) -> tuple[str, int]:
        clean_user = (username or "").strip()
        if not clean_user or len(clean_user) > 64 or not password or len(password.encode("utf-8")) > 128:
            raise IdentityProblem(400, "请输入有效的账号与密码。", "invalid_credentials")

        grant = await self._call(
            "/login",
            is_login=True,
            body={
                "username": clean_user,
                "password": password,
                "client_label": self.cfg.client_label,
            },
        )
        token = str(grant.get("token") or "")
        expires_in = grant.get("expires_in")
        expires_at = grant.get("expires_at")
        if (
            not SESSION_RE.fullmatch(token)
            or not isinstance(expires_in, int)
            or not isinstance(expires_at, int)
        ):
            raise IdentityProblem(503, "身份认证服务返回了无效会话。", "auth_invalid_grant")

        ttl = min(WEEK_SECONDS, expires_in, expires_at - int(time.time()))
        if ttl <= 0:
            raise IdentityProblem(401, "登录会话已过期，请重新登录。", "auth_expired")

        self._cache.pop(token, None)
        return token, ttl

    async def verify(self, token: str) -> dict[str, str]:
        if not token or not SESSION_RE.fullmatch(token):
            raise IdentityProblem(401, "请先登录体验账号。", "auth_required")

        now = time.monotonic()
        cached = self._cache.get(token)
        if cached and cached[0] > now:
            return cached[1]

        perm = quote(self.cfg.auth_permission, safe="")
        ctx = quote(self.cfg.auth_login_context, safe="")
        data = await self._call(f"/auth/session?permission={perm}&context={ctx}", token=token)
        actor = data.get("actor")
        if (
            data.get("allowed") is not True
            or not isinstance(actor, dict)
            or (self.cfg.auth_login_context and actor.get("login_context") != self.cfg.auth_login_context)
            or not ACTOR_RE.fullmatch(str(actor.get("id") or ""))
            or not ACTOR_RE.fullmatch(str(actor.get("session_id") or ""))
            or not isinstance(actor.get("username"), str)
        ):
            self._cache.pop(token, None)
            raise IdentityProblem(403, "当前会话缺少有效访问授权。", "auth_required")

        verified = {
            "id": str(actor["id"]),
            "username": str(actor["username"]),
            "nickname": str(actor.get("nickname") or actor["username"]),
        }
        if len(self._cache) >= 256:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
        self._cache[token] = (now + VERIFY_CACHE_TTL_SECONDS, verified)
        return verified

    async def logout(self, token: str) -> None:
        self._cache.pop(token, None)
        if not token:
            return
        try:
            await self._call("/logout", token=token, body={})
        except IdentityProblem as exc:
            if exc.status != 401:
                raise


def render_login_html(base_path: str = "", title: str = "林晚 · AI 陪伴数字人体验") -> str:
    safe_title = html.escape(title)
    api_login = f"{base_path}/api/auth/login" if base_path else "/api/auth/login"
    home_url = f"{base_path}/" if base_path else "/"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #fff8f4;
      --card: #ffffff;
      --ink: #2c221e;
      --muted: #8b766c;
      --accent: #e86f52;
      --accent-hover: #d85d40;
      --border: #f2dfd6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif;
      background: radial-gradient(circle at 50% 15%, #ffede4 0%, var(--bg) 65%);
      color: var(--ink);
    }}
    .login-card {{
      width: 100%;
      max-width: 380px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 28px 26px;
      box-shadow: 0 18px 44px rgba(130, 74, 52, 0.09);
    }}
    .avatar {{
      width: 48px;
      height: 48px;
      border-radius: 16px;
      background: #fff0e8;
      display: grid;
      place-items: center;
      font-size: 24px;
      margin-bottom: 14px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 20px; font-weight: 700; }}
    p {{ margin: 0 0 20px; font-size: 13.5px; color: var(--muted); line-height: 1.5; }}
    label {{ display: block; font-size: 12.5px; font-weight: 600; margin-bottom: 12px; color: #5c4940; }}
    input {{
      width: 100%;
      margin-top: 6px;
      padding: 11px 13px;
      border-radius: 12px;
      border: 1px solid var(--border);
      font-size: 14px;
      outline: none;
      background: #fffcfa;
    }}
    input:focus {{ border-color: var(--accent); background: #fff; }}
    button {{
      width: 100%;
      margin-top: 8px;
      padding: 12px;
      border: 0;
      border-radius: 12px;
      background: var(--accent);
      color: #fff;
      font-size: 14.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-hover); }}
    button:disabled {{ opacity: 0.65; cursor: default; }}
    .err {{
      margin-top: 12px;
      font-size: 13px;
      color: #c93b2b;
      min-height: 18px;
    }}
  </style>
</head>
<body>
  <form class="login-card" id="loginForm">
    <div class="avatar">🌙</div>
    <h1>林晚 · 线上体验入口</h1>
    <p>请输入评审体验账号进入对话（支持语音聊天、发照片/短视频与持久记忆体验）。</p>
    <label>账号
      <input type="text" name="username" autocomplete="username" required autofocus />
    </label>
    <label>密码
      <input type="password" name="password" autocomplete="current-password" required />
    </label>
    <button type="submit" id="submitBtn">进入聊天</button>
    <div class="err" id="errBox"></div>
  </form>
  <script>
    const form = document.getElementById("loginForm");
    const btn = document.getElementById("submitBtn");
    const errBox = document.getElementById("errBox");
    form.addEventListener("submit", async (e) => {{
      e.preventDefault();
      errBox.textContent = "";
      btn.disabled = true;
      btn.textContent = "正在验证...";
      try {{
        const fd = new FormData(form);
        const resp = await fetch({api_login!r}, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            username: String(fd.get("username") || "").trim(),
            password: String(fd.get("password") || ""),
          }}),
        }});
        const data = await resp.json().catch(() => ({{}}));
        if (!resp.ok) {{
          errBox.textContent = data.message || data.detail || "登录失败，请核对账号密码";
          return;
        }}
        window.location.replace({home_url!r});
      }} catch {{
        errBox.textContent = "网络异常，请稍后重试";
      }} finally {{
        btn.disabled = false;
        btn.textContent = "进入聊天";
      }}
    }});
  </script>
</body>
</html>"""
