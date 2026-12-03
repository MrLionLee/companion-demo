"""Image Generation & Short Video Generation adapters with graceful degradation.

Supports OpenAI-compatible and Volcengine Ark (Doubao Seedream / Seedance) endpoints:
- Image Gen: POST {base_url}/images/generations (supports both b64_json and image URL download)
- Video Gen:
  1. Volcengine Ark async task API: POST {base_url}/contents/generations/tasks + polling GET .../tasks/{id}
  2. OpenAI-compatible video endpoint: POST {base_url}/videos/generations (+ optional task polling)

Zero API keys are hardcoded; all parameters come from SettingsStore (.data/settings.json).
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from .database import CompanionDatabase


class MediaGenNotConfiguredError(RuntimeError):
    """Raised when image_gen or video_gen API Key / Base URL / Model is missing."""


class MediaGenInvocationError(RuntimeError):
    """Raised when upstream image_gen or video_gen gateway fails."""


def normalize_media_base_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    if not url:
        return ""
    for suffix in (
        "/images/generations",
        "/videos/generations",
        "/contents/generations/tasks",
        "/chat/completions",
    ):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


def _detect_image_ext_and_mime(data: bytes) -> tuple[str, str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    return ".jpg", "image/jpeg"


async def generate_image(
    *,
    prompt: str,
    title: str,
    image_cfg: dict[str, Any],
    media_dir: Path,
    db: CompanionDatabase | None = None,
    save_to_db: bool = True,
    trigger_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Generate an image via OpenAI / Volcengine Ark compatible /images/generations."""
    api_key = str(image_cfg.get("api_key") or "").strip()
    base_url = normalize_media_base_url(str(image_cfg.get("base_url") or ""))
    model = str(image_cfg.get("model") or "").strip()
    size = str(image_cfg.get("size") or "1024x1024").strip() or "1024x1024"

    if not api_key or not base_url or not model:
        raise MediaGenNotConfiguredError(
            "图像生成服务尚未配置：请前往管理后台「AI 服务设置」填写图像生成 API Key、接口地址和模型名（已自动降级为相册/文字回复）。"
        )

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise MediaGenInvocationError("图像生成提示词不能为空。")

    endpoint = f"{base_url}/images/generations"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "prompt": clean_prompt,
        "size": size,
    }

    img_bytes = b""
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code >= 400:
                detail = resp.text[:240]
                raise MediaGenInvocationError(f"图像生成接口返回 HTTP {resp.status_code}：{detail}")
            body = resp.json()
            items = body.get("data") if isinstance(body, dict) else None
            first = items[0] if isinstance(items, list) and items else (body if isinstance(body, dict) else {})
            if isinstance(first, dict) and isinstance(first.get("b64_json"), str) and first["b64_json"]:
                img_bytes = base64.b64decode(first["b64_json"])
            elif isinstance(first, dict) and isinstance(first.get("url"), str) and first["url"]:
                dl = await client.get(first["url"])
                if dl.status_code >= 400:
                    raise MediaGenInvocationError(f"下载生成图片失败 HTTP {dl.status_code}")
                img_bytes = dl.content
    except MediaGenInvocationError:
        raise
    except Exception as exc:
        raise MediaGenInvocationError(f"调用图像生成服务失败：{exc}") from exc

    if not img_bytes:
        raise MediaGenInvocationError("图像生成服务未返回有效图片数据。")

    media_dir.mkdir(parents=True, exist_ok=True)
    ext, mime = _detect_image_ext_and_mime(img_bytes)
    filename = f"gen_img_{uuid4().hex[:12]}{ext}"
    out_path = media_dir / filename
    out_path.write_bytes(img_bytes)

    clean_title = (title or "随手拍的新照片").strip()[:60]
    if save_to_db and db is not None:
        return db.create_media_asset(
            media_type="photo",
            title=clean_title,
            filename=filename,
            mime_type=mime,
            byte_size=len(img_bytes),
            scene_description=clean_prompt[:240],
            trigger_keywords=trigger_keywords or [],
            proactive_enabled=bool(trigger_keywords),
            cooldown_turns=3,
            is_builtin=False,
        )

    return {
        "id": f"preview_{uuid4().hex[:8]}",
        "media_type": "photo",
        "title": clean_title,
        "filename": filename,
        "mime_type": mime,
        "byte_size": len(img_bytes),
        "url": f"/media/{filename}",
    }


def _extract_video_url(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    for direct_key in ("video_url", "url"):
        val = obj.get(direct_key)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    content = obj.get("content")
    if isinstance(content, dict):
        val = content.get("video_url") or content.get("url")
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    output = obj.get("output")
    if isinstance(output, dict):
        val = output.get("video_url") or output.get("url")
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    data = obj.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        val = data[0].get("url") or data[0].get("video_url")
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    return ""


async def generate_video(
    *,
    prompt: str,
    title: str,
    video_cfg: dict[str, Any],
    media_dir: Path,
    db: CompanionDatabase | None = None,
    save_to_db: bool = True,
    trigger_keywords: list[str] | None = None,
    poll_interval_seconds: float = 2.0,
    max_polls: int = 45,
) -> dict[str, Any]:
    """Generate a short MP4 video via Volcengine Ark Seedance tasks or OpenAI-compatible video API."""
    api_key = str(video_cfg.get("api_key") or "").strip()
    base_url = normalize_media_base_url(str(video_cfg.get("base_url") or ""))
    model = str(video_cfg.get("model") or "").strip()
    protocol = str(video_cfg.get("protocol") or "auto").strip()

    if not api_key or not base_url or not model:
        raise MediaGenNotConfiguredError(
            "视频生成服务尚未配置：请前往管理后台「AI 服务设置」填写视频生成 API Key、接口地址和模型名（已自动降级为相册/文字回复）。"
        )

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise MediaGenInvocationError("视频生成提示词不能为空。")

    use_ark_tasks = protocol == "volc_ark_tasks" or (
        protocol == "auto" and ("volces.com" in base_url.lower() or "seedance" in model.lower())
    )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    video_bytes = b""
    try:
        async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
            if use_ark_tasks:
                create_url = f"{base_url}/contents/generations/tasks"
                resp = await client.post(
                    create_url,
                    headers=headers,
                    json={
                        "model": model,
                        "content": [{"type": "text", "text": clean_prompt}],
                    },
                )
                if resp.status_code >= 400:
                    raise MediaGenInvocationError(
                        f"视频生成任务创建失败 HTTP {resp.status_code}：{resp.text[:240]}"
                    )
                task_info = resp.json()
                video_url = _extract_video_url(task_info)
                task_id = str(task_info.get("id") or "").strip() if isinstance(task_info, dict) else ""
                if not video_url and not task_id:
                    raise MediaGenInvocationError("视频生成服务未返回任务 ID 或视频地址。")

                if not video_url:
                    status_url = f"{create_url}/{task_id}"
                    for _ in range(max_polls):
                        await asyncio.sleep(poll_interval_seconds)
                        poll_resp = await client.get(status_url, headers=headers)
                        if poll_resp.status_code >= 400:
                            raise MediaGenInvocationError(
                                f"查询视频任务状态失败 HTTP {poll_resp.status_code}：{poll_resp.text[:200]}"
                            )
                        poll_body = poll_resp.json()
                        st = str(poll_body.get("status") or "").lower()
                        if st in {"succeeded", "completed", "success"}:
                            video_url = _extract_video_url(poll_body)
                            break
                        if st in {"failed", "error", "cancelled", "canceled"}:
                            err_obj = poll_body.get("error") or poll_body
                            raise MediaGenInvocationError(f"视频生成任务失败：{str(err_obj)[:220]}")
                    if not video_url:
                        raise MediaGenInvocationError("视频生成任务等待超时，请稍后重试。")

                dl = await client.get(video_url)
                if dl.status_code >= 400:
                    raise MediaGenInvocationError(f"下载生成视频失败 HTTP {dl.status_code}")
                video_bytes = dl.content
            else:
                gen_url = f"{base_url}/videos/generations"
                resp = await client.post(
                    gen_url,
                    headers=headers,
                    json={"model": model, "prompt": clean_prompt},
                )
                if resp.status_code >= 400:
                    raise MediaGenInvocationError(
                        f"视频生成接口返回 HTTP {resp.status_code}：{resp.text[:240]}"
                    )
                body = resp.json()
                items = body.get("data") if isinstance(body, dict) else None
                first = items[0] if isinstance(items, list) and items else (body if isinstance(body, dict) else {})
                if isinstance(first, dict) and isinstance(first.get("b64_json"), str) and first["b64_json"]:
                    video_bytes = base64.b64decode(first["b64_json"])
                else:
                    video_url = _extract_video_url(body)
                    task_id = str(body.get("id") or "").strip() if isinstance(body, dict) else ""
                    if not video_url and task_id:
                        for _ in range(max_polls):
                            await asyncio.sleep(poll_interval_seconds)
                            poll_resp = await client.get(f"{gen_url}/{task_id}", headers=headers)
                            if poll_resp.status_code >= 400:
                                raise MediaGenInvocationError(
                                    f"查询视频状态失败 HTTP {poll_resp.status_code}：{poll_resp.text[:200]}"
                                )
                            poll_body = poll_resp.json()
                            st = str(poll_body.get("status") or "").lower()
                            if st in {"succeeded", "completed", "success"}:
                                video_url = _extract_video_url(poll_body)
                                break
                            if st in {"failed", "error", "cancelled", "canceled"}:
                                raise MediaGenInvocationError(f"视频生成失败：{str(poll_body)[:220]}")
                    if video_url:
                        dl = await client.get(video_url)
                        if dl.status_code >= 400:
                            raise MediaGenInvocationError(f"下载生成视频失败 HTTP {dl.status_code}")
                        video_bytes = dl.content
    except MediaGenInvocationError:
        raise
    except Exception as exc:
        raise MediaGenInvocationError(f"调用视频生成服务失败：{exc}") from exc

    if not video_bytes:
        raise MediaGenInvocationError("视频生成服务未返回有效视频数据。")

    media_dir.mkdir(parents=True, exist_ok=True)
    filename = f"gen_vid_{uuid4().hex[:12]}.mp4"
    (media_dir / filename).write_bytes(video_bytes)

    clean_title = (title or "刚拍的小视频").strip()[:60]
    if save_to_db and db is not None:
        return db.create_media_asset(
            media_type="video",
            title=clean_title,
            filename=filename,
            mime_type="video/mp4",
            byte_size=len(video_bytes),
            scene_description=clean_prompt[:240],
            trigger_keywords=trigger_keywords or [],
            proactive_enabled=bool(trigger_keywords),
            cooldown_turns=4,
            is_builtin=False,
        )

    return {
        "id": f"preview_{uuid4().hex[:8]}",
        "media_type": "video",
        "title": clean_title,
        "filename": filename,
        "mime_type": "video/mp4",
        "byte_size": len(video_bytes),
        "url": f"/media/{filename}",
    }
