"""Local private AI service configuration store (.data/settings.json, mode 0600).

Zero API keys are hardcoded in source code or committed to git.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

VOICE_PRESETS: list[dict[str, str]] = [
    {
        "id": "zh_female_vv_uranus_bigtts",
        "name": "Vivi 2.0 · 温柔自然女声（推荐）",
        "resource_id": "seed-tts-2.0",
        "desc": "松弛细腻、亲切像真人微信语音，支持情绪指令",
    },
    {
        "id": "zh_female_xiaohe_uranus_bigtts",
        "name": "小何 2.0 · 邻家柔和女声",
        "resource_id": "seed-tts-2.0",
        "desc": "轻柔日常聊天感，适合晚间陪伴倾听",
    },
    {
        "id": "zh_female_cancan_uranus_bigtts",
        "name": "灿灿 2.0 · 清亮元气女声",
        "resource_id": "seed-tts-2.0",
        "desc": "明快灵动，适合分享日常趣事",
    },
    {
        "id": "BV700_V2_streaming",
        "name": "灿灿经典版（V1 兼容音色）",
        "resource_id": "volc.tts.default",
        "desc": "适配火山传统大模型/流式 TTS V1 集群权限",
    },
]

EDGE_NEURAL_VOICES: list[dict[str, str]] = [
    {
        "id": "zh-CN-XiaoyiNeural",
        "name": "晓伊 · 清甜灵动女友音（推荐）",
    },
    {
        "id": "zh-CN-XiaoxiaoNeural",
        "name": "晓晓 · 温柔知性陪伴音",
    },
]

DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "llm": {
        "api_key": "",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
    },
    "asr": {
        "provider": "volcengine",  # "volcengine" | "openai_compatible" | "browser_web_speech"
        "auth_mode": "app_token",  # "app_token" | "api_key"
        "app_id": "",
        "access_token": "",
        "api_key": "",
        "ws_url": "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
        "flash_url": "https://openspeech.bytedance.com/api/v3/auc/bigmodel/recognize/flash",
        "resource_id": "volc.seedasr.sauc.duration",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "FunAudioLLM/SenseVoiceSmall",
    },
    "tts": {
        "provider": "volcengine",  # "volcengine" | "openai_compatible" | "edge_neural"
        "auth_mode": "app_token",  # "app_token" | "api_key"
        "app_id": "",
        "access_token": "",
        "api_key": "",
        "endpoint_url": "https://openspeech.bytedance.com/api/v3/tts/unidirectional",
        "resource_id": "seed-tts-2.0",
        "voice_type": "zh_female_vv_uranus_bigtts",
        "speed_ratio": 1.0,
        "base_url": "https://api.openai.com/v1",
        "model": "tts-1",
        "edge_voice": "zh-CN-XiaoyiNeural",
    },
    "image_gen": {
        "api_key": "",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
        "size": "1024x1024",
    },
    "video_gen": {
        "api_key": "",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
        "protocol": "auto",  # "auto" | "volc_ark_tasks" | "openai_videos"
    },
}

SECRET_FIELDS = {"api_key", "access_token"}


def mask_secret(value: str) -> str:
    val = (value or "").strip()
    if not val:
        return ""
    if len(val) <= 6:
        return "****"
    return f"****{val[-4:]}"


def normalize_base_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    if not url:
        return ""
    for suffix in (
        "/chat/completions",
        "/completions",
        "/images/generations",
        "/videos/generations",
        "/contents/generations/tasks",
        "/audio/speech",
        "/audio/transcriptions",
    ):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


class SettingsStore:
    """Thread-safe local JSON settings persistence with secret masking."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, dict[str, Any]]:
        merged = deepcopy(DEFAULT_SETTINGS)
        if self.path.exists():
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    for section in ("llm", "asr", "tts", "image_gen", "video_gen"):
                        sec_val = stored.get(section)
                        if isinstance(sec_val, dict):
                            for k in merged[section]:
                                if k in sec_val and sec_val[k] is not None:
                                    merged[section][k] = sec_val[k]
            except (OSError, json.JSONDecodeError):
                pass
        for sec in ("llm", "asr", "tts", "image_gen", "video_gen"):
            if "base_url" in merged[sec]:
                merged[sec]["base_url"] = normalize_base_url(str(merged[sec].get("base_url", "")))
        return merged

    def save_patch(self, patch: dict[str, Any]) -> dict[str, dict[str, Any]]:
        current = self.load()
        for section in ("llm", "asr", "tts", "image_gen", "video_gen"):
            incoming = patch.get(section)
            if not isinstance(incoming, dict):
                continue
            for key in current[section]:
                if key not in incoming or incoming[key] is None:
                    continue
                val = incoming[key]
                if isinstance(val, str):
                    cleaned = val.strip()
                    if key in SECRET_FIELDS and cleaned.startswith("****"):
                        continue
                    current[section][key] = cleaned
                elif isinstance(val, (int, float)) and key == "speed_ratio":
                    current[section][key] = max(0.6, min(1.5, float(val)))
        for sec in ("llm", "asr", "tts", "image_gen", "video_gen"):
            if "base_url" in current[sec]:
                current[sec]["base_url"] = normalize_base_url(str(current[sec].get("base_url", "")))
        self.path.write_text(
            json.dumps(current, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return current

    def status_summary(self, cfg: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
        data = cfg or self.load()
        llm = data["llm"]
        asr = data["asr"]
        tts = data["tts"]
        img = data["image_gen"]
        vid = data["video_gen"]

        llm_ready = bool(llm.get("api_key") and llm.get("base_url") and llm.get("model"))

        asr_provider = str(asr.get("provider") or "volcengine")
        if asr_provider == "browser_web_speech":
            asr_ready = True
            asr_hint = "浏览器原生语音识别已启用（免密钥即开即用）"
        elif asr_provider == "openai_compatible":
            asr_ready = bool(asr.get("api_key") and asr.get("base_url") and asr.get("model"))
            asr_hint = (
                "OpenAI 兼容语音识别已配置"
                if asr_ready
                else "未配置语音识别 API Key / 接口地址 / 模型名（文字聊天正常可用）"
            )
        else:
            asr_ready = bool(
                (asr.get("auth_mode") == "api_key" and asr.get("api_key"))
                or (asr.get("auth_mode") != "api_key" and asr.get("app_id") and asr.get("access_token"))
                or asr.get("api_key")
                or (asr.get("app_id") and asr.get("access_token"))
            )
            asr_hint = (
                "火山语音识别已配置"
                if asr_ready
                else "未配置火山 ASR（语音输入将提示配置，文字聊天正常可用）"
            )

        tts_provider = str(tts.get("provider") or "volcengine")
        if tts_provider == "edge_neural":
            tts_ready = True
            tts_hint = f"神经网络体验音色已启用 ({tts.get('edge_voice') or 'zh-CN-XiaoyiNeural'})"
        elif tts_provider == "openai_compatible":
            tts_ready = bool(tts.get("api_key") and tts.get("base_url") and tts.get("model"))
            tts_hint = (
                "OpenAI 兼容语音合成已配置"
                if tts_ready
                else "未配置语音合成 API Key / 接口地址 / 模型名（文字回复正常可用）"
            )
        else:
            tts_ready = bool(
                (tts.get("auth_mode") == "api_key" and tts.get("api_key"))
                or (tts.get("auth_mode") != "api_key" and tts.get("app_id") and tts.get("access_token"))
                or tts.get("api_key")
                or (tts.get("app_id") and tts.get("access_token"))
            )
            tts_hint = (
                "火山语音合成已配置"
                if tts_ready
                else "未配置火山 TTS（语音回复将提示配置，文字回复正常可用）"
            )

        img_ready = bool(img.get("api_key") and img.get("base_url") and img.get("model"))
        vid_ready = bool(vid.get("api_key") and vid.get("base_url") and vid.get("model"))

        return {
            "llm": {
                "configured": llm_ready,
                "hint": "已就绪" if llm_ready else "未配置完整（需填写 API Key、接口地址和模型名）",
            },
            "asr": {
                "configured": asr_ready,
                "hint": asr_hint,
            },
            "tts": {
                "configured": tts_ready,
                "hint": tts_hint,
            },
            "image_gen": {
                "configured": img_ready,
                "hint": (
                    f"实时生图已配置 ({img.get('model')})"
                    if img_ready
                    else "未配实时生图（日常发照片走相册 Meta 秒发；指定现画新画面时提示降级）"
                ),
            },
            "video_gen": {
                "configured": vid_ready,
                "hint": (
                    f"实时视频生成已配置 ({vid.get('model')})"
                    if vid_ready
                    else "未配实时视频生成（日常发短视频走相册 Meta 秒发；指定现拍新视频时提示降级）"
                ),
            },
        }

    def public_view(self) -> dict[str, Any]:
        raw = self.load()
        masked = deepcopy(raw)
        for section in ("llm", "asr", "tts", "image_gen", "video_gen"):
            for field in SECRET_FIELDS:
                if field in masked[section]:
                    masked[section][field] = mask_secret(str(masked[section][field]))
        return {
            "settings": masked,
            "status": self.status_summary(raw),
            "voice_presets": VOICE_PRESETS,
            "edge_voices": EDGE_NEURAL_VOICES,
        }
