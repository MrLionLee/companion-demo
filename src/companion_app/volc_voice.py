"""Multi-provider ASR & TTS voice engine for Web companion chat.

Supported ASR providers:
1. `volcengine` (default): Volcengine Seed-ASR SAUC v1 binary streaming WebSocket
   (supports both App ID + Access Token and unified X-Api-Key)
2. `openai_compatible`: Standard `POST {base_url}/audio/transcriptions` (Whisper / SenseVoice / Groq)
   wrapping 16kHz 16-bit mono PCM in a 44-byte RIFF WAV header
3. `browser_web_speech`: Recognition runs in the browser

Supported TTS providers:
1. `volcengine` (default): Volcengine Seed-TTS V3 unidirectional streaming + V1 HTTP fallback
2. `openai_compatible`: Standard `POST {base_url}/audio/speech`
3. `edge_neural`: Zero-key neural sweet female voice (`zh-CN-XiaoyiNeural` / `zh-CN-XiaoxiaoNeural`)
   with emotion-aware prosody tuning for instant out-of-the-box voice experience
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode
from uuid import uuid4

import httpx
import websockets

EMOTION_DIRECTIONS: dict[str, str] = {
    "gentle": "用温柔自然、放松亲切的恋人日常聊天语气说，像在手机微信里轻声说话",
    "happy": "带着开心弯眼笑的轻快语气说，自然不夸张",
    "caring": "用关切心疼、轻柔体贴的语气说",
    "playful": "带一点俏皮撒娇和小得意的语气说，自然灵动",
    "shy": "带一点不好意思的轻声柔和语气说",
    "sleepy": "用慵懒放松的晚安轻柔语气说",
}

EDGE_EMOTION_PROSODY: dict[str, tuple[int, str]] = {
    "gentle": (0, "+1Hz"),
    "happy": (5, "+3Hz"),
    "caring": (-3, "+0Hz"),
    "playful": (4, "+4Hz"),
    "shy": (-4, "+2Hz"),
    "sleepy": (-8, "-2Hz"),
}


class VoiceServiceNotConfiguredError(RuntimeError):
    """Raised when ASR or TTS credentials are missing."""


class VoiceServiceInvocationError(RuntimeError):
    """Raised when ASR or TTS upstream returns an error."""


# ============================================================================
# PCM -> WAV Helper for OpenAI-compatible /audio/transcriptions
# ============================================================================
def pcm16le_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    data_size = len(pcm_bytes)
    riff_header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return riff_header + pcm_bytes


def _normalize_voice_base_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    for suffix in ("/audio/transcriptions", "/audio/speech", "/chat/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


# ============================================================================
# Volcengine SAUC v1 Binary Frame Protocol (for Seed-ASR streaming WebSocket)
# ============================================================================
PROTOCOL_HEADER_BYTE0 = 0x11
MSG_FULL_CLIENT_REQUEST = 0b0001
MSG_AUDIO_ONLY = 0b0010
MSG_SERVER_RESULT = 0b1001
MSG_SERVER_ACK = 0b1011
MSG_SERVER_ERROR = 0b1111
SERIALIZATION_JSON = 0b0001
COMPRESSION_NONE = 0b0000
FLAG_SEQUENCE_PRESENT = 0b0001
FLAG_LAST_PACKAGE = 0b0010


def build_sauc_frame(msg_type: int, flags: int, payload: bytes) -> bytes:
    header = bytes([
        PROTOCOL_HEADER_BYTE0,
        ((msg_type & 0x0F) << 4) | (flags & 0x0F),
        (SERIALIZATION_JSON << 4) | COMPRESSION_NONE,
        0x00,
    ])
    return header + struct.pack(">I", len(payload)) + payload


def build_asr_init_frame(uid: str) -> bytes:
    req = {
        "user": {"uid": uid},
        "audio": {"format": "pcm", "codec": "raw", "rate": 16000, "bits": 16, "channel": 1},
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_nonstream": True,
            "enable_punc": True,
            "show_utterances": True,
            "result_type": "single",
            "end_window_size": 800,
        },
    }
    return build_sauc_frame(MSG_FULL_CLIENT_REQUEST, 0b0000, json.dumps(req).encode("utf-8"))


def build_asr_audio_frame(pcm_bytes: bytes, is_last: bool = False) -> bytes:
    return build_sauc_frame(MSG_AUDIO_ONLY, FLAG_LAST_PACKAGE if is_last else 0b0000, pcm_bytes)


def parse_sauc_server_frame(data: bytes) -> dict[str, Any]:
    if len(data) < 4:
        return {"kind": "ignore"}
    header_words = data[0] & 0x0F
    header_size = header_words * 4
    if len(data) < header_size:
        return {"kind": "ignore"}

    msg_type = (data[1] >> 4) & 0x0F
    flags = data[1] & 0x0F

    if msg_type == MSG_SERVER_ACK:
        return {"kind": "ignore"}
    offset = header_size

    if msg_type == MSG_SERVER_ERROR:
        if len(data) < offset + 8:
            return {"kind": "error", "message": "火山 ASR 返回协议错误帧"}
        code = struct.unpack(">I", data[offset : offset + 4])[0]
        payload_len = struct.unpack(">I", data[offset + 4 : offset + 8])[0]
        raw_msg = data[offset + 8 : offset + 8 + payload_len].decode("utf-8", errors="replace")
        return {"kind": "error", "code": code, "message": raw_msg[:240]}

    if msg_type != MSG_SERVER_RESULT:
        return {"kind": "ignore"}

    if flags & FLAG_SEQUENCE_PRESENT:
        if len(data) < offset + 4:
            return {"kind": "ignore"}
        offset += 4
    if len(data) < offset + 4:
        return {"kind": "ignore"}
    payload_len = struct.unpack(">I", data[offset : offset + 4])[0]
    offset += 4
    payload_bytes = data[offset : offset + payload_len]
    try:
        obj = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"kind": "ignore"}

    if isinstance(obj, dict) and obj.get("error"):
        return {"kind": "error", "message": str(obj.get("error"))[:240]}

    result = obj.get("result") if isinstance(obj, dict) else None
    if result is None and isinstance(obj, dict) and isinstance(obj.get("payload_msg"), dict):
        result = obj["payload_msg"].get("result")
    if not isinstance(result, dict):
        return {"kind": "ignore"}

    text = str(result.get("text") or "")
    utterances = result.get("utterances")
    if not text and isinstance(utterances, list):
        text = "".join(str(u.get("text") or "") for u in utterances if isinstance(u, dict))

    return {
        "kind": "result",
        "text": text,
        "utterances": utterances if isinstance(utterances, list) else [],
        "is_last": bool(flags & FLAG_LAST_PACKAGE),
    }


def volc_asr_diagnostic(code: int | None, detail: str = "") -> str:
    if code == 45000001 or "45000001" in detail or "resource not granted" in detail.lower():
        return (
            "火山 ASR 资源未授权（45000001 / resource not granted）。请核对应用开通的 Resource ID："
            "小时版 volc.seedasr.sauc.duration，并发版 volc.seedasr.sauc.concurrent。"
        )
    if code in (401, 403):
        return (
            f"火山 ASR 鉴权失败（HTTP {code}）。请核对语音控制台的 APP ID + Access Token，"
            "切勿误填 IAM AK/SK。单 API Key 请选用独立鉴权模式，不要填进 Access Token。"
        )
    return f"火山 ASR 请求失败（错误码 {code}）。" if code else "火山 ASR 连接失败，请检查网络和 WebSocket 地址。"


def volc_connection_error(exc: Exception) -> str:
    # 握手响应可能带有含短卡的 URL，仅将状态码与已知诊断返回客户端。
    response = getattr(exc, "response", None)
    if isinstance(exc, TimeoutError):
        return "火山 ASR 服务响应超时，请稍后再试。"
    detail = str(response.body) if response is not None else str(exc)
    return volc_asr_diagnostic(getattr(response, "status_code", None), detail)


async def fetch_asr_sts_jwt(app_id: str, access_token: str) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                "https://openspeech.bytedance.com/api/v1/sts/token",
                headers={"Authorization": f"Bearer; {access_token}"},
                json={"appid": app_id, "duration": 900},
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    token = payload.get("jwt_token") if isinstance(payload, dict) else None
    return token.strip() if isinstance(token, str) and token.strip() else None


async def resolve_asr_target(asr_cfg: dict[str, Any]) -> tuple[str, dict[str, str]]:
    if asr_cfg.get("provider") == "browser_web_speech":
        raise VoiceServiceNotConfiguredError("已选择浏览器原生识别，请前往陪伴对话页使用麦克风。")
    ws_url = str(asr_cfg.get("ws_url") or "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async").strip()
    resource_id = str(asr_cfg.get("resource_id") or "volc.seedasr.sauc.duration").strip()
    auth_mode = str(asr_cfg.get("auth_mode") or "app_token").strip()
    api_key = str(asr_cfg.get("api_key") or "").strip()
    app_id = str(asr_cfg.get("app_id") or "").strip()
    access_token = str(asr_cfg.get("access_token") or "").strip()

    headers: dict[str, str] = {
        "X-Api-Resource-Id": resource_id,
        "X-Api-Connect-Id": str(uuid4()),
    }
    if (auth_mode == "api_key" and api_key) or (api_key and not (app_id and access_token)):
        headers["X-Api-Key"] = api_key
    elif app_id and access_token:
        jwt = await fetch_asr_sts_jwt(app_id, access_token)
        if jwt:
            query = urlencode(
                {"api_resource_id": resource_id, "api_appid": app_id, "api_access_key": f"Jwt; {jwt}"},
                quote_via=quote,
            )
            separator = "&" if "?" in ws_url else "?"
            return f"{ws_url}{separator}{query}", {"X-Api-Connect-Id": headers["X-Api-Connect-Id"]}
        headers["X-Api-App-Key"] = app_id
        headers["X-Api-Access-Key"] = access_token
    else:
        raise VoiceServiceNotConfiguredError(
            "语音识别尚未配置：请前往管理后台「AI 服务设置」填写 ASR 凭据（文字聊天正常可用）。"
        )
    return ws_url, headers


def ensure_openai_asr_configured(asr_cfg: dict[str, Any]) -> tuple[str, str, str]:
    api_key = str(asr_cfg.get("api_key") or "").strip()
    base_url = _normalize_voice_base_url(str(asr_cfg.get("base_url") or ""))
    model = str(asr_cfg.get("model") or "").strip()
    if not api_key or not base_url or not model:
        raise VoiceServiceNotConfiguredError(
            "语音识别尚未配置完整：请在管理后台填写 OpenAI 兼容 ASR 的 API Key、接口地址和模型名（文字聊天正常可用）。"
        )
    return api_key, base_url, model


async def _transcribe_pcm_via_openai_compatible(pcm_bytes: bytes, asr_cfg: dict[str, Any]) -> str:
    api_key, base_url, model = ensure_openai_asr_configured(asr_cfg)
    wav_bytes = pcm16le_to_wav_bytes(pcm_bytes, sample_rate=16000)
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.post(
                f"{base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                data={"model": model},
            )
            if resp.status_code >= 400:
                raise VoiceServiceInvocationError(
                    f"语音识别接口返回 HTTP {resp.status_code}：{resp.text[:220]}"
                )
            payload = resp.json()
            text = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
    except VoiceServiceInvocationError:
        raise
    except Exception as exc:
        raise VoiceServiceInvocationError(f"调用 OpenAI 兼容语音识别失败：{exc}") from exc

    if not text:
        raise VoiceServiceInvocationError("没有听清刚才这段话，可以靠近麦克风再试一次～")
    return text


async def transcribe_pcm_via_volc(pcm_bytes: bytes, asr_cfg: dict[str, Any]) -> str:
    """Transcribe 16kHz 16-bit mono PCM audio via configured ASR provider."""
    if not pcm_bytes:
        raise VoiceServiceInvocationError("未采集到有效语音内容，请按住麦克风说话后再松开。")

    provider = str(asr_cfg.get("provider") or "volcengine").strip()
    if provider == "openai_compatible":
        return await _transcribe_pcm_via_openai_compatible(pcm_bytes, asr_cfg)

    ws_url, headers = await resolve_asr_target(asr_cfg)
    uid = f"companion_{uuid4().hex[:10]}"
    latest_text = ""
    confirmed_parts: list[str] = []
    seen_ends: set[int] = set()

    try:
        async with websockets.connect(
            ws_url,
            additional_headers=headers,
            open_timeout=10,
            close_timeout=5,
            max_size=4 * 1024 * 1024,
        ) as ws:
            await ws.send(build_asr_init_frame(uid))
            chunk_size = 6400  # 200ms of 16kHz 16-bit mono PCM
            for offset in range(0, len(pcm_bytes), chunk_size):
                await ws.send(build_asr_audio_frame(pcm_bytes[offset : offset + chunk_size], is_last=False))
            await ws.send(build_asr_audio_frame(b"", is_last=True))

            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=30)
                if not isinstance(raw, bytes):
                    continue
                parsed = parse_sauc_server_frame(raw)
                if parsed["kind"] == "error":
                    raise VoiceServiceInvocationError(volc_asr_diagnostic(parsed.get("code"), parsed["message"]))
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
                        latest_text = "".join(confirmed_parts) + "".join(pending_tail)
                    elif parsed.get("text"):
                        latest_text = str(parsed["text"])
                    if parsed.get("is_last"):
                        break
    except VoiceServiceInvocationError:
        raise
    except Exception as exc:
        raise VoiceServiceInvocationError(volc_connection_error(exc)) from exc

    cleaned = latest_text.strip()
    if not cleaned:
        raise VoiceServiceInvocationError("没有听清刚才这段话，可以靠近麦克风再试一次～")
    return cleaned


async def test_asr_connectivity(asr_cfg: dict[str, Any]) -> dict[str, Any]:
    """Send 0.2s silent audio to verify ASR credentials & gateway handshake."""
    provider = str(asr_cfg.get("provider") or "volcengine").strip()
    if provider == "browser_web_speech":
        return {"ok": True, "message": "已启用浏览器端原生语音识别，可前往 5202 点击麦克风或按住说话体验。"}
    silence = b"\x00" * 6400

    if provider == "openai_compatible":
        api_key, base_url, model = ensure_openai_asr_configured(asr_cfg)
        wav_bytes = pcm16le_to_wav_bytes(silence, sample_rate=16000)
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.post(
                    f"{base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": ("probe.wav", wav_bytes, "audio/wav")},
                    data={"model": model},
                )
                if resp.status_code >= 400:
                    raise VoiceServiceInvocationError(
                        f"ASR 接口鉴权或模型报错 HTTP {resp.status_code}：{resp.text[:200]}"
                    )
            return {"ok": True, "message": f"OpenAI 兼容 ASR ({model}) 握手与鉴权通过"}
        except VoiceServiceInvocationError:
            raise
        except Exception as exc:
            raise VoiceServiceInvocationError(f"OpenAI 兼容 ASR 连接失败：{exc}") from exc

    ws_url, headers = await resolve_asr_target(asr_cfg)
    uid = f"probe_{uuid4().hex[:8]}"
    try:
        async with websockets.connect(
            ws_url,
            additional_headers=headers,
            open_timeout=8,
            close_timeout=4,
        ) as ws:
            await ws.send(build_asr_init_frame(uid))
            await ws.send(build_asr_audio_frame(silence, is_last=True))
            async with asyncio.timeout(10):
                while True:
                    raw = await ws.recv()
                    if isinstance(raw, bytes):
                        parsed = parse_sauc_server_frame(raw)
                        if parsed["kind"] == "error":
                            raise VoiceServiceInvocationError(volc_asr_diagnostic(parsed.get("code"), parsed["message"]))
                        if parsed["kind"] == "result" and parsed["is_last"]:
                            break
        return {"ok": True, "message": "火山引擎 ASR WebSocket 握手与鉴权通过"}
    except VoiceServiceInvocationError:
        raise
    except Exception as exc:
        raise VoiceServiceInvocationError(volc_connection_error(exc)) from exc


# ============================================================================
# TTS Engines (Volcengine Seed-TTS / OpenAI Compatible / Edge Neural Experience)
# ============================================================================
def _v3_tts_url(endpoint_url: str) -> str:
    raw = (endpoint_url or "").strip() or "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
    return raw


def _v1_tts_url(endpoint_url: str) -> str:
    raw = (endpoint_url or "").strip()
    if "/api/v3/" in raw:
        return raw.split("/api/v3/")[0].rstrip("/") + "/api/v1/tts"
    if raw.endswith("/api/v1/tts"):
        return raw
    return "https://openspeech.bytedance.com/api/v1/tts"


def _candidate_resources(configured_resource: str, speaker: str) -> list[str]:
    res = (configured_resource or "seed-tts-2.0").strip()
    candidates = [res]
    if speaker.startswith("S_"):
        for fallback in ("seed-icl-2.0", "volc.megatts.default", "seed-icl-1.0"):
            if fallback not in candidates:
                candidates.append(fallback)
    elif "_uranus_bigtts" in speaker and "seed-tts-2.0" not in candidates:
        candidates.append("seed-tts-2.0")
    return candidates


async def _decode_v3_stream(response: httpx.Response) -> bytes:
    decoder = json.JSONDecoder()
    audio = bytearray()
    pending = ""
    async for chunk in response.aiter_text():
        pending = (pending + chunk).lstrip()
        while pending:
            if pending.startswith("data:"):
                pending = pending[5:].lstrip()
            try:
                frame, end = decoder.raw_decode(pending)
            except json.JSONDecodeError:
                break
            if isinstance(frame, dict):
                code = frame.get("code", 0)
                if code not in (0, 20000000):
                    raise VoiceServiceInvocationError(
                        f"火山 Seed-TTS 错误 (code={code})：{frame.get('message', '未知错误')}"
                    )
                b64 = frame.get("data")
                if isinstance(b64, str) and b64:
                    audio.extend(base64.b64decode(b64))
            pending = pending[end:].lstrip()
    return bytes(audio)


async def _synthesize_via_edge_neural(
    *,
    clean_text: str,
    emotion: str,
    tts_cfg: dict[str, Any],
    audio_dir: Path,
) -> dict[str, Any]:
    try:
        import edge_tts
    except ImportError as exc:
        raise VoiceServiceInvocationError("未安装 edge-tts 语音引擎依赖。") from exc

    edge_voice = str(tts_cfg.get("edge_voice") or "zh-CN-XiaoyiNeural").strip() or "zh-CN-XiaoyiNeural"
    speed_ratio = float(tts_cfg.get("speed_ratio") or 1.0)
    emo_rate_delta, pitch = EDGE_EMOTION_PROSODY.get(emotion, (0, "+1Hz"))
    pct = int(round((speed_ratio - 1.0) * 100)) + emo_rate_delta
    rate_str = f"{pct:+d}%"

    audio_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"edge|{edge_voice}|{rate_str}|{pitch}|{clean_text}".encode("utf-8")
    ).hexdigest()[:20]
    filename = f"tts_{digest}.mp3"
    out_file = audio_dir / filename
    if out_file.exists() and out_file.stat().st_size > 128:
        return {
            "audio_url": f"/media/audio/{filename}",
            "mime_type": "audio/mpeg",
            "voice_type": edge_voice,
            "cached": True,
        }

    try:
        comm = edge_tts.Communicate(text=clean_text, voice=edge_voice, rate=rate_str, pitch=pitch)
        await comm.save(str(out_file))
    except Exception as exc:
        raise VoiceServiceInvocationError(f"神经网络语音合成失败：{exc}") from exc

    if not out_file.exists() or out_file.stat().st_size < 128:
        raise VoiceServiceInvocationError("神经网络语音合成未生成有效音频数据。")

    return {
        "audio_url": f"/media/audio/{filename}",
        "mime_type": "audio/mpeg",
        "voice_type": edge_voice,
        "cached": False,
    }


async def _synthesize_via_openai_compatible(
    *,
    clean_text: str,
    tts_cfg: dict[str, Any],
    audio_dir: Path,
) -> dict[str, Any]:
    api_key = str(tts_cfg.get("api_key") or "").strip()
    base_url = _normalize_voice_base_url(str(tts_cfg.get("base_url") or ""))
    model = str(tts_cfg.get("model") or "").strip()
    voice = str(tts_cfg.get("voice_type") or "nova").strip() or "nova"
    speed_ratio = float(tts_cfg.get("speed_ratio") or 1.0)

    if not api_key or not base_url or not model:
        raise VoiceServiceNotConfiguredError(
            "语音合成尚未配置完整：请在管理后台填写 OpenAI 兼容 TTS 的 API Key、接口地址和模型名（已自动保留文字回复）。"
        )

    audio_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"oai|{base_url}|{model}|{voice}|{speed_ratio:.2f}|{clean_text}".encode("utf-8")
    ).hexdigest()[:20]
    filename = f"tts_{digest}.mp3"
    out_file = audio_dir / filename
    if out_file.exists() and out_file.stat().st_size > 128:
        return {
            "audio_url": f"/media/audio/{filename}",
            "mime_type": "audio/mpeg",
            "voice_type": voice,
            "cached": True,
        }

    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.post(
                f"{base_url}/audio/speech",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "input": clean_text,
                    "voice": voice,
                    "speed": speed_ratio,
                    "response_format": "mp3",
                },
            )
            if resp.status_code >= 400:
                raise VoiceServiceInvocationError(
                    f"语音合成接口返回 HTTP {resp.status_code}：{resp.text[:220]}"
                )
            audio_bytes = resp.content
    except VoiceServiceInvocationError:
        raise
    except Exception as exc:
        raise VoiceServiceInvocationError(f"调用 OpenAI 兼容语音合成失败：{exc}") from exc

    if not audio_bytes:
        raise VoiceServiceInvocationError("语音合成接口未返回有效音频数据。")

    out_file.write_bytes(audio_bytes)
    return {
        "audio_url": f"/media/audio/{filename}",
        "mime_type": "audio/mpeg",
        "voice_type": voice,
        "cached": False,
    }


async def synthesize_speech(
    *,
    text: str,
    emotion: str,
    tts_cfg: dict[str, Any],
    audio_dir: Path,
) -> dict[str, Any]:
    """Synthesize spoken audio using configured TTS provider and cache MP3 locally."""
    clean_text = " ".join((text or "").split()).strip()
    if not clean_text:
        raise VoiceServiceInvocationError("语音合成文本不能为空。")

    provider = str(tts_cfg.get("provider") or "volcengine").strip()
    if provider == "edge_neural":
        return await _synthesize_via_edge_neural(
            clean_text=clean_text,
            emotion=emotion,
            tts_cfg=tts_cfg,
            audio_dir=audio_dir,
        )
    if provider == "openai_compatible":
        return await _synthesize_via_openai_compatible(
            clean_text=clean_text,
            tts_cfg=tts_cfg,
            audio_dir=audio_dir,
        )

    auth_mode = str(tts_cfg.get("auth_mode") or "app_token").strip()
    api_key = str(tts_cfg.get("api_key") or "").strip()
    app_id = str(tts_cfg.get("app_id") or "").strip()
    access_token = str(tts_cfg.get("access_token") or "").strip()
    speaker = str(tts_cfg.get("voice_type") or "zh_female_vv_uranus_bigtts").strip()
    resource_id = str(tts_cfg.get("resource_id") or "seed-tts-2.0").strip()
    endpoint_url = str(tts_cfg.get("endpoint_url") or "").strip()
    speed_ratio = float(tts_cfg.get("speed_ratio") or 1.0)

    use_api_key = (auth_mode == "api_key" and bool(api_key)) or (bool(api_key) and not (app_id and access_token))
    use_app_token = bool(app_id and access_token)
    if not use_api_key and not use_app_token:
        raise VoiceServiceNotConfiguredError(
            "语音合成尚未配置：请前往管理后台「AI 服务设置」填写火山 TTS 凭据或切换体验音色（已自动保留文字回复）。"
        )

    audio_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"{speaker}|{speed_ratio:.2f}|{emotion}|{clean_text}".encode("utf-8")
    ).hexdigest()[:20]
    filename = f"tts_{digest}.mp3"
    out_file = audio_dir / filename
    if out_file.exists() and out_file.stat().st_size > 128:
        return {
            "audio_url": f"/media/audio/{filename}",
            "mime_type": "audio/mpeg",
            "voice_type": speaker,
            "cached": True,
        }

    direction = EMOTION_DIRECTIONS.get(emotion, EMOTION_DIRECTIONS["gentle"])
    v3_payload: dict[str, Any] = {
        "user": {"uid": "companion_web_user"},
        "req_params": {
            "text": clean_text,
            "speaker": speaker,
            "audio_params": {
                "format": "mp3",
                "sample_rate": 24000,
                "speech_rate": int(round((speed_ratio - 1.0) * 50)),
            },
            "additions": json.dumps(
                {
                    "explicit_language": "crosslingual",
                    "context_texts": [direction],
                },
                ensure_ascii=False,
            ),
        },
    }

    last_error = ""
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
        # 1) Try Seed-TTS V3 streaming endpoint unless speaker is classic V1 BV* in app_token mode
        if not (speaker.startswith("BV") and use_app_token and not use_api_key):
            for res_candidate in _candidate_resources(resource_id, speaker):
                headers: dict[str, str] = {
                    "Content-Type": "application/json",
                    "X-Api-Resource-Id": res_candidate,
                    "X-Api-Request-Id": str(uuid4()),
                }
                if use_api_key:
                    headers["X-Api-Key"] = api_key
                else:
                    headers["X-Api-App-Id"] = app_id
                    headers["X-Api-Access-Key"] = access_token
                try:
                    async with client.stream(
                        "POST", _v3_tts_url(endpoint_url), headers=headers, json=v3_payload
                    ) as resp:
                        if resp.status_code >= 400:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                            last_error = f"HTTP {resp.status_code}: {err_body}"
                            continue
                        audio_bytes = await _decode_v3_stream(resp)
                        if audio_bytes:
                            out_file.write_bytes(audio_bytes)
                            return {
                                "audio_url": f"/media/audio/{filename}",
                                "mime_type": "audio/mpeg",
                                "voice_type": speaker,
                                "cached": False,
                            }
                except VoiceServiceInvocationError as exc:
                    last_error = str(exc)
                except httpx.HTTPError as exc:
                    last_error = str(exc)

        # 2) Fallback to Volcengine V1 /api/v1/tts when AppID + Access Token are provided
        if use_app_token:
            cluster = "volcano_icl" if speaker.startswith("S_") else "volcano_tts"
            v1_speaker = speaker if speaker.startswith(("BV", "S_")) else "BV700_V2_streaming"
            try:
                resp = await client.post(
                    _v1_tts_url(endpoint_url),
                    headers={"Authorization": f"Bearer;{access_token}"},
                    json={
                        "app": {"appid": app_id, "token": "access_token", "cluster": cluster},
                        "user": {"uid": "companion_web_user"},
                        "audio": {
                            "voice_type": v1_speaker,
                            "encoding": "mp3",
                            "speed_ratio": speed_ratio,
                        },
                        "request": {
                            "reqid": str(uuid4()),
                            "text": clean_text,
                            "operation": "query",
                        },
                    },
                )
                if resp.is_success:
                    payload = resp.json()
                    if isinstance(payload, dict) and payload.get("code") in (0, 3000) and isinstance(payload.get("data"), str):
                        audio_bytes = base64.b64decode(payload["data"])
                        if audio_bytes:
                            out_file.write_bytes(audio_bytes)
                            return {
                                "audio_url": f"/media/audio/{filename}",
                                "mime_type": "audio/mpeg",
                                "voice_type": v1_speaker,
                                "cached": False,
                            }
                    last_error = f"V1 返回错误：{str(payload)[:200]}"
                else:
                    last_error = f"V1 HTTP {resp.status_code}: {resp.text[:200]}"
            except httpx.HTTPError as exc:
                last_error = str(exc)

    raise VoiceServiceInvocationError(f"火山语音合成失败（{last_error or '未返回音频数据'}）")
