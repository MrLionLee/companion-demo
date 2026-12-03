"""End-to-end offline & contract tests for companion-demo (Three-Layer Memory + Native Harness)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.datastructures import Headers
from fastapi.testclient import TestClient

from agent_harness.llm.types import AssistantMessage, ModelResponse, ModelToolCall, TokenUsage
from companion_app.main import create_app
from companion_app.media_gen import generate_image, generate_video
from companion_app.volc_voice import (
    FLAG_LAST_PACKAGE,
    MSG_SERVER_RESULT,
    MSG_SERVER_ERROR,
    PROTOCOL_HEADER_BYTE0,
    SERIALIZATION_JSON,
    build_asr_audio_frame,
    build_asr_init_frame,
    build_sauc_frame,
    parse_sauc_server_frame,
    pcm16le_to_wav_bytes,
)
from companion_app.wiki_memory import PersonalWikiMemory

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_internal_brand_and_zero_hardcoded_keys() -> None:
    """Ensure all source files in companion-demo are clean for external submission."""
    # Split the search terms so the scanner can check its own source as well.
    banned_brand = re.compile(
        "|".join(
            (
                "asta" + "rx",
                "xin" + "da",
                "ux" + "arts",
                "liyu" + "xiong",
                "yuxiong" + "li",
                "ulion" + "lee",
                "77077" + "46596",
                "101.35." + "235.31",
            )
        ),
        re.IGNORECASE,
    )
    hardcoded_key = re.compile(r"\b(sk-[A-Za-z0-9]{20,}|AKLT[A-Za-z0-9]{16,})\b")

    checked = 0
    extra_files = [
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "docker-compose.yml",
        REPO_ROOT / ".env.example",
        REPO_ROOT / "Makefile",
    ]
    paths = list(extra_files)
    for ext in ("*.py", "*.ts", "*.tsx", "*.html", "*.css", "*.md", "*.toml", "*.json", "*.yml"):
        paths.extend(REPO_ROOT.rglob(ext))

    for path in paths:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(
            rel.startswith(skip)
            for skip in (".venv/", "node_modules/", "dist/", ".data/", "pnpm-lock.yaml")
        ):
            continue
        text = path.read_text(encoding="utf-8")
        assert not banned_brand.search(text), f"Found banned brand/PII term in {rel}"
        assert not hardcoded_key.search(text), f"Found hardcoded key pattern in {rel}"
        checked += 1
    assert checked >= 20


def test_personal_wiki_memory_contradiction_hotwords_and_media_links(tmp_path: Path) -> None:
    """Verify Layer-2 Personal Wiki (.data/wiki/) Markdown storage, dynamic hotwords, media links & trash."""
    wiki_dir = tmp_path / "wiki"
    trash_dir = tmp_path / "trash"
    wiki = PersonalWikiMemory(wiki_dir, trash_dir)

    wiki.upsert_node(
        slug="preferences/diet-cilantro",
        title="饮食忌口",
        category="preferences",
        summary="不吃香菜",
        content="点外卖和吃火锅都不放香菜。",
        hotwords=["香菜", "忌口", "火锅", "点菜", "外卖"],
    )
    first_city = wiki.upsert_node(
        slug="profile/living-city",
        title="居住城市",
        category="profile",
        summary="目前住在北京",
        content="在北京海淀工作生活。",
        hotwords=["北京", "住哪", "城市", "定居"],
    )
    assert first_city["action"] == "created"

    # Contradictory update on same topic -> updates Markdown in-place & records superseded_summary!
    updated_city = wiki.upsert_node(
        slug="profile/living-city",
        title="居住城市",
        category="profile",
        summary="刚搬到上海定居",
        content="已经搬来上海徐汇定居啦。",
        hotwords=["上海", "搬家", "定居"],
        media_links=["media_house_01"],
    )
    assert updated_city["action"] == "updated"
    assert updated_city["summary"] == "刚搬到上海定居"
    assert updated_city["superseded_summary"] == "目前住在北京"
    assert "media_house_01" in updated_city["media_links"]

    # Reopen Wiki from disk to verify persistence & <wiki_memory_context> rendering
    wiki_reopened = PersonalWikiMemory(wiki_dir, trash_dir)
    ctx_block = wiki_reopened.render_wiki_memory_context()
    assert "<wiki_memory_context>" in ctx_block
    assert "刚搬到上海定居" in ctx_block

    # Dynamic hotword matching (Route A): "晚上吃火锅" hits preferences/diet-cilantro via associative hotword!
    hits = wiki_reopened.match_hotwords("晚上准备去吃火锅点菜啦")
    assert any(h["slug"] == "preferences/diet-cilantro" for h in hits)

    # Forget moves file to trash rather than destructive delete
    assert wiki_reopened.forget_node("preferences/diet-cilantro") is True
    assert any(trash_dir.glob("*.md"))


def test_settings_masking_and_graceful_degradation(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        boot = client.get("/api/bootstrap").json()
        assert boot["service_status"]["llm"]["configured"] is False
        assert boot["service_status"]["asr"]["configured"] is False
        assert boot["service_status"]["tts"]["configured"] is False
        assert len(boot["kb_qa_entries"]) >= 6  # 6 preset Girlfriend Brain QA+Meta entries

        chat_unconfigured = client.post("/api/chat/send", json={"text": "你好呀"})
        assert chat_unconfigured.status_code == 400
        assert "设置" in chat_unconfigured.json()["message"]

        asr_unconfigured = client.post("/api/voice/asr/recognize", content=b"\x00" * 3200)
        assert asr_unconfigured.status_code == 400
        assert "语音识别" in asr_unconfigured.json()["message"]

        saved = client.put(
            "/api/settings",
            json={
                "llm": {
                    "api_key": "test-secret-key-9876",
                    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                    "model": "doubao-seed-test",
                }
            },
        ).json()
        assert saved["status"]["llm"]["configured"] is True
        assert saved["settings"]["llm"]["api_key"] == "****9876"

        saved2 = client.put(
            "/api/settings",
            json={"llm": {"api_key": "****9876", "model": "doubao-seed-v2"}},
        ).json()
        assert saved2["status"]["llm"]["configured"] is True
        raw_loaded = app.state.settings_store.load()
        assert raw_loaded["llm"]["api_key"] == "test-secret-key-9876"
        assert raw_loaded["llm"]["model"] == "doubao-seed-v2"


def test_three_layer_pipeline_wiki_link_recall_kb_qa_meta_and_compaction(tmp_path: Path) -> None:
    """Verify Single-Root AgentRunner, JSONL Journal, Wiki Media Links, QA+Meta, Compaction & Proactive Care."""
    app = create_app(data_dir=tmp_path)

    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    def fake_call_model_for(
        spec: Any,
        messages: Any,
        tools: Any = None,
        max_tokens: Any = None,
        response_format: Any = None,
        on_delta: Any = None,
        thinking: bool = False,
        tool_choice: Any = None,
        observe_request: Any = None,
    ) -> ModelResponse:
        sys_prompt = str(messages[0].get("content") or "")
        last_human_idx = max(
            (
                idx
                for idx, m in enumerate(messages)
                if m.get("role") == "user" and not m.get("name")
            ),
            default=len(messages) - 1,
        )
        last_user = str(messages[last_human_idx].get("content") or "")
        has_tool_result = any(m.get("role") == "tool" for m in messages[last_human_idx + 1 :])
        usage = TokenUsage(prompt_tokens=320, completion_tokens=80, total_tokens=400)

        # 1) Session Compactor SingleAgent
        if "context_compactor" in sys_prompt:
            summary_md = (
                "## 近期话题与情绪氛围\n轻松温馨的日常聊天。\n"
                "## 已确认的重要事实与偏好\n养了一只猫叫年糕。\n"
                "## 约定与待跟进事项\n下周三（2026-12-09）参加重要面试。\n"
                "## 共同回忆与分享过的画面\n他发过年糕的照片，林晚分享过番茄牛腩面。\n"
                "## 当前对话自然延续点\n继续关心他的日常与面试准备。"
            )
            return ModelResponse(message=AssistantMessage(content=summary_md), finish_reason="stop", usage=usage)

        # 2) Proactive Follow-up SingleAgent
        if "主动关心他的开场短消息" in last_user:
            out = {
                "bubbles": [
                    {"text": "对了，你周三那个面试进展顺利吗？一直惦记着呢～", "emotion": "caring", "media_id": ""}
                ]
            }
            return ModelResponse(message=AssistantMessage(content=json.dumps(out, ensure_ascii=False)), finish_reason="stop", usage=usage)

        # 3) Child SingleAgent: Bubble Expression Editor
        if "bubble_expression_editor" in sys_prompt:
            # Extract first unlocked media_id from sys_prompt if present
            m_match = re.search(r'"media_id":\s*"([^"]+)"', sys_prompt)
            unlocked_id = m_match.group(1) if m_match else ""
            out = {
                "bubbles": [
                    {"text": "一直给你好好记着呢～", "emotion": "gentle", "media_id": ""},
                    {"text": "喏，给你看看这个画面！", "emotion": "happy", "media_id": unlocked_id},
                ]
            }
            return ModelResponse(message=AssistantMessage(content=json.dumps(out, ensure_ascii=False)), finish_reason="stop", usage=usage)

        # 4) Main CompanionAgent (AgentRunner.run with FunctionTools)
        if tools and not has_tool_result:
            # Case A: User sends cat photo + interview schedule -> call wiki_upsert twice!
            if "年糕" in last_user and "面试" in last_user:
                att_match = re.search(r"media_id=(media_[a-z0-9_]+)", last_user)
                att_id = att_match.group(1) if att_match else ""
                return ModelResponse(
                    message=AssistantMessage(
                        content="",
                        tool_calls=(
                            ModelToolCall(
                                id="call_w1",
                                name="wiki_upsert",
                                arguments=json.dumps(
                                    {
                                        "slug": "profile/pet-niangao",
                                        "title": "宠物猫年糕",
                                        "category": "profile",
                                        "summary": "养了一只可爱的猫叫年糕",
                                        "content": "他家里养了猫咪年糕，还发了照片给我。",
                                        "hotwords": ["年糕", "主子", "猫照片"],
                                        "event_date": "",
                                        "media_links": [att_id] if att_id else [],
                                    },
                                    ensure_ascii=False,
                                ),
                            ),
                            ModelToolCall(
                                id="call_w2",
                                name="wiki_upsert",
                                arguments=json.dumps(
                                    {
                                        "slug": "events/interview",
                                        "title": "下周三重要面试",
                                        "category": "events",
                                        "summary": "2026-12-09 参加重要面试",
                                        "content": "下周三有个重要面试。",
                                        "hotwords": ["面试", "简历", "offer"],
                                        "event_date": "2026-12-09",
                                        "media_links": [],
                                    },
                                    ensure_ascii=False,
                                ),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=usage,
                )

            # Case B: User triggers Route A Wiki hotword ("看看上次发你的年糕猫照片") -> call wiki_read!
            if "上次" in last_user and "年糕" in last_user:
                return ModelResponse(
                    message=AssistantMessage(
                        content="",
                        tool_calls=(
                            ModelToolCall(
                                id="call_r_wiki",
                                name="wiki_read",
                                arguments=json.dumps({"slug": "profile/pet-niangao"}, ensure_ascii=False),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=usage,
                )

            # Case C: User triggers Route B Girlfriend QA hotword ("好饿还没吃晚饭") -> call kb_qa_read!
            if "晚饭" in last_user or "饿" in last_user:
                return ModelResponse(
                    message=AssistantMessage(
                        content="",
                        tool_calls=(
                            ModelToolCall(
                                id="call_r_kb",
                                name="kb_qa_read",
                                arguments=json.dumps({"qa_id": "qa_builtin_dinner"}, ensure_ascii=False),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=usage,
                )

        return ModelResponse(
            message=AssistantMessage(content="我都记在小本本里啦，快看看这个～"),
            finish_reason="stop",
            usage=usage,
        )

    with patch("agent_harness.llm.client.call_model_for", side_effect=fake_call_model_for):
        with TestClient(app) as client:
            client.put(
                "/api/settings",
                json={
                    "llm": {
                        "api_key": "mock-key-123456",
                        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                        "model": "doubao-seed-mock",
                    }
                },
            )
            client.patch("/api/persona", json={"simulated_now": "2026-12-02T19:00:00", "receive_mode": "text"})

            # 1) Upload user's cat photo via /api/chat/upload and send Turn 1 -> archives into Wiki media_links!
            up_att = client.post(
                "/api/chat/upload",
                files={"file": ("niangao.png", io.BytesIO(png_1x1), "image/png")},
                data={"title": "年糕打哈欠"},
            ).json()["item"]

            r1 = client.post(
                "/api/chat/send",
                json={
                    "text": "给你看我家猫年糕，另外我下周三有个重要面试",
                    "uploaded_media_id": up_att["id"],
                },
            ).json()
            assert r1["user_message"]["media"]["id"] == up_att["id"]
            wiki_ws = client.get("/api/wiki").json()
            pet_node = next(n for n in wiki_ws["nodes"] if n["slug"] == "profile/pet-niangao")
            assert up_att["id"] in pet_node["media_links"]

            # 2) Trigger Route A Wiki hotword ("还记得上次发你的年糕猫照片吗") -> wiki_read unlocks & sends back the Wiki photo!
            r2 = client.post("/api/chat/send", json={"text": "还记得上次发你的年糕猫照片吗"}).json()
            assert r2["hotword_routes"]["wiki_route_a"][0]["slug"] == "profile/pet-niangao"
            recalled_media = [m["media"] for m in r2["assistant_messages"] if m["media"] is not None]
            assert len(recalled_media) == 1
            assert recalled_media[0]["id"] == up_att["id"]

            # 3) Trigger Route B Girlfriend Brain Preset QA ("加班好饿还没吃晚饭") -> kb_qa_read unlocks & sends dinner photo Meta!
            r3 = client.post("/api/chat/send", json={"text": "加班到现在还没吃晚饭，好饿"}).json()
            assert any(h["qa_id"] == "qa_builtin_dinner" for h in r3["hotword_routes"]["kb_route_b"])
            kb_media = [m["media"] for m in r3["assistant_messages"] if m["media"] is not None]
            assert len(kb_media) == 1
            assert kb_media[0]["id"] == "media_builtin_dinner"

            # 4) Verify Layer-1 Session Context Compaction (/api/session/compact) + post-compact continuation!
            comp_res = client.post("/api/session/compact")
            assert comp_res.status_code == 200
            comp_session = comp_res.json()["session"]
            assert comp_session["compaction_count"] == 1
            assert "养了一只猫叫年糕" in comp_session["last_summary"]
            assert any(m["name"] == "context_summary" for m in comp_session["messages"])
            assert any(m["name"] == "runtime_context" for m in comp_session["messages"])

            # Send a new chat turn right after compaction to prove clean continuation with zero orphan tool calls
            r4 = client.post("/api/chat/send", json={"text": "早点休息晚安啦"}).json()
            assert len(r4["assistant_messages"]) >= 1

            # 5) Advance simulated clock past 2026-12-09 -> scans Wiki events/interview.md and sends proactive care!
            client.patch("/api/persona", json={"simulated_now": "2026-12-10T20:00:00"})
            pro = client.post("/api/chat/proactive-check").json()
            assert pro["triggered"] is True
            assert pro["assistant_messages"][0]["is_proactive"] is True

            # 6) Verify Native JSONL RunItemJournal & RunEvidenceStore APIs
            runs_list = client.get("/api/admin/runs").json()["items"]
            assert len(runs_list) >= 5
            turn_r3 = next(r for r in runs_list if r["turn_id"] == r3["turn_id"])
            assert turn_r3["media_trigger"] == "kb_qa_hotword"

            detail = client.get(f"/api/admin/runs/{r3['turn_id']}").json()
            assert detail["subruns"][0]["role_key"] == "companion_agent"
            assert detail["subruns"][1]["role_key"] == "bubble_expression_editor"
            assert "kb_qa_read" in detail["subruns"][0]["tool_calls"]
            # Confirm physical JSONL file was written by JsonlRunItemJournal!
            assert (tmp_path / "runs" / "items" / f"{r3['turn_id']}.jsonl").is_file()
            assert (tmp_path / "runs" / "observations" / f"{r3['turn_id']}.jsonl").is_file()


def test_volc_sauc_frame_codec() -> None:
    init_frame = build_asr_init_frame("uid_test")
    assert init_frame[0] == PROTOCOL_HEADER_BYTE0
    assert struct.unpack(">I", init_frame[4:8])[0] == len(init_frame[8:])
    assert json.loads(init_frame[8:])["request"]["enable_nonstream"] is True
    audio_frame = build_asr_audio_frame(b"\x01\x02" * 160, is_last=True)
    assert (audio_frame[1] & FLAG_LAST_PACKAGE) != 0

    body = json.dumps(
        {"result": {"text": "你好林晚", "utterances": [{"text": "你好林晚", "definite": True}]}}
    ).encode("utf-8")
    server_frame = (
        bytes(
            [
                PROTOCOL_HEADER_BYTE0,
                (MSG_SERVER_RESULT << 4) | FLAG_LAST_PACKAGE,
                (SERIALIZATION_JSON << 4),
                0x00,
            ]
        )
        + struct.pack(">I", len(body))
        + body
    )
    parsed = parse_sauc_server_frame(server_frame)
    assert parsed["kind"] == "result"
    assert parsed["text"] == "你好林晚"
    assert parsed["is_last"] is True


def test_browser_asr_settings_and_volc_degradation(tmp_path: Path) -> None:
    with TestClient(create_app(data_dir=tmp_path)) as client:
        assert client.get("/api/bootstrap").json()["settings"]["asr"]["provider"] == "volcengine"
        client.put("/api/settings", json={"asr": {"provider": "browser_web_speech"}}).raise_for_status()
        boot = client.get("/api/bootstrap").json()
        assert boot["settings"]["asr"]["provider"] == "browser_web_speech"
        assert boot["service_status"]["asr"] == {
            "configured": True, "hint": "浏览器原生语音识别已启用（免密钥即开即用）",
        }
        probe = client.post("/api/settings/test/asr")
        assert probe.status_code == 200
        assert probe.json()["ok"] and "5202" in probe.json()["message"]

        client.put("/api/settings", json={"asr": {"provider": "volcengine"}}).raise_for_status()
        assert client.get("/api/bootstrap").json()["service_status"]["asr"]["configured"] is False
        probe = client.post("/api/settings/test/asr")
        assert probe.status_code == 400
        assert "文字聊天正常可用" in probe.json()["message"]


@pytest.mark.parametrize("sts_status, auth_mode", [(200, "app_token"), (403, "app_token"), (None, "api_key")])
def test_volc_asr_probe_handshake(tmp_path: Path, sts_status: int | None, auth_mode: str) -> None:
    ws_url = "wss://speech.example.test/stream?profile=test"
    cfg = {"ws_url": ws_url, "app_id": "demo app", "access_token": "mock-access",
           "auth_mode": auth_mode, "api_key": "mock-single", "resource_id": "demo/resource"}
    final = build_sauc_frame(MSG_SERVER_RESULT, FLAG_LAST_PACKAGE, b'{"result":{"text":""}}')
    ws = AsyncMock()
    ws.recv.return_value = final
    with (
        TestClient(create_app(data_dir=tmp_path)) as client,
        patch("companion_app.volc_voice.httpx.AsyncClient.post", new_callable=AsyncMock) as sts,
        patch("companion_app.volc_voice.websockets.connect") as connect,
    ):
        connect.return_value.__aenter__.return_value = ws
        if sts_status:
            sts.return_value = httpx.Response(sts_status, json={"jwt_token": "mock+/ticket"})
        probe = client.post("/api/settings/test/asr", json={"asr": cfg})
        assert probe.status_code == 200
        connect.assert_called_once()
        target, = connect.call_args.args
        headers = dict(connect.call_args.kwargs["additional_headers"])
        assert headers.pop("X-Api-Connect-Id")
        if auth_mode == "api_key":
            sts.assert_not_awaited()
            assert target == ws_url
            assert headers == {"X-Api-Key": "mock-single", "X-Api-Resource-Id": "demo/resource"}
        else:
            sts.assert_awaited_once_with(
                "https://openspeech.bytedance.com/api/v1/sts/token",
                headers={"Authorization": "Bearer; mock-access"}, json={"appid": "demo app", "duration": 900},
            )
            if sts_status == 200:
                assert target == (ws_url + "&api_resource_id=demo%2Fresource&api_appid=demo%20app"
                                  "&api_access_key=Jwt%3B%20mock%2B%2Fticket")
                assert headers == {}
            else:
                assert target == ws_url
                assert headers == {"X-Api-App-Key": "demo app", "X-Api-Access-Key": "mock-access",
                                   "X-Api-Resource-Id": "demo/resource"}


@pytest.mark.parametrize("status, body", [(401, b""), (403, b""), (403, b"resource not granted"), (None, b"denied")])
def test_volc_asr_diagnostics(tmp_path: Path, status: int | None, body: bytes) -> None:
    with TestClient(create_app(data_dir=tmp_path)) as client, patch("companion_app.volc_voice.websockets.connect") as connect:
        connection = connect.return_value
        if status:
            connection.__aenter__.side_effect = InvalidStatus(Response(status, "Forbidden", Headers(), body))
        else:
            # Acknowledge first, then reject the resource in a binary error frame.
            ws = AsyncMock()
            connection.__aenter__.return_value = ws
            ws.recv.side_effect = [
                bytes([0x11, 0xb0, 0, 0]),
                bytes([0x11, MSG_SERVER_ERROR << 4, 0, 0]) + struct.pack(">II", 45000001, len(body)) + body,
            ]
        resp = client.post("/api/settings/test/asr", json={"asr": {"auth_mode": "api_key", "api_key": "mock"}})
        assert resp.status_code == 502
        msg = resp.json()["message"]
        if not status or body:
            assert "volc.seedasr.sauc.duration" in msg and "volc.seedasr.sauc.concurrent" in msg
        else:
            assert str(status) in msg and "APP ID + Access Token" in msg and "IAM AK/SK" in msg and "单 API Key" in msg


def test_volc_voice_live_and_http_transcripts(tmp_path: Path) -> None:
    """Both capture paths must carry the original PCM and receive a final result."""
    streams: list[list[bytes]] = []
    pcm = b"\x10\x00" * 640
    final_text = "今天下雨了"

    class Upstream:
        def __init__(self) -> None:
            self.frames: list[bytes] = []
            self.results: asyncio.Queue[bytes] = asyncio.Queue()

        async def send(self, frame: bytes) -> None:
            self.frames.append(frame)
            if frame[1] >> 4 != 2:  # Full client request precedes the audio frames.
                return
            flags = frame[1] & FLAG_LAST_PACKAGE
            payload = {"result": {"text": final_text if flags else "今天"}}
            self.results.put_nowait(build_sauc_frame(MSG_SERVER_RESULT, flags, json.dumps(payload).encode()))

        async def recv(self) -> bytes:
            return await self.results.get()

        async def __aiter__(self):
            while True:
                yield await self.recv()

    @asynccontextmanager
    async def connect(url: str, *, additional_headers: dict, **kwargs: Any):
        assert "api_access_key=Jwt%3B%20mock-ticket" in url
        assert set(additional_headers) == {"X-Api-Connect-Id"}
        ws = Upstream()
        streams.append(ws.frames)
        yield ws

    with (
        TestClient(create_app(data_dir=tmp_path)) as client,
        patch("companion_app.volc_voice.fetch_asr_sts_jwt", return_value="mock-ticket"),
        patch("companion_app.volc_voice.websockets.connect", connect),
    ):
        client.put("/api/settings", json={"asr": {"app_id": "test-app", "access_token": "mock"}}).raise_for_status()
        with client.websocket_connect("/api/voice/asr/ws") as live:
            assert live.receive_json() == {"type": "ready"}
            live.send_bytes(pcm)
            assert live.receive_json() == {"type": "transcript", "text": "今天", "is_final": False}
            live.send_text('{"type":"finish"}')
            assert live.receive_json() == {"type": "transcript", "text": final_text, "is_final": True}

        fallback = client.post("/api/voice/asr/recognize", content=pcm)
        assert fallback.status_code == 200 and fallback.json()["text"] == final_text
        assert len(streams) == 2
        for init, audio, last in streams:
            assert json.loads(init[8:])["request"]["enable_nonstream"] is True
            assert audio == build_asr_audio_frame(pcm)
            assert last == build_asr_audio_frame(b"", is_last=True)


def test_five_service_diagnostics_and_live_media_gen_adapters(tmp_path: Path) -> None:
    wav = pcm16le_to_wav_bytes(b"\x00\x00" * 160, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"

    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        t_img = client.post("/api/settings/test/image_gen", json={})
        assert t_img.status_code == 400
        t_vid = client.post("/api/settings/test/video_gen", json={})
        assert t_vid.status_code == 400

        s_edge = client.put("/api/settings", json={"tts": {"provider": "edge_neural"}}).json()
        assert s_edge["status"]["tts"]["configured"] is True
        s_volc = client.put("/api/settings", json={"tts": {"provider": "volcengine"}}).json()
        assert s_volc["status"]["tts"]["configured"] is False

    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            if url.endswith("/images/generations"):
                return httpx.Response(
                    200,
                    json={"data": [{"b64_json": base64.b64encode(png_bytes).decode("ascii")}]},
                )
            if url.endswith("/contents/generations/tasks"):
                return httpx.Response(200, json={"id": "task_vid_001", "status": "running"})
            return httpx.Response(404)

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            if url.endswith("/contents/generations/tasks/task_vid_001"):
                return httpx.Response(
                    200,
                    json={
                        "id": "task_vid_001",
                        "status": "succeeded",
                        "content": {"video_url": "https://cdn.example.test/out.mp4"},
                    },
                )
            if url == "https://cdn.example.test/out.mp4":
                return httpx.Response(200, content=fake_mp4)
            return httpx.Response(404)

    db = app.state.db
    media_dir = app.state.media_dir
    with patch("companion_app.media_gen.httpx.AsyncClient", FakeAsyncClient):
        img_asset = asyncio.run(
            generate_image(
                prompt="海边日落水彩小猫",
                title="现画海边小猫",
                image_cfg={
                    "api_key": "mock-img-key",
                    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                    "model": "doubao-seedream-mock",
                },
                media_dir=media_dir,
                db=db,
                save_to_db=True,
            )
        )
        assert img_asset["media_type"] == "photo"
        vid_asset = asyncio.run(
            generate_video(
                prompt="海浪轻轻拍打沙滩",
                title="现拍海边晚风",
                video_cfg={
                    "api_key": "mock-vid-key",
                    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                    "model": "doubao-seedance-mock",
                    "protocol": "volc_ark_tasks",
                },
                media_dir=media_dir,
                db=db,
                save_to_db=True,
                poll_interval_seconds=0.01,
            )
        )
        assert vid_asset["media_type"] == "video"


def test_public_web_only_subpath_and_external_auth_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify online preview boundary: subpath stripping, login/session/logout, and 404 blocking of admin/settings."""
    valid_token = "t" * 64
    actor_id = "a" * 32
    session_id = "b" * 32
    logged_out: list[str] = []

    async def fake_auth_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/login" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("username") == "reviewer" and body.get("password") == "pass1234":
                assert request.headers.get("X-Custom-Context") == "builder"
                return httpx.Response(
                    200,
                    json={
                        "token": valid_token,
                        "expires_in": 3600,
                        "expires_at": 4102444800,
                    },
                )
            return httpx.Response(401, json={"error": "invalid credentials"})
        if request.url.path == "/auth/session":
            auth = request.headers.get("Authorization", "")
            if auth == f"Bearer {valid_token}" and valid_token not in logged_out:
                return httpx.Response(
                    200,
                    json={
                        "allowed": True,
                        "actor": {
                            "id": actor_id,
                            "session_id": session_id,
                            "username": "reviewer",
                            "nickname": "评审体验官",
                            "login_context": "builder",
                        },
                    },
                )
            return httpx.Response(401, json={"allowed": False})
        if request.url.path == "/logout":
            logged_out.append(valid_token)
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    monkeypatch.setenv("PUBLIC_ORIGIN", "https://demo.example.com")
    monkeypatch.setenv("PUBLIC_BASE_PATH", "/companion")
    monkeypatch.setenv("PUBLIC_WEB_ONLY", "1")
    monkeypatch.setenv("AUTH_ORIGIN", "https://auth.example.com")
    monkeypatch.setenv("AUTH_CONTEXT_HEADER", "X-Custom-Context")
    monkeypatch.setenv("AUTH_LOGIN_CONTEXT", "builder")
    monkeypatch.setenv("AUTH_PERMISSION", "builder.product")

    app = create_app(tmp_path / "data", auth_transport=httpx.MockTransport(fake_auth_handler))
    with TestClient(app, base_url="https://demo.example.com") as client:
        # 1. Health is public and minimal
        health = client.get("/companion/api/health")
        assert health.status_code == 200
        assert health.json() == {"ok": True, "public_web_only": True, "auth_enabled": True}

        # 2. Admin & settings routes are completely hidden (404 even before auth)
        assert client.get("/companion/api/settings").status_code == 404
        assert client.put("/companion/api/settings", json={}).status_code == 404
        assert client.get("/companion/api/admin/overview").status_code == 404
        assert client.get("/companion/docs").status_code == 404

        # 3. Anonymous HTML visits redirect to /companion/login; API returns 401
        anon_home = client.get("/companion/", follow_redirects=False)
        assert anon_home.status_code == 302
        assert anon_home.headers["location"] == "/companion/login"
        assert client.get("/companion/api/bootstrap").status_code == 401
        assert client.get("/companion/login").status_code == 200

        # 4. Login issues __Secure-companion-session cookie scoped to /companion/
        bad_login = client.post(
            "/companion/api/auth/login",
            json={"username": "reviewer", "password": "wrong"},
        )
        assert bad_login.status_code == 401

        ok_login = client.post(
            "/companion/api/auth/login",
            json={"username": "reviewer", "password": "pass1234"},
        )
        assert ok_login.status_code == 200
        assert "__Secure-companion-session=" in ok_login.headers.get("set-cookie", "")

        # 5. Authenticated bootstrap + static /media & /assets mounts succeed under subpath
        boot = client.get("/companion/api/bootstrap")
        assert boot.status_code == 200
        payload = boot.json()
        assert payload["public_web_only"] is True
        assert payload["auth_user"]["username"] == "reviewer"
        assert payload["settings"]["llm"]["base_url"] == ""
        seed_img = client.get("/companion/media/dinner_tomato_beef.jpg")
        assert seed_img.status_code == 200
        assert seed_img.headers["content-type"].startswith("image/")

        # Persona patch in public_web_only only updates receive_mode, ignoring prompt tampering
        patched = client.patch(
            "/companion/api/persona",
            json={"receive_mode": "both", "name": "HackedName"},
        )
        assert patched.status_code == 200
        assert patched.json()["persona"]["receive_mode"] == "both"
        assert patched.json()["persona"]["name"] != "HackedName"

        # 6. Logout invalidates session immediately
        out = client.post("/companion/api/auth/logout")
        assert out.status_code == 200
        assert client.get("/companion/api/bootstrap").status_code == 401
