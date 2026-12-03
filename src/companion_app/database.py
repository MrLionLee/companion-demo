"""SQLite persistence for Persona, Layer-1 Session Continuity, Layer-3 Girlfriend Brain QA+Meta KB, and Media Store."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_harness.llm import PromptMessage, TokenUsage

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS persona (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT NOT NULL,
    age TEXT NOT NULL,
    occupation TEXT NOT NULL,
    city TEXT NOT NULL,
    personality TEXT NOT NULL,
    speaking_style TEXT NOT NULL,
    avatar_emoji TEXT NOT NULL DEFAULT '🌙',
    receive_mode TEXT NOT NULL DEFAULT 'both',
    simulated_now TEXT NOT NULL DEFAULT '',
    turn_counter INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    session_id TEXT NOT NULL DEFAULT 'sess_companion_main',
    conversation_context_json TEXT NOT NULL DEFAULT '[]',
    context_usage_json TEXT NOT NULL DEFAULT '{}',
    compaction_count INTEGER NOT NULL DEFAULT 0,
    last_summary TEXT NOT NULL DEFAULT '',
    last_run_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_files (
    id TEXT PRIMARY KEY,
    media_type TEXT NOT NULL CHECK (media_type IN ('photo', 'video', 'audio')),
    source_kind TEXT NOT NULL DEFAULT 'kb_preset',
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    scene_description TEXT NOT NULL DEFAULT '',
    is_builtin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_qa_entries (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    hotwords_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    proactive_enabled INTEGER NOT NULL DEFAULT 1,
    cooldown_turns INTEGER NOT NULL DEFAULT 3,
    last_used_turn INTEGER NOT NULL DEFAULT -999,
    use_count INTEGER NOT NULL DEFAULT 0,
    is_builtin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    turn_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    emotion TEXT NOT NULL DEFAULT 'gentle',
    input_mode TEXT NOT NULL DEFAULT 'text',
    audio_url TEXT NOT NULL DEFAULT '',
    media_asset_id TEXT NOT NULL DEFAULT '',
    is_proactive INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_messages_turn ON messages(turn_id);
"""

DEFAULT_PERSONA: dict[str, Any] = {
    "name": "林晚",
    "age": "24",
    "occupation": "自由插画师",
    "city": "杭州",
    "personality": (
        "温柔松弛、真实有烟火气，偶尔带一点俏皮和小傲娇。"
        "平时在家画插画、喜欢研究做饭和烘焙，养了一只圆滚滚的橘白猫叫「糯米」，傍晚喜欢出门散步吹晚风。"
        "非常在意男朋友说过的生活小事、喜好和重要日程，不会讲大道理，而是像真实恋人一样陪伴和回应。"
    ),
    "speaking_style": (
        "像真人在手机微信上聊天：每次回复自然拆成 1~3 条简短口语消息（每条通常 6~28 个字），"
        "绝不用客服腔、总结腔、分点编号（1. 2. 3.）或 Markdown 标题粗体；"
        "句尾标点轻盈自然，偶尔带『呀、啦、唔、哈哈、哼』等真人语气，不油腻、不演戏过头。"
    ),
    "avatar_emoji": "🌙",
    "receive_mode": "both",
    "simulated_now": "",
}


class CompanionDatabase:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            if conn.execute("SELECT id FROM persona WHERE id = 1").fetchone() is None:
                conn.execute(
                    """
                    INSERT INTO persona (
                        id, name, age, occupation, city, personality, speaking_style,
                        avatar_emoji, receive_mode, simulated_now, turn_counter, updated_at
                    ) VALUES (1, :name, :age, :occupation, :city, :personality, :speaking_style,
                              :avatar_emoji, :receive_mode, :simulated_now, 0, :updated_at)
                    """,
                    {**DEFAULT_PERSONA, "updated_at": now},
                )
            if conn.execute("SELECT id FROM session_state WHERE id = 1").fetchone() is None:
                conn.execute(
                    """
                    INSERT INTO session_state (
                        id, session_id, conversation_context_json, context_usage_json,
                        compaction_count, last_summary, last_run_id, updated_at
                    ) VALUES (1, 'sess_companion_main', '[]', '{}', 0, '', '', ?)
                    """,
                    (now,),
                )
            # Migrate any legacy media_assets rows into media_files seamlessly
            legacy_tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='media_assets'"
            ).fetchone()
            if legacy_tbl is not None:
                legacy_rows = conn.execute("SELECT * FROM media_assets").fetchall()
                for lr in legacy_rows:
                    d = dict(lr)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO media_files (
                            id, media_type, source_kind, title, filename, mime_type,
                            byte_size, scene_description, is_builtin, created_at, updated_at
                        ) VALUES (?, ?, 'kb_preset', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            d["id"],
                            d["media_type"],
                            d["title"],
                            d["filename"],
                            d["mime_type"],
                            d["byte_size"],
                            d.get("scene_description", ""),
                            d.get("is_builtin", 0),
                            d["created_at"],
                            d["updated_at"],
                        ),
                    )

    def current_clock(self) -> datetime:
        persona = self.get_persona()
        sim = (persona.get("simulated_now") or "").strip()
        if sim:
            try:
                return datetime.fromisoformat(sim)
            except ValueError:
                pass
        return datetime.now()

    def now_iso(self) -> str:
        return self.current_clock().isoformat(timespec="seconds")

    # ---------------- Persona ----------------
    def get_persona(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM persona WHERE id = 1").fetchone()
            return dict(row) if row else dict(DEFAULT_PERSONA)

    def update_persona(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "name",
            "age",
            "occupation",
            "city",
            "personality",
            "speaking_style",
            "avatar_emoji",
            "receive_mode",
            "simulated_now",
        }
        updates = {k: str(v).strip() for k, v in patch.items() if k in allowed and v is not None}
        if "receive_mode" in updates and updates["receive_mode"] not in {"text", "voice", "both"}:
            updates.pop("receive_mode")
        if not updates:
            return self.get_persona()
        updates["updated_at"] = datetime.now().isoformat(timespec="seconds")
        cols = ", ".join(f"{k} = :{k}" for k in updates)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE persona SET {cols} WHERE id = 1", updates)
        return self.get_persona()

    def next_turn_number(self) -> int:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE persona SET turn_counter = turn_counter + 1 WHERE id = 1")
            row = conn.execute("SELECT turn_counter FROM persona WHERE id = 1").fetchone()
            return int(row["turn_counter"]) if row else 1

    def get_turn_number(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT turn_counter FROM persona WHERE id = 1").fetchone()
            return int(row["turn_counter"]) if row else 0

    # ---------------- Layer 1: Session Conversation Continuity & Compaction ----------------
    def get_session_state(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM session_state WHERE id = 1").fetchone()
        if row is None:
            return {
                "session_id": "sess_companion_main",
                "conversation_context": (),
                "context_usage": None,
                "compaction_count": 0,
                "last_summary": "",
                "last_run_id": "",
                "updated_at": "",
            }
        d = dict(row)
        try:
            raw_ctx = json.loads(d.get("conversation_context_json") or "[]")
            cleaned_ctx: list[dict[str, Any]] = [m for m in raw_ctx if isinstance(m, dict)]
            # Drop any orphan `tool` message not preceded by an assistant `tool_calls` message
            valid_ctx: list[dict[str, Any]] = []
            open_tool_ids: set[str] = set()
            for m in cleaned_ctx:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    open_tool_ids = {
                        str(tc.get("id"))
                        for tc in (m.get("tool_calls") or [])
                        if isinstance(tc, dict) and tc.get("id")
                    }
                    valid_ctx.append(m)
                elif m.get("role") == "tool":
                    if str(m.get("tool_call_id") or "") in open_tool_ids:
                        valid_ctx.append(m)
                else:
                    open_tool_ids = set()
                    valid_ctx.append(m)
            ctx_tuple = tuple(valid_ctx)
        except json.JSONDecodeError:
            ctx_tuple = ()
        try:
            raw_u = json.loads(d.get("context_usage_json") or "{}")
            usage = (
                TokenUsage(
                    prompt_tokens=int(raw_u["prompt_tokens"]),
                    completion_tokens=int(raw_u["completion_tokens"]),
                    total_tokens=int(raw_u["total_tokens"]),
                )
                if isinstance(raw_u, dict) and "total_tokens" in raw_u
                else None
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            usage = None
        return {
            "session_id": d["session_id"],
            "conversation_context": ctx_tuple,
            "context_usage": usage,
            "compaction_count": int(d.get("compaction_count") or 0),
            "last_summary": str(d.get("last_summary") or ""),
            "last_run_id": str(d.get("last_run_id") or ""),
            "updated_at": str(d.get("updated_at") or ""),
        }

    def save_session_state(
        self,
        *,
        conversation_context: tuple[PromptMessage, ...] | list[dict[str, Any]],
        context_usage: TokenUsage | None,
        last_run_id: str = "",
        compaction_delta: int = 0,
        last_summary: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now().isoformat(timespec="seconds")
        ctx_list = list(conversation_context)
        # Auto-extract latest [早先对话摘要] if Runner performed automatic compaction inside this Run!
        detected_summary = None
        for msg in reversed(ctx_list):
            if isinstance(msg, dict) and msg.get("name") == "context_summary":
                content = str(msg.get("content") or "")
                if content.startswith("[早先对话摘要]\n"):
                    detected_summary = content[len("[早先对话摘要]\n") :].strip()
                    break

        usage_dict = (
            {
                "prompt_tokens": context_usage.prompt_tokens,
                "completion_tokens": context_usage.completion_tokens,
                "total_tokens": context_usage.total_tokens,
            }
            if context_usage is not None
            else {}
        )
        with self._lock, self._connect() as conn:
            cur = conn.execute("SELECT compaction_count, last_summary, last_run_id FROM session_state WHERE id = 1").fetchone()
            prev_count = int(cur["compaction_count"]) if cur else 0
            prev_summary = str(cur["last_summary"]) if cur else ""
            prev_run = str(cur["last_run_id"]) if cur else ""

            effective_summary = (
                last_summary
                if last_summary is not None
                else (detected_summary if detected_summary is not None else prev_summary)
            )
            auto_bump = (
                1
                if compaction_delta == 0 and detected_summary and detected_summary != prev_summary
                else 0
            )
            new_count = prev_count + compaction_delta + auto_bump
            conn.execute(
                """
                UPDATE session_state
                SET conversation_context_json = ?,
                    context_usage_json = ?,
                    compaction_count = ?,
                    last_summary = ?,
                    last_run_id = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    json.dumps(ctx_list, ensure_ascii=False),
                    json.dumps(usage_dict, ensure_ascii=False),
                    new_count,
                    effective_summary,
                    last_run_id or prev_run,
                    now,
                ),
            )
        return self.get_session_state()

    def session_public_snapshot(self, compact_threshold: int) -> dict[str, Any]:
        st = self.get_session_state()
        ctx: tuple[dict[str, Any], ...] = st["conversation_context"]
        usage: TokenUsage | None = st["context_usage"]
        preview_msgs = []
        for idx, m in enumerate(ctx):
            role = str(m.get("role") or "")
            name = str(m.get("name") or "")
            content = str(m.get("content") or "")
            tool_calls = [
                (tc.get("function") or {}).get("name")
                for tc in (m.get("tool_calls") or [])
                if isinstance(tc, dict)
            ]
            preview_msgs.append(
                {
                    "index": idx,
                    "role": role,
                    "name": name,
                    "tool_calls": [t for t in tool_calls if t],
                    "preview": content[:260] + ("…" if len(content) > 260 else ""),
                    "char_length": len(content),
                }
            )
        return {
            "session_id": st["session_id"],
            "message_count": len(ctx),
            "context_tokens": usage.total_tokens if usage else 0,
            "compact_threshold": compact_threshold,
            "compaction_count": st["compaction_count"],
            "last_summary": st["last_summary"],
            "last_run_id": st["last_run_id"],
            "updated_at": st["updated_at"],
            "messages": preview_msgs,
        }

    # ---------------- Unified Media Files Store (Photo / Video / Audio) ----------------
    @staticmethod
    def _media_file_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["is_builtin"] = bool(d.get("is_builtin"))
        d["url"] = f"/media/{d['filename']}"
        return d

    def create_media_asset(
        self,
        *,
        media_type: str,
        title: str,
        filename: str,
        mime_type: str,
        byte_size: int,
        scene_description: str = "",
        source_kind: str = "kb_preset",
        is_builtin: bool = False,
        asset_id: str | None = None,
        # Ignored legacy kwargs kept so media_gen callers work unchanged
        trigger_keywords: list[str] | None = None,
        proactive_enabled: bool = True,
        cooldown_turns: int = 3,
    ) -> dict[str, Any]:
        del trigger_keywords, proactive_enabled, cooldown_turns
        aid = asset_id or f"media_{uuid4().hex[:12]}"
        mtype = media_type if media_type in {"photo", "video", "audio"} else "photo"
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO media_files (
                    id, media_type, source_kind, title, filename, mime_type,
                    byte_size, scene_description, is_builtin, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    mtype,
                    source_kind,
                    title.strip() or filename,
                    filename,
                    mime_type,
                    int(byte_size),
                    scene_description.strip(),
                    1 if is_builtin else 0,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM media_files WHERE id = ?", (aid,)).fetchone()
        return self._media_file_dict(row)

    def get_media_asset(self, asset_id: str) -> dict[str, Any] | None:
        if not asset_id:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM media_files WHERE id = ?", (asset_id,)).fetchone()
        return self._media_file_dict(row) if row else None

    def get_media_assets_by_ids(self, asset_ids: list[str]) -> list[dict[str, Any]]:
        clean_ids = [str(i).strip() for i in asset_ids if str(i).strip()]
        if not clean_ids:
            return []
        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM media_files WHERE id IN ({placeholders})",
                clean_ids,
            ).fetchall()
        by_id = {r["id"]: self._media_file_dict(r) for r in rows}
        return [by_id[i] for i in clean_ids if i in by_id]

    def list_media_assets(
        self, media_type: str | None = None, source_kind: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if media_type in {"photo", "video", "audio"}:
            clauses.append("media_type = ?")
            params.append(media_type)
        if source_kind:
            clauses.append("source_kind = ?")
            params.append(source_kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM media_files {where} ORDER BY is_builtin ASC, created_at DESC",
                params,
            ).fetchall()
        return [self._media_file_dict(r) for r in rows]

    def delete_media_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM media_files WHERE id = ?", (asset_id,)).fetchone()
            if row is None:
                return None
            item = self._media_file_dict(row)
            conn.execute("DELETE FROM media_files WHERE id = ?", (asset_id,))
            return item

    # ---------------- Layer 3: Girlfriend Brain Preset Knowledge Base (QA + Meta) ----------------
    def _enrich_kb_qa(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            kws = json.loads(d.pop("hotwords_json", "[]") or "[]")
            d["hotwords"] = [str(k).strip() for k in kws if str(k).strip()] if isinstance(kws, list) else []
        except json.JSONDecodeError:
            d["hotwords"] = []
        try:
            meta = json.loads(d.pop("meta_json", "{}") or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except json.JSONDecodeError:
            meta = {}
        media_ids = [str(x).strip() for x in (meta.get("media_ids") or []) if str(x).strip()]
        media_items = self.get_media_assets_by_ids(media_ids)
        d["meta"] = {
            **meta,
            "media_ids": [m["id"] for m in media_items],
            "media_items": media_items,
        }
        d["proactive_enabled"] = bool(d.get("proactive_enabled"))
        d["is_builtin"] = bool(d.get("is_builtin"))
        return d

    def upsert_kb_qa(
        self,
        *,
        qa_id: str | None = None,
        topic: str,
        question: str,
        answer: str,
        hotwords: list[str],
        media_ids: list[str] | None = None,
        proactive_enabled: bool = True,
        cooldown_turns: int = 3,
        is_builtin: bool = False,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        qid = qa_id or f"qa_{uuid4().hex[:10]}"
        now = datetime.now().isoformat(timespec="seconds")
        clean_kws = [str(k).strip() for k in hotwords if str(k).strip()]
        meta = {
            **(extra_meta or {}),
            "media_ids": [str(m).strip() for m in (media_ids or []) if str(m).strip()],
        }
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT last_used_turn, use_count, created_at FROM kb_qa_entries WHERE id = ?", (qid,)).fetchone()
            last_used = int(existing["last_used_turn"]) if existing else -999
            use_count = int(existing["use_count"]) if existing else 0
            created_at = str(existing["created_at"]) if existing else now
            conn.execute(
                """
                INSERT OR REPLACE INTO kb_qa_entries (
                    id, topic, question, answer, hotwords_json, meta_json,
                    proactive_enabled, cooldown_turns, last_used_turn, use_count,
                    is_builtin, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    topic.strip(),
                    question.strip(),
                    answer.strip(),
                    json.dumps(clean_kws, ensure_ascii=False),
                    json.dumps(meta, ensure_ascii=False),
                    1 if proactive_enabled else 0,
                    max(1, int(cooldown_turns)),
                    last_used,
                    use_count,
                    1 if is_builtin else 0,
                    created_at,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM kb_qa_entries WHERE id = ?", (qid,)).fetchone()
        return self._enrich_kb_qa(row)

    def update_kb_qa(
        self,
        qa_id: str,
        *,
        topic: str | None = None,
        question: str | None = None,
        answer: str | None = None,
        hotwords: list[str] | None = None,
        media_ids: list[str] | None = None,
        proactive_enabled: bool | None = None,
        cooldown_turns: int | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_kb_qa(qa_id)
        if existing is None:
            return None
        return self.upsert_kb_qa(
            qa_id=qa_id,
            topic=existing["topic"] if topic is None else topic,
            question=existing["question"] if question is None else question,
            answer=existing["answer"] if answer is None else answer,
            hotwords=existing["hotwords"] if hotwords is None else hotwords,
            media_ids=existing["meta"]["media_ids"] if media_ids is None else media_ids,
            proactive_enabled=(
                existing["proactive_enabled"] if proactive_enabled is None else proactive_enabled
            ),
            cooldown_turns=(
                existing["cooldown_turns"] if cooldown_turns is None else cooldown_turns
            ),
            is_builtin=existing["is_builtin"],
        )

    def get_kb_qa(self, qa_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM kb_qa_entries WHERE id = ?", (qa_id,)).fetchone()
        return self._enrich_kb_qa(row) if row else None

    def list_kb_qa(self, query: str = "", media_type: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM kb_qa_entries ORDER BY is_builtin ASC, updated_at DESC"
            ).fetchall()
        items = [self._enrich_kb_qa(r) for r in rows]
        if media_type in {"photo", "video", "audio"}:
            items = [
                it
                for it in items
                if any(m["media_type"] == media_type for m in it["meta"]["media_items"])
            ]
        q = (query or "").strip().lower()
        if not q:
            return items
        terms = [t for t in re.split(r"\s+", q) if t]
        return [
            it
            for it in items
            if any(
                t in it["topic"].lower()
                or t in it["question"].lower()
                or t in it["answer"].lower()
                or any(t in hw.lower() for hw in it["hotwords"])
                for t in terms
            )
        ]

    def delete_kb_qa(self, qa_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM kb_qa_entries WHERE id = ?", (qa_id,))
            return cur.rowcount > 0

    def mark_kb_qa_used(self, qa_id: str, turn_number: int) -> None:
        now = self.now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE kb_qa_entries
                SET last_used_turn = ?, use_count = use_count + 1, updated_at = ?
                WHERE id = ?
                """,
                (turn_number, now, qa_id),
            )

    def match_kb_qa_hotwords(
        self,
        text: str,
        current_turn: int,
        *,
        explicit_media_type: str = "none",
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Route B of Dual-Route Hotword Router: match Girlfriend Brain QA + Meta."""
        haystack = (text or "").strip().lower()
        entries = self.list_kb_qa()

        if explicit_media_type in {"photo", "video"}:
            typed = [
                e
                for e in entries
                if any(m["media_type"] == explicit_media_type for m in e["meta"]["media_items"])
            ]
            # Sort by keyword overlap first, then least-recently used
            scored_exp: list[tuple[int, int, dict[str, Any]]] = []
            for e in typed:
                matched = [hw for hw in e["hotwords"] if hw.lower() in haystack]
                scored_exp.append((len(matched), -e["use_count"], {**e, "matched_hotwords": matched}))
            scored_exp.sort(key=lambda x: (x[0], x[1]), reverse=True)
            return [x[2] for x in scored_exp[:limit]]

        if not haystack:
            return []

        most_recent = max((e["last_used_turn"] for e in entries), default=-999)
        in_global_cooldown = (current_turn - most_recent) < 2

        matched_list: list[tuple[int, int, dict[str, Any]]] = []
        for e in entries:
            hits = [hw for hw in e["hotwords"] if hw.lower() in haystack]
            if not hits:
                continue
            cooling = (
                not e["proactive_enabled"]
                or in_global_cooldown
                or (current_turn - e["last_used_turn"] < e["cooldown_turns"])
            )
            matched_list.append(
                (
                    0 if cooling else 1,
                    len(hits) * 3 - e["use_count"],
                    {**e, "matched_hotwords": hits, "in_cooldown": cooling},
                )
            )
        matched_list.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [m[2] for m in matched_list[:limit]]

    # ---------------- UI Chat Messages ----------------
    def add_message(
        self,
        *,
        turn_id: str,
        role: str,
        content: str,
        emotion: str = "gentle",
        input_mode: str = "text",
        audio_url: str = "",
        media_asset_id: str = "",
        is_proactive: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = f"msg_{uuid4().hex[:12]}"
        now = self.now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, turn_id, role, content, emotion, input_mode,
                    audio_url, media_asset_id, is_proactive, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    turn_id,
                    role,
                    content,
                    emotion,
                    input_mode,
                    audio_url,
                    media_asset_id,
                    1 if is_proactive else 0,
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        return self._enrich_message(conn_row=row)

    def update_message_audio(self, message_id: str, audio_url: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE messages SET audio_url = ? WHERE id = ?", (audio_url, message_id))

    def _enrich_message(self, conn_row: sqlite3.Row) -> dict[str, Any]:
        d = dict(conn_row)
        d["is_proactive"] = bool(d.get("is_proactive"))
        try:
            d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
        except json.JSONDecodeError:
            d["meta"] = {}
        media_id = d.get("media_asset_id") or ""
        d["media"] = self.get_media_asset(media_id) if media_id else None
        return d

    def list_messages(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._enrich_message(r) for r in reversed(rows)]

    def clear_messages(self) -> None:
        """Clear Layer-1 UI messages & session context while preserving Layer-2 Wiki & Layer-3 KB!"""
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM messages")
            conn.execute(
                """
                UPDATE session_state
                SET conversation_context_json = '[]',
                    context_usage_json = '{}',
                    last_summary = '',
                    updated_at = ?
                WHERE id = 1
                """,
                (now,),
            )
