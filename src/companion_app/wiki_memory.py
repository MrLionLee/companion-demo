"""Layer 2: Unified Personal Wiki Memory Engine (.data/wiki/).

Merges project memory and personal long-term memory into a structured local Markdown Wiki:
- `wiki/index.md`: Bounded pointer catalog of all memory nodes
- `wiki/hot.md`: Active recent memories & upcoming schedules
- `wiki/log.md`: Append-only revision & contradiction audit trail
- `wiki/<category>/<slug>.md`: Topic pages storing structured frontmatter
  (`title`, `category`, `summary`, `hotwords`, `media_links`, `event_date`,
   `followed_up`, `superseded_summary`) + rich Markdown body.

Provides:
1. `<wiki_memory_context>` rendering for `Agent.wiki_memory_context_resolver`
2. Dynamic hotword matching (Route A of Dual-Route Hotword Router)
3. Contradiction-aware upsert without hardcoded alias tables
4. Recoverable soft-deletion into `.data/trash/wiki/`
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from agent_harness.core.runtime.capability import WIKI_MEMORY_CONTEXT_TAG

WIKI_CATEGORIES = ("preferences", "profile", "events", "moments")
CATEGORY_LABELS = {
    "preferences": "喜好与习惯",
    "profile": "个人档案与宠物",
    "events": "重要日程约定",
    "moments": "共同回忆与瞬间",
}
OVERVIEW_CHAR_LIMIT = 4096


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _sanitize_slug(raw_slug: str, category: str = "profile") -> str:
    cat = category if category in WIKI_CATEGORIES else "profile"
    cleaned = (raw_slug or "").strip().replace("\\", "/").strip("/")
    if cleaned.startswith("wiki/"):
        cleaned = cleaned[5:]
    if cleaned.endswith(".md"):
        cleaned = cleaned[:-3]
    parts = [p for p in cleaned.split("/") if p and p != ".."]
    if len(parts) >= 2 and parts[0] in WIKI_CATEGORIES:
        cat = parts[0]
        leaf = "-".join(parts[1:])
    else:
        leaf = "-".join(parts) if parts else "note"
    safe_leaf = re.sub(r"[^a-z0-9\u4e00-\u9fff_-]+", "-", leaf.lower()).strip("-_")
    if not safe_leaf:
        safe_leaf = f"item-{datetime.now().strftime('%H%M%S')}"
    return f"{cat}/{safe_leaf[:48]}"


def _normalize_hotwords(words: list[str] | tuple[str, ...], title: str = "") -> list[str]:
    seen: list[str] = []
    candidates = [*words]
    if title.strip() and len(title.strip()) <= 10:
        candidates.insert(0, title.strip())
    for w in candidates:
        s = str(w or "").strip()
        if len(s) < 1 or len(s) > 24:
            continue
        if s.lower() not in {x.lower() for x in seen}:
            seen.append(s)
    return seen[:16]


def _parse_wiki_markdown(raw_text: str) -> tuple[dict[str, Any], str]:
    lines = raw_text.splitlines()
    if len(lines) >= 3 and lines[0].strip() == "---":
        try:
            end_idx = lines[1:].index("---") + 1
            meta_str = "\n".join(lines[1:end_idx])
            body = "\n".join(lines[end_idx + 1 :]).strip()
            meta: dict[str, Any] = {}
            for line in meta_str.splitlines():
                if ":" not in line:
                    continue
                k, _, v = line.partition(":")
                key = k.strip()
                val_str = v.strip()
                if not key:
                    continue
                if val_str.startswith(("[", "{", '"')) or val_str in {"true", "false"}:
                    try:
                        meta[key] = json.loads(val_str)
                        continue
                    except json.JSONDecodeError:
                        pass
                meta[key] = val_str
            return meta, body
        except ValueError:
            pass
    return {}, raw_text.strip()


def _serialize_wiki_markdown(meta: dict[str, Any], body: str) -> str:
    ordered_keys = (
        "slug",
        "title",
        "category",
        "summary",
        "hotwords",
        "media_links",
        "event_date",
        "followed_up",
        "superseded_summary",
        "created_at",
        "updated_at",
    )
    header_lines = ["---"]
    for key in ordered_keys:
        val = meta.get(key)
        if isinstance(val, (list, dict, bool)):
            encoded = json.dumps(val, ensure_ascii=False)
        else:
            encoded = json.dumps(str(val if val is not None else ""), ensure_ascii=False)
        header_lines.append(f"{key}: {encoded}")
    header_lines.append("---")
    clean_body = (body or meta.get("summary") or "").strip()
    return "\n".join(header_lines) + "\n\n" + clean_body + "\n"


class PersonalWikiMemory:
    """Thread-safe local Markdown Wiki engine for unified personal memory."""

    def __init__(self, wiki_root: Path, trash_root: Path) -> None:
        self.root = wiki_root.resolve()
        self.trash_root = trash_root.resolve()
        self._lock = threading.RLock()
        self._ensure_scaffold()

    def _ensure_scaffold(self) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self.trash_root.mkdir(parents=True, exist_ok=True)
            for cat in WIKI_CATEGORIES:
                (self.root / cat).mkdir(parents=True, exist_ok=True)
            if not (self.root / "log.md").exists():
                _atomic_write_text(
                    self.root / "log.md",
                    "# 个人 Wiki 记忆变更日志\n\n记录每次新增、矛盾修订、关联媒体挂载与归档。\n\n",
                )
            self._rebuild_overview_pages()

    def _confined_node_path(self, slug: str) -> tuple[str, Path]:
        parts = PurePosixPath(slug.replace("\\", "/").lstrip("/")).parts
        if len(parts) == 2 and parts[0] in WIKI_CATEGORIES:
            norm_slug = f"{parts[0]}/{parts[1].removesuffix('.md')}"
        else:
            norm_slug = _sanitize_slug(slug)
        candidate = (self.root / f"{norm_slug}.md").resolve()
        if self.root not in candidate.parents:
            raise ValueError("Invalid wiki node path outside wiki root")
        if candidate.exists() and candidate.is_symlink():
            raise ValueError("Wiki node cannot be a symlink")
        return norm_slug, candidate

    def _append_log(self, now_iso: str, action: str, slug: str, detail: str) -> None:
        log_path = self.root / "log.md"
        existing = log_path.read_text(encoding="utf-8") if log_path.exists() else "# 个人 Wiki 记忆变更日志\n\n"
        line = f"- `{now_iso}` **[{action}]** `[[wiki/{slug}.md]]` — {detail}\n"
        lines = existing.splitlines(keepends=True)
        if len(lines) > 220:
            lines = lines[:3] + lines[-180:]
        _atomic_write_text(log_path, "".join(lines) + line)

    def _iter_node_files(self) -> list[Path]:
        files: list[Path] = []
        for cat in WIKI_CATEGORIES:
            cat_dir = self.root / cat
            if not cat_dir.is_dir() or cat_dir.is_symlink():
                continue
            for f in sorted(cat_dir.glob("*.md")):
                if f.is_file() and not f.is_symlink() and not f.name.startswith("."):
                    files.append(f)
        return files

    def _load_node_from_file(self, path: Path) -> dict[str, Any]:
        rel = path.relative_to(self.root).as_posix()
        slug = rel.removesuffix(".md")
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_wiki_markdown(raw)
        cat = str(meta.get("category") or slug.split("/")[0] or "profile")
        if cat not in WIKI_CATEGORIES:
            cat = "profile"
        title = str(meta.get("title") or Path(slug).name)
        summary = str(meta.get("summary") or body.splitlines()[0] if body else title).strip()[:160]
        raw_hw = meta.get("hotwords")
        hotwords = [str(x).strip() for x in raw_hw if str(x).strip()] if isinstance(raw_hw, list) else []
        raw_links = meta.get("media_links")
        media_links = [str(x).strip() for x in raw_links if str(x).strip()] if isinstance(raw_links, list) else []
        return {
            "id": slug,
            "slug": slug,
            "path": f"wiki/{rel}",
            "title": title,
            "category": cat,
            "summary": summary,
            "content": body or summary,
            "raw_markdown": raw,
            "hotwords": hotwords,
            "media_links": media_links,
            "event_date": str(meta.get("event_date") or ""),
            "followed_up": bool(meta.get("followed_up", False)),
            "superseded_summary": str(meta.get("superseded_summary") or ""),
            "created_at": str(meta.get("created_at") or ""),
            "updated_at": str(meta.get("updated_at") or ""),
        }

    def list_nodes(self, query: str = "", category: str = "") -> list[dict[str, Any]]:
        with self._lock:
            nodes = [self._load_node_from_file(p) for p in self._iter_node_files()]
        nodes.sort(key=lambda n: (n["updated_at"], n["slug"]), reverse=True)
        if category and category in WIKI_CATEGORIES:
            nodes = [n for n in nodes if n["category"] == category]
        q = (query or "").strip().lower()
        if not q:
            return nodes
        terms = [t for t in re.split(r"\s+", q) if t]
        return [
            n
            for n in nodes
            if any(
                t in n["title"].lower()
                or t in n["summary"].lower()
                or t in n["content"].lower()
                or t in n["slug"].lower()
                or any(t in hw.lower() for hw in n["hotwords"])
                for t in terms
            )
        ]

    def get_node(self, slug_or_path: str) -> dict[str, Any] | None:
        cleaned = (slug_or_path or "").strip()
        if cleaned in {"wiki/index.md", "index.md", "wiki/hot.md", "hot.md", "wiki/log.md", "log.md"}:
            fname = cleaned.removeprefix("wiki/")
            p = self.root / fname
            if not p.is_file():
                return None
            text = p.read_text(encoding="utf-8")
            return {
                "id": fname.removesuffix(".md"),
                "slug": fname.removesuffix(".md"),
                "path": f"wiki/{fname}",
                "title": fname,
                "category": "system",
                "summary": f"系统导览页 {fname}",
                "content": text,
                "raw_markdown": text,
                "hotwords": [],
                "media_links": [],
                "event_date": "",
                "followed_up": False,
                "superseded_summary": "",
                "created_at": "",
                "updated_at": "",
            }
        try:
            _, path = self._confined_node_path(cleaned)
        except ValueError:
            return None
        with self._lock:
            if not path.is_file():
                return None
            return self._load_node_from_file(path)

    def _find_contradiction_target(
        self, norm_slug: str, title: str, category: str, hotwords: list[str]
    ) -> Path | None:
        _, direct_path = self._confined_node_path(norm_slug)
        if direct_path.is_file():
            return direct_path
        # Dynamic semantic/hotword overlap check within the same category (zero hardcoded domain rules!)
        title_norm = title.strip().lower()
        hw_set = {w.lower() for w in hotwords if len(w) >= 2}
        for existing_path in self._iter_node_files():
            node = self._load_node_from_file(existing_path)
            if node["category"] != category:
                continue
            if node["title"].strip().lower() == title_norm:
                return existing_path
            existing_hw = {w.lower() for w in node["hotwords"] if len(w) >= 2}
            if hw_set and existing_hw and len(hw_set & existing_hw) >= 2 and (
                title_norm in node["title"].lower() or node["title"].lower() in title_norm
            ):
                return existing_path
        return None

    def upsert_node(
        self,
        *,
        slug: str,
        title: str,
        category: str = "profile",
        summary: str,
        content: str = "",
        hotwords: list[str] | None = None,
        media_links: list[str] | None = None,
        event_date: str = "",
        now_iso: str | None = None,
        replace_media_links: bool = False,
    ) -> dict[str, Any]:
        cat = category if category in WIKI_CATEGORIES else "profile"
        norm_slug = _sanitize_slug(slug, cat)
        clean_title = (title or Path(norm_slug).name).strip()[:60]
        clean_summary = (summary or content or clean_title).strip().replace("\n", " ")[:150]
        clean_body = (content or clean_summary).strip()
        clean_date = (event_date or "").strip()[:10]
        if clean_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", clean_date):
            clean_date = ""
        now = now_iso or datetime.now().isoformat(timespec="seconds")
        norm_hw = _normalize_hotwords(hotwords or [], clean_title)
        incoming_links = [str(m).strip() for m in (media_links or []) if str(m).strip()]

        with self._lock:
            target_path = self._find_contradiction_target(norm_slug, clean_title, cat, norm_hw)
            if target_path is not None and target_path.is_file():
                prev = self._load_node_from_file(target_path)
                norm_slug = prev["slug"]
                superseded = prev["superseded_summary"]
                if prev["summary"] != clean_summary:
                    superseded = prev["summary"]
                merged_hw = _normalize_hotwords([*norm_hw, *prev["hotwords"]], clean_title)
                merged_links = (
                    incoming_links
                    if replace_media_links
                    else list(dict.fromkeys([*prev["media_links"], *incoming_links]))
                )
                followed_up = prev["followed_up"]
                if clean_date and clean_date != prev["event_date"]:
                    followed_up = False
                meta = {
                    "slug": norm_slug,
                    "title": clean_title,
                    "category": cat,
                    "summary": clean_summary,
                    "hotwords": merged_hw,
                    "media_links": merged_links,
                    "event_date": clean_date or prev["event_date"],
                    "followed_up": followed_up,
                    "superseded_summary": superseded,
                    "created_at": prev["created_at"] or now,
                    "updated_at": now,
                }
                _atomic_write_text(target_path, _serialize_wiki_markdown(meta, clean_body))
                self._rebuild_overview_pages()
                self._append_log(now, "updated", norm_slug, f"{clean_title}: {clean_summary}")
                return {**self._load_node_from_file(target_path), "action": "updated"}

            _, new_path = self._confined_node_path(norm_slug)
            meta = {
                "slug": norm_slug,
                "title": clean_title,
                "category": cat,
                "summary": clean_summary,
                "hotwords": norm_hw,
                "media_links": list(dict.fromkeys(incoming_links)),
                "event_date": clean_date,
                "followed_up": False,
                "superseded_summary": "",
                "created_at": now,
                "updated_at": now,
            }
            _atomic_write_text(new_path, _serialize_wiki_markdown(meta, clean_body))
            self._rebuild_overview_pages()
            self._append_log(now, "created", norm_slug, f"{clean_title}: {clean_summary}")
            return {**self._load_node_from_file(new_path), "action": "created"}

    def forget_node(self, slug_or_path: str, now_iso: str | None = None) -> bool:
        try:
            norm_slug, path = self._confined_node_path(slug_or_path)
        except ValueError:
            return False
        now = now_iso or datetime.now().isoformat(timespec="seconds")
        with self._lock:
            if not path.is_file():
                return False
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            trash_dest = self.trash_root / f"{norm_slug.replace('/', '__')}_{stamp}.md"
            trash_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(trash_dest))
            self._rebuild_overview_pages()
            self._append_log(now, "archived_to_trash", norm_slug, f"移入回收站 {trash_dest.name}")
            return True

    def _rebuild_overview_pages(self) -> None:
        nodes = [self._load_node_from_file(p) for p in self._iter_node_files()]
        nodes.sort(key=lambda n: (n["updated_at"], n["slug"]), reverse=True)

        # 1) Build wiki/index.md (structured by category with 1-line hooks, hotwords & media link counts)
        index_lines = ["# 个人记忆 Wiki 导航 (index.md)", ""]
        if not nodes:
            index_lines.append("（当前尚未记录任何个人记忆节点；对话中提及喜好、近况、约定或共同回忆时将自动归档至此。）")
        else:
            for cat in WIKI_CATEGORIES:
                cat_nodes = [n for n in nodes if n["category"] == cat]
                if not cat_nodes:
                    continue
                index_lines.append(f"## {CATEGORY_LABELS[cat]} (`{cat}/`)")
                for n in cat_nodes[:40]:
                    hw_preview = "、".join(n["hotwords"][:6])
                    extra = []
                    if n["event_date"]:
                        extra.append(f"日期:{n['event_date']}")
                    if n["media_links"]:
                        extra.append(f"关联媒体:{len(n['media_links'])}个")
                    if hw_preview:
                        extra.append(f"热词:{hw_preview}")
                    suffix = f" （{' | '.join(extra)}）" if extra else ""
                    index_lines.append(f"- [[wiki/{n['slug']}.md|{n['title']}]] — {n['summary']}{suffix}")
                index_lines.append("")
        _atomic_write_text(self.root / "index.md", "\n".join(index_lines).strip() + "\n")

        # 2) Build wiki/hot.md (upcoming schedules + latest 8 updated memories)
        hot_lines = ["# 近期活跃记忆与待跟进约定 (hot.md)", ""]
        pending_events = [
            n for n in nodes if n["event_date"] and not n["followed_up"]
        ]
        pending_events.sort(key=lambda n: n["event_date"])
        if pending_events:
            hot_lines.append("## 待跟进重要约定")
            for ev in pending_events[:10]:
                hot_lines.append(
                    f"- 📅 `{ev['event_date']}` [[wiki/{ev['slug']}.md|{ev['title']}]]：{ev['summary']}"
                )
            hot_lines.append("")

        recent = nodes[:8]
        if recent:
            hot_lines.append("## 最近更新记忆")
            for r in recent:
                sup = f"（已覆盖旧记录：{r['superseded_summary']}）" if r["superseded_summary"] else ""
                media_tag = f" [含媒体Link: {','.join(r['media_links'])}]" if r["media_links"] else ""
                hot_lines.append(
                    f"- [[wiki/{r['slug']}.md|{r['title']}]]：{r['summary']}{sup}{media_tag}"
                )
        else:
            hot_lines.append("（暂无近期活跃记忆）")
        _atomic_write_text(self.root / "hot.md", "\n".join(hot_lines).strip() + "\n")

    def render_wiki_memory_context(self) -> str:
        """Render bounded `<wiki_memory_context>` payload for AgentRunner runtime_context."""
        with self._lock:
            pages = []
            for rel_name in ("hot.md", "index.md"):
                p = self.root / rel_name
                if not p.is_file():
                    continue
                raw = p.read_text(encoding="utf-8")
                truncated = len(raw) > OVERVIEW_CHAR_LIMIT
                pages.append(
                    {
                        "path": f"wiki/{rel_name}",
                        "text": raw[:OVERVIEW_CHAR_LIMIT],
                        "truncated": truncated,
                    }
                )
        encoded = json.dumps(
            {"kind": "wiki_memory_overview", "pages": pages},
            ensure_ascii=False,
        )
        encoded = encoded.replace("<", r"\u003c").replace(">", r"\u003e")
        return f"<{WIKI_MEMORY_CONTEXT_TAG}>\n{encoded}\n</{WIKI_MEMORY_CONTEXT_TAG}>"

    def match_hotwords(self, text: str, limit: int = 4) -> list[dict[str, Any]]:
        """Route A of Dual-Route Hotword Router: match user message against dynamic Wiki hotwords."""
        haystack = (text or "").strip().lower()
        if not haystack:
            return []
        with self._lock:
            nodes = [self._load_node_from_file(p) for p in self._iter_node_files()]

        scored: list[tuple[int, str, dict[str, Any]]] = []
        for node in nodes:
            matched_words: list[str] = []
            for hw in node["hotwords"]:
                w = hw.strip().lower()
                if w and w in haystack:
                    matched_words.append(hw)
            title_low = node["title"].strip().lower()
            if len(title_low) >= 2 and title_low in haystack and node["title"] not in matched_words:
                matched_words.append(node["title"])
            if matched_words:
                score = len(matched_words) * 3 + (2 if node["media_links"] else 0)
                scored.append(
                    (
                        score,
                        node["updated_at"],
                        {
                            "slug": node["slug"],
                            "title": node["title"],
                            "category": node["category"],
                            "summary": node["summary"],
                            "matched_hotwords": matched_words,
                            "media_links": node["media_links"],
                            "event_date": node["event_date"],
                        },
                    )
                )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def due_followup_nodes(self, today_str: str) -> list[dict[str, Any]]:
        """Return Wiki schedule nodes created on an earlier day whose event_date <= today_str."""
        with self._lock:
            nodes = [self._load_node_from_file(p) for p in self._iter_node_files()]
        due = [
            n
            for n in nodes
            if n["category"] == "events"
            and n["event_date"]
            and n["event_date"] <= today_str
            and (not n["created_at"] or n["created_at"][:10] < today_str)
            and not n["followed_up"]
        ]
        due.sort(key=lambda n: n["event_date"])
        return due

    def mark_nodes_followed_up(self, slugs: list[str], now_iso: str | None = None) -> None:
        now = now_iso or datetime.now().isoformat(timespec="seconds")
        with self._lock:
            changed = False
            for s in slugs:
                try:
                    _, path = self._confined_node_path(s)
                except ValueError:
                    continue
                if not path.is_file():
                    continue
                meta, body = _parse_wiki_markdown(path.read_text(encoding="utf-8"))
                meta["followed_up"] = True
                meta["updated_at"] = now
                _atomic_write_text(path, _serialize_wiki_markdown(meta, body))
                changed = True
            if changed:
                self._rebuild_overview_pages()

    def overview_files(self) -> dict[str, str]:
        with self._lock:
            out: dict[str, str] = {}
            for name in ("hot.md", "index.md", "log.md"):
                p = self.root / name
                out[name] = p.read_text(encoding="utf-8") if p.is_file() else ""
            return out
