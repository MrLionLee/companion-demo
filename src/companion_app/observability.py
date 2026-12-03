"""Native Harness JSONL RunItemJournal & RunObserver Store + Query-Time Evidence Reader.

Aligned with Desktop & Build observability architecture:
- `.data/runs/items/<run_id>.jsonl`: Written EXCLUSIVELY by `AgentRunner` via `JsonlRunItemJournal`
- `.data/runs/observations/<run_id>.jsonl`: Physical operation durations & run envelopes via `RunObserver`
- `.data/runs/meta/<run_id>.json`: Run identity, `parent_run_id` causal link, dual-route hotword hits,
  Wiki mutations, verified media selection, and warnings.
- Query-time `RunEvidenceStore`: Joins root Run + child Runs (`compaction`, `expression`) without
  maintaining a duplicate SQL trace table.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_harness.core.runtime.journal import JsonlRunItemJournal
from agent_harness.core.runtime.observability import (
    OperationMeasurement,
    RunEnvelope,
    RunObserver,
)

OBSERVATION_SCHEMA_VERSION = 1


def _summarize_serialized_item(payload: dict[str, Any]) -> tuple[str, str, dict[str, int] | None]:
    itype = str(payload.get("type") or "")
    tool_name = ""
    usage: dict[str, int] | None = None

    if itype == "agent_start_item":
        ctx_len = len(payload.get("context_messages") or [])
        inv_kind = payload.get("invocation_kind") or "standard"
        return f"激活角色 {payload.get('agent_name')} ({inv_kind}, 继承历史 {ctx_len} 条)", "", payload.get("context_usage")

    if itype == "user_input_item":
        msg = payload.get("raw_message") or {}
        content = str(msg.get("content") or "")
        return f"真人输入：{content[:90]}", "", None

    if itype == "runtime_input_item":
        reason = str(payload.get("injection_reason") or payload.get("reason") or "runtime_context")
        has_wiki = bool(payload.get("wiki_memory_context"))
        comp_mode = payload.get("compaction_mode")
        tags = [reason]
        if has_wiki:
            tags.append("含 <wiki_memory_context>")
        if comp_mode:
            tags.append(f"压缩重组:{comp_mode}")
        return f"Runtime 上下文检查点 ({', '.join(tags)})", "", None

    if itype == "model_generation_item":
        usage = payload.get("token_usage")
        msg = payload.get("raw_message") or {}
        calls = payload.get("tool_calls") or msg.get("tool_calls") or []
        if calls:
            names = [
                str((c.get("function") or {}).get("name") or c.get("name") or "")
                for c in calls
                if isinstance(c, dict)
            ]
            tool_name = ", ".join(n for n in names if n)
            return f"模型请求调用工具 -> {tool_name}", tool_name, usage
        preview = str(msg.get("content") or "").strip().replace("\n", " ")[:96]
        return f"模型输出：{preview or '(空)'}", "", usage

    if itype == "tool_call_item":
        raw_call = payload.get("raw_item") or {}
        tool_name = str(raw_call.get("name") or "")
        args_preview = str(raw_call.get("arguments") or "")[:90]
        return f"执行工具 {tool_name}({args_preview})", tool_name, None

    if itype == "tool_call_output_item":
        raw_out = payload.get("raw_item") or {}
        tool_name = str(raw_out.get("name") or "")
        is_err = bool(raw_out.get("is_error"))
        out_str = json.dumps(raw_out.get("output"), ensure_ascii=False)[:96]
        return f"工具回执 {tool_name} ({'错误' if is_err else '成功'})：{out_str}", tool_name, None

    if itype == "agent_end_item":
        return f"角色 {payload.get('agent_name')} 完成退出 ({payload.get('end_type', 'final_output')})", "", None

    return itype, "", None


class RunEvidenceStore(RunObserver):
    """Canonical JSONL RunItemJournal + Observation + Meta store & query-time reader."""

    def __init__(self, runs_root: Path) -> None:
        self.root = runs_root.resolve()
        self.items_dir = self.root / "items"
        self.obs_dir = self.root / "observations"
        self.meta_dir = self.root / "meta"
        self._lock = threading.RLock()
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        self.items_dir.mkdir(parents=True, exist_ok=True)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

    def journal(self, run_id: str) -> JsonlRunItemJournal:
        self._ensure_dirs()
        return JsonlRunItemJournal(path=self.items_dir / f"{run_id}.jsonl", run_id=run_id)

    # ---------------- RunObserver callbacks (fail-open) ----------------
    def on_run_envelope(self, envelope: RunEnvelope) -> None:
        payload = {
            "run_id": envelope.run_id,
            "parent_run_id": envelope.parent_run_id,
            "parent_item_id": envelope.parent_item_id,
            "status": envelope.status,
            "observed_at_unix_ns": envelope.observed_at_unix_ns,
            "error_type": envelope.error_type,
        }
        self._append_obs(envelope.run_id, "envelope", payload)

    def on_operation(self, measurement: OperationMeasurement) -> None:
        u = measurement.token_usage
        payload = {
            "run_id": measurement.run_id,
            "kind": measurement.kind,
            "name": measurement.name,
            "agent_name": measurement.agent_name,
            "turn": measurement.turn,
            "call_id": measurement.call_id,
            "item_id": measurement.item_id,
            "started_at_unix_ns": measurement.started_at_unix_ns,
            "ended_at_unix_ns": measurement.ended_at_unix_ns,
            "duration_ns": measurement.duration_ns,
            "status": measurement.status,
            "error_type": measurement.error_type,
            "token_usage": (
                {
                    "prompt_tokens": u.prompt_tokens,
                    "completion_tokens": u.completion_tokens,
                    "total_tokens": u.total_tokens,
                }
                if u is not None
                else None
            ),
        }
        self._append_obs(measurement.run_id, "measurement", payload)

    def _append_obs(self, run_id: str, record_type: str, payload: dict[str, Any]) -> None:
        line = json.dumps(
            {
                "version": OBSERVATION_SCHEMA_VERSION,
                "run_id": run_id,
                "record_type": record_type,
                "payload": payload,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        with self._lock:
            self._ensure_dirs()
            obs_path = self.obs_dir / f"{run_id}.jsonl"
            with obs_path.open("a", encoding="utf-8") as stream:
                stream.write(f"{line}\n")

    # ---------------- Run Metadata ----------------
    def write_meta(self, run_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._ensure_dirs()
            meta_path = self.meta_dir / f"{run_id}.json"
            current: dict[str, Any] = {"run_id": run_id}
            if meta_path.is_file():
                try:
                    current = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    current = {"run_id": run_id}
            for k, v in fields.items():
                if v is not None:
                    current[k] = v
            if "created_at" not in current:
                current["created_at"] = datetime.now().isoformat(timespec="seconds")
            meta_path.write_text(
                json.dumps(current, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return current

    def read_meta(self, run_id: str) -> dict[str, Any] | None:
        meta_path = self.meta_dir / f"{run_id}.json"
        if not meta_path.is_file():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    # ---------------- Query-Time Projection ----------------
    def _read_single_run_projection(self, run_id: str) -> dict[str, Any]:
        meta = self.read_meta(run_id) or {"run_id": run_id}
        raw_items: tuple[dict[str, Any], ...] = ()
        items_path = self.items_dir / f"{run_id}.jsonl"
        if items_path.is_file():
            try:
                raw_items = JsonlRunItemJournal(path=items_path, run_id=run_id).read_serialized_items()
            except Exception:
                raw_items = ()

        operations: list[dict[str, Any]] = []
        envelope_status = ""
        obs_path = self.obs_dir / f"{run_id}.jsonl"
        if obs_path.is_file():
            try:
                for line in obs_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    p = rec.get("payload") or {}
                    if rec.get("record_type") == "envelope":
                        envelope_status = str(p.get("status") or envelope_status)
                    elif rec.get("record_type") == "measurement":
                        operations.append(
                            {
                                "run_id": run_id,
                                "kind": p.get("kind", "run"),
                                "name": p.get("name", ""),
                                "agent_name": p.get("agent_name", ""),
                                "turn": p.get("turn"),
                                "call_id": p.get("call_id"),
                                "duration_ms": round(int(p.get("duration_ns") or 0) / 1_000_000, 2),
                                "status": p.get("status", "ok"),
                                "error_type": p.get("error_type"),
                                "token_usage": p.get("token_usage"),
                            }
                        )
            except Exception:
                pass

        run_ops = [op for op in operations if op["kind"] == "run"]
        model_ops = [op for op in operations if op["kind"] == "model"]
        duration_ms = round(sum(op["duration_ms"] for op in run_ops), 2) if run_ops else round(
            sum(op["duration_ms"] for op in model_ops), 2
        )

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tool_calls: list[str] = []
        formatted_items: list[dict[str, Any]] = []

        for item in raw_items:
            summary, tname, usage = _summarize_serialized_item(item)
            if item.get("type") == "tool_call_item" and tname:
                tool_calls.append(tname)
            if item.get("type") == "model_generation_item" and isinstance(usage, dict):
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                total_tokens += int(usage.get("total_tokens") or 0)
            formatted_items.append(
                {
                    "item_id": item.get("item_id", ""),
                    "type": item.get("type", ""),
                    "agent_name": item.get("agent_name", ""),
                    "origin": item.get("origin", ""),
                    "tool_name": tname,
                    "summary": summary,
                    "token_usage": usage,
                    "payload": item,
                }
            )

        status = str(meta.get("status") or envelope_status or "completed")
        return {
            "run_id": run_id,
            "parent_run_id": meta.get("parent_run_id"),
            "role_key": str(meta.get("role_key") or meta.get("kind") or "companion_agent"),
            "role_label": str(meta.get("role_label") or meta.get("kind") or run_id),
            "status": status,
            "error": str(meta.get("error_message") or ""),
            "duration_ms": duration_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tool_calls": tool_calls,
            "operations": operations,
            "items": formatted_items,
            "meta": meta,
        }

    def _all_metas(self) -> list[dict[str, Any]]:
        if not self.meta_dir.is_dir():
            return []
        metas: list[dict[str, Any]] = []
        for f in self.meta_dir.glob("*.json"):
            try:
                metas.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        metas.sort(key=lambda m: (str(m.get("created_at") or ""), str(m.get("run_id") or "")), reverse=True)
        return metas

    def list_runs(self, limit: int = 80, query: str = "", status: str = "") -> list[dict[str, Any]]:
        metas = self._all_metas()
        children_by_parent: dict[str, list[str]] = {}
        roots: list[dict[str, Any]] = []
        for m in metas:
            pid = m.get("parent_run_id")
            if pid:
                children_by_parent.setdefault(str(pid), []).append(str(m["run_id"]))
            else:
                roots.append(m)

        q = (query or "").strip().lower()
        st_filter = (status or "").strip()
        results: list[dict[str, Any]] = []

        for idx, root_meta in enumerate(roots):
            rid = str(root_meta["run_id"])
            root_proj = self._read_single_run_projection(rid)
            child_ids = list(reversed(children_by_parent.get(rid, [])))
            child_projs = [self._read_single_run_projection(cid) for cid in child_ids]
            all_subruns = [root_proj, *child_projs]

            agg_duration = round(sum(s["duration_ms"] for s in all_subruns), 2)
            agg_prompt = sum(s["prompt_tokens"] for s in all_subruns)
            agg_comp = sum(s["completion_tokens"] for s in all_subruns)
            agg_total = sum(s["total_tokens"] for s in all_subruns)
            agg_tools = sum(len(s["tool_calls"]) for s in all_subruns)

            final_status = str(root_meta.get("status") or root_proj["status"] or "completed")
            if st_filter and final_status != st_filter:
                continue

            user_input = str(root_meta.get("user_input") or "")
            output_preview = str(root_meta.get("output_preview") or "")
            stage = str(root_meta.get("stage") or root_meta.get("kind") or "turn")

            if q and not (
                q in rid.lower()
                or q in user_input.lower()
                or q in output_preview.lower()
                or q in stage.lower()
            ):
                continue

            hotword_routes = root_meta.get("hotword_routes") or {"wiki_route_a": [], "kb_route_b": []}
            wiki_mutations = root_meta.get("wiki_mutations") or []

            results.append(
                {
                    "seq": len(roots) - idx,
                    "turn_id": rid,
                    "trigger_kind": str(root_meta.get("kind") or "turn"),
                    "input_mode": str(root_meta.get("input_mode") or "text"),
                    "user_input": user_input,
                    "stage": stage,
                    "media_trigger": str(root_meta.get("media_trigger") or "none"),
                    "selected_media_title": str(root_meta.get("selected_media_title") or ""),
                    "bubble_count": int(root_meta.get("bubble_count") or 0),
                    "output_preview": output_preview,
                    "model_alias": str(root_meta.get("model_alias") or ""),
                    "status": final_status,
                    "error_message": str(root_meta.get("error_message") or ""),
                    "total_duration_ms": agg_duration,
                    "prompt_tokens": agg_prompt,
                    "completion_tokens": agg_comp,
                    "total_tokens": agg_total,
                    "tool_call_count": agg_tools,
                    "memory_write_count": len(wiki_mutations),
                    "compacted": any(s["role_key"] in {"context_compactor", "compaction", "compact"} for s in all_subruns),
                    "hotword_routes": hotword_routes,
                    "created_at": str(root_meta.get("created_at") or ""),
                    "roles": [
                        {
                            "role_key": s["role_key"],
                            "role_label": s["role_label"],
                            "duration_ms": s["duration_ms"],
                            "total_tokens": s["total_tokens"],
                            "tool_calls": s["tool_calls"],
                            "status": s["status"],
                        }
                        for s in all_subruns
                    ],
                }
            )
            if len(results) >= limit:
                break
        return results

    def get_run_detail(self, run_id: str) -> dict[str, Any] | None:
        root_meta = self.read_meta(run_id)
        if root_meta is None:
            return None
        metas = self._all_metas()
        child_ids = [
            str(m["run_id"])
            for m in reversed(metas)
            if str(m.get("parent_run_id") or "") == run_id
        ]
        root_proj = self._read_single_run_projection(run_id)
        child_projs = [self._read_single_run_projection(cid) for cid in child_ids]
        all_subruns = [root_proj, *child_projs]
        for s in all_subruns:
            s.pop("meta", None)

        wiki_mutations = root_meta.get("wiki_mutations") or []
        hotword_routes = root_meta.get("hotword_routes") or {"wiki_route_a": [], "kb_route_b": []}

        return {
            "seq": 1,
            "turn_id": run_id,
            "trigger_kind": str(root_meta.get("kind") or "turn"),
            "input_mode": str(root_meta.get("input_mode") or "text"),
            "user_input": str(root_meta.get("user_input") or ""),
            "stage": str(root_meta.get("stage") or root_meta.get("kind") or "turn"),
            "media_trigger": str(root_meta.get("media_trigger") or "none"),
            "selected_media_title": str(root_meta.get("selected_media_title") or ""),
            "bubble_count": int(root_meta.get("bubble_count") or 0),
            "output_preview": str(root_meta.get("output_preview") or ""),
            "model_alias": str(root_meta.get("model_alias") or ""),
            "status": str(root_meta.get("status") or root_proj["status"] or "completed"),
            "error_message": str(root_meta.get("error_message") or ""),
            "total_duration_ms": round(sum(s["duration_ms"] for s in all_subruns), 2),
            "prompt_tokens": sum(s["prompt_tokens"] for s in all_subruns),
            "completion_tokens": sum(s["completion_tokens"] for s in all_subruns),
            "total_tokens": sum(s["total_tokens"] for s in all_subruns),
            "tool_call_count": sum(len(s["tool_calls"]) for s in all_subruns),
            "memory_write_count": len(wiki_mutations),
            "compacted": any(s["role_key"] in {"context_compactor", "compaction", "compact"} for s in all_subruns),
            "hotword_routes": hotword_routes,
            "created_at": str(root_meta.get("created_at") or ""),
            "subruns": all_subruns,
            "memory_mutations": wiki_mutations,
            "warnings": root_meta.get("warnings") or [],
        }

    def overview_stats(self, *, wiki_count: int, kb_qa_count: int, message_count: int) -> dict[str, Any]:
        runs = self.list_runs(limit=500)
        total_runs = len(runs)
        completed = sum(1 for r in runs if r["status"] == "completed")
        failed = total_runs - completed
        total_tokens = sum(r["total_tokens"] for r in runs)
        total_tools = sum(r["tool_call_count"] for r in runs)
        avg_dur = round(sum(r["total_duration_ms"] for r in runs) / total_runs, 1) if total_runs else 0.0
        return {
            "total_runs": total_runs,
            "completed_runs": completed,
            "failed_runs": failed,
            "total_tokens": total_tokens,
            "total_tool_calls": total_tools,
            "avg_duration_ms": avg_dur,
            "memory_count": wiki_count,
            "media_count": kb_qa_count,
            "message_count": message_count,
        }

    def clear_all(self) -> None:
        with self._lock:
            for d in (self.items_dir, self.obs_dir, self.meta_dir):
                if d.is_dir():
                    shutil.rmtree(d)
            self._ensure_dirs()
