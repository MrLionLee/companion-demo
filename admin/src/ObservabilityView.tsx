import React, { useEffect, useState } from "react";
import {
  RefreshCw,
  Search,
  ChevronRight,
  Cpu,
  Wrench,
  Clock,
  CheckCircle2,
  XCircle,
  Layers,
  Trash2,
  Minimize2,
} from "lucide-react";
import { adminApi } from "./api";
import type {
  CanonicalRunItemView,
  OverviewStats,
  SessionSnapshot,
  TraceRunDetail,
  TraceRunSummary,
} from "./types";

const ITEM_TYPE_LABELS: Record<string, { label: string; color: string }> = {
  agent_start_item: { label: "Agent Start", color: "#6366f1" },
  runtime_input_item: { label: "Runtime Context", color: "#64748b" },
  user_input_item: { label: "User Input", color: "#0284c7" },
  model_generation_item: { label: "Model Generation", color: "#7c3aed" },
  tool_call_item: { label: "Tool Call", color: "#d97706" },
  tool_call_output_item: { label: "Tool Output", color: "#059669" },
  agent_end_item: { label: "Agent End", color: "#0f766e" },
};

const ROLE_COLORS: Record<string, string> = {
  companion_agent: "#2563eb",
  context_compactor: "#9333ea",
  bubble_expression_editor: "#0f766e",
  proactive_followup: "#db2777",
};

interface Props {
  stats: OverviewStats | null;
  session: SessionSnapshot | null;
  onRefreshOverview: () => void;
  onNotify: (msg: string, isErr?: boolean) => void;
}

export const ObservabilityView: React.FC<Props> = ({
  stats,
  session,
  onRefreshOverview,
  onNotify,
}) => {
  const [runs, setRuns] = useState<TraceRunSummary[]>([]);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [compacting, setCompacting] = useState(false);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TraceRunDetail | null>(null);
  const [selectedItem, setSelectedItem] = useState<CanonicalRunItemView | null>(null);

  const loadRuns = async (keepSelection = true) => {
    setLoading(true);
    try {
      const res = await adminApi.listRuns(query, statusFilter);
      setRuns(res.items);
      onRefreshOverview();
      const targetId =
        keepSelection && selectedTurnId && res.items.some((r) => r.turn_id === selectedTurnId)
          ? selectedTurnId
          : res.items[0]?.turn_id || null;
      setSelectedTurnId(targetId);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadRuns(false);
  }, [statusFilter]);

  useEffect(() => {
    if (!selectedTurnId) {
      setDetail(null);
      setSelectedItem(null);
      return;
    }
    let active = true;
    adminApi
      .getRun(selectedTurnId)
      .then((d) => {
        if (!active) return;
        setDetail(d);
        const firstInteresting =
          d.subruns.flatMap((s) => s.items).find((it) => it.type === "runtime_input_item") ||
          d.subruns.flatMap((s) => s.items).find((it) => it.type === "model_generation_item") ||
          d.subruns[0]?.items[0] ||
          null;
        setSelectedItem(firstInteresting);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [selectedTurnId]);

  const handleManualCompact = async () => {
    setCompacting(true);
    try {
      const res = await adminApi.compactSession();
      onNotify(
        `已完成会话上下文压缩（累计第 ${res.session.compaction_count} 次），摘要与最新 Wiki 目录已重组！`
      );
      await loadRuns(false);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "压缩失败", true);
    } finally {
      setCompacting(false);
    }
  };

  const routeACount = detail?.hotword_routes?.wiki_route_a?.length || 0;
  const routeBCount = detail?.hotword_routes?.kb_route_b?.length || 0;

  return (
    <div className="obs-container">
      {/* KPI Metrics Row */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Root Runs (JSONL 证据)</span>
          <strong className="kpi-value">{stats?.total_runs ?? 0}</strong>
          <span className="kpi-sub">
            成功 {stats?.completed_runs ?? 0} · 异常 {stats?.failed_runs ?? 0}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">超长会话水位 / 压缩</span>
          <strong className="kpi-value">
            {(session?.context_tokens ?? 0).toLocaleString("zh-CN")} tok
          </strong>
          <span className="kpi-sub">
            上下文 {session?.message_count ?? 0} 条 · 已压缩 {session?.compaction_count ?? 0} 次
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Runner 工具调用</span>
          <strong className="kpi-value">{stats?.total_tool_calls ?? 0}</strong>
          <span className="kpi-sub">Wiki 读写 / QA 检索 / 实时生成</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">平均端到端延迟</span>
          <strong className="kpi-value">{stats?.avg_duration_ms ?? 0} ms</strong>
          <span className="kpi-sub">AgentRunner → Child Invocations</span>
        </div>
      </div>

      {/* Filter Toolbar */}
      <div className="panel-toolbar">
        <form
          className="obs-search"
          onSubmit={(e) => {
            e.preventDefault();
            void loadRuns();
          }}
        >
          <Search size={15} />
          <input
            type="text"
            placeholder="按 Run ID、用户输入、输出预览或阶段搜索..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </form>
        <div className="toolbar-right">
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="">全部状态</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>
          <button
            type="button"
            className="adm-btn"
            disabled={compacting}
            onClick={handleManualCompact}
            title="立即调用 context_compactor 角色压缩当前会话历史并重组 <wiki_memory_context>"
          >
            <Minimize2 size={14} /> {compacting ? "压缩中..." : "手动 /compact"}
          </button>
          <button type="button" className="adm-btn" onClick={() => loadRuns()}>
            <RefreshCw size={14} className={loading ? "spin" : ""} /> 刷新证据
          </button>
          {runs.length > 0 && (
            <button
              type="button"
              className="adm-btn"
              onClick={async () => {
                await adminApi.clearRuns();
                setSelectedTurnId(null);
                setDetail(null);
                setSelectedItem(null);
                await loadRuns(false);
              }}
              title="清空 .data/runs JSONL 观测记录"
            >
              <Trash2 size={14} /> 清空观测
            </button>
          )}
        </div>
      </div>

      {/* Workbench Split Layout */}
      <div className="workbench-split">
        {/* Left: Root Run List */}
        <div className="runs-list-pane">
          <div className="pane-head">
            <span>Root Runs 列表 ({runs.length}) · 原生 JSONL Journal</span>
          </div>
          {runs.length === 0 ? (
            <div className="adm-empty">
              暂无运行轨迹。在陪伴前端 (5202) 发一条消息或点击上方「手动 /compact」，即可实时查看原版{" "}
              <code>JsonlRunItemJournal</code> 与双路热词命中轨迹！
            </div>
          ) : (
            <div className="run-rows">
              {runs.map((r) => {
                const hitA = r.hotword_routes?.wiki_route_a?.length || 0;
                const hitB = r.hotword_routes?.kb_route_b?.length || 0;
                return (
                  <button
                    key={r.turn_id}
                    type="button"
                    className={`run-row-item ${selectedTurnId === r.turn_id ? "selected" : ""}`}
                    onClick={() => setSelectedTurnId(r.turn_id)}
                  >
                    <div className="run-row-top">
                      <span className={`status-dot ${r.status}`} />
                      <code className="mono-id">{r.turn_id}</code>
                      <span className="stage-chip">{r.stage || r.trigger_kind}</span>
                      {r.compacted && <span className="stage-chip compact-tag">📦 Compaction</span>}
                      <span className="run-time">{r.created_at.slice(11, 19)}</span>
                    </div>
                    <div className="run-row-input">{r.user_input || "（系统触发）"}</div>
                    <div className="run-row-metrics">
                      {r.input_mode === "voice" && <span className="stage-chip">🎤 语音输入</span>}
                      <span>
                        <Clock size={12} /> {Math.round(r.total_duration_ms)}ms
                      </span>
                      <span>
                        <Cpu size={12} /> {r.total_tokens} tok
                      </span>
                      {r.tool_call_count > 0 && (
                        <span className="tool-hit">
                          <Wrench size={12} /> {r.tool_call_count} tools
                        </span>
                      )}
                      {hitA > 0 && <span className="route-a-pill">🔥 Wiki热词×{hitA}</span>}
                      {hitB > 0 && <span className="route-b-pill">🌸 QA热词×{hitB}</span>}
                      {r.media_trigger !== "none" && (
                        <span className="media-hit">📸 {r.media_trigger}</span>
                      )}
                      <ChevronRight size={14} className="row-arrow" />
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Right: RunWorkbench Trace Drill-Down */}
        <div className="run-detail-pane">
          {!detail ? (
            <div className="adm-empty">
              选择左侧任一 Root Run 查看主/子角色因果树、双路热词命中与 Canonical RunItem JSONL 载荷
            </div>
          ) : (
            <div className="detail-scroll">
              <div className="detail-summary-bar">
                <div>
                  <div className="detail-title-line">
                    <h3>{detail.turn_id}</h3>
                    <span className={`adm-badge ${detail.status === "completed" ? "ok" : "err"}`}>
                      {detail.status === "completed" ? (
                        <CheckCircle2 size={13} />
                      ) : (
                        <XCircle size={13} />
                      )}
                      {detail.status}
                    </span>
                    {detail.input_mode === "voice" && <span className="adm-badge neutral">🎤 语音输入</span>}
                    <span className="adm-badge neutral">模型: {detail.model_alias || "—"}</span>
                    <span className="adm-badge neutral">阶段: {detail.stage}</span>
                  </div>
                  <p className="detail-io-preview">
                    <strong>输入：</strong>
                    {detail.user_input} <br />
                    <strong>输出预览 ({detail.bubble_count} 气泡)：</strong>
                    {detail.output_preview || detail.error_message}
                  </p>
                </div>
                <div className="detail-stat-box">
                  <div>
                    <span>总耗时</span>
                    <strong>{detail.total_duration_ms} ms</strong>
                  </div>
                  <div>
                    <span>Tokens (In/Out)</span>
                    <strong>
                      {detail.prompt_tokens} / {detail.completion_tokens}
                    </strong>
                  </div>
                </div>
              </div>

              {/* Dual-Route Hotword Hits Panel */}
              {(routeACount > 0 || routeBCount > 0) && (
                <div className="mutations-strip">
                  {detail.hotword_routes?.wiki_route_a.map((a) => (
                    <span key={a.slug} className="route-a-chip">
                      🔥 路线A·个人Wiki命中 [{a.slug}]《{a.title}》 (热词:{" "}
                      {a.matched_hotwords.join("、")})
                    </span>
                  ))}
                  {detail.hotword_routes?.kb_route_b.map((b) => (
                    <span key={b.qa_id} className="route-b-chip">
                      🌸 路线B·女友QA命中 [{b.qa_id}]《{b.topic}》 (热词:{" "}
                      {b.matched_hotwords.join("、")}
                      {b.in_cooldown ? " · 冷却中" : ""})
                    </span>
                  ))}
                </div>
              )}

              {/* Root -> Child Causal Waterfall */}
              <div className="waterfall-box">
                <div className="section-mini-title">
                  <Layers size={14} /> Root → Child 执行因果瀑布 (observations/*.jsonl)
                </div>
                {detail.subruns.map((sub, i) => {
                  const pct = Math.max(
                    6,
                    Math.min(100, (sub.duration_ms / Math.max(1, detail.total_duration_ms)) * 100)
                  );
                  const barColor = ROLE_COLORS[sub.role_key] || "#3b82f6";
                  return (
                    <div key={sub.run_id} className="waterfall-row">
                      <div className="wf-label">
                        <strong>
                          {i === 0 ? "Root · " : "↳ Child · "}
                          {sub.role_label}
                        </strong>
                        <code className="mono-xs">
                          {sub.run_id}
                          {sub.tool_calls.length > 0 ? ` · tools: ${sub.tool_calls.join(", ")}` : ""}
                        </code>
                      </div>
                      <div className="wf-bar-track">
                        <div
                          className="wf-bar-fill"
                          style={{ width: `${pct}%`, background: barColor }}
                        />
                      </div>
                      <div className="wf-meta">
                        <span>{sub.duration_ms} ms</span>
                        <span>{sub.total_tokens} tok</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Wiki Mutations & Warnings */}
              {(detail.memory_mutations.length > 0 || detail.warnings.length > 0) && (
                <div className="mutations-strip">
                  {detail.memory_mutations.map((m) => (
                    <span key={m.id} className="mutation-chip">
                      📔 Wiki {m.action === "updated" ? "覆写修订" : m.action === "deleted" ? "移入回收站" : "新建节点"}{" "}
                      [{m.fact_key}]: {m.content}
                      {m.hotwords && m.hotwords.length > 0
                        ? ` (动态热词: ${m.hotwords.join("、")})`
                        : ""}
                      {m.media_links && m.media_links.length > 0
                        ? ` [挂载媒体Link×${m.media_links.length}]`
                        : ""}
                    </span>
                  ))}
                  {detail.warnings.map((w, idx) => (
                    <span key={idx} className="warning-chip">
                      ⚠️ 降级提示 [{w.service}]: {w.message}
                    </span>
                  ))}
                </div>
              )}

              {/* Canonical RunItems Timeline + Payload Inspector */}
              <div className="items-inspector-grid">
                <div className="items-timeline-col">
                  <div className="section-mini-title">Canonical RunItems (items/*.jsonl)</div>
                  {detail.subruns.map((sub) => (
                    <div key={sub.run_id} className="subrun-group">
                      <div className="subrun-group-header">{sub.role_label}</div>
                      {sub.items.map((it) => {
                        const meta = ITEM_TYPE_LABELS[it.type] || {
                          label: it.type,
                          color: "#475569",
                        };
                        const isSel = selectedItem?.item_id === it.item_id;
                        return (
                          <button
                            key={it.item_id}
                            type="button"
                            className={`item-step-btn ${isSel ? "active" : ""}`}
                            onClick={() => setSelectedItem(it)}
                          >
                            <span
                              className="item-type-tag"
                              style={{
                                color: meta.color,
                                borderColor: `${meta.color}40`,
                                background: `${meta.color}10`,
                              }}
                            >
                              {meta.label}
                            </span>
                            <span className="item-step-summary">{it.summary}</span>
                          </button>
                        );
                      })}
                    </div>
                  ))}
                </div>

                <div className="item-payload-col">
                  <div className="section-mini-title">
                    单步原始 JSONL 证据载荷 ({selectedItem?.item_id || "未选择"})
                  </div>
                  {selectedItem ? (
                    <pre className="json-viewer">
                      {JSON.stringify(selectedItem.payload, null, 2)}
                    </pre>
                  ) : (
                    <div className="adm-empty">点击左侧任意 RunItem 查看原始协议 JSON</div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
