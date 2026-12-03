import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Settings,
  BookOpen,
  UserCog,
  ExternalLink,
} from "lucide-react";
import { adminApi } from "./api";
import { ObservabilityView } from "./ObservabilityView";
import { SettingsView } from "./SettingsView";
import { ThreeLayerMemoryView, PersonaAndMemoryView } from "./MediaAndPersonaViews";
import type {
  OverviewStats,
  Persona,
  ServiceStatusMap,
  SessionSnapshot,
} from "./types";

type AdminRoute = "observability" | "memory" | "settings" | "persona";

const WEB_ORIGIN = `http://${window.location.hostname || "127.0.0.1"}:5202`;

function parseHashRoute(): AdminRoute {
  const raw = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  if (raw === "settings" || raw === "persona") return raw;
  if (raw === "memory" || raw === "media") return "memory";
  return "observability";
}

const ROUTE_META: Record<AdminRoute, { title: string; desc: string }> = {
  observability: {
    title: "Harness 运行观测 (JSONL Evidence)",
    desc: "对齐原版 AgentRunner 控制面：实时检视 Root → Child 因果树、双路热词命中、自动/手动压缩与 Canonical RunItems",
  },
  memory: {
    title: "三层记忆与大脑工作台",
    desc: "统一可视化管理：第 1 层超长会话压缩 (Session) · 第 2 层个人 Wiki 记忆与媒体 Link (.data/wiki/) · 第 3 层女友预设大脑知识库 (QA + Meta)",
  },
  settings: {
    title: "AI 服务配置中心",
    desc: "统一管理大模型 (LLM)、语音识别 (ASR)、语音合成 (TTS)、图像生成与视频生成全部 5 项服务凭据",
  },
  persona: {
    title: "角色调教与时间推进验收",
    desc: "调教林晚人设与口语分气泡风格，模拟跨日时间推进验证个人 Wiki 到期日程主动关怀",
  },
};

export const App: React.FC = () => {
  const [route, setRoute] = useState<AdminRoute>(parseHashRoute);
  const [stats, setStats] = useState<OverviewStats | null>(null);
  const [session, setSession] = useState<SessionSnapshot | null>(null);
  const [serviceStatus, setServiceStatus] = useState<ServiceStatusMap | null>(null);
  const [persona, setPersona] = useState<Persona | null>(null);
  const [clock, setClock] = useState("");
  const [toast, setToast] = useState<{ msg: string; isErr: boolean } | null>(null);

  const notify = (msg: string, isErr = false) => {
    setToast({ msg, isErr });
    window.clearTimeout((notify as unknown as { _t?: number })._t);
    (notify as unknown as { _t?: number })._t = window.setTimeout(() => setToast(null), 4400);
  };

  const refreshOverview = useCallback(() => {
    adminApi
      .overview()
      .then((res) => {
        setStats(res.stats);
        setSession(res.session);
        setServiceStatus(res.service_status);
        setPersona(res.persona);
        setClock(res.clock);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshOverview();
    const onHash = () => setRoute(parseHashRoute());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, [refreshOverview]);

  const navigate = (next: AdminRoute) => {
    window.location.hash = `#/${next}`;
    setRoute(next);
  };

  const meta = ROUTE_META[route];

  return (
    <div className="admin-shell">
      {toast && (
        <div className={`adm-toast ${toast.isErr ? "err" : "ok"}`}>{toast.msg}</div>
      )}

      {/* Left Sidebar */}
      <aside className="admin-sidebar">
        <div className="admin-brand-row">
          <span className="brand-square">C</span>
          <div>
            <strong>Companion Studio</strong>
            <span className="brand-sub">Harness Admin</span>
          </div>
        </div>

        <nav className="admin-nav">
          <button
            type="button"
            className={route === "observability" ? "active" : ""}
            onClick={() => navigate("observability")}
          >
            <Activity size={16} />
            <span>运行观测</span>
            {stats ? <em className="nav-pill">{stats.total_runs}</em> : null}
          </button>
          <button
            type="button"
            className={route === "memory" ? "active" : ""}
            onClick={() => navigate("memory")}
          >
            <BookOpen size={16} />
            <span>三层记忆与大脑</span>
            {stats ? (
              <em className="nav-pill">{stats.memory_count + stats.media_count}</em>
            ) : null}
          </button>
          <button
            type="button"
            className={route === "settings" ? "active" : ""}
            onClick={() => navigate("settings")}
          >
            <Settings size={16} />
            <span>AI 服务设置</span>
            <i
              className={`nav-dot ${
                serviceStatus?.llm.configured ? "ok" : "warn"
              }`}
            />
          </button>
          <button
            type="button"
            className={route === "persona" ? "active" : ""}
            onClick={() => navigate("persona")}
          >
            <UserCog size={16} />
            <span>人设与时间模拟</span>
          </button>
        </nav>

        <div className="admin-sidebar-footer">
          <div className="svc-mini-list">
            <div>
              <span>LLM 内核</span>
              <b className={serviceStatus?.llm.configured ? "ok" : "warn"}>
                {serviceStatus?.llm.configured ? "就绪" : "未配"}
              </b>
            </div>
            <div>
              <span>语音识别 ASR</span>
              <b className={serviceStatus?.asr.configured ? "ok" : "warn"}>
                {serviceStatus?.asr.configured ? "就绪" : "未配"}
              </b>
            </div>
            <div>
              <span>语音合成 TTS</span>
              <b className={serviceStatus?.tts.configured ? "ok" : "warn"}>
                {serviceStatus?.tts.configured ? "就绪" : "未配"}
              </b>
            </div>
            <div>
              <span>图像 / 视频生成</span>
              <b
                className={
                  serviceStatus?.image_gen?.configured || serviceStatus?.video_gen?.configured
                    ? "ok"
                    : "warn"
                }
              >
                {serviceStatus?.image_gen?.configured || serviceStatus?.video_gen?.configured
                  ? "已配"
                  : "QA兜底"}
              </b>
            </div>
          </div>

          <a
            href={WEB_ORIGIN}
            target="_blank"
            rel="noreferrer"
            className="open-web-btn"
          >
            <span>打开前台陪伴页 (5202)</span>
            <ExternalLink size={14} />
          </a>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="admin-main-col">
        <header className="admin-topbar">
          <div className="admin-breadcrumb">
            Companion Studio / <strong>{meta.title}</strong>
          </div>
          <div className="topbar-right-status">
            <span>当前角色：{persona?.name || "林晚"}</span>
            <span>·</span>
            <span>Wiki 节点：{stats?.memory_count ?? 0}</span>
            <span>·</span>
            <span>预设 QA：{stats?.media_count ?? 0}</span>
            <span>·</span>
            <span>时钟：{clock ? clock.slice(0, 16).replace("T", " ") : "—"}</span>
          </div>
        </header>

        <main className="admin-viewport">
          <div className="page-heading">
            <h1>{meta.title}</h1>
            <p>{meta.desc}</p>
          </div>

          {route === "observability" && (
            <ObservabilityView
              stats={stats}
              session={session}
              onRefreshOverview={refreshOverview}
              onNotify={notify}
            />
          )}
          {route === "memory" && (
            <ThreeLayerMemoryView
              onNotify={notify}
              onRefreshOverview={refreshOverview}
            />
          )}
          {route === "settings" && (
            <SettingsView
              onStatusUpdated={(st) => setServiceStatus(st)}
              onNotify={notify}
            />
          )}
          {route === "persona" && (
            <PersonaAndMemoryView
              persona={persona}
              clock={clock}
              onPersonaUpdated={(p, c) => {
                setPersona(p);
                setClock(c);
              }}
              onNotify={notify}
            />
          )}
        </main>
      </div>
    </div>
  );
};
