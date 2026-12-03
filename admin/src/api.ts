import type {
  EdgeVoiceOption,
  KbQaEntry,
  MediaAsset,
  OverviewStats,
  Persona,
  ServiceSettings,
  ServiceStatusMap,
  SessionSnapshot,
  TraceRunDetail,
  TraceRunSummary,
  VoicePreset,
  WikiCategory,
  WikiNode,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data?.message || data?.detail || `HTTP ${resp.status}`);
  }
  return data as T;
}

export const adminApi = {
  overview: () =>
    req<{
      stats: OverviewStats;
      session: SessionSnapshot;
      service_status: ServiceStatusMap;
      active_model: string;
      clock: string;
      persona: Persona;
    }>("/api/admin/overview"),

  listRuns: (q = "", status = "") =>
    req<{ items: TraceRunSummary[] }>(
      `/api/admin/runs?q=${encodeURIComponent(q)}&status=${encodeURIComponent(status)}`
    ),

  getRun: (turnId: string) => req<TraceRunDetail>(`/api/admin/runs/${turnId}`),

  clearRuns: () => req<{ ok: boolean }>("/api/admin/runs", { method: "DELETE" }),

  getSession: () => req<SessionSnapshot>("/api/session"),

  compactSession: () =>
    req<{ ok: boolean; session: SessionSnapshot }>("/api/session/compact", {
      method: "POST",
    }),

  getWiki: (q = "") =>
    req<{ overview: Record<string, string>; nodes: WikiNode[] }>(
      `/api/wiki?q=${encodeURIComponent(q)}`
    ),

  upsertWikiNode: (body: {
    slug: string;
    title: string;
    category: WikiCategory;
    summary: string;
    content?: string;
    hotwords: string[];
    media_links: string[];
    event_date?: string;
    replace_media_links?: boolean;
  }) =>
    req<{
      node: WikiNode;
      overview: Record<string, string>;
      nodes: WikiNode[];
    }>("/api/wiki/nodes", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  deleteWikiNode: (slug: string) =>
    req<{ deleted: boolean; overview: Record<string, string>; nodes: WikiNode[] }>(
      `/api/wiki/nodes?slug=${encodeURIComponent(slug)}`,
      { method: "DELETE" }
    ),

  listKbQa: (q = "") =>
    req<{ items: KbQaEntry[] }>(`/api/kb/qa?q=${encodeURIComponent(q)}`),

  upsertKbQa: (body: {
    qa_id?: string;
    topic: string;
    question: string;
    answer: string;
    hotwords: string[];
    media_ids: string[];
    proactive_enabled: boolean;
    cooldown_turns: number;
  }) =>
    req<{ item: KbQaEntry; items: KbQaEntry[] }>("/api/kb/qa", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  patchKbQa: (
    id: string,
    body: {
      topic?: string;
      question?: string;
      answer?: string;
      hotwords?: string[];
      media_ids?: string[];
      proactive_enabled?: boolean;
      cooldown_turns?: number;
    }
  ) =>
    req<{ item: KbQaEntry; items: KbQaEntry[] }>(`/api/kb/qa/${id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  deleteKbQa: (id: string) =>
    req<{ deleted: boolean; items: KbQaEntry[] }>(`/api/kb/qa/${id}`, {
      method: "DELETE",
    }),

  listMedia: () => req<{ items: MediaAsset[] }>("/api/media"),

  uploadMedia: (fd: FormData) =>
    req<{
      item: MediaAsset;
      qa_item?: KbQaEntry;
      items: MediaAsset[];
      qa_items: KbQaEntry[];
    }>("/api/media", {
      method: "POST",
      body: fd,
    }),

  deleteMedia: (id: string) =>
    req<{ deleted: boolean; items: MediaAsset[] }>(`/api/media/${id}`, {
      method: "DELETE",
    }),

  getSettings: () =>
    req<{
      settings: ServiceSettings;
      status: ServiceStatusMap;
      voice_presets: VoicePreset[];
      edge_voices?: EdgeVoiceOption[];
    }>("/api/settings"),

  saveSettings: (patch: Partial<ServiceSettings>) =>
    req<{
      settings: ServiceSettings;
      status: ServiceStatusMap;
      voice_presets: VoicePreset[];
      edge_voices?: EdgeVoiceOption[];
    }>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),

  testService: (svc: "llm" | "asr" | "tts" | "image_gen" | "video_gen") =>
    req<{ ok: boolean; message: string; audio_url?: string; media_url?: string }>(
      `/api/settings/test/${svc}`,
      { method: "POST", body: JSON.stringify({}) }
    ),

  patchPersona: (body: Partial<Persona>) =>
    req<{ persona: Persona; clock: string }>("/api/persona", {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  triggerProactiveCheck: () =>
    req<{ triggered: boolean; assistant_messages: unknown[] }>(
      "/api/chat/proactive-check",
      { method: "POST" }
    ),

  clearChat: () =>
    req<{ ok: boolean; memories_preserved: number; session: SessionSnapshot }>(
      "/api/chat/clear",
      { method: "POST" }
    ),
};
