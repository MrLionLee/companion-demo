import type {
  BootstrapPayload,
  ChatMessage,
  MediaAsset,
  MemoryCategory,
  MemoryItem,
  Persona,
  ServiceSettings,
  ServiceStatusMap,
  ServiceWarning,
  VoicePreset,
} from "./types";

export class ApiRequestError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export const BASE_PATH = (() => {
  const seg = window.location.pathname.split("/").filter(Boolean)[0];
  if (!seg || seg === "login" || seg === "api" || seg === "media" || seg === "assets") {
    return "";
  }
  return `/${seg}`;
})();

export function resolveAppUrl(url?: string): string {
  if (!url) return "";
  if (/^(https?:|blob:|data:)/.test(url)) return url;
  if (BASE_PATH && url.startsWith("/") && !url.startsWith(`${BASE_PATH}/`)) {
    return `${BASE_PATH}${url}`;
  }
  return url;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(resolveAppUrl(url), {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    if (resp.status === 401 && data?.code === "auth_required") {
      window.location.assign(resolveAppUrl("/login"));
    }
    const msg = data?.message || data?.detail || `请求失败 (${resp.status})`;
    throw new ApiRequestError(resp.status, data?.code || "request_error", msg);
  }
  return data as T;
}

export const api = {
  bootstrap: () => requestJson<BootstrapPayload>("/api/bootstrap"),

  saveSettings: (patch: Partial<ServiceSettings>) =>
    requestJson<{
      settings: ServiceSettings;
      status: ServiceStatusMap;
      voice_presets: VoicePreset[];
    }>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),

  testService: (service: "llm" | "asr" | "tts", override?: Partial<ServiceSettings>) =>
    requestJson<{ ok: boolean; message: string; audio_url?: string }>(
      `/api/settings/test/${service}`,
      {
        method: "POST",
        body: JSON.stringify(override || {}),
      }
    ),

  updatePersona: (patch: Partial<Persona>) =>
    requestJson<{ persona: Persona; clock: string }>("/api/persona", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  sendChat: (
    text: string,
    input_mode: "text" | "voice" = "text",
    uploaded_media_id = ""
  ) =>
    requestJson<{
      user_message: ChatMessage;
      assistant_messages: ChatMessage[];
      memories: MemoryItem[];
      warnings: ServiceWarning[];
    }>("/api/chat/send", {
      method: "POST",
      body: JSON.stringify({ text, input_mode, uploaded_media_id }),
    }),

  uploadChatAttachment: (file: File, title = "") => {
    const fd = new FormData();
    fd.append("file", file);
    if (title) fd.append("title", title);
    return requestJson<{ item: MediaAsset }>("/api/chat/upload", {
      method: "POST",
      body: fd,
    });
  },

  proactiveCheck: () =>
    requestJson<{
      triggered: boolean;
      assistant_messages: ChatMessage[];
      memories?: MemoryItem[];
      warnings: ServiceWarning[];
    }>("/api/chat/proactive-check", { method: "POST" }),

  clearChat: () =>
    requestJson<{ ok: boolean; memories_preserved: number }>("/api/chat/clear", {
      method: "POST",
    }),

  addMemory: (payload: {
    fact_key: string;
    content: string;
    category: MemoryCategory;
    event_date?: string;
  }) =>
    requestJson<{ item: MemoryItem; items: MemoryItem[] }>("/api/memories", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateMemory: (
    id: string,
    payload: { content: string; category?: MemoryCategory; event_date?: string }
  ) =>
    requestJson<{ item: MemoryItem; items: MemoryItem[] }>(`/api/memories/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  deleteMemory: (id: string) =>
    requestJson<{ deleted: boolean; items: MemoryItem[] }>(`/api/memories/${id}`, {
      method: "DELETE",
    }),

  uploadMedia: (form: FormData) =>
    requestJson<{ item: MediaAsset; items: MediaAsset[] }>("/api/media", {
      method: "POST",
      body: form,
    }),

  updateMediaMeta: (
    id: string,
    payload: {
      title?: string;
      scene_description?: string;
      trigger_keywords?: string[];
      proactive_enabled?: boolean;
      cooldown_turns?: number;
    }
  ) =>
    requestJson<{ item: MediaAsset; items: MediaAsset[] }>(`/api/media/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  deleteMedia: (id: string) =>
    requestJson<{ deleted: boolean; items: MediaAsset[] }>(`/api/media/${id}`, {
      method: "DELETE",
    }),

  synthesizeTts: (text: string, emotion = "gentle", message_id?: string) =>
    requestJson<{ audio_url: string; mime_type: string }>("/api/voice/tts", {
      method: "POST",
      body: JSON.stringify({ text, emotion, message_id }),
    }),

  logout: () =>
    requestJson<{ ok: boolean }>("/api/auth/logout", {
      method: "POST",
    }),
};
