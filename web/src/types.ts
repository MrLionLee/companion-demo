export type ReceiveMode = "text" | "voice" | "both";
export type MemoryCategory = "preference" | "profile" | "schedule" | "story";
export type MediaType = "photo" | "video" | "audio";

export interface Persona {
  name: string;
  age: string;
  occupation: string;
  city: string;
  personality: string;
  speaking_style: string;
  avatar_emoji: string;
  receive_mode: ReceiveMode;
  simulated_now: string;
  turn_counter: number;
}

export interface MediaAsset {
  id: string;
  media_type: MediaType;
  title: string;
  filename: string;
  mime_type: string;
  byte_size: number;
  scene_description: string;
  is_builtin: boolean;
  url: string;
  created_at: string;
}

export interface MemoryItem {
  id: string;
  slug?: string;
  title?: string;
  category: MemoryCategory;
  fact_key: string;
  content: string;
  body?: string;
  hotwords?: string[];
  media_links?: string[];
  media_items?: MediaAsset[];
  superseded_value: string;
  event_date: string;
  followed_up: boolean;
  source_quote: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  seq?: number;
  id: string;
  turn_id: string;
  role: "user" | "assistant";
  content: string;
  emotion: string;
  input_mode: "text" | "voice";
  audio_url: string;
  media_asset_id: string;
  media: MediaAsset | null;
  is_proactive: boolean;
  meta: Record<string, unknown>;
  created_at: string;
}

export interface ServiceSettings {
  llm: {
    api_key: string;
    base_url: string;
    model: string;
  };
  asr: {
    provider?: "volcengine" | "openai_compatible" | "browser_web_speech";
    auth_mode: "app_token" | "api_key";
    app_id: string;
    access_token: string;
    api_key: string;
    ws_url: string;
    flash_url: string;
    resource_id: string;
  };
  tts: {
    auth_mode: "app_token" | "api_key";
    app_id: string;
    access_token: string;
    api_key: string;
    endpoint_url: string;
    resource_id: string;
    voice_type: string;
    speed_ratio: number;
  };
}

export interface ServiceStatusMap {
  llm: { configured: boolean; hint: string };
  asr: { configured: boolean; hint: string };
  tts: { configured: boolean; hint: string };
  image_gen?: { configured: boolean; hint: string };
  video_gen?: { configured: boolean; hint: string };
}

export interface VoicePreset {
  id: string;
  name: string;
  resource_id: string;
  desc: string;
}

export interface BootstrapPayload {
  persona: Persona;
  clock: string;
  messages: ChatMessage[];
  memories: MemoryItem[];
  media_assets: MediaAsset[];
  settings: ServiceSettings;
  service_status: ServiceStatusMap;
  voice_presets: VoicePreset[];
  public_web_only?: boolean;
  auth_user?: { id: string; username: string; nickname: string } | null;
}

export interface ServiceWarning {
  service: string;
  message: string;
}
