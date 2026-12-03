export type MemoryCategory = "preference" | "profile" | "schedule" | "story";
export type WikiCategory = "preferences" | "profile" | "events" | "moments";

export interface Persona {
  name: string;
  age: string;
  occupation: string;
  city: string;
  personality: string;
  speaking_style: string;
  avatar_emoji: string;
  receive_mode: "text" | "voice" | "both";
  simulated_now: string;
  turn_counter: number;
}

export interface MediaAsset {
  id: string;
  media_type: "photo" | "video" | "audio";
  source_kind?: string;
  title: string;
  filename: string;
  mime_type: string;
  byte_size: number;
  scene_description: string;
  is_builtin: boolean;
  url: string;
  created_at: string;
}

export interface SessionMessagePreview {
  index: number;
  role: string;
  name: string;
  tool_calls: string[];
  preview: string;
  char_length: number;
}

export interface SessionSnapshot {
  session_id: string;
  message_count: number;
  context_tokens: number;
  compact_threshold: number;
  compaction_count: number;
  last_summary: string;
  last_run_id: string;
  updated_at: string;
  messages: SessionMessagePreview[];
}

export interface WikiNode {
  id: string;
  slug: string;
  path: string;
  title: string;
  category: WikiCategory | "system";
  summary: string;
  content: string;
  raw_markdown: string;
  hotwords: string[];
  media_links: string[];
  media_items: MediaAsset[];
  event_date: string;
  followed_up: boolean;
  superseded_summary: string;
  created_at: string;
  updated_at: string;
}

export interface KbQaEntry {
  id: string;
  topic: string;
  question: string;
  answer: string;
  hotwords: string[];
  proactive_enabled: boolean;
  cooldown_turns: number;
  last_used_turn: number;
  use_count: number;
  is_builtin: boolean;
  created_at: string;
  updated_at: string;
  meta: {
    media_ids: string[];
    media_items: MediaAsset[];
  };
}

export interface MemoryItem {
  id: string;
  category: MemoryCategory;
  fact_key: string;
  title?: string;
  content: string;
  hotwords?: string[];
  media_links?: string[];
  superseded_value: string;
  event_date: string;
  followed_up: boolean;
  source_quote: string;
  created_at: string;
  updated_at: string;
}

export interface ServiceSettings {
  llm: { api_key: string; base_url: string; model: string };
  asr: {
    provider?: "volcengine" | "openai_compatible" | "browser_web_speech";
    auth_mode: "app_token" | "api_key";
    app_id: string;
    access_token: string;
    api_key: string;
    ws_url: string;
    flash_url: string;
    resource_id: string;
    base_url: string;
    model: string;
  };
  tts: {
    provider?: "volcengine" | "openai_compatible" | "edge_neural";
    auth_mode: "app_token" | "api_key";
    app_id: string;
    access_token: string;
    api_key: string;
    endpoint_url: string;
    resource_id: string;
    voice_type: string;
    speed_ratio: number;
    base_url: string;
    model: string;
    edge_voice: string;
  };
  image_gen: { api_key: string; base_url: string; model: string; size?: string };
  video_gen: {
    api_key: string;
    base_url: string;
    model: string;
    protocol?: "auto" | "volc_ark_tasks" | "openai_videos";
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

export interface EdgeVoiceOption {
  id: string;
  name: string;
}

export interface OverviewStats {
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  total_tokens: number;
  total_tool_calls: number;
  avg_duration_ms: number;
  memory_count: number;
  media_count: number;
  message_count: number;
}

export interface SubrunRoleSummary {
  role_key: string;
  role_label: string;
  duration_ms: number;
  total_tokens: number;
  tool_calls: string[];
  status: string;
}

export interface HotwordRoutesMeta {
  wiki_route_a: Array<{ slug: string; title: string; matched_hotwords: string[] }>;
  kb_route_b: Array<{
    qa_id: string;
    topic: string;
    matched_hotwords: string[];
    in_cooldown?: boolean;
  }>;
}

export interface TraceRunSummary {
  seq: number;
  turn_id: string;
  trigger_kind: string;
  input_mode: string;
  user_input: string;
  stage: string;
  media_trigger: string;
  selected_media_title: string;
  bubble_count: number;
  output_preview: string;
  model_alias: string;
  status: string;
  error_message: string;
  total_duration_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  tool_call_count: number;
  memory_write_count: number;
  compacted?: boolean;
  hotword_routes?: HotwordRoutesMeta;
  created_at: string;
  roles: SubrunRoleSummary[];
}

export interface CanonicalRunItemView {
  item_id: string;
  type: string;
  agent_name: string;
  origin: string;
  tool_name: string;
  summary: string;
  token_usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null;
  payload: Record<string, unknown>;
}

export interface OperationMetricView {
  run_id: string;
  kind: "run" | "model" | "tool";
  name: string;
  agent_name: string;
  turn: number | null;
  call_id: string | null;
  duration_ms: number;
  status: string;
  error_type: string | null;
  token_usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null;
}

export interface SubrunDetail {
  run_id: string;
  role_key: string;
  role_label: string;
  status: string;
  error: string;
  duration_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  tool_calls: string[];
  operations: OperationMetricView[];
  items: CanonicalRunItemView[];
}

export interface TraceRunDetail extends Omit<TraceRunSummary, "roles"> {
  subruns: SubrunDetail[];
  memory_mutations: Array<MemoryItem & { action?: string }>;
  warnings: Array<{ service: string; message: string }>;
}
