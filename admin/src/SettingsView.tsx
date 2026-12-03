import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  AlertCircle,
  Volume2,
  Loader2,
  Sparkles,
  Mic,
  Cpu,
  Image as ImageIcon,
  Film,
  Save,
  ExternalLink,
} from "lucide-react";
import { adminApi } from "./api";
import type {
  EdgeVoiceOption,
  ServiceSettings,
  ServiceStatusMap,
  VoicePreset,
} from "./types";

interface Props {
  onStatusUpdated: (status: ServiceStatusMap) => void;
  onNotify: (msg: string, isErr?: boolean) => void;
}

type TestableService = "llm" | "asr" | "tts" | "image_gen" | "video_gen";

export const SettingsView: React.FC<Props> = ({ onStatusUpdated, onNotify }) => {
  const [draft, setDraft] = useState<ServiceSettings | null>(null);
  const [status, setStatus] = useState<ServiceStatusMap | null>(null);
  const [voicePresets, setVoicePresets] = useState<VoicePreset[]>([]);
  const [edgeVoices, setEdgeVoices] = useState<EdgeVoiceOption[]>([]);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [testResult, setTestResult] = useState<
    Record<string, { ok: boolean; msg: string; mediaUrl?: string }>
  >({});

  useEffect(() => {
    adminApi
      .getSettings()
      .then((res) => {
        setDraft(res.settings);
        setStatus(res.status);
        setVoicePresets(res.voice_presets);
        setEdgeVoices(
          res.edge_voices || [
            { id: "zh-CN-XiaoyiNeural", name: "晓伊 · 清甜灵动女友音（推荐）" },
            { id: "zh-CN-XiaoxiaoNeural", name: "晓晓 · 温柔知性陪伴音" },
          ]
        );
      })
      .catch((err) => onNotify(err.message, true));
  }, []);

  if (!draft || !status) {
    return <div className="adm-empty">正在读取本地 AI 服务配置...</div>;
  }

  const handleSaveAll = async () => {
    setSaving(true);
    try {
      const res = await adminApi.saveSettings(draft);
      setDraft(res.settings);
      setStatus(res.status);
      onStatusUpdated(res.status);
      onNotify("全部 5 项 AI 服务配置已安全写入 .data/settings.json (0600)");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "保存失败", true);
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async (svc: TestableService) => {
    setTesting((t) => ({ ...t, [svc]: true }));
    try {
      const saved = await adminApi.saveSettings(draft);
      setDraft(saved.settings);
      setStatus(saved.status);
      onStatusUpdated(saved.status);
      const res = await adminApi.testService(svc);
      setTestResult((r) => ({
        ...r,
        [svc]: { ok: res.ok, msg: res.message, mediaUrl: res.media_url },
      }));
      if (svc === "tts" && res.audio_url) {
        const audio = new Audio(res.audio_url);
        void audio.play().catch(() => {});
      }
    } catch (err) {
      setTestResult((r) => ({
        ...r,
        [svc]: { ok: false, msg: err instanceof Error ? err.message : "测试失败" },
      }));
    } finally {
      setTesting((t) => ({ ...t, [svc]: false }));
    }
  };

  const syncAsrToTts = () => {
    setDraft((d) =>
      d
        ? {
            ...d,
            tts: {
              ...d.tts,
              provider: "volcengine",
              auth_mode: d.asr.auth_mode,
              app_id: d.asr.app_id || d.tts.app_id,
              access_token:
                d.asr.access_token && !d.asr.access_token.startsWith("****")
                  ? d.asr.access_token
                  : d.tts.access_token,
              api_key:
                d.asr.api_key && !d.asr.api_key.startsWith("****")
                  ? d.asr.api_key
                  : d.tts.api_key,
            },
          }
        : d
    );
    onNotify("已将火山 ASR 鉴权信息同步复制到 TTS 表单，点保存即可生效");
  };

  const asrProvider = draft.asr.provider || "volcengine";
  const ttsProvider = draft.tts.provider || "volcengine";

  return (
    <div className="settings-page">
      <div className="settings-top-banner">
        <div>
          <strong>安全与降级策略：</strong>
          仓库与源码不硬编码任何密钥；全部 5 类 AI 服务（LLM / ASR / TTS / 图像生成 / 视频生成）均支持自定义接口地址、模型名与密钥，仅保存在本地 <code>.data/settings.json</code>。任一服务未配置或失败时自动给出明确提示，不影响其他能力运行。
        </div>
        <button type="button" className="adm-primary-btn" disabled={saving} onClick={handleSaveAll}>
          <Save size={15} /> {saving ? "保存中..." : "保存全部设置"}
        </button>
      </div>

      <div className="settings-cards-grid">
        {/* 1. LLM */}
        <section className="adm-card">
          <div className="adm-card-head">
            <div className="adm-card-title">
              <Cpu size={17} />
              <h3>1. 大语言模型 (LLM · Harness 内核驱动)</h3>
            </div>
            <span className={`adm-badge ${status.llm.configured ? "ok" : "warn"}`}>
              {status.llm.configured ? "已配置" : "待配置"}
            </span>
          </div>

          <div className="quick-preset-row">
            <span>快捷网关：</span>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  llm: { ...draft.llm, base_url: "https://ark.cn-beijing.volces.com/api/v3" },
                })
              }
            >
              火山方舟 (Doubao)
            </button>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  llm: {
                    ...draft.llm,
                    base_url: "https://api.deepseek.com/v1",
                    model: draft.llm.model || "deepseek-chat",
                  },
                })
              }
            >
              DeepSeek
            </button>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  llm: { ...draft.llm, base_url: "https://api.openai.com/v1" },
                })
              }
            >
              OpenAI 标准
            </button>
          </div>

          <div className="adm-grid-2">
            <label className="adm-field">
              <span>接口地址 (Base URL)</span>
              <input
                type="text"
                value={draft.llm.base_url}
                onChange={(e) =>
                  setDraft({ ...draft, llm: { ...draft.llm, base_url: e.target.value } })
                }
              />
            </label>
            <label className="adm-field">
              <span>模型名 / Endpoint ID</span>
              <input
                type="text"
                placeholder="如 doubao-seed-1-6-250615 / deepseek-chat"
                value={draft.llm.model}
                onChange={(e) =>
                  setDraft({ ...draft, llm: { ...draft.llm, model: e.target.value } })
                }
              />
            </label>
          </div>
          <label className="adm-field">
            <span>API Key</span>
            <input
              type="password"
              placeholder="输入 API Key（已存密钥脱敏为 ****）"
              value={draft.llm.api_key}
              onChange={(e) =>
                setDraft({ ...draft, llm: { ...draft.llm, api_key: e.target.value } })
              }
            />
          </label>
          <div className="adm-card-foot">
            <button
              type="button"
              className="adm-btn"
              disabled={testing.llm}
              onClick={() => handleTest("llm")}
            >
              {testing.llm ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
              保存并测试大模型连通性
            </button>
            {testResult.llm && (
              <span className={`test-feedback ${testResult.llm.ok ? "ok" : "err"}`}>
                {testResult.llm.ok ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
                {testResult.llm.msg}
              </span>
            )}
          </div>
        </section>

        {/* 2. ASR */}
        <section className="adm-card">
          <div className="adm-card-head">
            <div className="adm-card-title">
              <Mic size={17} />
              <h3>2. 语音识别 (ASR · 按住说话与点击录音)</h3>
            </div>
            <span className={`adm-badge ${status.asr.configured ? "ok" : "warn"}`}>
              {status.asr.configured ? "已配置" : "未配置"}
            </span>
          </div>

          <div className="quick-preset-row">
            <span>识别协议：</span>
            <button
              type="button"
              className={`adm-chip ${asrProvider === "volcengine" ? "active" : ""}`}
              onClick={() =>
                setDraft({ ...draft, asr: { ...draft.asr, provider: "volcengine" } })
              }
            >
              火山引擎豆包 Seed-ASR
            </button>
            <button
              type="button"
              className={`adm-chip ${asrProvider === "openai_compatible" ? "active" : ""}`}
              onClick={() =>
                setDraft({ ...draft, asr: { ...draft.asr, provider: "openai_compatible" } })
              }
            >
              OpenAI 兼容接口 (/audio/transcriptions)
            </button>
            <button
              type="button"
              className={`adm-chip ${asrProvider === "browser_web_speech" ? "active" : ""}`}
              onClick={() => setDraft({ ...draft, asr: { ...draft.asr, provider: "browser_web_speech" } })}
            >
              免密钥浏览器原生识别 (Web Speech)
            </button>
          </div>

          {asrProvider === "browser_web_speech" ? (
            <div className="adm-card-desc">
              免密钥即开即用：直接使用 Chrome / Edge 内置 <code>Web Speech API</code> 进行中文流式语音识别，无需填写任何云端密钥。保存后打开陪伴对话页（5202）点击麦克风或按住说话即可体验。
            </div>
          ) : asrProvider === "volcengine" ? (
            <>
              <div className="quick-preset-row">
                <span>鉴权模式：</span>
                <button
                  type="button"
                  className={`adm-chip ${draft.asr.auth_mode === "app_token" ? "active" : ""}`}
                  onClick={() =>
                    setDraft({ ...draft, asr: { ...draft.asr, auth_mode: "app_token" } })
                  }
                >
                  App ID + Access Token
                </button>
                <button
                  type="button"
                  className={`adm-chip ${draft.asr.auth_mode === "api_key" ? "active" : ""}`}
                  onClick={() =>
                    setDraft({ ...draft, asr: { ...draft.asr, auth_mode: "api_key" } })
                  }
                >
                  统一 API Key (X-Api-Key)
                </button>
              </div>

              {draft.asr.auth_mode === "app_token" ? (
                <div className="adm-grid-2">
                  <label className="adm-field">
                    <span>火山 App ID</span>
                    <input
                      type="text"
                      placeholder="控制台 App ID"
                      value={draft.asr.app_id}
                      onChange={(e) =>
                        setDraft({ ...draft, asr: { ...draft.asr, app_id: e.target.value } })
                      }
                    />
                  </label>
                  <label className="adm-field">
                    <span>Access Token</span>
                    <input
                      type="password"
                      placeholder="控制台 Access Token"
                      value={draft.asr.access_token}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          asr: { ...draft.asr, access_token: e.target.value },
                        })
                      }
                    />
                  </label>
                </div>
              ) : (
                <label className="adm-field">
                  <span>火山语音 API Key (X-Api-Key)</span>
                  <input
                    type="password"
                    value={draft.asr.api_key}
                    onChange={(e) =>
                      setDraft({ ...draft, asr: { ...draft.asr, api_key: e.target.value } })
                    }
                  />
                </label>
              )}

              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>WebSocket 接口地址</span>
                  <input
                    type="text"
                    value={draft.asr.ws_url}
                    onChange={(e) =>
                      setDraft({ ...draft, asr: { ...draft.asr, ws_url: e.target.value } })
                    }
                  />
                </label>
                <label className="adm-field">
                  <span>Resource ID (模型资源名)</span>
                  <input
                    type="text"
                    value={draft.asr.resource_id}
                    onChange={(e) =>
                      setDraft({ ...draft, asr: { ...draft.asr, resource_id: e.target.value } })
                    }
                  />
                </label>
              </div>
              <div className="quick-preset-row">
                <span>Resource ID 快选：</span>
                {[
                  ["Seed-ASR 2.0 小时版", "volc.seedasr.sauc.duration"],
                  ["2.0 并发版", "volc.seedasr.sauc.concurrent"],
                  ["1.0 小时版", "volc.bigasr.sauc.duration"],
                ].map(([label, id]) => (
                  <button
                    key={id}
                    type="button"
                    className={`adm-chip ${draft.asr.resource_id === id ? "active" : ""}`}
                    aria-pressed={draft.asr.resource_id === id}
                    onClick={() => setDraft({ ...draft, asr: { ...draft.asr, resource_id: id } })}
                  >
                    {label} {id}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <>
              <div className="quick-preset-row">
                <span>快捷网关：</span>
                <button
                  type="button"
                  className="adm-chip"
                  onClick={() =>
                    setDraft({
                      ...draft,
                      asr: {
                        ...draft.asr,
                        base_url: "https://api.siliconflow.cn/v1",
                        model: "FunAudioLLM/SenseVoiceSmall",
                      },
                    })
                  }
                >
                  SiliconFlow (SenseVoice)
                </button>
                <button
                  type="button"
                  className="adm-chip"
                  onClick={() =>
                    setDraft({
                      ...draft,
                      asr: {
                        ...draft.asr,
                        base_url: "https://api.openai.com/v1",
                        model: "whisper-1",
                      },
                    })
                  }
                >
                  OpenAI Whisper
                </button>
              </div>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>接口地址 (Base URL)</span>
                  <input
                    type="text"
                    value={draft.asr.base_url}
                    onChange={(e) =>
                      setDraft({ ...draft, asr: { ...draft.asr, base_url: e.target.value } })
                    }
                  />
                </label>
                <label className="adm-field">
                  <span>模型名 (Model)</span>
                  <input
                    type="text"
                    placeholder="如 whisper-1 / FunAudioLLM/SenseVoiceSmall"
                    value={draft.asr.model}
                    onChange={(e) =>
                      setDraft({ ...draft, asr: { ...draft.asr, model: e.target.value } })
                    }
                  />
                </label>
              </div>
              <label className="adm-field">
                <span>API Key</span>
                <input
                  type="password"
                  placeholder="输入 ASR 服务 API Key"
                  value={draft.asr.api_key}
                  onChange={(e) =>
                    setDraft({ ...draft, asr: { ...draft.asr, api_key: e.target.value } })
                  }
                />
              </label>
            </>
          )}

          <div className="adm-card-foot">
            <button
              type="button"
              className="adm-btn"
              disabled={testing.asr}
              onClick={() => handleTest("asr")}
            >
              {testing.asr ? <Loader2 size={14} className="spin" /> : <Mic size={14} />}
              {asrProvider === "browser_web_speech" ? "保存并启用浏览器识别" : "保存并测试 ASR 握手"}
            </button>
            {asrProvider === "volcengine" && (
              <button type="button" className="adm-link-btn" onClick={syncAsrToTts}>
                同步凭据至 TTS →
              </button>
            )}
            {testResult.asr && (
              <span className={`test-feedback ${testResult.asr.ok ? "ok" : "err"}`}>
                {testResult.asr.ok ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
                {testResult.asr.msg}
              </span>
            )}
          </div>
        </section>

        {/* 3. TTS */}
        <section className="adm-card">
          <div className="adm-card-head">
            <div className="adm-card-title">
              <Volume2 size={17} />
              <h3>3. 语音合成 (TTS · 匹配女友音色回复)</h3>
            </div>
            <span className={`adm-badge ${status.tts.configured ? "ok" : "warn"}`}>
              {status.tts.configured ? "已配置" : "未配置"}
            </span>
          </div>

          <div className="quick-preset-row">
            <span>合成引擎：</span>
            <button
              type="button"
              className={`adm-chip ${ttsProvider === "volcengine" ? "active" : ""}`}
              onClick={() =>
                setDraft({ ...draft, tts: { ...draft.tts, provider: "volcengine" } })
              }
            >
              火山豆包 Seed-TTS
            </button>
            <button
              type="button"
              className={`adm-chip ${ttsProvider === "openai_compatible" ? "active" : ""}`}
              onClick={() =>
                setDraft({ ...draft, tts: { ...draft.tts, provider: "openai_compatible" } })
              }
            >
              OpenAI 兼容 (/audio/speech)
            </button>
            <button
              type="button"
              className={`adm-chip ${ttsProvider === "edge_neural" ? "active" : ""}`}
              onClick={() =>
                setDraft({ ...draft, tts: { ...draft.tts, provider: "edge_neural" } })
              }
            >
              免密钥神经网络体验音色
            </button>
          </div>

          {ttsProvider === "volcengine" && (
            <>
              <div className="quick-preset-row">
                <span>鉴权模式：</span>
                <button
                  type="button"
                  className={`adm-chip ${draft.tts.auth_mode === "app_token" ? "active" : ""}`}
                  onClick={() =>
                    setDraft({ ...draft, tts: { ...draft.tts, auth_mode: "app_token" } })
                  }
                >
                  App ID + Access Token
                </button>
                <button
                  type="button"
                  className={`adm-chip ${draft.tts.auth_mode === "api_key" ? "active" : ""}`}
                  onClick={() =>
                    setDraft({ ...draft, tts: { ...draft.tts, auth_mode: "api_key" } })
                  }
                >
                  统一 API Key (X-Api-Key)
                </button>
              </div>

              {draft.tts.auth_mode === "app_token" ? (
                <div className="adm-grid-2">
                  <label className="adm-field">
                    <span>火山 App ID</span>
                    <input
                      type="text"
                      value={draft.tts.app_id}
                      onChange={(e) =>
                        setDraft({ ...draft, tts: { ...draft.tts, app_id: e.target.value } })
                      }
                    />
                  </label>
                  <label className="adm-field">
                    <span>Access Token</span>
                    <input
                      type="password"
                      value={draft.tts.access_token}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          tts: { ...draft.tts, access_token: e.target.value },
                        })
                      }
                    />
                  </label>
                </div>
              ) : (
                <label className="adm-field">
                  <span>火山语音 API Key (X-Api-Key)</span>
                  <input
                    type="password"
                    value={draft.tts.api_key}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, api_key: e.target.value } })
                    }
                  />
                </label>
              )}

              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>角色预设音色</span>
                  <select
                    value={
                      voicePresets.some((p) => p.id === draft.tts.voice_type)
                        ? draft.tts.voice_type
                        : "__custom__"
                    }
                    onChange={(e) => {
                      const chosen = voicePresets.find((p) => p.id === e.target.value);
                      if (chosen) {
                        setDraft({
                          ...draft,
                          tts: {
                            ...draft.tts,
                            voice_type: chosen.id,
                            resource_id: chosen.resource_id,
                          },
                        });
                      }
                    }}
                  >
                    {voicePresets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                    <option value="__custom__">自定义音色 / 复刻 ID</option>
                  </select>
                </label>
                <label className="adm-field">
                  <span>音色标识 (Voice Type)</span>
                  <input
                    type="text"
                    value={draft.tts.voice_type}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, voice_type: e.target.value } })
                    }
                  />
                </label>
              </div>

              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>接口地址</span>
                  <input
                    type="text"
                    value={draft.tts.endpoint_url}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, endpoint_url: e.target.value } })
                    }
                  />
                </label>
                <label className="adm-field">
                  <span>Resource ID</span>
                  <input
                    type="text"
                    value={draft.tts.resource_id}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, resource_id: e.target.value } })
                    }
                  />
                </label>
              </div>
            </>
          )}

          {ttsProvider === "openai_compatible" && (
            <>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>接口地址 (Base URL)</span>
                  <input
                    type="text"
                    value={draft.tts.base_url}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, base_url: e.target.value } })
                    }
                  />
                </label>
                <label className="adm-field">
                  <span>模型名 (Model)</span>
                  <input
                    type="text"
                    placeholder="如 tts-1 / FunAudioLLM/CosyVoice2-0.5B"
                    value={draft.tts.model}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, model: e.target.value } })
                    }
                  />
                </label>
              </div>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>音色标识 (Voice)</span>
                  <input
                    type="text"
                    placeholder="如 nova / shimmer"
                    value={draft.tts.voice_type}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, voice_type: e.target.value } })
                    }
                  />
                </label>
                <label className="adm-field">
                  <span>API Key</span>
                  <input
                    type="password"
                    placeholder="输入 TTS API Key"
                    value={draft.tts.api_key}
                    onChange={(e) =>
                      setDraft({ ...draft, tts: { ...draft.tts, api_key: e.target.value } })
                    }
                  />
                </label>
              </div>
            </>
          )}

          {ttsProvider === "edge_neural" && (
            <div className="adm-grid-2">
              <label className="adm-field">
                <span>体验神经网络女声</span>
                <select
                  value={draft.tts.edge_voice || "zh-CN-XiaoyiNeural"}
                  onChange={(e) =>
                    setDraft({ ...draft, tts: { ...draft.tts, edge_voice: e.target.value } })
                  }
                >
                  {edgeVoices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="adm-field">
                <span>语速倍率 (0.6 ~ 1.5)</span>
                <input
                  type="number"
                  step="0.05"
                  min="0.6"
                  max="1.5"
                  value={draft.tts.speed_ratio}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      tts: { ...draft.tts, speed_ratio: Number(e.target.value) || 1.0 },
                    })
                  }
                />
              </label>
            </div>
          )}

          <div className="adm-card-foot">
            <button
              type="button"
              className="adm-btn"
              disabled={testing.tts}
              onClick={() => handleTest("tts")}
            >
              {testing.tts ? <Loader2 size={14} className="spin" /> : <Volume2 size={14} />}
              保存并合成试听
            </button>
            {testResult.tts && (
              <span className={`test-feedback ${testResult.tts.ok ? "ok" : "err"}`}>
                {testResult.tts.ok ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
                {testResult.tts.msg}
              </span>
            )}
          </div>
        </section>

        {/* 4. Image Gen */}
        <section className="adm-card">
          <div className="adm-card-head">
            <div className="adm-card-title">
              <ImageIcon size={17} />
              <h3>4. 图像生成 (Image Gen · 实时新画面生成)</h3>
            </div>
            <span
              className={`adm-badge ${status.image_gen?.configured ? "ok" : "neutral"}`}
            >
              {status.image_gen?.configured ? "已配置" : "相册 Meta 兜底"}
            </span>
          </div>
          <p className="adm-card-desc">
            日常发照片优先由「相册知识库 Meta + 热词匹配」秒发；当用户明确指定「现画/现场生成某个新画面」时，Harness 将调用下方接口生成图片并自动写入相册库。
          </p>

          <div className="quick-preset-row">
            <span>快捷网关：</span>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  image_gen: {
                    ...draft.image_gen,
                    base_url: "https://ark.cn-beijing.volces.com/api/v3",
                    model: draft.image_gen.model || "doubao-seedream-3-0-t2i-250415",
                  },
                })
              }
            >
              火山方舟 Seedream
            </button>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  image_gen: {
                    ...draft.image_gen,
                    base_url: "https://api.siliconflow.cn/v1",
                    model: draft.image_gen.model || "Kwai-Kolors/Kolors",
                  },
                })
              }
            >
              SiliconFlow Kolors
            </button>
            <button
              type="button"
              className="adm-chip"
              onClick={() =>
                setDraft({
                  ...draft,
                  image_gen: {
                    ...draft.image_gen,
                    base_url: "https://api.openai.com/v1",
                    model: draft.image_gen.model || "gpt-image-1",
                  },
                })
              }
            >
              OpenAI Images
            </button>
          </div>

          <div className="adm-grid-2">
            <label className="adm-field">
              <span>接口地址 (Base URL)</span>
              <input
                type="text"
                value={draft.image_gen.base_url}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    image_gen: { ...draft.image_gen, base_url: e.target.value },
                  })
                }
              />
            </label>
            <label className="adm-field">
              <span>图像生成模型名</span>
              <input
                type="text"
                placeholder="如 doubao-seedream-3-0-t2i-250415"
                value={draft.image_gen.model}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    image_gen: { ...draft.image_gen, model: e.target.value },
                  })
                }
              />
            </label>
          </div>

          <div className="adm-grid-2">
            <label className="adm-field">
              <span>API Key</span>
              <input
                type="password"
                placeholder="未配置则仅使用相册 Meta 照片并在现画时提示"
                value={draft.image_gen.api_key}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    image_gen: { ...draft.image_gen, api_key: e.target.value },
                  })
                }
              />
            </label>
            <label className="adm-field">
              <span>默认尺寸 (Size)</span>
              <input
                type="text"
                placeholder="1024x1024"
                value={draft.image_gen.size || "1024x1024"}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    image_gen: { ...draft.image_gen, size: e.target.value },
                  })
                }
              />
            </label>
          </div>

          <div className="adm-card-foot">
            <button
              type="button"
              className="adm-btn"
              disabled={testing.image_gen}
              onClick={() => handleTest("image_gen")}
            >
              {testing.image_gen ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <ImageIcon size={14} />
              )}
              保存并测试图像生成
            </button>
            {testResult.image_gen && (
              <span className={`test-feedback ${testResult.image_gen.ok ? "ok" : "err"}`}>
                {testResult.image_gen.ok ? (
                  <CheckCircle2 size={14} />
                ) : (
                  <AlertCircle size={14} />
                )}
                {testResult.image_gen.msg}
                {testResult.image_gen.mediaUrl && (
                  <a
                    href={testResult.image_gen.mediaUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="adm-link-btn"
                  >
                    预览样图 <ExternalLink size={12} />
                  </a>
                )}
              </span>
            )}
          </div>
        </section>

        {/* 5. Video Gen */}
        <section className="adm-card">
          <div className="adm-card-head">
            <div className="adm-card-title">
              <Film size={17} />
              <h3>5. 视频生成 (Video Gen · 实时短视频生成)</h3>
            </div>
            <span
              className={`adm-badge ${status.video_gen?.configured ? "ok" : "neutral"}`}
            >
              {status.video_gen?.configured ? "已配置" : "相册 Meta 兜底"}
            </span>
          </div>
          <p className="adm-card-desc">
            日常发短视频优先走相册知识库 Meta 秒发；当用户要求实时生成指定新场景视频时，支持火山方舟 Seedance 异步任务轮询与 OpenAI 标准视频生成协议。
          </p>

          <div className="quick-preset-row">
            <span>协议适配：</span>
            <button
              type="button"
              className={`adm-chip ${
                (draft.video_gen.protocol || "auto") === "auto" ? "active" : ""
              }`}
              onClick={() =>
                setDraft({
                  ...draft,
                  video_gen: { ...draft.video_gen, protocol: "auto" },
                })
              }
            >
              自动识别 (Auto)
            </button>
            <button
              type="button"
              className={`adm-chip ${
                draft.video_gen.protocol === "volc_ark_tasks" ? "active" : ""
              }`}
              onClick={() =>
                setDraft({
                  ...draft,
                  video_gen: {
                    ...draft.video_gen,
                    protocol: "volc_ark_tasks",
                    base_url: "https://ark.cn-beijing.volces.com/api/v3",
                    model: draft.video_gen.model || "doubao-seedance-1-0-lite-t2v-250428",
                  },
                })
              }
            >
              火山方舟 Seedance 任务流
            </button>
            <button
              type="button"
              className={`adm-chip ${
                draft.video_gen.protocol === "openai_videos" ? "active" : ""
              }`}
              onClick={() =>
                setDraft({
                  ...draft,
                  video_gen: { ...draft.video_gen, protocol: "openai_videos" },
                })
              }
            >
              OpenAI 兼容 (/videos/generations)
            </button>
          </div>

          <div className="adm-grid-2">
            <label className="adm-field">
              <span>接口地址 (Base URL)</span>
              <input
                type="text"
                value={draft.video_gen.base_url}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    video_gen: { ...draft.video_gen, base_url: e.target.value },
                  })
                }
              />
            </label>
            <label className="adm-field">
              <span>视频生成模型名</span>
              <input
                type="text"
                placeholder="如 doubao-seedance-1-0-lite-t2v-250428"
                value={draft.video_gen.model}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    video_gen: { ...draft.video_gen, model: e.target.value },
                  })
                }
              />
            </label>
          </div>

          <label className="adm-field">
            <span>API Key</span>
            <input
              type="password"
              placeholder="未配置则仅使用相册 Meta 短视频并在实时生成时提示"
              value={draft.video_gen.api_key}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  video_gen: { ...draft.video_gen, api_key: e.target.value },
                })
              }
            />
          </label>

          <div className="adm-card-foot">
            <button
              type="button"
              className="adm-btn"
              disabled={testing.video_gen}
              onClick={() => handleTest("video_gen")}
            >
              {testing.video_gen ? <Loader2 size={14} className="spin" /> : <Film size={14} />}
              保存并测试视频生成
            </button>
            {testResult.video_gen && (
              <span className={`test-feedback ${testResult.video_gen.ok ? "ok" : "err"}`}>
                {testResult.video_gen.ok ? (
                  <CheckCircle2 size={14} />
                ) : (
                  <AlertCircle size={14} />
                )}
                {testResult.video_gen.msg}
                {testResult.video_gen.mediaUrl && (
                  <a
                    href={testResult.video_gen.mediaUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="adm-link-btn"
                  >
                    预览视频 <ExternalLink size={12} />
                  </a>
                )}
              </span>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
