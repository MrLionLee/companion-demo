import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Send,
  Mic,
  Square,
  Keyboard,
  Volume2,
  Heart,
  Sparkles,
  AlertCircle,
  ExternalLink,
  X,
  Search,
  Trash2,
  ImagePlus,
  RotateCcw,
  LogOut,
} from "lucide-react";
import { api, resolveAppUrl } from "./api";
import { startBrowserWebSpeechAsr, startLiveVolcAsr, type LiveAsrSession } from "./pcmRecorder";
import type {
  ChatMessage,
  MediaAsset,
  MemoryCategory,
  MemoryItem,
  Persona,
  ReceiveMode,
  ServiceStatusMap,
  ServiceSettings,
} from "./types";

const ADMIN_ORIGIN = `http://${window.location.hostname || "127.0.0.1"}:5203`;

const QUICK_STARTERS = [
  "我不吃香菜，下周三有个重要面试，家里养了只猫叫年糕～",
  "告诉你个好消息，我刚搬到上海定居啦",
  "加班到现在还没吃晚饭，好饿呀",
  "发张照片看看你在干嘛呀",
  "拍个短视频给我看看呗",
];

const MEMORY_TAG_NAMES: Record<MemoryCategory, string> = {
  preference: "你的喜好",
  profile: "关于你",
  schedule: "重要约定",
  story: "日常点滴",
};

export const App: React.FC = () => {
  const [loading, setLoading] = useState(true);
  const [persona, setPersona] = useState<Persona | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [serviceStatus, setServiceStatus] = useState<ServiceStatusMap>({
    llm: { configured: false, hint: "" },
    asr: { configured: false, hint: "" },
    tts: { configured: false, hint: "" },
  });

  const [inputText, setInputText] = useState("");
  const [pendingMedia, setPendingMedia] = useState<MediaAsset | null>(null);
  const [uploadingAttach, setUploadingAttach] = useState(false);
  const [sending, setSending] = useState(false);
  const [typingIndicator, setTypingIndicator] = useState(false);
  const [memorySheetOpen, setMemorySheetOpen] = useState(false);
  const [memorySearch, setMemorySearch] = useState("");
  const [toast, setToast] = useState<{ text: string; isError: boolean } | null>(null);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [expandedTranscriptIds, setExpandedTranscriptIds] = useState<Set<string>>(new Set());
  const [playingMsgId, setPlayingMsgId] = useState<string | null>(null);

  // Voice input states (Hold-to-Talk & Click-to-Record)
  const [holdTalkBarMode, setHoldTalkBarMode] = useState(false);
  const [recordingMode, setRecordingMode] = useState<"idle" | "click" | "hold">("idle");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [micLevel, setMicLevel] = useState(0);

  const [asrProvider, setAsrProvider] = useState<NonNullable<ServiceSettings["asr"]["provider"]>>("volcengine");
  const [publicWebOnly, setPublicWebOnly] = useState(false);
  const [authUser, setAuthUser] = useState<{ id: string; username: string; nickname: string } | null>(null);
  const asrSessionRef = useRef<Promise<LiveAsrSession> | null>(null);
  const finalizingRef = useRef(false);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const messagesBoxRef = useRef<HTMLElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const checkingProactiveRef = useRef(false);

  const notify = useCallback((text: string, isError = false) => {
    setToast({ text, isError });
    window.clearTimeout((notify as unknown as { _t?: number })._t);
    (notify as unknown as { _t?: number })._t = window.setTimeout(() => {
      setToast(null);
    }, 4800);
  }, []);

  const playAudioSequence = useCallback(async (items: ChatMessage[]) => {
    for (const msg of items) {
      if (!msg.audio_url) continue;
      await new Promise<void>((resolve) => {
        if (audioPlayerRef.current) audioPlayerRef.current.pause();
        const audio = new Audio(resolveAppUrl(msg.audio_url));
        audioPlayerRef.current = audio;
        setPlayingMsgId(msg.id);
        audio.onended = () => {
          setPlayingMsgId(null);
          resolve();
        };
        audio.onerror = () => {
          setPlayingMsgId(null);
          resolve();
        };
        audio.play().catch(() => {
          setPlayingMsgId(null);
          resolve();
        });
      });
    }
  }, []);

  const revealBubblesSequentially = useCallback(
    async (incoming: ChatMessage[], receiveMode: ReceiveMode) => {
      setTypingIndicator(true);
      for (let i = 0; i < incoming.length; i++) {
        await new Promise((r) => setTimeout(r, i === 0 ? 280 : 460));
        setMessages((prev) => {
          if (prev.some((m) => m.id === incoming[i].id)) return prev;
          return [...prev, incoming[i]];
        });
      }
      setTypingIndicator(false);
      if (receiveMode === "voice" || receiveMode === "both") {
        void playAudioSequence(incoming);
      }
    },
    [playAudioSequence]
  );

  const syncStateAndProactive = useCallback(async () => {
    const data = await api.bootstrap();
    setPersona(data.persona);
    setMessages(data.messages);
    setMemories(data.memories);
    setServiceStatus(data.service_status);
    setAsrProvider(data.settings.asr.provider || "volcengine");
    setPublicWebOnly(Boolean(data.public_web_only));
    setAuthUser(data.auth_user || null);

    if (data.service_status.llm.configured && !checkingProactiveRef.current) {
      checkingProactiveRef.current = true;
      try {
        const pro = await api.proactiveCheck().catch(() => null);
        if (pro?.triggered && pro.assistant_messages.length > 0) {
          if (pro.memories) setMemories(pro.memories);
          await revealBubblesSequentially(pro.assistant_messages, data.persona.receive_mode);
        }
      } finally {
        checkingProactiveRef.current = false;
      }
    }
  }, [revealBubblesSequentially]);

  useEffect(() => {
    void syncStateAndProactive().finally(() => setLoading(false));

    // Auto-sync when switching back from Admin tab (e.g. after saving API keys or advancing simulated date!)
    const onFocus = () => {
      if (!sending) {
        void syncStateAndProactive().catch(() => {});
      }
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [syncStateAndProactive, sending]);

  useEffect(() => {
    const el = messagesBoxRef.current;
    if (el) {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    }
  }, [messages, typingIndicator]);

  const handlePickAttachment = async (file: File) => {
    setUploadingAttach(true);
    try {
      const res = await api.uploadChatAttachment(file);
      setPendingMedia(res.item);
    } catch (err) {
      notify(err instanceof Error ? err.message : "上传照片/视频失败", true);
    } finally {
      setUploadingAttach(false);
    }
  };

  const handleSend = async (rawText?: string, mode: "text" | "voice" = "text") => {
    const attach = rawText === undefined ? pendingMedia : null;
    const rawVal = (rawText ?? inputText).trim();
    const content =
      rawVal ||
      (attach
        ? `给你看个${attach.media_type === "video" ? "短视频" : "照片"}～`
        : "");
    if ((!content && !attach) || sending || !persona) return;

    if (!serviceStatus.llm.configured) {
      notify("尚未配置大模型服务，请先在后台工作台填写 API Key。", true);
      return;
    }

    if (rawText === undefined) {
      setInputText("");
      setPendingMedia(null);
    }
    setSending(true);
    setTypingIndicator(true);

    const tempId = `temp_${Date.now()}`;
    const optimisticUser: ChatMessage = {
      id: tempId,
      turn_id: tempId,
      role: "user",
      content,
      emotion: "gentle",
      input_mode: mode,
      audio_url: "",
      media_asset_id: attach?.id || "",
      media: attach,
      is_proactive: false,
      meta: {},
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const res = await api.sendChat(content, mode, attach?.id || "");
      setMessages((prev) => prev.map((m) => (m.id === tempId ? res.user_message : m)));
      setMemories(res.memories);
      if (res.warnings?.length) {
        notify(res.warnings[0].message, true);
      }
      await revealBubblesSequentially(res.assistant_messages, persona.receive_mode);
    } catch (err) {
      setTypingIndicator(false);
      setMessages((prev) => prev.filter((m) => m.id !== tempId));
      if (rawText === undefined) {
        setInputText(rawVal);
        setPendingMedia(attach);
      }
      notify(err instanceof Error ? err.message : "消息发送失败", true);
    } finally {
      setSending(false);
    }
  };

  const handleReceiveModeChange = async (mode: ReceiveMode) => {
    if (!persona) return;
    if ((mode === "voice" || mode === "both") && !serviceStatus.tts.configured) {
      notify("语音合成尚未在后台启用，将自动保留文字气泡展示。", true);
    }
    try {
      const res = await api.updatePersona({ receive_mode: mode });
      setPersona(res.persona);
    } catch (err) {
      notify(err instanceof Error ? err.message : "切换失败", true);
    }
  };

  const handlePlaySingleBubble = async (msg: ChatMessage) => {
    if (playingMsgId === msg.id && audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      setPlayingMsgId(null);
      return;
    }
    let url = msg.audio_url;
    if (!url) {
      if (!serviceStatus.tts.configured) {
        notify("语音合成尚未在后台配置，可前往后台开启体验音色或填写凭据。", true);
        return;
      }
      try {
        const res = await api.synthesizeTts(msg.content, msg.emotion, msg.id);
        url = res.audio_url;
        setMessages((prev) =>
          prev.map((m) => (m.id === msg.id ? { ...m, audio_url: url } : m))
        );
      } catch (err) {
        notify(err instanceof Error ? err.message : "语音合成失败", true);
        return;
      }
    }
    if (audioPlayerRef.current) audioPlayerRef.current.pause();
    const audio = new Audio(resolveAppUrl(url));
    audioPlayerRef.current = audio;
    setPlayingMsgId(msg.id);
    audio.onended = () => setPlayingMsgId(null);
    audio.onerror = () => setPlayingMsgId(null);
    void audio.play();
  };

  const beginRecording = async (kind: "click" | "hold") => {
    if (asrSessionRef.current || finalizingRef.current || sending) return;
    if (!serviceStatus.asr.configured) {
      notify("语音识别尚未配置，请在后台设置 ASR 后使用语音，文字聊天正常可用～", true);
      return;
    }
    setLiveTranscript("");
    setRecordingMode(kind);
    const start = asrProvider === "browser_web_speech" ? startBrowserWebSpeechAsr : startLiveVolcAsr;
    const pending = start({
      onTranscript: (text) => setLiveTranscript(text),
      onLevel: setMicLevel,
      onError: (msg) => {
        notify(msg, true);
        if (asrProvider === "browser_web_speech") cancelRecording();
      },
    });
    asrSessionRef.current = pending;
    try {
      await pending;
    } catch (err) {
      if (asrSessionRef.current !== pending) return;
      asrSessionRef.current = null;
      setRecordingMode("idle");
      notify(err instanceof Error ? err.message : "无法开启麦克风", true);
    }
  };

  const finishRecordingAndSend = async () => {
    const pending = asrSessionRef.current;
    if (!pending) return;
    asrSessionRef.current = null;
    finalizingRef.current = true;
    setRecordingMode("idle");
    setMicLevel(0);
    try {
      const session = await pending;
      const recognized = await session.stopAndFinalize();
      if (!recognized) {
        notify("没听清刚刚那句，再试一下呀～", true);
        return;
      }
      await handleSend(recognized, "voice");
    } catch (err) {
      notify(err instanceof Error ? err.message : "语音识别未完成", true);
    } finally {
      finalizingRef.current = false;
      setLiveTranscript("");
    }
  };

  const cancelRecording = () => {
    void asrSessionRef.current?.then((session) => session.cancel(), () => {});
    asrSessionRef.current = null;
    setRecordingMode("idle");
    setLiveTranscript("");
    setMicLevel(0);
  };

  if (loading || !persona) {
    return (
      <div className="cute-boot">
        <div className="cute-heart-pulse">🌙</div>
        <p>正在连线...</p>
      </div>
    );
  }

  const receiveMode = persona.receive_mode;

  return (
    <div className="companion-stage">
      {/* Ambient soft background blobs */}
      <div className="ambient-blob blob-1" />
      <div className="ambient-blob blob-2" />

      {toast && (
        <div className={`cute-toast ${toast.isError ? "warn" : "sweet"}`}>
          {toast.isError ? <AlertCircle size={15} /> : <Sparkles size={15} />}
          <span>{toast.text}</span>
          {toast.isError && !publicWebOnly && (
            <a
              href={`${ADMIN_ORIGIN}/#/settings`}
              target="_blank"
              rel="noreferrer"
              className="toast-link"
            >
              去后台设置 <ExternalLink size={12} />
            </a>
          )}
          <button type="button" onClick={() => setToast(null)} className="toast-x">
            <X size={13} />
          </button>
        </div>
      )}

      {/* Centered Pure Mobile-Feel Companion Card */}
      <div className="phone-card">
        <header className="phone-header">
          <div className="her-profile">
            <div className="her-avatar">
              <span>{persona.avatar_emoji || "🌙"}</span>
              <i className="her-online" />
            </div>
            <div className="her-meta">
              <div className="her-name-line">
                <h1>{persona.name}</h1>
                <span className="her-city-tag">
                  {persona.city} · {persona.occupation}
                </span>
              </div>
              <p className="her-sub">
                {typingIndicator ? "对方正在输入..." : "✨ 随时陪你聊日常"}
              </p>
            </div>
          </div>

          <div className="phone-top-right">
            <div className="mode-pill-group" title="回复接收方式">
              <button
                type="button"
                className={receiveMode === "text" ? "active" : ""}
                onClick={() => handleReceiveModeChange("text")}
              >
                文字
              </button>
              <button
                type="button"
                className={receiveMode === "voice" ? "active" : ""}
                onClick={() => handleReceiveModeChange("voice")}
              >
                语音
              </button>
              <button
                type="button"
                className={receiveMode === "both" ? "active" : ""}
                onClick={() => handleReceiveModeChange("both")}
              >
                全部
              </button>
            </div>

            <button
              type="button"
              className={`memory-heart-btn ${memorySheetOpen ? "open" : ""}`}
              onClick={() => setMemorySheetOpen((v) => !v)}
              title="查看她记住的小事"
            >
              <Heart size={15} />
              <span>{memories.length}</span>
            </button>

            {messages.length > 0 && (
              <button
                type="button"
                className="memory-heart-btn"
                title="清空当前对话记录（保留记忆）"
                onClick={async () => {
                  try {
                    await api.clearChat();
                    setMessages([]);
                    notify("已清空当前聊天记录，她记住的事都还在哦～");
                  } catch (err) {
                    notify(err instanceof Error ? err.message : "清空失败", true);
                  }
                }}
              >
                <RotateCcw size={14} />
              </button>
            )}

            {authUser && (
              <button
                type="button"
                className="memory-heart-btn"
                title={`退出登录 (${authUser.nickname || authUser.username})`}
                onClick={async () => {
                  await api.logout().catch(() => {});
                  window.location.assign(resolveAppUrl("/login"));
                }}
              >
                <LogOut size={14} />
              </button>
            )}
          </div>
        </header>

        {!serviceStatus.llm.configured && !publicWebOnly && (
          <div className="gentle-config-tip">
            <span>需要先在管理后台配置大模型 Key 才能开始聊天哦～</span>
            <a href={`${ADMIN_ORIGIN}/#/settings`} target="_blank" rel="noreferrer">
              打开后台 <ExternalLink size={12} />
            </a>
          </div>
        )}

        {/* Chat Stream */}
        <main className="phone-messages" ref={messagesBoxRef}>
          {messages.length === 0 ? (
            <div className="empty-greeting">
              <div className="greeting-bubble-icon">{persona.avatar_emoji || "🌙"}</div>
              <h2>嗨，今天过得开心吗？</h2>
              <p>像平时发微信一样随便聊聊吧～点下面任一句可以直接发给她：</p>
              <div className="starter-chips">
                {QUICK_STARTERS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="starter-chip"
                    onClick={() => handleSend(q, "text")}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              const isUser = msg.role === "user";
              const showVoiceOnly =
                !isUser && receiveMode === "voice" && Boolean(msg.audio_url);
              const expanded = expandedTranscriptIds.has(msg.id);

              return (
                <div
                  key={msg.id}
                  className={`bubble-row ${isUser ? "mine" : "hers"}`}
                >
                  {!isUser && (
                    <div className="mini-avatar">{persona.avatar_emoji || "🌙"}</div>
                  )}

                  <div className="bubble-col">
                    {msg.is_proactive && !isUser && (
                      <span className="sweet-proactive-badge">
                        {msg.meta?.proactive_reason === "memory_followup"
                          ? "💭 一直记着你的事"
                          : "📸 随手拍给你看"}
                      </span>
                    )}

                    {/* Voice Pill */}
                    {!isUser &&
                      (receiveMode === "voice" ||
                        receiveMode === "both" ||
                        Boolean(msg.audio_url)) &&
                      msg.audio_url && (
                        <div className="voice-bar-wrap">
                          <button
                            type="button"
                            className={`cute-voice-bar ${
                              playingMsgId === msg.id ? "playing" : ""
                            }`}
                            onClick={() => handlePlaySingleBubble(msg)}
                          >
                            <Volume2 size={15} />
                            <span className="sound-waves">
                              <i />
                              <i />
                              <i />
                              <i />
                            </span>
                            <span>
                              {Math.max(2, Math.min(15, Math.ceil(msg.content.length / 4)))}"
                            </span>
                          </button>
                          {showVoiceOnly && (
                            <button
                              type="button"
                              className="to-text-btn"
                              onClick={() =>
                                setExpandedTranscriptIds((prev) => {
                                  const next = new Set(prev);
                                  if (next.has(msg.id)) next.delete(msg.id);
                                  else next.add(msg.id);
                                  return next;
                                })
                              }
                            >
                              {expanded ? "收起" : "转文字"}
                            </button>
                          )}
                        </div>
                      )}

                    {/* Text Bubble */}
                    {(!showVoiceOnly || expanded) && msg.content && (
                      <div className="msg-bubble">
                        <span>{msg.content}</span>
                        {!isUser && !msg.audio_url && serviceStatus.tts.configured && (
                          <button
                            type="button"
                            className="replay-icon-btn"
                            title="听她读这句"
                            onClick={() => handlePlaySingleBubble(msg)}
                          >
                            <Volume2 size={13} />
                          </button>
                        )}
                        {isUser && msg.input_mode === "voice" && (
                          <span className="user-mic-mark">🎤</span>
                        )}
                      </div>
                    )}

                    {/* Photo / Short Video Attachment */}
                    {msg.media && (
                      <div className="media-polaroid">
                        {msg.media.media_type === "video" ? (
                          <video
                            src={resolveAppUrl(msg.media.url)}
                            controls
                            playsInline
                            loop
                          />
                        ) : (
                          <img
                            src={resolveAppUrl(msg.media.url)}
                            alt={msg.media.title}
                            onClick={() => setLightboxUrl(resolveAppUrl(msg.media!.url))}
                          />
                        )}
                        <div className="polaroid-caption">{msg.media.title}</div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {typingIndicator && (
            <div className="bubble-row hers">
              <div className="mini-avatar">{persona.avatar_emoji || "🌙"}</div>
              <div className="msg-bubble typing-bubble">
                <span />
                <span />
                <span />
              </div>
            </div>
          )}
        </main>

        {/* Soft Floating "What She Remembers" Sticky-Note Sheet */}
        {memorySheetOpen && (
          <div className="memory-sheet-overlay" onClick={() => setMemorySheetOpen(false)}>
            <div className="memory-sheet" onClick={(e) => e.stopPropagation()}>
              <div className="sheet-header">
                <div className="sheet-title">
                  <Heart size={16} className="pink-heart" />
                  <h3>{persona.name}的小记事本</h3>
                </div>
                <button
                  type="button"
                  className="sheet-close"
                  onClick={() => setMemorySheetOpen(false)}
                >
                  <X size={16} />
                </button>
              </div>
              <p className="sheet-sub">聊过的喜好、近况和约定都会悄悄记在这里，关掉再打开也不会忘～</p>
              {memories.length > 0 && (
                <div className="sheet-search-box">
                  <Search size={14} />
                  <input
                    type="text"
                    placeholder="搜索她记住的小事..."
                    value={memorySearch}
                    onChange={(e) => setMemorySearch(e.target.value)}
                  />
                </div>
              )}
              <div className="sheet-list">
                {memories.length === 0 ? (
                  <div className="sheet-empty">
                    还没有记下小秘密呢～快跟她聊聊你的喜好、宠物或最近要做的事吧！
                  </div>
                ) : (
                  memories
                    .filter((m) => {
                      const q = memorySearch.trim().toLowerCase();
                      if (!q) return true;
                      return (
                        m.content.toLowerCase().includes(q) ||
                        (m.title || "").toLowerCase().includes(q) ||
                        m.fact_key.toLowerCase().includes(q) ||
                        (m.hotwords || []).some((hw) => hw.toLowerCase().includes(q)) ||
                        (MEMORY_TAG_NAMES[m.category] || "").includes(q)
                      );
                    })
                    .map((m) => (
                      <div key={m.id} className="sweet-note-card">
                        <div className="sweet-note-head">
                          <div className="sweet-note-tags">
                            <span className={`sweet-cat cat-${m.category}`}>
                              {MEMORY_TAG_NAMES[m.category] || "小事"}
                            </span>
                            {m.title && <strong className="sweet-note-title">{m.title}</strong>}
                            {m.event_date && (
                              <span className="sweet-date">📅 {m.event_date}</span>
                            )}
                          </div>
                          <button
                            type="button"
                            className="sweet-forget-btn"
                            title="让她忘掉这条记录"
                            onClick={async () => {
                              try {
                                const res = await api.deleteMemory(m.id);
                                setMemories(res.items);
                              } catch (err) {
                                notify(err instanceof Error ? err.message : "删除失败", true);
                              }
                            }}
                          >
                            <Trash2 size={12} /> 忘掉
                          </button>
                        </div>
                        <p className="sweet-note-text">{m.content}</p>
                        {m.hotwords && m.hotwords.length > 0 && (
                          <div className="sweet-hotword-row">
                            {m.hotwords.slice(0, 6).map((hw) => (
                              <span key={hw} className="sweet-hw-pill">
                                #{hw}
                              </span>
                            ))}
                          </div>
                        )}
                        {m.media_items && m.media_items.length > 0 && (
                          <div className="sweet-linked-thumbs">
                            {m.media_items.map((med) =>
                              med.media_type === "video" ? (
                                <video key={med.id} src={resolveAppUrl(med.url)} muted playsInline />
                              ) : (
                                <img
                                  key={med.id}
                                  src={resolveAppUrl(med.url)}
                                  alt={med.title}
                                  onClick={() => setLightboxUrl(resolveAppUrl(med.url))}
                                />
                              )
                            )}
                          </div>
                        )}
                        {m.superseded_value && (
                          <p className="sweet-updated-from">
                            已更新（之前记的是：{m.superseded_value}）
                          </p>
                        )}
                      </div>
                    ))
                )}
              </div>
            </div>
          </div>
        )}

        {/* Live Recording Status Bar */}
        {recordingMode !== "idle" && (
          <div className="live-voice-strip">
            <div className="voice-dot-wrap">
              <span
                className="voice-live-dot"
                style={{ transform: `scale(${1 + micLevel * 0.8})` }}
              />
              <strong>{recordingMode === "hold" ? "松开发送" : "正在听你说..."}</strong>
            </div>
            <p className="voice-live-text">
              {liveTranscript || "请对着麦克风说话..."}
            </p>
            <div className="voice-strip-btns">
              <button type="button" className="cancel-rec-btn" onClick={cancelRecording}>
                取消
              </button>
              {recordingMode === "click" && (
                <button
                  type="button"
                  className="done-rec-btn"
                  onClick={finishRecordingAndSend}
                >
                  <Square size={11} /> 发送
                </button>
              )}
            </div>
          </div>
        )}

        {/* Pending User Photo/Video Attachment Strip */}
        {pendingMedia && (
          <div className="pending-attach-strip">
            {pendingMedia.media_type === "video" ? (
              <video src={resolveAppUrl(pendingMedia.url)} muted playsInline />
            ) : (
              <img src={resolveAppUrl(pendingMedia.url)} alt={pendingMedia.title} />
            )}
            <div className="pending-attach-info">
              <strong>已选{pendingMedia.media_type === "video" ? "短视频" : "照片"}：{pendingMedia.title}</strong>
              <span>发给她后可自动归档进个人 Wiki 记忆 Link～</span>
            </div>
            <button
              type="button"
              className="pending-attach-remove"
              onClick={() => setPendingMedia(null)}
            >
              <X size={14} />
            </button>
          </div>
        )}

        {/* Cute Input Composer */}
        <footer className="phone-composer">
          <input
            ref={fileInputRef}
            type="file"
            hidden
            accept="image/png,image/jpeg,image/webp,video/mp4,video/webm,video/quicktime"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handlePickAttachment(f);
              e.currentTarget.value = "";
            }}
          />
          <button
            type="button"
            className="round-icon-btn"
            title={holdTalkBarMode ? "切换打字输入" : "切换按住说话"}
            onClick={() => setHoldTalkBarMode((v) => !v)}
          >
            {holdTalkBarMode ? <Keyboard size={19} /> : <Mic size={19} />}
          </button>

          {holdTalkBarMode ? (
            <button
              type="button"
              className={`hold-talk-pill ${recordingMode === "hold" ? "active" : ""}`}
              onMouseDown={() => beginRecording("hold")}
              onMouseUp={() => {
                if (recordingMode === "hold") void finishRecordingAndSend();
              }}
              onMouseLeave={() => {
                if (recordingMode === "hold") void finishRecordingAndSend();
              }}
              onTouchStart={(e) => {
                e.preventDefault();
                void beginRecording("hold");
              }}
              onTouchEnd={(e) => {
                e.preventDefault();
                if (recordingMode === "hold") void finishRecordingAndSend();
              }}
            >
              <Mic size={16} />
              <span>{recordingMode === "hold" ? "松开 立即发送" : "按住 说话"}</span>
            </button>
          ) : (
            <>
              <button
                type="button"
                className="round-icon-btn"
                title="发照片或短视频给林晚（自动沉淀进 Wiki 记忆 Link）"
                disabled={uploadingAttach || sending}
                onClick={() => fileInputRef.current?.click()}
              >
                <ImagePlus size={18} />
              </button>
              <input
                type="text"
                className="cute-input"
                placeholder={
                  uploadingAttach
                    ? "正在上传附件..."
                    : `跟${persona.name}说点什么...`
                }
                value={inputText}
                disabled={sending}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
              />
              <button
                type="button"
                className={`round-icon-btn ${recordingMode === "click" ? "rec-on" : ""}`}
                title={recordingMode === "click" ? "说完了点击发送" : "点击录音"}
                onClick={() => {
                  if (recordingMode === "click") void finishRecordingAndSend();
                  else void beginRecording("click");
                }}
              >
                {recordingMode === "click" ? <Square size={16} /> : <Mic size={18} />}
              </button>
              <button
                type="button"
                className="cute-send-btn"
                disabled={(!inputText.trim() && !pendingMedia) || sending}
                onClick={() => handleSend()}
              >
                <Send size={16} />
              </button>
            </>
          )}
        </footer>
      </div>

      {/* Subtle Bottom Link to Studio Admin for Local Evaluators */}
      {!publicWebOnly && (
        <a
          href={ADMIN_ORIGIN}
          target="_blank"
          rel="noreferrer"
          className="corner-studio-badge"
          title="打开后台设置与 Harness 运行观测工作台"
        >
          <span>Companion Studio · 后台设置与观测</span>
          <ExternalLink size={12} />
        </a>
      )}

      {lightboxUrl && (
        <div className="photo-lightbox" onClick={() => setLightboxUrl(null)}>
          <img src={lightboxUrl} alt="照片大图" />
        </div>
      )}
    </div>
  );
};
