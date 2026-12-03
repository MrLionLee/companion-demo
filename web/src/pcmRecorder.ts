/**
 * Browser 16kHz 16-bit mono PCM microphone capture + real-time Volcengine ASR WebSocket bridge.
 * Supports both Push-to-Talk (hold) and Click-to-Record modes.
 */

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 640; // 40ms @ 16kHz

const WORKLET_NAME = "companion-pcm-capture-worklet";
const WORKLET_SOURCE = `
class CompanionPcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / ${TARGET_SAMPLE_RATE};
    this.buf = new Int16Array(${CHUNK_SAMPLES});
    this.idx = 0;
    this.pos = 0;
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || !ch.length) return true;
    let sumSq = 0;
    for (let i = 0; i < ch.length; i++) sumSq += ch[i] * ch[i];
    const rms = Math.sqrt(sumSq / ch.length);
    while (this.pos < ch.length) {
      const i0 = Math.floor(this.pos);
      const s = Math.max(-1, Math.min(1, ch[Math.min(i0, ch.length - 1)]));
      this.buf[this.idx++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.idx >= ${CHUNK_SAMPLES}) {
        const copy = this.buf.slice();
        this.port.postMessage({ pcm: copy.buffer, rms }, [copy.buffer]);
        this.idx = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    return true;
  }
}
registerProcessor("${WORKLET_NAME}", CompanionPcmCapture);
`;

import { resolveAppUrl } from "./api";

export interface LiveAsrCallbacks {
  onTranscript: (text: string, isFinal: boolean) => void;
  onLevel: (level: number) => void;
  onError: (message: string) => void;
}

export interface LiveAsrSession {
  stopAndFinalize: () => Promise<string>;
  cancel: () => void;
}

interface NativeSpeechRecognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: { results: SpeechRecognitionResultList }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

export async function startBrowserWebSpeechAsr(callbacks: LiveAsrCallbacks): Promise<LiveAsrSession> {
  const browser = window as Window & {
    SpeechRecognition?: new () => NativeSpeechRecognition;
    webkitSpeechRecognition?: new () => NativeSpeechRecognition;
  };
  const Recognition = browser.SpeechRecognition || browser.webkitSpeechRecognition;
  if (!Recognition) {
    throw new Error("当前浏览器不支持原生语音识别，请前往管理后台切换火山或 OpenAI 兼容 ASR。");
  }

  const recognition = new Recognition();
  recognition.lang = "zh-CN";
  recognition.continuous = true;
  recognition.interimResults = true;
  let transcript = "";
  let failure = "";
  let ended = false;
  let finish!: () => void;
  const completion = new Promise<void>((resolve) => { finish = resolve; });
  const end = () => {
    ended = true;
    finish();
  };

  recognition.onresult = ({ results }) => {
    if (ended) return;
    // results contains the full session, including revisions to interim text.
    const segments = Array.from(results);
    transcript = segments.map((segment) => segment[0]?.transcript || "").join("").trim();
    callbacks.onTranscript(transcript, segments.every((segment) => segment.isFinal));
  };
  recognition.onend = end;
  recognition.onerror = ({ error }) => {
    if (ended) return;
    failure = error === "not-allowed" || error === "service-not-allowed"
      ? "浏览器语音识别权限被拒绝，请允许使用麦克风和语音识别。"
      : `浏览器语音识别失败（${error}），可在后台切换火山或 OpenAI 兼容 ASR。`;
    end();
    callbacks.onError(failure);
  };
  recognition.start();

  return {
    async stopAndFinalize() {
      if (!ended) {
        recognition.stop();
        const timer = window.setTimeout(() => {
          end();
          recognition.abort();
        }, 3200);
        try {
          await completion;
        } finally {
          window.clearTimeout(timer);
        }
      }
      if (failure) throw new Error(failure);
      return transcript;
    },
    cancel() {
      if (ended) return;
      end();
      recognition.abort();
    },
  };
}

export async function startLiveVolcAsr(callbacks: LiveAsrCallbacks): Promise<LiveAsrSession> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("当前浏览器环境不支持麦克风录音，请使用 localhost 或 HTTPS 访问。");
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  if (ctx.state === "suspended") {
    await ctx.resume();
  }

  const allPcmChunks: Uint8Array[] = [];
  const preReadyQueue: Uint8Array<ArrayBuffer>[] = [];
  let upstreamReady = false;
  let latestTranscript = "";
  let closed = false;
  let wsFailedMessage = "";

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}${resolveAppUrl("/api/voice/asr/ws")}`;
  const ws = new WebSocket(wsUrl);
  ws.binaryType = "arraybuffer";

  let resolveFinal: ((val: string) => void) | null = null;

  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(String(ev.data));
      if (data.type === "ready") {
        if (closed || upstreamReady || ws.readyState !== WebSocket.OPEN) return;
        for (const bytes of preReadyQueue) ws.send(bytes);
        preReadyQueue.length = 0;
        upstreamReady = true;
      } else if (data.type === "transcript") {
        latestTranscript = data.text || "";
        callbacks.onTranscript(latestTranscript, Boolean(data.is_final));
        if (data.is_final && resolveFinal) {
          resolveFinal(latestTranscript);
          resolveFinal = null;
        }
      } else if (data.type === "error") {
        if (data.code === "auth_required") {
          window.location.assign(resolveAppUrl("/login"));
          return;
        }
        wsFailedMessage = data.message || "语音识别连接异常";
        callbacks.onError(wsFailedMessage);
        if (resolveFinal) {
          resolveFinal(latestTranscript);
          resolveFinal = null;
        }
      }
    } catch {
      // Ignore malformed frame
    }
  };

  ws.onclose = () => {
    if (resolveFinal) {
      resolveFinal(latestTranscript);
      resolveFinal = null;
    }
  };

  const source = ctx.createMediaStreamSource(stream);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  mute.connect(ctx.destination);

  let workletNode: AudioWorkletNode | null = null;
  let workletBlobUrl: string | null = null;

  const pushPcm = (bytes: Uint8Array<ArrayBuffer>, rms: number) => {
    if (closed) return;
    callbacks.onLevel(Math.min(1, rms * 7));
    allPcmChunks.push(bytes);
    if (!upstreamReady) {
      preReadyQueue.push(bytes);
    } else if (ws.readyState === WebSocket.OPEN) {
      ws.send(bytes);
    }
  };

  if (ctx.audioWorklet) {
    workletBlobUrl = URL.createObjectURL(
      new Blob([WORKLET_SOURCE], { type: "application/javascript" })
    );
    await ctx.audioWorklet.addModule(workletBlobUrl);
    workletNode = new AudioWorkletNode(ctx, WORKLET_NAME);
    workletNode.port.onmessage = (e) => {
      pushPcm(new Uint8Array(e.data.pcm), e.data.rms || 0);
    };
    source.connect(workletNode);
    workletNode.connect(mute);
  } else {
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    const ratio = ctx.sampleRate / TARGET_SAMPLE_RATE;
    proc.onaudioprocess = (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      let sq = 0;
      for (let i = 0; i < ch.length; i++) sq += ch[i] * ch[i];
      const outLen = Math.floor(ch.length / ratio);
      const pcm16 = new Int16Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const s = Math.max(-1, Math.min(1, ch[Math.floor(i * ratio)]));
        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      pushPcm(new Uint8Array(pcm16.buffer), Math.sqrt(sq / ch.length));
    };
    source.connect(proc);
    proc.connect(mute);
  }

  const cleanupAudio = () => {
    if (closed) return;
    closed = true;
    callbacks.onLevel(0);
    workletNode?.disconnect();
    source.disconnect();
    mute.disconnect();
    if (workletBlobUrl) URL.revokeObjectURL(workletBlobUrl);
    stream.getTracks().forEach((t) => t.stop());
    void ctx.close().catch(() => {});
  };

  return {
    async stopAndFinalize(): Promise<string> {
      cleanupAudio();
      if (!upstreamReady) {
        ws.onmessage = null;
        ws.close();
      } else if (wsFailedMessage) {
        try {
          ws.close();
        } catch {
          // ignore
        }
        throw new Error(wsFailedMessage);
      }

      if (upstreamReady && ws.readyState === WebSocket.OPEN) {
        const finalText = await new Promise<string>((resolve) => {
          const timer = window.setTimeout(() => resolve(latestTranscript), 3200);
          resolveFinal = (val) => {
            window.clearTimeout(timer);
            resolve(val);
          };
          ws.send(JSON.stringify({ type: "finish" }));
        });
        try {
          ws.close();
        } catch {
          // ignore
        }
        if (wsFailedMessage) throw new Error(wsFailedMessage);
        if (finalText.trim()) return finalText.trim();
      }

      // Fallback: if WS was still connecting when quick-released, send buffered PCM via HTTP
      const totalLen = allPcmChunks.reduce((acc, c) => acc + c.byteLength, 0);
      if (totalLen > 0) {
        const merged = new Uint8Array(totalLen);
        let offset = 0;
        for (const c of allPcmChunks) {
          merged.set(c, offset);
          offset += c.byteLength;
        }
        const resp = await fetch(resolveAppUrl("/api/voice/asr/recognize"), {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: merged,
        });
        const body = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          throw new Error(body?.message || "语音识别失败");
        }
        return String(body.text || "").trim();
      }

      if (wsFailedMessage) throw new Error(wsFailedMessage);
      return latestTranscript.trim();
    },

    cancel() {
      cleanupAudio();
      ws.onmessage = null;
      try {
        ws.close();
      } catch {
        // ignore
      }
    },
  };
}
