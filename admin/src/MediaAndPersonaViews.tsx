import React, { useEffect, useState } from "react";
import {
  Upload,
  Edit3,
  Trash2,
  Plus,
  Clock,
  RotateCcw,
  Sparkles,
  Check,
  BookOpen,
  Database,
  MessageSquare,
  Minimize2,
  Link2,
  FileText,
} from "lucide-react";
import { adminApi } from "./api";
import type {
  KbQaEntry,
  MediaAsset,
  Persona,
  SessionSnapshot,
  WikiCategory,
  WikiNode,
} from "./types";

const WIKI_CAT_LABELS: Record<WikiCategory, string> = {
  preferences: "喜好与习惯 (preferences/)",
  profile: "个人档案与宠物 (profile/)",
  events: "重要日程约定 (events/)",
  moments: "共同回忆与瞬间 (moments/)",
};

/* =========================================================================
 * Unified Three-Layer Memory Workbench (Session -> Personal Wiki -> Girlfriend QA KB)
 * ========================================================================= */
export const ThreeLayerMemoryView: React.FC<{
  onNotify: (msg: string, isErr?: boolean) => void;
  onRefreshOverview: () => void;
}> = ({ onNotify, onRefreshOverview }) => {
  const [activeLayer, setActiveLayer] = useState<"wiki" | "kb_qa" | "session">("wiki");

  // Layer 1: Session & Compaction state
  const [session, setSession] = useState<SessionSnapshot | null>(null);
  const [compacting, setCompacting] = useState(false);

  // Layer 2: Personal Wiki state (.data/wiki/)
  const [wikiOverview, setWikiOverview] = useState<Record<string, string>>({});
  const [wikiNodes, setWikiNodes] = useState<WikiNode[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>("__hot__");
  const [allMedia, setAllMedia] = useState<MediaAsset[]>([]);

  // Wiki Create / Edit form
  const [showNewWiki, setShowNewWiki] = useState(false);
  const [wCat, setWCat] = useState<WikiCategory>("profile");
  const [wSlugLeaf, setWSlugLeaf] = useState("");
  const [wTitle, setWTitle] = useState("");
  const [wSummary, setWSummary] = useState("");
  const [wContent, setWContent] = useState("");
  const [wHotwords, setWHotwords] = useState("");
  const [wDate, setWDate] = useState("");
  const [wMediaIds, setWMediaIds] = useState<string[]>([]);

  // Layer 3: Girlfriend Brain Preset QA + Meta KB
  const [qaItems, setQaItems] = useState<KbQaEntry[]>([]);
  const [showUploadQa, setShowUploadQa] = useState(false);
  const [qaFile, setQaFile] = useState<File | null>(null);
  const [qaTitle, setQaTitle] = useState("");
  const [qaQuestion, setQaQuestion] = useState("");
  const [qaAnswer, setQaAnswer] = useState("");
  const [qaHotwords, setQaHotwords] = useState("");
  const [qaProactive, setQaProactive] = useState(true);
  const [qaCooldown, setQaCooldown] = useState(3);
  const [uploadingQa, setUploadingQa] = useState(false);

  const [editQaId, setEditQaId] = useState<string | null>(null);
  const [editQaTopic, setEditQaTopic] = useState("");
  const [editQaQuestion, setEditQaQuestion] = useState("");
  const [editQaAnswer, setEditQaAnswer] = useState("");
  const [editQaHotwords, setEditQaHotwords] = useState("");
  const [editQaCooldown, setEditQaCooldown] = useState(3);

  const reloadAll = async () => {
    try {
      const [sess, wikiRes, kbRes, mediaRes] = await Promise.all([
        adminApi.getSession(),
        adminApi.getWiki(),
        adminApi.listKbQa(),
        adminApi.listMedia(),
      ]);
      setSession(sess);
      setWikiOverview(wikiRes.overview);
      setWikiNodes(wikiRes.nodes);
      setQaItems(kbRes.items);
      setAllMedia(mediaRes.items);
      onRefreshOverview();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "加载记忆工作台失败", true);
    }
  };

  useEffect(() => {
    void reloadAll();
  }, []);

  const selectedWikiNode = wikiNodes.find((n) => n.slug === selectedSlug) || null;

  const populateWikiEditor = (node?: WikiNode) => {
    if (!node) {
      setWCat("profile");
      setWSlugLeaf("");
      setWTitle("");
      setWSummary("");
      setWContent("");
      setWHotwords("");
      setWDate("");
      setWMediaIds([]);
      setShowNewWiki(true);
      return;
    }
    const cat = (node.category === "system" ? "profile" : node.category) as WikiCategory;
    setWCat(cat);
    setWSlugLeaf(node.slug.split("/")[1] || node.slug);
    setWTitle(node.title);
    setWSummary(node.summary);
    setWContent(node.content);
    setWHotwords(node.hotwords.join(", "));
    setWDate(node.event_date);
    setWMediaIds(node.media_links);
    setShowNewWiki(true);
  };

  const handleSaveWikiNode = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!wTitle.trim() || !wSummary.trim()) {
      onNotify("请填写 Wiki 节点标题与一句话摘要", true);
      return;
    }
    const slug = `${wCat}/${(wSlugLeaf || wTitle).trim()}`;
    const hwArr = wHotwords
      .split(/[,，\s]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await adminApi.upsertWikiNode({
        slug,
        title: wTitle.trim(),
        category: wCat,
        summary: wSummary.trim(),
        content: wContent.trim() || wSummary.trim(),
        hotwords: hwArr,
        media_links: wMediaIds,
        event_date: wDate.trim(),
        replace_media_links: true,
      });
      setWikiOverview(res.overview);
      setWikiNodes(res.nodes);
      setSelectedSlug(res.node.slug);
      setShowNewWiki(false);
      onRefreshOverview();
      onNotify(`Wiki 节点已写入：wiki/${res.node.slug}.md`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "保存 Wiki 节点失败", true);
    }
  };

  const handleUploadMediaIntoWikiNode = async (node: WikiNode, file: File) => {
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("title", `${node.title}·回忆附件`);
      fd.append("scene_description", `归属于个人 Wiki 记忆《${node.title}》的媒体记录`);
      fd.append("create_qa", "false");
      const uploaded = await adminApi.uploadMedia(fd);
      setAllMedia(uploaded.items);
      const nextLinks = Array.from(new Set([...node.media_links, uploaded.item.id]));
      const saved = await adminApi.upsertWikiNode({
        slug: node.slug,
        title: node.title,
        category: node.category as WikiCategory,
        summary: node.summary,
        content: node.content,
        hotwords: node.hotwords,
        media_links: nextLinks,
        event_date: node.event_date,
        replace_media_links: true,
      });
      setWikiOverview(saved.overview);
      setWikiNodes(saved.nodes);
      onNotify(`媒体已挂载至 Wiki 节点《${node.title}》的 media_links！`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "挂载媒体失败", true);
    }
  };

  const handleArchiveWikiNode = async (slug: string) => {
    try {
      const res = await adminApi.deleteWikiNode(slug);
      setWikiOverview(res.overview);
      setWikiNodes(res.nodes);
      setSelectedSlug("__hot__");
      onRefreshOverview();
      onNotify(`节点 wiki/${slug}.md 已移入回收站 (.data/trash/wiki/)`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "归档失败", true);
    }
  };

  const handleCreateQa = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!qaTitle.trim() || !qaAnswer.trim()) {
      onNotify("请填写预设记忆主题与女友记忆回答内容", true);
      return;
    }
    setUploadingQa(true);
    try {
      const kwArr = qaHotwords
        .split(/[,，\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (qaFile) {
        const fd = new FormData();
        fd.append("file", qaFile);
        fd.append("title", qaTitle.trim());
        fd.append("scene_description", qaAnswer.trim());
        fd.append("question", qaQuestion.trim() || `关于《${qaTitle.trim()}》的日常记忆`);
        fd.append("answer", qaAnswer.trim());
        fd.append("trigger_keywords", JSON.stringify(kwArr));
        fd.append("proactive_enabled", String(qaProactive));
        fd.append("cooldown_turns", String(qaCooldown));
        fd.append("create_qa", "true");
        const res = await adminApi.uploadMedia(fd);
        setQaItems(res.qa_items);
        setAllMedia(res.items);
      } else {
        const res = await adminApi.upsertKbQa({
          topic: qaTitle.trim(),
          question: qaQuestion.trim() || `关于《${qaTitle.trim()}》的日常记忆`,
          answer: qaAnswer.trim(),
          hotwords: kwArr,
          media_ids: [],
          proactive_enabled: qaProactive,
          cooldown_turns: qaCooldown,
        });
        setQaItems(res.items);
      }
      setQaFile(null);
      setQaTitle("");
      setQaQuestion("");
      setQaAnswer("");
      setQaHotwords("");
      setShowUploadQa(false);
      onRefreshOverview();
      onNotify("女友预设大脑 QA + Meta 条目已入库");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "入库失败", true);
    } finally {
      setUploadingQa(false);
    }
  };

  const saveEditQa = async (id: string) => {
    try {
      const kwArr = editQaHotwords
        .split(/[,，\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await adminApi.patchKbQa(id, {
        topic: editQaTopic.trim(),
        question: editQaQuestion.trim(),
        answer: editQaAnswer.trim(),
        hotwords: kwArr,
        cooldown_turns: editQaCooldown,
      });
      setQaItems(res.items);
      setEditQaId(null);
      onNotify("女友预设 QA 条目与热词已更新");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "更新失败", true);
    }
  };

  const handleCompactNow = async () => {
    setCompacting(true);
    try {
      const res = await adminApi.compactSession();
      setSession(res.session);
      onRefreshOverview();
      onNotify(`上下文压缩成功！生成最新 [早先对话摘要]（累计第 ${res.session.compaction_count} 次）`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "压缩失败", true);
    } finally {
      setCompacting(false);
    }
  };

  const handleClearSession = async () => {
    const res = await adminApi.clearChat();
    setSession(res.session);
    onRefreshOverview();
    onNotify(`已清空第 1 层当前会话消息，${res.memories_preserved} 个个人 Wiki 节点与女友知识库完好保留`);
  };

  return (
    <div className="media-admin-page">
      {/* Layer Switcher Tabs */}
      <div className="layer-tabs-bar">
        <button
          type="button"
          className={`layer-tab-btn ${activeLayer === "wiki" ? "active" : ""}`}
          onClick={() => setActiveLayer("wiki")}
        >
          <BookOpen size={15} />
          <span>第 2 层 · 个人 Wiki 记忆库 (.data/wiki/)</span>
          <em>{wikiNodes.length}</em>
        </button>
        <button
          type="button"
          className={`layer-tab-btn ${activeLayer === "kb_qa" ? "active" : ""}`}
          onClick={() => setActiveLayer("kb_qa")}
        >
          <Database size={15} />
          <span>第 3 层 · 女友预设大脑知识库 (QA + Meta)</span>
          <em>{qaItems.length}</em>
        </button>
        <button
          type="button"
          className={`layer-tab-btn ${activeLayer === "session" ? "active" : ""}`}
          onClick={() => setActiveLayer("session")}
        >
          <MessageSquare size={15} />
          <span>第 1 层 · 超长会话记忆与压缩 (Session)</span>
          <em>{session?.message_count ?? 0}</em>
        </button>
      </div>

      {/* =================================================================
          TAB 1 (Default Focus): Layer 2 - Personal Wiki Memory (.data/wiki/)
         ================================================================= */}
      {activeLayer === "wiki" && (
        <>
          <div className="panel-toolbar">
            <div>
              <strong>个人 Wiki 记忆机制（路线 A）：</strong>
              Runner 自动将有界 <code>hot.md</code> + <code>index.md</code> 注入{" "}
              <code>&lt;wiki_memory_context&gt;</code>；每个主题节点保存动态热词与历史出现过的照片/视频{" "}
              <code>media_links</code>，聊天命中热词后调 <code>wiki_read</code> 即可展开正文并取出关联媒体发送！
            </div>
            <button
              type="button"
              className="adm-primary-btn"
              onClick={() => populateWikiEditor(undefined)}
            >
              <Plus size={15} /> 新建 Wiki 记忆节点
            </button>
          </div>

          {showNewWiki && (
            <form className="adm-card upload-form-box" onSubmit={handleSaveWikiNode}>
              <h3>编写 / 修订个人 Wiki 记忆节点</h3>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>所属目录分类</span>
                  <select
                    value={wCat}
                    onChange={(e) => setWCat(e.target.value as WikiCategory)}
                  >
                    <option value="preferences">preferences/ (喜好与忌口)</option>
                    <option value="profile">profile/ (居住地 / 工作 / 宠物)</option>
                    <option value="events">events/ (重要日程约定)</option>
                    <option value="moments">moments/ (共同回忆与照片瞬间)</option>
                  </select>
                </label>
                <label className="adm-field">
                  <span>节点标识文件名 (同维度复用同一名称即可覆旧)</span>
                  <input
                    type="text"
                    placeholder="如 living-city / diet-cilantro / pet-cat"
                    value={wSlugLeaf}
                    onChange={(e) => setWSlugLeaf(e.target.value)}
                  />
                </label>
              </div>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>节点标题</span>
                  <input
                    type="text"
                    placeholder="如：居住城市 / 宠物猫年糕"
                    value={wTitle}
                    onChange={(e) => setWTitle(e.target.value)}
                  />
                </label>
                <label className="adm-field">
                  <span>约定日期 (仅 events/ 日程选填)</span>
                  <input
                    type="date"
                    value={wDate}
                    onChange={(e) => setWDate(e.target.value)}
                  />
                </label>
              </div>
              <label className="adm-field">
                <span>一句话指针摘要（进入 index.md）</span>
                <input
                  type="text"
                  placeholder="如：目前刚搬到上海定居"
                  value={wSummary}
                  onChange={(e) => setWSummary(e.target.value)}
                />
              </label>
              <label className="adm-field">
                <span>动态触发热词 hotwords（逗号分隔，命中即走路线 A 激活该节点）</span>
                <input
                  type="text"
                  placeholder="如：上海, 搬家, 城市, 住哪, 定居"
                  value={wHotwords}
                  onChange={(e) => setWHotwords(e.target.value)}
                />
              </label>
              <label className="adm-field">
                <span>节点完整 Markdown 正文</span>
                <textarea
                  rows={3}
                  value={wContent}
                  onChange={(e) => setWContent(e.target.value)}
                />
              </label>
              <label className="adm-field">
                <span>挂载关联媒体 Link（勾选归属于该记忆节点的照片/视频/音频）</span>
                <div className="media-link-picker">
                  {allMedia.map((m) => {
                    const checked = wMediaIds.includes(m.id);
                    return (
                      <label key={m.id} className={`media-pick-chip ${checked ? "active" : ""}`}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            if (e.target.checked) setWMediaIds([...wMediaIds, m.id]);
                            else setWMediaIds(wMediaIds.filter((x) => x !== m.id));
                          }}
                        />
                        <span>
                          [{m.media_type}] {m.title}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </label>
              <div className="adm-card-foot">
                <button
                  type="button"
                  className="adm-btn"
                  onClick={() => setShowNewWiki(false)}
                >
                  取消
                </button>
                <button type="submit" className="adm-primary-btn">
                  <Check size={14} /> 写入 Wiki 并重建索引
                </button>
              </div>
            </form>
          )}

          <div className="workbench-split">
            {/* Left: Wiki Directory Tree */}
            <div className="runs-list-pane">
              <div className="pane-head">Wiki 目录树 (.data/wiki/)</div>
              <div className="run-rows">
                <div className="wiki-tree-section">系统概览页 (送入 &lt;wiki_memory_context&gt;)</div>
                {[
                  { id: "__hot__", label: "🔥 wiki/hot.md (近期活跃与待办)" },
                  { id: "__index__", label: "🧭 wiki/index.md (全量指针目录)" },
                  { id: "__log__", label: "📜 wiki/log.md (修订与归档日志)" },
                ].map((sys) => (
                  <button
                    key={sys.id}
                    type="button"
                    className={`run-row-item ${selectedSlug === sys.id ? "selected" : ""}`}
                    onClick={() => setSelectedSlug(sys.id)}
                  >
                    <strong>{sys.label}</strong>
                  </button>
                ))}

                {(Object.keys(WIKI_CAT_LABELS) as WikiCategory[]).map((cat) => {
                  const group = wikiNodes.filter((n) => n.category === cat);
                  if (group.length === 0) return null;
                  return (
                    <React.Fragment key={cat}>
                      <div className="wiki-tree-section">{WIKI_CAT_LABELS[cat]}</div>
                      {group.map((node) => (
                        <button
                          key={node.slug}
                          type="button"
                          className={`run-row-item ${selectedSlug === node.slug ? "selected" : ""}`}
                          onClick={() => setSelectedSlug(node.slug)}
                        >
                          <div className="run-row-top">
                            <FileText size={13} />
                            <strong>{node.title}</strong>
                            {node.media_links.length > 0 && (
                              <span className="media-hit">🔗×{node.media_links.length}</span>
                            )}
                          </div>
                          <div className="run-row-input">{node.summary}</div>
                          <div className="hotword-list">
                            {node.hotwords.slice(0, 5).map((hw) => (
                              <span key={hw} className="hotword-tag">
                                #{hw}
                              </span>
                            ))}
                          </div>
                        </button>
                      ))}
                    </React.Fragment>
                  );
                })}
              </div>
            </div>

            {/* Right: Wiki Node Inspector */}
            <div className="run-detail-pane">
              {selectedSlug === "__hot__" ||
              selectedSlug === "__index__" ||
              selectedSlug === "__log__" ? (
                <div className="detail-scroll">
                  <div className="detail-title-line">
                    <h3>
                      {selectedSlug === "__hot__"
                        ? "wiki/hot.md"
                        : selectedSlug === "__index__"
                        ? "wiki/index.md"
                        : "wiki/log.md"}
                    </h3>
                    <span className="adm-badge ok">Runtime 自动维护</span>
                  </div>
                  <pre className="json-viewer" style={{ maxHeight: 520 }}>
                    {wikiOverview[
                      selectedSlug === "__hot__"
                        ? "hot.md"
                        : selectedSlug === "__index__"
                        ? "index.md"
                        : "log.md"
                    ] || "（空）"}
                  </pre>
                </div>
              ) : selectedWikiNode ? (
                <div className="detail-scroll">
                  <div className="detail-summary-bar">
                    <div>
                      <div className="detail-title-line">
                        <h3>{selectedWikiNode.title}</h3>
                        <code className="mono-xs">{selectedWikiNode.path}</code>
                        {selectedWikiNode.event_date && (
                          <span
                            className={`adm-badge ${
                              selectedWikiNode.followed_up ? "ok" : "warn"
                            }`}
                          >
                            📅 {selectedWikiNode.event_date} (
                            {selectedWikiNode.followed_up ? "已回访" : "待回访"})
                          </span>
                        )}
                      </div>
                      <p className="detail-io-preview">{selectedWikiNode.summary}</p>
                    </div>
                    <div className="adm-icon-group">
                      <button
                        type="button"
                        className="adm-btn"
                        onClick={() => populateWikiEditor(selectedWikiNode)}
                      >
                        <Edit3 size={13} /> 编辑节点 / 热词 / Link
                      </button>
                      <button
                        type="button"
                        className="adm-btn"
                        onClick={() => handleArchiveWikiNode(selectedWikiNode.slug)}
                      >
                        <Trash2 size={13} /> 移入回收站
                      </button>
                    </div>
                  </div>

                  {selectedWikiNode.superseded_summary && (
                    <div className="adm-mem-diff">
                      矛盾覆写审计：旧记忆 <s>{selectedWikiNode.superseded_summary}</s> → 已更新为当前内容
                    </div>
                  )}

                  <div>
                    <div className="section-mini-title">🔥 动态触发热词 (路线 A 匹配词)</div>
                    <div className="hotword-list">
                      {selectedWikiNode.hotwords.length === 0 ? (
                        <span className="muted-xs">暂无热词</span>
                      ) : (
                        selectedWikiNode.hotwords.map((hw) => (
                          <span key={hw} className="hotword-tag">
                            #{hw}
                          </span>
                        ))
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="section-mini-title" style={{ justifyContent: "space-between" }}>
                      <span>
                        <Link2 size={14} /> 归属该记忆节点的媒体 Link (触发并读取该节点时可直接发出)
                      </span>
                      <label className="adm-link-btn" style={{ cursor: "pointer" }}>
                        + 上传新照片/视频挂入此节点
                        <input
                          type="file"
                          hidden
                          accept="image/*,video/*,audio/*"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) void handleUploadMediaIntoWikiNode(selectedWikiNode, f);
                            e.currentTarget.value = "";
                          }}
                        />
                      </label>
                    </div>
                    {selectedWikiNode.media_items.length === 0 ? (
                      <div className="muted-xs">
                        当前节点暂无挂载媒体（用户在前台发照片/视频或后台挂载后会自动展示在这里）
                      </div>
                    ) : (
                      <div className="wiki-linked-media-row">
                        {selectedWikiNode.media_items.map((m) => (
                          <div key={m.id} className="wiki-media-thumb">
                            {m.media_type === "video" ? (
                              <video src={m.url} controls playsInline />
                            ) : m.media_type === "audio" ? (
                              <audio src={m.url} controls />
                            ) : (
                              <img src={m.url} alt={m.title} />
                            )}
                            <span>{m.title}</span>
                            <code className="mono-xs">{m.id}</code>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <div className="section-mini-title">节点原始 Markdown 文件内容</div>
                    <pre className="json-viewer">{selectedWikiNode.raw_markdown}</pre>
                  </div>
                </div>
              ) : (
                <div className="adm-empty">选择左侧任意 Wiki 页面查看详情</div>
              )}
            </div>
          </div>
        </>
      )}

      {/* =================================================================
          TAB 2: Layer 3 - Girlfriend Brain Preset QA + Meta Knowledge Base
         ================================================================= */}
      {activeLayer === "kb_qa" && (
        <>
          <div className="panel-toolbar">
            <div>
              <strong>女友预设大脑知识库（路线 B · QA + Meta）：</strong>
              存储林晚自身的生活记忆问答对，每条 QA 的 <code>meta</code> 可绑定专属照片、短视频或语音；只有主 Agent 调用{" "}
              <code>kb_qa_read</code> 真实读取命中条目后，才从对应 <code>meta</code> 中解锁媒体发出。
            </div>
            <button
              type="button"
              className="adm-primary-btn"
              onClick={() => setShowUploadQa((v) => !v)}
            >
              <Upload size={15} /> 新增女友预设 QA + 媒体 Meta
            </button>
          </div>

          {showUploadQa && (
            <form className="adm-card upload-form-box" onSubmit={handleCreateQa}>
              <h3>新增女友大脑预设记忆 (QA + 照片/视频/音频 Meta)</h3>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>记忆主题</span>
                  <input
                    type="text"
                    placeholder="如：周末烘焙巴斯克蛋糕"
                    value={qaTitle}
                    onChange={(e) => setQaTitle(e.target.value)}
                  />
                </label>
                <label className="adm-field">
                  <span>关联媒体文件 (可选：支持照片 / MP4视频 / MP3音频)</span>
                  <input
                    type="file"
                    accept="image/*,video/*,audio/*"
                    onChange={(e) => setQaFile(e.target.files?.[0] || null)}
                  />
                </label>
              </div>
              <label className="adm-field">
                <span>预设问题 (Question · 什么场景/提问对应这段记忆)</span>
                <input
                  type="text"
                  placeholder="如：周末在家喜欢做什么甜品？下午茶吃什么？"
                  value={qaQuestion}
                  onChange={(e) => setQaQuestion(e.target.value)}
                />
              </label>
              <label className="adm-field">
                <span>女友预设记忆回答 (Answer · 供模型还原真实生活细节)</span>
                <textarea
                  rows={2}
                  placeholder="如：周末下午最喜欢在家烤流心巴斯克芝士蛋糕，配一杯冰美式超满足～"
                  value={qaAnswer}
                  onChange={(e) => setQaAnswer(e.target.value)}
                />
              </label>
              <div className="adm-grid-2">
                <label className="adm-field">
                  <span>路线 B 触发热词（逗号或空格分隔）</span>
                  <input
                    type="text"
                    placeholder="如：蛋糕, 甜品, 下午茶, 烘焙"
                    value={qaHotwords}
                    onChange={(e) => setQaHotwords(e.target.value)}
                  />
                </label>
                <label className="adm-field">
                  <span>防刷屏冷却轮数</span>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={qaCooldown}
                    onChange={(e) => setQaCooldown(Number(e.target.value) || 3)}
                  />
                </label>
              </div>
              <div className="adm-card-foot">
                <label className="adm-check">
                  <input
                    type="checkbox"
                    checked={qaProactive}
                    onChange={(e) => setQaProactive(e.target.checked)}
                  />
                  <span>允许命中热词时主动分享</span>
                </label>
                <button type="submit" className="adm-primary-btn" disabled={uploadingQa}>
                  {uploadingQa ? "入库中..." : "确认写入女友知识库"}
                </button>
              </div>
            </form>
          )}

          <div className="media-grid">
            {qaItems.map((qa) => {
              const firstMedia = qa.meta.media_items[0] || null;
              return (
                <div key={qa.id} className="adm-card media-card-adm">
                  {firstMedia && (
                    <div className="media-preview-box">
                      {firstMedia.media_type === "video" ? (
                        <video src={firstMedia.url} controls playsInline preload="metadata" />
                      ) : firstMedia.media_type === "audio" ? (
                        <div style={{ padding: 24 }}>
                          <audio src={firstMedia.url} controls style={{ width: "100%" }} />
                        </div>
                      ) : (
                        <img src={firstMedia.url} alt={firstMedia.title} loading="lazy" />
                      )}
                      <span className={`media-badge ${firstMedia.media_type}`}>
                        META · {firstMedia.media_type.toUpperCase()}
                      </span>
                    </div>
                  )}

                  {editQaId === qa.id ? (
                    <div className="adm-edit-stack">
                      <input
                        type="text"
                        value={editQaTopic}
                        onChange={(e) => setEditQaTopic(e.target.value)}
                        placeholder="主题"
                      />
                      <input
                        type="text"
                        value={editQaQuestion}
                        onChange={(e) => setEditQaQuestion(e.target.value)}
                        placeholder="预设问题 Q"
                      />
                      <textarea
                        rows={3}
                        value={editQaAnswer}
                        onChange={(e) => setEditQaAnswer(e.target.value)}
                        placeholder="预设记忆回答 A"
                      />
                      <input
                        type="text"
                        value={editQaHotwords}
                        onChange={(e) => setEditQaHotwords(e.target.value)}
                        placeholder="热词逗号分隔"
                      />
                      <div className="adm-card-foot">
                        <button
                          type="button"
                          className="adm-btn"
                          onClick={() => setEditQaId(null)}
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          className="adm-primary-btn"
                          onClick={() => saveEditQa(qa.id)}
                        >
                          <Check size={14} /> 保存
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="media-head-row">
                        <h4>{qa.topic}</h4>
                        <div className="adm-icon-group">
                          <button
                            type="button"
                            className="adm-icon-btn"
                            onClick={() => {
                              setEditQaId(qa.id);
                              setEditQaTopic(qa.topic);
                              setEditQaQuestion(qa.question);
                              setEditQaAnswer(qa.answer);
                              setEditQaHotwords(qa.hotwords.join(", "));
                              setEditQaCooldown(qa.cooldown_turns);
                            }}
                          >
                            <Edit3 size={14} />
                          </button>
                          <button
                            type="button"
                            className="adm-icon-btn danger"
                            onClick={async () => {
                              const res = await adminApi.deleteKbQa(qa.id);
                              setQaItems(res.items);
                              onRefreshOverview();
                              onNotify("已移除该条预设 QA");
                            }}
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </div>
                      <div className="qa-q-line">
                        <strong>Q：</strong>
                        {qa.question}
                      </div>
                      <p className="adm-card-desc">
                        <strong>A：</strong>
                        {qa.answer}
                      </p>
                      <div className="hotword-list">
                        {qa.hotwords.map((kw) => (
                          <span key={kw} className="hotword-tag">
                            #{kw}
                          </span>
                        ))}
                      </div>
                      <div className="media-meta-footer">
                        <label className="adm-check">
                          <input
                            type="checkbox"
                            checked={qa.proactive_enabled}
                            onChange={async () => {
                              const res = await adminApi.patchKbQa(qa.id, {
                                proactive_enabled: !qa.proactive_enabled,
                              });
                              setQaItems(res.items);
                            }}
                          />
                          <span>开启路线 B 热词主动分享</span>
                        </label>
                        <span className="muted-xs">
                          冷却 {qa.cooldown_turns} 轮 · 已读 {qa.use_count} 次
                        </span>
                      </div>
                    </>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* =================================================================
          TAB 3: Layer 1 - Ultra-Long Session Continuity & Context Compaction
         ================================================================= */}
      {activeLayer === "session" && (
        <div className="persona-memory-grid">
          <section className="adm-card">
            <div className="adm-card-head">
              <h3>📦 第 1 层：超长会话压缩与上下文重组</h3>
              <span className="adm-badge ok">
                已压缩 {session?.compaction_count ?? 0} 次
              </span>
            </div>
            <p className="adm-card-desc">
              告别固定截断最近 N 条的做法：完整保存{" "}
              <code>RunResult.conversation_context</code>（含工具往返）；当上下文达到阈值（默认{" "}
              <code>{session?.compact_threshold ?? 24000}</code> tokens）或手动触发时，由{" "}
              <code>context_compactor</code> 生成结构化摘要，并按{" "}
              <code>&lt;wiki_memory_context&gt; → [早先对话摘要] → 最近完整轮次</code> 无损重组！
            </p>
            <div className="adm-card-foot">
              <button
                type="button"
                className="adm-primary-btn"
                disabled={compacting}
                onClick={handleCompactNow}
              >
                <Minimize2 size={14} />{" "}
                {compacting ? "正在生成摘要..." : "立即执行上下文压缩 (/compact)"}
              </button>
              <button type="button" className="adm-btn" onClick={handleClearSession}>
                清空第 1 层当前会话（保留 Wiki 与知识库）
              </button>
            </div>

            <div className="section-mini-title" style={{ marginTop: 8 }}>
              最新 [早先对话摘要] 检查点 (name=&quot;context_summary&quot;)
            </div>
            {session?.last_summary ? (
              <pre className="json-viewer" style={{ maxHeight: 340 }}>
                {session.last_summary}
              </pre>
            ) : (
              <div className="adm-empty">
                当前尚未产生压缩检查点。在陪伴页聊 1 轮以上后点击上方「立即执行上下文压缩 (/compact)」即可现场检验压缩重组效果！
              </div>
            )}
          </section>

          <section className="adm-card">
            <h3>
              📜 当前持久化送模消息序列 ({session?.messages.length ?? 0} 条)
            </h3>
            <p className="adm-card-desc">
              下一轮 <code>AgentRunner.run</code> 实际继承的跨轮{" "}
              <code>conversation_context</code> 视图：
            </p>
            <div className="adm-mem-list">
              {!session || session.messages.length === 0 ? (
                <div className="adm-empty">当前会话上下文为空</div>
              ) : (
                session.messages.map((m) => (
                  <div key={m.index} className="adm-mem-item">
                    <div className="adm-mem-head">
                      <span className="adm-badge neutral">#{m.index}</span>
                      <code className="mono-xs">role={m.role}</code>
                      {m.name && <span className="adm-badge ok">name={m.name}</span>}
                      {m.tool_calls.length > 0 && (
                        <span className="adm-badge warn">
                          tools: {m.tool_calls.join(", ")}
                        </span>
                      )}
                      <span className="muted-xs" style={{ marginLeft: "auto" }}>
                        {m.char_length} chars
                      </span>
                    </div>
                    <div className="adm-mem-body" style={{ fontSize: 12.5, color: "#334155" }}>
                      {m.preview || "（工具调用消息）"}
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
};

/* =========================================================================
 * View 4: Persona Tuning & Cross-Day Time Simulation Verifier
 * ========================================================================= */
export const PersonaAndMemoryView: React.FC<{
  persona: Persona | null;
  clock: string;
  onPersonaUpdated: (p: Persona, clock: string) => void;
  onNotify: (msg: string, isErr?: boolean) => void;
}> = ({ persona, clock, onPersonaUpdated, onNotify }) => {
  const [draft, setDraft] = useState<Persona | null>(persona);
  const [savingP, setSavingP] = useState(false);
  const [simulating, setSimulating] = useState(false);

  useEffect(() => {
    setDraft(persona);
  }, [persona]);

  if (!draft) return null;

  const savePersona = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingP(true);
    try {
      const res = await adminApi.patchPersona({
        name: draft.name,
        age: draft.age,
        city: draft.city,
        occupation: draft.occupation,
        avatar_emoji: draft.avatar_emoji,
        personality: draft.personality,
        speaking_style: draft.speaking_style,
      });
      onPersonaUpdated(res.persona, res.clock);
      onNotify("角色设定已保存，前台下一轮对话立即生效");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "保存失败", true);
    } finally {
      setSavingP(false);
    }
  };

  const advanceClockAndTrigger = async (days: number) => {
    setSimulating(true);
    try {
      const d = new Date(clock);
      d.setDate(d.getDate() + days);
      const pad = (n: number) => String(n).padStart(2, "0");
      const simIso = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T20:00:00`;
      const pRes = await adminApi.patchPersona({ simulated_now: simIso });
      onPersonaUpdated(pRes.persona, pRes.clock);
      const pro = await adminApi.triggerProactiveCheck();
      if (pro.triggered) {
        onNotify(
          "已推进时间并扫描 Wiki events/ 触发到期日程主动关心！切回前台聊天页 (5202) 即可看到她发来的问候。"
        );
      } else {
        onNotify(`参考时间已推进至 ${simIso.slice(0, 10)}（当前 Wiki 无未回访到期日程）`);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "推进失败", true);
    } finally {
      setSimulating(false);
    }
  };

  const resetClock = async () => {
    const res = await adminApi.patchPersona({ simulated_now: "" });
    onPersonaUpdated(res.persona, res.clock);
    onNotify("已恢复系统真实时间");
  };

  const handleClearMessages = async () => {
    const res = await adminApi.clearChat();
    onNotify(
      `已清空前台聊天流与第 1 层会话，${res.memories_preserved} 个个人 Wiki 记忆节点完好保留`
    );
  };

  return (
    <div className="persona-memory-grid">
      <section className="adm-card">
        <h3>⏰ 跨日时间推进与主动关怀验收器</h3>
        <p className="adm-card-desc">
          当前系统参考时钟：<code>{clock.slice(0, 16).replace("T", " ")}</code>
          {persona?.simulated_now ? "（模拟时钟）" : "（真实时钟）"}。
          在前台告诉她「下周三要面试」后（自动写入 <code>wiki/events/</code>），点击下方按钮模拟时间过了那天，系统会扫描个人 Wiki 到期事件并主动发消息关心进展！
        </p>
        <div className="adm-card-foot">
          <button
            type="button"
            className="adm-primary-btn"
            disabled={simulating}
            onClick={() => advanceClockAndTrigger(8)}
          >
            <Sparkles size={14} /> {simulating ? "唤醒中..." : "推进 +8 天并触发主动问候"}
          </button>
          {persona?.simulated_now && (
            <button type="button" className="adm-btn" onClick={resetClock}>
              <RotateCcw size={14} /> 恢复真实时间
            </button>
          )}
          <button type="button" className="adm-btn" onClick={handleClearMessages}>
            <Clock size={14} /> 清空前台消息（保留 Wiki 记忆）
          </button>
        </div>
      </section>

      <form className="adm-card" onSubmit={savePersona}>
        <h3>🎭 数字人角色设定与气泡口语规范</h3>
        <div className="adm-grid-2">
          <label className="adm-field">
            <span>角色昵称</span>
            <input
              type="text"
              value={draft.name}
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
            />
          </label>
          <label className="adm-field">
            <span>头像 Emoji</span>
            <input
              type="text"
              value={draft.avatar_emoji}
              onChange={(e) => setDraft({ ...draft, avatar_emoji: e.target.value })}
            />
          </label>
        </div>
        <div className="adm-grid-2">
          <label className="adm-field">
            <span>年龄</span>
            <input
              type="text"
              value={draft.age}
              onChange={(e) => setDraft({ ...draft, age: e.target.value })}
            />
          </label>
          <label className="adm-field">
            <span>城市 / 职业</span>
            <input
              type="text"
              value={`${draft.city} / ${draft.occupation}`}
              onChange={(e) => {
                const [c, ...o] = e.target.value.split("/");
                setDraft({
                  ...draft,
                  city: (c || "").trim(),
                  occupation: o.join("/").trim() || draft.occupation,
                });
              }}
            />
          </label>
        </div>
        <label className="adm-field">
          <span>人设背景与性格细节</span>
          <textarea
            rows={4}
            value={draft.personality}
            onChange={(e) => setDraft({ ...draft, personality: e.target.value })}
          />
        </label>
        <label className="adm-field">
          <span>Expression 子角色口语分气泡规范</span>
          <textarea
            rows={3}
            value={draft.speaking_style}
            onChange={(e) => setDraft({ ...draft, speaking_style: e.target.value })}
          />
        </label>
        <div className="adm-card-foot">
          <button type="submit" className="adm-primary-btn" disabled={savingP}>
            {savingP ? "保存中..." : "保存角色设定"}
          </button>
        </div>
      </form>
    </div>
  );
};
