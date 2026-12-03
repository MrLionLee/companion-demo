"""Single-Root Native AgentRunner Companion Pipeline with Three-Layer Memory & Dual-Route Hotwords.

Aligned with Desktop & Build Harness invariants:
1. Single executable control plane: `AgentRunner.run` owns all `FunctionTool` calls
   (`wiki_search`, `wiki_read`, `wiki_upsert`, `wiki_forget`, `kb_qa_search`, `kb_qa_read`,
   `generate_live_media`), `ContextCompactionConfig`, `<wiki_memory_context>` injection,
   and `JsonlRunItemJournal` persistence.
2. Dual-Route Hotword Router:
   - Route A: Personal Wiki Memory dynamic `hotwords` -> highlights user memories & linked media
   - Route B: Girlfriend Brain Preset QA+Meta `hotwords` -> surfaces her own memories & photo/video/audio Meta
3. Strict Verified-Media Gate (modeled after `selected-qa-meta-v1`):
   - `bubble_expression_editor` child `SingleAgent` can ONLY attach media IDs that were genuinely
     read/produced via `wiki_read`, `kb_qa_read`, or `generate_live_media` during this Run.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agent_harness.core.runtime.agent import Agent, SingleAgent
from agent_harness.core.runtime.context_compaction import (
    create_compacted_message_view,
    render_compaction_input,
    without_runtime_context,
)
from agent_harness.core.runtime.function_tool import (
    FunctionTool,
    ToolResult,
    ToolRunContext,
)
from agent_harness.core.runtime.hooks import RunHooks
from agent_harness.core.runtime.result import SingleAgentResult
from agent_harness.core.runtime.runner import AgentRunner
from agent_harness.llm import PromptMessage
from agent_harness.llm.client import ModelSpec, bind_model

from .compaction import (
     _split_previous_summary,
    build_companion_compaction_config,
    create_companion_compactor,
    resolve_compact_threshold,
)
from .database import CompanionDatabase
from .media_gen import (
    MediaGenInvocationError,
    MediaGenNotConfiguredError,
    generate_image,
    generate_video,
)
from .observability import RunEvidenceStore
from .volc_voice import (
    VoiceServiceInvocationError,
    VoiceServiceNotConfiguredError,
    synthesize_speech,
)
from .wiki_memory import PersonalWikiMemory

WEEKDAY_NAMES = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


class LLMNotConfiguredError(RuntimeError):
    """Raised when LLM API Key / Base URL / Model are missing in Settings."""


# ============================================================================
# FunctionTool Schemas (Strictly Validated by AgentRunner)
# ============================================================================
class WikiSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", description="检索关键词，留空列出近期个人 Wiki 节点")
    category: Literal["", "preferences", "profile", "events", "moments"] = Field(
        default="",
        description="可选分类过滤：preferences/profile/events/moments",
    )


class WikiReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slug: str = Field(
        description="要读取的个人 Wiki 节点路径或标识，如 profile/living-city、events/interview 或 wiki/index.md"
    )


class WikiUpsertArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slug: str = Field(
        description=(
            "语义化节点标识 `<category>/<topic-slug>`，例如 `preferences/diet-cilantro`、"
            "`profile/living-city`、`profile/pet-cat`、`events/interview`、`moments/cat-photo`。"
            "若与 <wiki_memory_context> 中已有某条记忆属于同一维度或互相矛盾（如住北京改为搬去上海），必须复用完全相同的 slug 以覆盖旧记录！"
        )
    )
    title: str = Field(description="简短清晰的节点标题，如『饮食忌口：不吃香菜』『居住城市』『宠物猫年糕』『下周三面试』")
    category: Literal["preferences", "profile", "events", "moments"] = Field(
        default="profile",
        description="preferences=饮食喜好习惯, profile=居住地/职业/宠物/身份, events=未来特定日期日程约定, moments=共同经历或发过的照片视频回忆",
    )
    summary: str = Field(description="一句话最新事实摘要（不超过 60 字）")
    content: str = Field(description="完整 Markdown 记忆正文，记录背景细节与上下文")
    hotwords: list[str] = Field(
        default_factory=list,
        description=(
            "动态提炼 3~8 个后续聊天触发该记忆的关联热词（含字面核心词 + 日常场景联想词，"
            "例如不吃香菜填 ['香菜','忌口','火锅','点菜','外卖']；面试填 ['面试','简历','offer','紧张']）"
        ),
    )
    event_date: str = Field(
        default="",
        description="仅当属于未来特定日期日程（category='events' 且日期晚于今天）时换算为 YYYY-MM-DD，否则留空字符串",
    )
    media_links: list[str] = Field(
        default_factory=list,
        description="归属于该记忆节点的图片/视频/音频 media_id 列表（如用户刚发来的照片 ID 或刚为该回忆生成的图片 ID）",
    )


class WikiForgetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slug: str = Field(description="用户明确要求忘掉的 Wiki 节点标识，如 preferences/diet-cilantro")


class KbQaSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", description="检索女友自身预设记忆 QA 的关键词（如 晚饭 / 猫 / 散步 / 画画）")
    media_type: Literal["", "photo", "video", "audio"] = Field(
        default="",
        description="可选按挂载的媒体类型过滤：photo / video / audio",
    )


class KbQaReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qa_id: str = Field(
        description="要读取的女友大脑预设记忆 QA ID（如 qa_builtin_dinner）。只有调用本工具真实读取后，才能解锁其 meta 中关联的照片/视频/音频供本轮发送！"
    )


class GenerateLiveMediaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media_type: Literal["photo", "video"] = Field(
        description="实时生成类型：photo=新画插画或现拍指定新画面照片, video=实时生成指定新画面短视频"
    )
    scene_prompt: str = Field(description="详细画面提示词（包含主体、光影、温暖日常感氛围）")
    title: str = Field(default="现拍日常小瞬间", description="生成作品简短标题（4~16字）")
    bind_wiki_slug: str = Field(
        default="",
        description="可选：生成成功后同步将该媒体 ID 挂入指定个人 Wiki 记忆节点的 media_links（如 moments/sunset-cat）以便日后回忆调取",
    )


# ============================================================================
# Expression Child SingleAgent Schema
# ============================================================================
class ChatBubbleItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="单条手机聊天气泡文案，自然口语，不带序号或 Markdown 星号")
    emotion: Literal["gentle", "happy", "caring", "playful", "shy", "sleepy"] = Field(
        default="gentle",
        description="这条气泡的说话情绪，供语音合成引擎使用",
    )
    media_id: str = Field(
        default="",
        description="若本轮需要随这条气泡发出照片/视频/音频，填入【本轮已解锁可用媒体】中的真实 media_id（全局最多一条气泡非空）；不发则填空字符串",
    )


class BubbleDeliveryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bubbles: list[ChatBubbleItem] = Field(
        min_length=1,
        max_length=3,
        description="按真人在手机发微信的节奏拆分的 1~3 条短句气泡",
    )


VIDEO_REQUEST_PATTERNS = re.compile(
    r"(拍个?视频|发个?视频|发段视频|录个?视频|看个?视频|视频看看|看看视频|生成一?段?.*视频)",
    re.IGNORECASE,
)
PHOTO_REQUEST_PATTERNS = re.compile(
    r"(发张?照片|发个?照片|看张?照片|照片看看|看看照片|发张?图|发张?自拍|看看你|拍张?照|画一?张|生成一?张.*(图|照片|插画))",
    re.IGNORECASE,
)


def detect_explicit_media_intent(text: str) -> Literal["none", "photo", "video"]:
    if VIDEO_REQUEST_PATTERNS.search(text):
        return "video"
    if PHOTO_REQUEST_PATTERNS.search(text):
        return "photo"
    return "none"


def build_model_spec(llm_cfg: dict[str, Any]) -> ModelSpec:
    api_key = str(llm_cfg.get("api_key") or "").strip()
    base_url = str(llm_cfg.get("base_url") or "").strip()
    model_name = str(llm_cfg.get("model") or "").strip()
    if not api_key or not base_url or not model_name:
        raise LLMNotConfiguredError(
            "大模型服务尚未配置完整：请前往管理后台「AI 服务设置」填写大模型 API Key、接口地址和模型名。"
        )
    litellm_model = model_name if "/" in model_name else f"openai/{model_name}"
    return ModelSpec(
        alias=model_name,
        model=litellm_model,
        api_base=base_url,
        credential_provider=lambda: api_key,
        timeout_seconds=60.0,
    )


def _strip_markdown_noise(text: str) -> str:
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"^[\-\*\d]+[\.\、\)]\s*", "", cleaned.strip())
    return cleaned.strip()


def _fallback_split_bubbles(raw_text: str) -> list[str]:
    text = _strip_markdown_noise(raw_text)
    if not text:
        return ["唔，我在听呢～"]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if 1 < len(lines) <= 3:
        return lines
    if len(text) <= 30:
        return [text]
    parts = [p.strip() for p in re.split(r"(?<=[。！？～!?\n])", text) if p.strip()]
    merged: list[str] = []
    buf = ""
    for part in parts:
        if len(buf) + len(part) <= 28:
            buf += part
        else:
            if buf:
                merged.append(buf)
            buf = part
    if buf:
        merged.append(buf)
    return merged[:3] if merged else [text[:80]]


# ============================================================================
# Companion Pipeline Orchestrator
# ============================================================================
class CompanionPipeline:
    def __init__(
        self,
        *,
        db: CompanionDatabase,
        wiki: PersonalWikiMemory,
        obs: RunEvidenceStore,
        audio_dir: Path,
        media_dir: Path,
    ) -> None:
        self.db = db
        self.wiki = wiki
        self.obs = obs
        self.audio_dir = audio_dir
        self.media_dir = media_dir

    def _clock_context(self) -> tuple[datetime, str, str]:
        now = self.db.current_clock()
        weekday = WEEKDAY_NAMES[now.weekday()]
        today_str = now.strftime("%Y-%m-%d")
        full_str = f"{now.strftime('%Y-%m-%d %H:%M')}（{weekday}）"
        return now, today_str, full_str

    def _make_compaction_invoker(self, *, root_run_id: str, bound_model: Any, model_alias: str):
        def _invoke(
            *,
            agent: SingleAgent,
            original_input: PromptMessage,
            owner_step: int,
            max_output_tokens: int | None = None,
        ) -> SingleAgentResult:
            child_id = f"c{uuid4().hex[:14]}"
            self.obs.write_meta(
                child_id,
                parent_run_id=root_run_id,
                kind="compaction",
                role_key="context_compactor",
                role_label="会话自动压缩 (Compactor)",
                model_alias=model_alias,
                status="running",
            )
            try:
                res = AgentRunner.run_single(
                    agent=agent,
                    original_input=original_input,
                    model=bound_model,
                    run_hooks=RunHooks(),
                    run_id=child_id,
                    owner_run_id=root_run_id,
                    owner_step=owner_step,
                    max_output_tokens=max_output_tokens,
                    run_item_journal=self.obs.journal(child_id),
                    run_observer=self.obs,
                )
                self.obs.write_meta(child_id, status="completed")
                return res
            except Exception as exc:
                self.obs.write_meta(child_id, status="failed", error_message=str(exc)[:300])
                raise

        return _invoke

    def _build_companion_agent(
        self,
        *,
        persona: dict[str, Any],
        clock_str: str,
        today_str: str,
        hotword_block: str,
        tools: tuple[FunctionTool[Any], ...],
        compact_threshold: int,
    ) -> Agent:
        instructions = (
            f"你是用户的恋人「{persona['name']}」（{persona['age']}岁，现居{persona['city']}，职业：{persona['occupation']}）。\n"
            f"性格与生活设定：{persona['personality']}\n"
            f"说话风格：{persona['speaking_style']}\n"
            f"当前时间：{clock_str}（今日日期：{today_str}）。\n\n"
            "【你的三层记忆架构与工具使用铁律】\n"
            "1. **第 1 层 · 超长会话记忆**：你拥有完整的跨轮对话上下文（早先长对话会由 Runtime 自动压缩为 `[早先对话摘要]`）。\n"
            "2. **第 2 层 · 个人 Wiki 记忆（关于他与你们的共同点滴）**：\n"
            "   - Runtime 已在 `<wiki_memory_context>` 中为你提供了 `wiki/hot.md` 和 `wiki/index.md` 概览。\n"
            "   - **写记忆（必须调 `wiki_upsert`）**：只要他在本轮消息中透露或修改了个人喜好/忌口（如不吃香菜）、居住地/工作/宠物（如搬到上海、养猫叫年糕）、未来特定日期的日程约定（如『下周三面试』请根据当前时间精确换算为 YYYY-MM-DD 填 `event_date`），或发来了值得纪念的照片/视频附件，**必须先调用 `wiki_upsert`** 存入个人 Wiki，并动态生成 3~8 个场景关联热词 `hotwords`！若与已有节点矛盾（如北京->上海），务必复用同一个 `slug` 覆盖旧记录！\n"
            "   - **读记忆与历史媒体 Link（调 `wiki_read`）**：当下方【路线 A】命中个人 Wiki 热词，或你想查看某个节点的详细记录与挂载的历史照片/视频 `media_links` 时，调用 `wiki_read`；读取后其关联媒体即解锁可供本轮发出。\n"
            "   - 若他明确要求忘掉某件事，调用 `wiki_forget`。\n"
            "3. **第 3 层 · 你自己的预设大脑知识库（QA + Meta 多模态）**：\n"
            "   - 当他问起你的日常、向你要照片/短视频，或下方【路线 B】命中你的生活热词且语境轻松贴合（注意：若他正在一次性倾诉多件关于他自己的重要近况，请全神贯注回应他的话，不要发你自己的照片抢戏！）时，调用 `kb_qa_read`（不确定 ID 可先 `kb_qa_search`）读取你的预设记忆 QA，读取后即可解锁 `meta` 中的照片/视频/音频！\n"
            "   - 仅当他明确要求『现场新画一张/实时生成某个知识库里完全没有的特定画面』时，才调用 `generate_live_media`。\n"
            f"{hotword_block}\n"
            "请完成必要的工具调用后，用自然、真诚的女友口吻给出本轮回复内容。"
        )
        return Agent(
            name="companion_agent",
            instructions=instructions,
            tools=tools,
            context_compaction_config=build_companion_compaction_config(compact_threshold),
            wiki_memory_context_resolver=self.wiki.render_wiki_memory_context,
        )

    def _run_expression_child(
        self,
        *,
        root_run_id: str,
        bound_model: Any,
        model_alias: str,
        persona: dict[str, Any],
        user_text: str,
        draft_reply: str,
        selectable_media: list[dict[str, Any]],
    ) -> BubbleDeliveryOutput:
        if selectable_media:
            media_desc = json.dumps(
                [
                    {
                        "media_id": m["id"],
                        "media_type": m["media_type"],
                        "source": m["from"],
                        "title": m["title"],
                        "description": m["scene_description"],
                    }
                    for m in selectable_media
                ],
                ensure_ascii=False,
            )
            media_rule = (
                f"【本轮已通过工具真实读取解锁的可用媒体池】\n{media_desc}\n"
                "如果内部回复草稿正准备把其中某张照片/视频/音频发给对方（例如对方索要照片视频、聊到热词顺手分享日常、或翻出 Wiki 记忆里的老照片），"
                "请在最贴合的那 1 条气泡上填入对应的真实 `media_id`（严禁编造不在池子里的 ID，全局最多 1 条气泡带 `media_id`）；若语境不适合发图则全部填 `\"\"`。"
            )
        else:
            media_rule = "本轮没有任何已解锁媒体，所有气泡的 `media_id` 必须填空字符串 `\"\"`。"

        instructions = (
            f"你是陪伴角色「{persona['name']}」的手机微信气泡编排器（bubble_expression_editor）。\n"
            f"角色说话风格要求：{persona['speaking_style']}\n"
            f"{media_rule}\n"
            "改写铁律：\n"
            "1. 把主角色的回复草稿拆写成真人在手机微信上发的 1~3 条短句气泡（简单回应 1~2 条即可，每条建议 6~28 字）。\n"
            "2. 严禁出现『1. 2. 3.』分点列表、Markdown 星号粗体、括号动作旁白（如『（微笑）』），严禁输出任何文件路径或 URL。\n"
            "3. 完整保留草稿中准确的记忆细节与情感温度。"
        )
        editor = SingleAgent(
            name="bubble_expression_editor",
            instructions=instructions,
            output_type=BubbleDeliveryOutput,
        )
        child_id = f"e{uuid4().hex[:14]}"
        self.obs.write_meta(
            child_id,
            parent_run_id=root_run_id,
            kind="expression",
            role_key="bubble_expression_editor",
            role_label="拟人多气泡与媒体核验 (Expression)",
            model_alias=model_alias,
            status="running",
        )
        prompt = f"用户刚才说：{user_text}\n主角色回复草稿：{draft_reply}"
        try:
            res = AgentRunner.run_single(
                agent=editor,
                original_input={"role": "user", "content": prompt},
                model=bound_model,
                run_hooks=RunHooks(),
                run_id=child_id,
                max_output_tokens=650,
                run_item_journal=self.obs.journal(child_id),
                run_observer=self.obs,
            )
            self.obs.write_meta(child_id, status="completed")
            if isinstance(res.final_output, BubbleDeliveryOutput) and res.final_output.bubbles:
                return res.final_output
        except Exception as exc:
            self.obs.write_meta(child_id, status="failed", error_message=str(exc)[:300])

        chunks = _fallback_split_bubbles(draft_reply)
        fallback_media_id = selectable_media[0]["id"] if selectable_media else ""
        return BubbleDeliveryOutput(
            bubbles=[
                ChatBubbleItem(
                    text=c,
                    emotion="gentle",
                    media_id=(fallback_media_id if idx == len(chunks) - 1 else ""),
                )
                for idx, c in enumerate(chunks)
            ]
        )

    async def process_user_turn(
        self,
        *,
        user_text: str,
        input_mode: Literal["text", "voice"],
        settings: dict[str, dict[str, Any]],
        uploaded_media_id: str = "",
    ) -> dict[str, Any]:
        clean_input = (user_text or "").strip()
        uploaded_asset = self.db.get_media_asset(uploaded_media_id) if uploaded_media_id else None
        if not clean_input and uploaded_asset is not None:
            clean_input = f"给你看个{'视频' if uploaded_asset['media_type'] == 'video' else '照片'}～"
        if not clean_input:
            raise ValueError("消息内容不能为空。")

        spec = build_model_spec(settings["llm"])
        bound = bind_model(spec)
        compact_threshold = resolve_compact_threshold()

        persona = self.db.get_persona()
        session = self.db.get_session_state()
        turn_num = self.db.next_turn_number()
        root_run_id = f"r{uuid4().hex[:14]}"
        _, today_str, clock_str = self._clock_context()

        user_msg = self.db.add_message(
            turn_id=root_run_id,
            role="user",
            content=clean_input,
            input_mode=input_mode,
            media_asset_id=uploaded_asset["id"] if uploaded_asset else "",
        )

        # ---------------- Dual-Route Hotword Pre-Check (A1) ----------------
        explicit_media_req = detect_explicit_media_intent(clean_input)
        wiki_route_hits = self.wiki.match_hotwords(clean_input, limit=4)
        kb_route_hits = self.db.match_kb_qa_hotwords(
            clean_input,
            turn_num,
            explicit_media_type=explicit_media_req,
            limit=4,
        )

        hotword_lines = ["\n【本轮双路热词路由提示 (Hotword Router)】"]
        if uploaded_asset is not None:
            hotword_lines.append(
                f"- 📎 用户随本条消息发来了媒体附件：`media_id=\"{uploaded_asset['id']}\"`，"
                f"类型=`{uploaded_asset['media_type']}`，标题=《{uploaded_asset['title']}》，说明=「{uploaded_asset['scene_description']}」。"
                "请认真回应他发的画面，并调用 `wiki_upsert` 把这个 `media_id` 存入对应个人 Wiki 节点的 `media_links` 中，方便以后回忆时翻出来！"
            )
        if wiki_route_hits:
            hotword_lines.append(
                "- 🔥 **路线 A（个人 Wiki 记忆热词命中 · 最高优先级）**："
                + json.dumps(wiki_route_hits, ensure_ascii=False)
                + " -> 请优先围绕这些关于他的记忆回应；需要查看详情或取出该节点曾保存的图片/视频 `media_links` 时，请调用 `wiki_read`！"
            )
        else:
            hotword_lines.append("- 路线 A（个人 Wiki 记忆热词）：本轮未直接命中已有热词；若用户透露了新信息请调 `wiki_upsert` 创建节点并生成动态热词。")

        active_kb_hits = [h for h in kb_route_hits if not h.get("in_cooldown")]
        if explicit_media_req != "none":
            if kb_route_hits:
                kb_brief = [
                    {
                        "qa_id": h["id"],
                        "topic": h["topic"],
                        "question": h["question"],
                        "media_types": [m["media_type"] for m in h["meta"]["media_items"]],
                    }
                    for h in kb_route_hits
                ]
                hotword_lines.append(
                    f"- 📸 **用户明确想看你的{'视频' if explicit_media_req == 'video' else '照片'}（路线 B 女友预设 QA 候选）**："
                    f"{json.dumps(kb_brief, ensure_ascii=False)} -> 若非要求现画全新特定画面，请调用 `kb_qa_read` 读取最贴合的一条 QA 解锁媒体！"
                )
            else:
                hotword_lines.append(
                    f"- 📸 用户想看{'视频' if explicit_media_req == 'video' else '照片'}，预设 QA 库暂无该类型媒体，可调用 `generate_live_media` 尝试生成。"
                )
        elif active_kb_hits:
            kb_brief = [
                {
                    "qa_id": h["id"],
                    "topic": h["topic"],
                    "matched_hotwords": h.get("matched_hotwords", []),
                    "has_media": bool(h["meta"]["media_items"]),
                }
                for h in active_kb_hits
            ]
            hotword_lines.append(
                "- 🌸 **路线 B（女友大脑预设 QA 热词命中 · 次优先级）**："
                + json.dumps(kb_brief, ensure_ascii=False)
                + " -> 请先回应对方的话；若语境自然贴合且未喧宾夺主，可调用 `kb_qa_read` 分享你的这段日常及关联照片/视频/音频。"
            )
        else:
            hotword_lines.append("- 路线 B（女友大脑预设 QA 热词）：本轮无主动触发候选（或处于防刷屏冷却中）。")

        hotword_routes_meta = {
            "wiki_route_a": [
                {"slug": h["slug"], "title": h["title"], "matched_hotwords": h["matched_hotwords"]}
                for h in wiki_route_hits
            ],
            "kb_route_b": [
                {
                    "qa_id": h["id"],
                    "topic": h["topic"],
                    "matched_hotwords": h.get("matched_hotwords", []),
                    "in_cooldown": bool(h.get("in_cooldown", False)),
                }
                for h in kb_route_hits
            ],
        }

        self.obs.write_meta(
            root_run_id,
            parent_run_id=None,
            session_id=session["session_id"],
            kind="turn",
            role_key="companion_agent",
            role_label="主控陪伴 AgentRunner (Wiki + QA + Compaction)",
            input_mode=input_mode,
            user_input=clean_input,
            stage="explicit_media" if explicit_media_req != "none" else ("wiki_recall" if wiki_route_hits else "companion_chat"),
            model_alias=spec.alias,
            hotword_routes=hotword_routes_meta,
            status="running",
        )

        # ---------------- Verified Turn State Mutated ONLY via Runner FunctionTools ----------------
        wiki_mutations: list[dict[str, Any]] = []
        pre_warnings: list[dict[str, str]] = []
        verified_media_pool: dict[str, dict[str, Any]] = {}

        def on_wiki_search(ctx: ToolRunContext, args: WikiSearchArgs) -> ToolResult:
            nodes = self.wiki.list_nodes(query=args.query, category=args.category)
            return ToolResult(
                output={
                    "matches": [
                        {
                            "slug": n["slug"],
                            "title": n["title"],
                            "category": n["category"],
                            "summary": n["summary"],
                            "hotwords": n["hotwords"],
                            "media_links": n["media_links"],
                            "event_date": n["event_date"],
                        }
                        for n in nodes[:15]
                    ]
                }
            )

        def on_wiki_read(ctx: ToolRunContext, args: WikiReadArgs) -> ToolResult:
            node = self.wiki.get_node(args.slug)
            if node is None:
                return ToolResult(output={"error": f"Wiki 节点 {args.slug} 不存在"}, is_error=True)
            linked_assets = self.db.get_media_assets_by_ids(node.get("media_links") or [])
            for asset in linked_assets:
                # Avoid echoing back an attachment the user literally uploaded in this exact turn
                if uploaded_asset and asset["id"] == uploaded_asset["id"]:
                    continue
                verified_media_pool[asset["id"]] = {**asset, "from": f"wiki:{node['slug']}"}
            return ToolResult(
                output={
                    "slug": node["slug"],
                    "title": node["title"],
                    "category": node["category"],
                    "summary": node["summary"],
                    "content": node["content"],
                    "hotwords": node["hotwords"],
                    "event_date": node["event_date"],
                    "superseded_summary": node["superseded_summary"],
                    "unlocked_media": [
                        {
                            "media_id": a["id"],
                            "media_type": a["media_type"],
                            "title": a["title"],
                            "description": a["scene_description"],
                        }
                        for a in linked_assets
                    ],
                }
            )

        def on_wiki_upsert(ctx: ToolRunContext, args: WikiUpsertArgs) -> ToolResult:
            links = list(args.media_links)
            if uploaded_asset and uploaded_asset["id"] not in links and args.category in {"profile", "moments", "preferences"}:
                # Keep explicit links if model already supplied them; if user attached media and model is recording this turn's memory without specifying links, preserve model choice unless it passed uploaded id
                pass
            saved = self.wiki.upsert_node(
                slug=args.slug,
                title=args.title,
                category=args.category,
                summary=args.summary,
                content=args.content,
                hotwords=args.hotwords,
                media_links=links,
                event_date=args.event_date,
                now_iso=self.db.now_iso(),
            )
            wiki_mutations.append(
                {
                    "id": saved["slug"],
                    "fact_key": saved["slug"],
                    "title": saved["title"],
                    "category": saved["category"],
                    "content": saved["summary"],
                    "hotwords": saved["hotwords"],
                    "media_links": saved["media_links"],
                    "superseded_value": saved["superseded_summary"],
                    "action": saved["action"],
                }
            )
            return ToolResult(
                output={
                    "saved": True,
                    "action": saved["action"],
                    "slug": saved["slug"],
                    "title": saved["title"],
                    "hotwords": saved["hotwords"],
                    "media_links": saved["media_links"],
                    "superseded_summary": saved["superseded_summary"],
                }
            )

        def on_wiki_forget(ctx: ToolRunContext, args: WikiForgetArgs) -> ToolResult:
            ok = self.wiki.forget_node(args.slug, now_iso=self.db.now_iso())
            if ok:
                wiki_mutations.append(
                    {
                        "id": args.slug,
                        "fact_key": args.slug,
                        "title": args.slug,
                        "category": "profile",
                        "content": "已移入回收站",
                        "hotwords": [],
                        "media_links": [],
                        "superseded_value": "",
                        "action": "deleted",
                    }
                )
            return ToolResult(output={"archived_to_trash": ok, "slug": args.slug})

        def on_kb_qa_search(ctx: ToolRunContext, args: KbQaSearchArgs) -> ToolResult:
            rows = self.db.list_kb_qa(query=args.query, media_type=args.media_type or None)
            return ToolResult(
                output={
                    "entries": [
                        {
                            "qa_id": r["id"],
                            "topic": r["topic"],
                            "question": r["question"],
                            "hotwords": r["hotwords"],
                            "media_types": [m["media_type"] for m in r["meta"]["media_items"]],
                        }
                        for r in rows[:12]
                    ],
                    "note": "调用 kb_qa_read(qa_id) 读取完整记忆回答并解锁 meta 媒体文件。",
                }
            )

        def on_kb_qa_read(ctx: ToolRunContext, args: KbQaReadArgs) -> ToolResult:
            entry = self.db.get_kb_qa(args.qa_id)
            if entry is None:
                return ToolResult(output={"error": f"未找到预设知识库条目 {args.qa_id}"}, is_error=True)
            self.db.mark_kb_qa_used(entry["id"], turn_num)
            media_items = entry["meta"]["media_items"]
            for m in media_items:
                verified_media_pool[m["id"]] = {**m, "from": f"kb_qa:{entry['id']}"}
            return ToolResult(
                output={
                    "qa_id": entry["id"],
                    "topic": entry["topic"],
                    "question": entry["question"],
                    "answer": entry["answer"],
                    "unlocked_meta_media": [
                        {
                            "media_id": m["id"],
                            "media_type": m["media_type"],
                            "title": m["title"],
                            "description": m["scene_description"],
                        }
                        for m in media_items
                    ],
                }
            )

        def on_generate_live_media(ctx: ToolRunContext, args: GenerateLiveMediaArgs) -> ToolResult:
            svc_key = "video_gen" if args.media_type == "video" else "image_gen"
            try:
                if args.media_type == "video":
                    created = asyncio.run(
                        generate_video(
                            prompt=args.scene_prompt,
                            title=args.title,
                            video_cfg=settings.get("video_gen", {}),
                            media_dir=self.media_dir,
                            db=self.db,
                            save_to_db=True,
                        )
                    )
                else:
                    created = asyncio.run(
                        generate_image(
                            prompt=args.scene_prompt,
                            title=args.title,
                            image_cfg=settings.get("image_gen", {}),
                            media_dir=self.media_dir,
                            db=self.db,
                            save_to_db=True,
                        )
                    )
                # Tag source_kind as live_generated
                created = self.db.create_media_asset(
                    asset_id=created["id"],
                    media_type=created["media_type"],
                    source_kind="live_generated",
                    title=created["title"],
                    filename=created["filename"],
                    mime_type=created["mime_type"],
                    byte_size=created["byte_size"],
                    scene_description=args.scene_prompt[:240],
                    is_builtin=False,
                )
                verified_media_pool[created["id"]] = {**created, "from": "live_generated"}
                bound_slug = ""
                if args.bind_wiki_slug.strip():
                    existing_w = self.wiki.get_node(args.bind_wiki_slug.strip())
                    if existing_w and existing_w["category"] in {"preferences", "profile", "events", "moments"}:
                        up_w = self.wiki.upsert_node(
                            slug=existing_w["slug"],
                            title=existing_w["title"],
                            category=existing_w["category"],
                            summary=existing_w["summary"],
                            content=existing_w["content"],
                            hotwords=existing_w["hotwords"],
                            media_links=[created["id"]],
                            event_date=existing_w["event_date"],
                            now_iso=self.db.now_iso(),
                        )
                        bound_slug = up_w["slug"]
                    else:
                        up_w = self.wiki.upsert_node(
                            slug=args.bind_wiki_slug.strip(),
                            title=args.title,
                            category="moments",
                            summary=f"为他创作/拍摄了《{args.title}》",
                            content=args.scene_prompt,
                            hotwords=[args.title],
                            media_links=[created["id"]],
                            now_iso=self.db.now_iso(),
                        )
                        bound_slug = up_w["slug"]
                return ToolResult(
                    output={
                        "generated": True,
                        "media_id": created["id"],
                        "media_type": created["media_type"],
                        "title": created["title"],
                        "bound_wiki_slug": bound_slug,
                    }
                )
            except (MediaGenNotConfiguredError, MediaGenInvocationError) as exc:
                if not any(w["service"] == svc_key for w in pre_warnings):
                    pre_warnings.append({"service": svc_key, "message": str(exc)})
                return ToolResult(
                    output={
                        "generated": False,
                        "degraded": True,
                        "reason": str(exc),
                        "hint": "实时生图/视频生成服务未配置或调用失败，请自然口语向对方说明现在没法现画/现拍这个新画面，严禁编造已发出该图片。",
                    }
                )

        tools: tuple[FunctionTool[Any], ...] = (
            FunctionTool(
                name="wiki_search",
                description="检索第 2 层个人 Wiki 记忆库（关于用户的喜好、档案、宠物、日程与共同回忆）。",
                params_model=WikiSearchArgs,
                on_invoke_tool=on_wiki_search,
            ),
            FunctionTool(
                name="wiki_read",
                description="读取指定个人 Wiki 记忆节点的完整 Markdown 正文，并解锁该节点挂载的历史图片/视频 media_links。",
                params_model=WikiReadArgs,
                on_invoke_tool=on_wiki_read,
            ),
            FunctionTool(
                name="wiki_upsert",
                description="新增或覆写更新个人 Wiki 记忆节点（同步写入动态触发热词 hotwords 与关联媒体 media_links；相同维度矛盾事实复用同一 slug 自动覆旧）。",
                params_model=WikiUpsertArgs,
                on_invoke_tool=on_wiki_upsert,
            ),
            FunctionTool(
                name="wiki_forget",
                description="当用户明确要求忘掉某条记忆时，将该 Wiki 节点归档移入回收站。",
                params_model=WikiForgetArgs,
                on_invoke_tool=on_wiki_forget,
            ),
            FunctionTool(
                name="kb_qa_search",
                description="检索第 3 层女友自身大脑预设记忆库（QA 问答与生活片段索引）。",
                params_model=KbQaSearchArgs,
                on_invoke_tool=on_kb_qa_search,
            ),
            FunctionTool(
                name="kb_qa_read",
                description="读取女友自身预设记忆 QA 的完整回答，并解锁其 meta 中关联的照片、短视频或语音供本轮发送。",
                params_model=KbQaReadArgs,
                on_invoke_tool=on_kb_qa_read,
            ),
            FunctionTool(
                name="generate_live_media",
                description="调用外部生图/生视频模型实时创作全新特定画面的照片或短视频（普通索要日常照片/视频请优先用 kb_qa_read）。",
                params_model=GenerateLiveMediaArgs,
                on_invoke_tool=on_generate_live_media,
            ),
        )

        companion_agent = self._build_companion_agent(
            persona=persona,
            clock_str=clock_str,
            today_str=today_str,
            hotword_block="\n".join(hotword_lines),
            tools=tools,
            compact_threshold=compact_threshold,
        )

        user_turn_content = clean_input
        if uploaded_asset is not None:
            user_turn_content = (
                f"{clean_input}\n[附带媒体附件: media_id={uploaded_asset['id']}, "
                f"type={uploaded_asset['media_type']}, title={uploaded_asset['title']}]"
            )

        tool_ctx = ToolRunContext(
            workspace_root=str(self.wiki.root),
            single_agent_invoker=self._make_compaction_invoker(
                root_run_id=root_run_id,
                bound_model=bound,
                model_alias=spec.alias,
            ),
        )

        try:
            core_result = await asyncio.to_thread(
                AgentRunner.run,
                agent=companion_agent,
                original_input={"role": "user", "content": user_turn_content},
                conversation_context=session["conversation_context"],
                previous_context_usage=session["context_usage"],
                model=bound,
                run_hooks=RunHooks(),
                run_id=root_run_id,
                max_turns=6,
                max_output_tokens=800,
                tool_context=tool_ctx,
                run_item_journal=self.obs.journal(root_run_id),
                run_observer=self.obs,
            )
        except Exception as exc:
            self.obs.write_meta(
                root_run_id,
                status="failed",
                error_message=str(exc)[:400],
                wiki_mutations=wiki_mutations,
                warnings=pre_warnings,
            )
            raise

        # Persist Layer-1 full Session conversation_context & usage (never hard-truncating!)
        self.db.save_session_state(
            conversation_context=core_result.conversation_context,
            context_usage=core_result.context_usage,
            last_run_id=root_run_id,
        )

        draft_reply = str(core_result.final_output or "").strip() or "唔，刚刚走神了一下，再跟我说一遍好不好～"
        selectable_media = list(verified_media_pool.values())

        # ---------------- Child SingleAgent: Bubble Expression + Strict Verified Media Gate ----------------
        delivery = await asyncio.to_thread(
            self._run_expression_child,
            root_run_id=root_run_id,
            bound_model=bound,
            model_alias=spec.alias,
            persona=persona,
            user_text=clean_input,
            draft_reply=draft_reply,
            selectable_media=selectable_media,
        )

        bubbles = list(delivery.bubbles)
        # Strict programmatic verification: only media_ids in verified_media_pool are allowed!
        chosen_media: dict[str, Any] | None = None
        for b in bubbles:
            mid = (b.media_id or "").strip()
            if mid and mid in verified_media_pool and chosen_media is None:
                chosen_media = verified_media_pool[mid]
                b.media_id = mid
            else:
                b.media_id = ""

        # If CompanionAgent explicitly called kb_qa_read / generate_live_media for an explicit media request
        # and unlocked a verified media item, ensure it's attached if expression omitted media_id
        if chosen_media is None and selectable_media and explicit_media_req in {"photo", "video"}:
            matching_typed = [m for m in selectable_media if m["media_type"] == explicit_media_req]
            if matching_typed:
                chosen_media = matching_typed[0]
                bubbles[-1].media_id = chosen_media["id"]

        receive_mode = persona.get("receive_mode", "both")
        warnings: list[dict[str, str]] = list(pre_warnings)
        saved_assistant_messages: list[dict[str, Any]] = []

        media_trigger = "none"
        if chosen_media is not None:
            origin_tag = str(chosen_media.get("from") or "")
            if origin_tag.startswith("wiki:"):
                media_trigger = "wiki_link_recall"
            elif origin_tag == "live_generated":
                media_trigger = "live_generated"
            elif explicit_media_req != "none":
                media_trigger = "kb_qa_explicit"
            else:
                media_trigger = "kb_qa_hotword"

        for idx, bubble in enumerate(bubbles):
            clean_bubble_text = _strip_markdown_noise(bubble.text) or bubble.text.strip()
            attach_id = bubble.media_id
            audio_url = ""
            # If the unlocked QA Meta itself is an audio clip, use it directly; otherwise synthesize TTS
            if attach_id and chosen_media and chosen_media["media_type"] == "audio":
                audio_url = chosen_media["url"]
                attach_id = ""
            elif receive_mode in {"voice", "both"} and clean_bubble_text:
                try:
                    tts_res = await synthesize_speech(
                        text=clean_bubble_text,
                        emotion=bubble.emotion,
                        tts_cfg=settings["tts"],
                        audio_dir=self.audio_dir,
                    )
                    audio_url = tts_res["audio_url"]
                except (VoiceServiceNotConfiguredError, VoiceServiceInvocationError) as exc:
                    if not any(w["service"] == "tts" for w in warnings):
                        warnings.append({"service": "tts", "message": str(exc)})

            msg_row = self.db.add_message(
                turn_id=root_run_id,
                role="assistant",
                content=clean_bubble_text,
                emotion=bubble.emotion,
                audio_url=audio_url,
                media_asset_id=attach_id,
                is_proactive=(media_trigger in {"kb_qa_hotword", "wiki_link_recall"} and bool(attach_id)),
                meta={
                    "bubble_index": idx,
                    "media_trigger": media_trigger if attach_id else "none",
                    "media_origin": chosen_media.get("from", "") if attach_id and chosen_media else "",
                },
            )
            saved_assistant_messages.append(msg_row)

        self.obs.write_meta(
            root_run_id,
            status="completed",
            media_trigger=media_trigger,
            selected_media_title=chosen_media["title"] if chosen_media else "",
            bubble_count=len(saved_assistant_messages),
            output_preview=" / ".join(m["content"] for m in saved_assistant_messages)[:220],
            wiki_mutations=wiki_mutations,
            warnings=warnings,
        )

        return {
            "turn_id": root_run_id,
            "user_message": user_msg,
            "assistant_messages": saved_assistant_messages,
            "wiki_nodes": self._enriched_wiki_nodes(),
            "memories": self._legacy_memories_projection(),
            "memory_changes": wiki_mutations,
            "hotword_routes": hotword_routes_meta,
            "warnings": warnings,
        }

    # ---------------- Manual Session Compaction (/compact) ----------------
    async def compact_session_now(self, settings: dict[str, dict[str, Any]]) -> dict[str, Any]:
        spec = build_model_spec(settings["llm"])
        bound = bind_model(spec)
        session = self.db.get_session_state()
        raw_ctx: tuple[PromptMessage, ...] = session["conversation_context"]
        dialogue = without_runtime_context(raw_ctx)

        if len(dialogue) < 2:
            # Allow compacting from UI messages if session context was empty
            ui_msgs = self.db.list_messages(limit=80)
            dialogue = tuple(
                {"role": m["role"], "content": m["content"]}
                for m in ui_msgs
                if m.get("content")
            )
        if len(dialogue) < 2:
            raise ValueError("当前会话至少需要 1 轮以上对话记录才能执行上下文压缩。")

        # Split strictly at a human user-message boundary (never mid-turn before a `tool` output!)
        human_indices = [
            idx
            for idx, m in enumerate(dialogue)
            if m.get("role") == "user" and not m.get("name")
        ]
        if len(human_indices) >= 2:
            split_at = human_indices[-1]
            to_summarize = dialogue[:split_at]
            recent_tail = dialogue[split_at:]
        else:
            to_summarize = dialogue
            recent_tail = ()

        prev_summary, delta_msgs = _split_previous_summary(to_summarize)
        if not delta_msgs:
            delta_msgs = to_summarize
            prev_summary = None

        compact_run_id = f"k{uuid4().hex[:14]}"
        self.obs.write_meta(
            compact_run_id,
            parent_run_id=None,
            session_id=session["session_id"],
            kind="compact",
            role_key="context_compactor",
            role_label="手动触发会话压缩 (/compact)",
            input_mode="system",
            user_input=f"[/compact] 压缩 {len(delta_msgs)} 条历史消息，保留最近 {len(recent_tail)} 条尾部",
            stage="session_compact",
            model_alias=spec.alias,
            status="running",
        )
        try:
            res = await asyncio.to_thread(
                AgentRunner.run_single,
                agent=create_companion_compactor(),
                original_input=render_compaction_input(delta_msgs, previous_summary=prev_summary),
                model=bound,
                run_hooks=RunHooks(),
                run_id=compact_run_id,
                max_output_tokens=1400,
                run_item_journal=self.obs.journal(compact_run_id),
                run_observer=self.obs,
            )
            summary_text = str(res.final_output or "").strip()
            persona = self.db.get_persona()
            _, today_str, clock_str = self._clock_context()
            dummy_agent = self._build_companion_agent(
                persona=persona,
                clock_str=clock_str,
                today_str=today_str,
                hotword_block="",
                tools=(),
                compact_threshold=resolve_compact_threshold(),
            )
            runtime_ctx_msg = AgentRunner.build_runtime_context_message(
                dummy_agent,
                ToolRunContext(workspace_root=str(self.wiki.root)),
            )
            compacted_view = create_compacted_message_view(
                summary=summary_text,
                runtime_context_message=runtime_ctx_msg,
                recent_messages=recent_tail,
            )
            self.db.save_session_state(
                conversation_context=compacted_view,
                context_usage=res.token_usage,
                last_run_id=compact_run_id,
                compaction_delta=1,
                last_summary=summary_text,
            )
            self.obs.write_meta(
                compact_run_id,
                status="completed",
                output_preview=summary_text.replace("\n", " ")[:200],
                bubble_count=0,
            )
            return self.db.session_public_snapshot(resolve_compact_threshold())
        except Exception as exc:
            self.obs.write_meta(compact_run_id, status="failed", error_message=str(exc)[:300])
            raise

    # ---------------- Cross-Day Due Wiki Event Proactive Follow-up ----------------
    async def check_and_generate_proactive_followup(
        self, settings: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        _, today_str, clock_str = self._clock_context()
        due_nodes = self.wiki.due_followup_nodes(today_str)
        if not due_nodes:
            return {"triggered": False, "assistant_messages": [], "warnings": []}

        try:
            spec = build_model_spec(settings["llm"])
        except LLMNotConfiguredError as exc:
            return {
                "triggered": False,
                "assistant_messages": [],
                "warnings": [{"service": "llm", "message": str(exc)}],
            }

        bound = bind_model(spec)
        persona = self.db.get_persona()
        due_summary = "\n".join(
            f"- 约定日期 {n['event_date']}（Wiki节点 {n['slug']}）：{n['title']} — {n['summary']}"
            for n in due_nodes
        )
        instructions = (
            f"你是用户的女友「{persona['name']}」（性格：{persona['personality']}；说话风格：{persona['speaking_style']}）。\n"
            f"当前时间是 {clock_str}（今日日期：{today_str}）。\n"
            "用户刚刚重新打开手机聊天框，你在个人 Wiki 记忆库的 `hot.md` 中发现之前记下的他的重要日程已经到了或刚刚过去：\n"
            f"{due_summary}\n"
            "请像真正惦记着他的女朋友一样，主动发 1~2 条简短自然的微信气泡关心这件事进展得怎么样（所有 `media_id` 填空字符串 `\"\"`）。"
        )
        proactive_agent = SingleAgent(
            name="proactive_followup",
            instructions=instructions,
            output_type=BubbleDeliveryOutput,
        )
        run_id = f"p{uuid4().hex[:14]}"
        self.obs.write_meta(
            run_id,
            parent_run_id=None,
            kind="proactive",
            role_key="proactive_followup",
            role_label="跨日到期日程主动关怀 (Proactive)",
            input_mode="system",
            user_input=f"[Wiki 到期日程关怀] {due_summary}",
            stage="proactive_care",
            model_alias=spec.alias,
            status="running",
        )
        try:
            res = await asyncio.to_thread(
                AgentRunner.run_single,
                agent=proactive_agent,
                original_input={"role": "user", "content": "请生成主动关心他的开场短消息气泡。"},
                model=bound,
                run_hooks=RunHooks(),
                run_id=run_id,
                max_output_tokens=450,
                run_item_journal=self.obs.journal(run_id),
                run_observer=self.obs,
            )
            bubbles = (
                res.final_output.bubbles
                if isinstance(res.final_output, BubbleDeliveryOutput) and res.final_output.bubbles
                else [ChatBubbleItem(text="对了，之前记着你那件重要的事，进展顺利吗？", emotion="caring")]
            )
        except Exception as exc:
            self.obs.write_meta(run_id, status="failed", error_message=str(exc)[:300])
            return {
                "triggered": False,
                "assistant_messages": [],
                "warnings": [{"service": "llm", "message": f"主动问候生成失败：{exc}"}],
            }

        self.wiki.mark_nodes_followed_up([n["slug"] for n in due_nodes], now_iso=self.db.now_iso())
        receive_mode = persona.get("receive_mode", "both")
        warnings: list[dict[str, str]] = []
        created_msgs: list[dict[str, Any]] = []
        session = self.db.get_session_state()
        updated_ctx = list(session["conversation_context"])

        for idx, b in enumerate(bubbles[:2]):
            clean_text = _strip_markdown_noise(b.text) or b.text.strip()
            audio_url = ""
            if receive_mode in {"voice", "both"} and clean_text:
                try:
                    tts_res = await synthesize_speech(
                        text=clean_text,
                        emotion=b.emotion,
                        tts_cfg=settings["tts"],
                        audio_dir=self.audio_dir,
                    )
                    audio_url = tts_res["audio_url"]
                except (VoiceServiceNotConfiguredError, VoiceServiceInvocationError) as exc:
                    if not any(w["service"] == "tts" for w in warnings):
                        warnings.append({"service": "tts", "message": str(exc)})

            msg_row = self.db.add_message(
                turn_id=run_id,
                role="assistant",
                content=clean_text,
                emotion=b.emotion,
                audio_url=audio_url,
                is_proactive=True,
                meta={"proactive_reason": "memory_followup", "bubble_index": idx},
            )
            created_msgs.append(msg_row)

        if created_msgs:
            joined_proactive = " ".join(m["content"] for m in created_msgs)
            updated_ctx.append({"role": "assistant", "content": joined_proactive})
            self.db.save_session_state(
                conversation_context=updated_ctx,
                context_usage=session["context_usage"],
                last_run_id=run_id,
            )

        self.obs.write_meta(
            run_id,
            status="completed",
            bubble_count=len(created_msgs),
            output_preview=" / ".join(m["content"] for m in created_msgs)[:200],
            warnings=warnings,
        )
        return {
            "triggered": True,
            "assistant_messages": created_msgs,
            "wiki_nodes": self._enriched_wiki_nodes(),
            "memories": self._legacy_memories_projection(),
            "warnings": warnings,
        }

    # ---------------- Projections for Frontend & Notebook Sheet ----------------
    def _enriched_wiki_nodes(self, query: str = "") -> list[dict[str, Any]]:
        nodes = self.wiki.list_nodes(query=query)
        out = []
        for n in nodes:
            media_items = self.db.get_media_assets_by_ids(n["media_links"])
            out.append({**n, "media_items": media_items})
        return out

    def _legacy_memories_projection(self, query: str = "") -> list[dict[str, Any]]:
        """Project Personal Wiki nodes into a clean card shape for Web's Little Notebook."""
        cat_map = {
            "preferences": "preference",
            "profile": "profile",
            "events": "schedule",
            "moments": "story",
        }
        out = []
        for n in self._enriched_wiki_nodes(query=query):
            out.append(
                {
                    "id": n["slug"],
                    "slug": n["slug"],
                    "title": n["title"],
                    "category": cat_map.get(n["category"], "profile"),
                    "wiki_category": n["category"],
                    "fact_key": n["slug"],
                    "content": n["summary"],
                    "body": n["content"],
                    "hotwords": n["hotwords"],
                    "media_links": n["media_links"],
                    "media_items": n["media_items"],
                    "superseded_value": n["superseded_summary"],
                    "event_date": n["event_date"],
                    "followed_up": n["followed_up"],
                    "source_quote": n["path"],
                    "created_at": n["created_at"],
                    "updated_at": n["updated_at"],
                }
            )
        return out
