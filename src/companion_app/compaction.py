"""Layer 1: Ultra-long Session Context Compaction Role & `/compact` Service.

Uses `agent_harness`'s native `ContextCompactionConfig`, `without_runtime_context`,
`render_compaction_input`, and `create_compacted_message_view`.
"""

from __future__ import annotations

import os
from typing import Any

from agent_harness.core.runtime.agent import Agent, SingleAgent
from agent_harness.core.runtime.context_compaction import (
    CONTEXT_SUMMARY_NAME,
    ContextCompactionConfig,
    MessageSummaryRequest,
    MessageSummaryResult,
    render_compaction_input,
)
from agent_harness.core.runtime.errors import ModelBehaviorError
from agent_harness.core.runtime.output_guardrail import (
    GuardrailFunctionOutput,
    OutputGuardrail,
)
from agent_harness.llm import PromptMessage

SUMMARY_PREFIX = "[早先对话摘要]\n"
DEFAULT_COMPACT_THRESHOLD = 24_000

REQUIRED_COMPACTION_HEADINGS = (
    "## 近期话题与情绪氛围",
    "## 已确认的重要事实与偏好",
    "## 约定与待跟进事项",
    "## 共同回忆与分享过的画面",
    "## 当前对话自然延续点",
)

COMPANION_COMPACTOR_INSTRUCTIONS = """\
你是超长陪伴对话的上下文压缩角色（context_compactor），不调用任何工具。
你将收到一段 `<DialogueHistory>...</DialogueHistory>` 历史对话记录（可能还附带旧的 `<previous-summary>`）。
请将早先对话高保真浓缩为结构化恢复摘要，供女友角色在后续长对话中无缝承接语气、事实与共同回忆。

严格要求：
1. 只依据对话中的真实内容提炼，绝不编造未发生过的约定或照片。
2. 必须严格按顺序输出以下五个二级标题（不要输出代码块包裹或任何开场白）：
## 近期话题与情绪氛围
## 已确认的重要事实与偏好
## 约定与待跟进事项
## 共同回忆与分享过的画面
## 当前对话自然延续点
"""


def resolve_compact_threshold() -> int:
    raw = os.environ.get("COMPANION_COMPACT_THRESHOLD", "").strip()
    if raw.isdigit() and int(raw) >= 200:
        return int(raw)
    return DEFAULT_COMPACT_THRESHOLD


def _split_previous_summary(
    messages: tuple[PromptMessage, ...],
) -> tuple[str | None, tuple[PromptMessage, ...]]:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") == "user" and msg.get("name") == CONTEXT_SUMMARY_NAME:
            content = str(msg.get("content") or "")
            if content.startswith(SUMMARY_PREFIX):
                return content[len(SUMMARY_PREFIX) :].strip(), messages[idx + 1 :]
    return None, messages


def _validate_compactor_shape(agent: Agent, candidate: Any) -> GuardrailFunctionOutput:
    del agent
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("压缩摘要不能为空")
    missing = [h for h in REQUIRED_COMPACTION_HEADINGS if h not in candidate]
    if missing:
        raise ValueError("压缩摘要缺少必需章节：" + "、".join(missing))
    return GuardrailFunctionOutput(final_output=candidate.strip())


def create_companion_compactor() -> SingleAgent:
    return SingleAgent(
        name="context_compactor",
        instructions=COMPANION_COMPACTOR_INSTRUCTIONS,
        tools=(),
        output_guardrail=OutputGuardrail(
            guardrail_function=_validate_compactor_shape,
            name="companion_compactor_shape",
        ),
    )


def summarize_companion_history(request: MessageSummaryRequest) -> MessageSummaryResult:
    invoker = request.tool_context.single_agent_invoker
    if invoker is None:
        raise RuntimeError("Context compaction requires ToolRunContext.single_agent_invoker")
    prev_summary, delta_msgs = _split_previous_summary(request.messages)
    if not delta_msgs and prev_summary:
        # Already compacted with no new delta
        delta_msgs = request.messages
        prev_summary = None
    prompt_msg = render_compaction_input(delta_msgs, previous_summary=prev_summary)
    result = invoker(
        agent=create_companion_compactor(),
        original_input=prompt_msg,
        owner_step=request.owner_step,
        max_output_tokens=1400,
    )
    summary = str(result.final_output or "").strip()
    if not summary:
        raise ModelBehaviorError("context_compactor returned empty summary")
    return MessageSummaryResult(
        summary=summary,
        invocation_id=result.invocation_id,
        model_item_id=result.model_item_id,
        token_usage=result.token_usage,
    )


def build_companion_compaction_config(threshold: int | None = None) -> ContextCompactionConfig:
    effective = threshold if threshold is not None else resolve_compact_threshold()
    return ContextCompactionConfig(
        compress_token_threshold=effective,
        summarize=summarize_companion_history,
        async_enabled=False,
        keep_recent_turns=2,
    )
