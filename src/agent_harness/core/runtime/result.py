"""AgentRunner 的 typed 结果与 canonical RunItems 派生投影。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

from agent_harness.core.runtime.agent import SingleAgent, Agent
from agent_harness.core.runtime.items import (
    RunItem,
    AgentEndItem,
    ToolCallItem,
)
from agent_harness.llm import PromptMessage, TokenUsage


# 一段文字、一条完整的 user 消息（content 可以是多模态列表）、或续跑用的 run items
RunInput: TypeAlias = str | PromptMessage | tuple[RunItem, ...]


@dataclass(frozen=True, slots=True)
class SingleAgentResult:
    """一次 Runtime-owned SingleAgent invocation 的完整结果。"""

    invocation_id: str
    original_input: PromptMessage
    run_items: tuple[RunItem, ...]
    final_output: Any
    last_agent: SingleAgent
    token_usage: TokenUsage | None
    model_item_id: str


@dataclass(frozen=True, slots=True)
class RunResultFinalOutput:
    """Run 已产生最终输出。"""


@dataclass(frozen=True, slots=True)
class RunResultInterrupted:
    """Run 尚未结束，正在等待这些 tool call 的外部结果。"""

    tool_calls: tuple[ToolCallItem, ...]


RunResultType: TypeAlias = RunResultFinalOutput | RunResultInterrupted


@dataclass(frozen=True, slots=True)
class RunResult:
    original_input: RunInput
    run_items: tuple[RunItem, ...]
    final_output: Any | None
    last_agent: Agent
    token_usage: TokenUsage | None
    turns: int
    # Complete model-visible history, including tools, runtime reminders and images.
    # Only a compaction checkpoint may replace existing messages.
    conversation_context: tuple[PromptMessage, ...] = ()
    # Exact usage of the last completed model call; overwritten, not cumulative.
    context_usage: TokenUsage | None = None
    run_result_type: RunResultType = field(
        default_factory=RunResultFinalOutput
    )

    @property
    def input_items(self) -> tuple[RunItem, ...]:
        return tuple(
            item for item in self.run_items
            if item.origin == "input"
        )

    @property
    def generated_items(self) -> tuple[RunItem, ...]:
        return tuple(
            item for item in self.run_items
            if item.origin == "generated"
        )

    @property
    def next_run_items(self) -> tuple[RunItem, ...]:
        return tuple(
            item for item in self.run_items
            if not isinstance(item, AgentEndItem)
        )
