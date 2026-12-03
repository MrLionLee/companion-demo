"""Runner step 的边界状态、转换结果与下一状态。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

from agent_harness.core.runtime.items import RunItem, ToolCallItem
from agent_harness.core.runtime.agent import Agent
from agent_harness.llm import (
    JsonSchemaResponseFormat,
    ModelResponse,
    PromptMessage,
    TokenUsage,
    ToolSchema,
)


@dataclass(frozen=True, slots=True)
class NextStepFinalOutput:
    output: Any


@dataclass(frozen=True, slots=True)
class NextStepRunAgain:
    """当前 step 已完成，但需要把新增消息交给同一 Agent 再跑一轮。"""


@dataclass(frozen=True, slots=True)
class NextStepInterrupted:
    """当前 step 已暂停，等待外部补齐这些 tool call 的结果。"""

    tool_calls: tuple[ToolCallItem, ...]


@dataclass(frozen=True, slots=True)
class NextStepHandoff:
    """模型已选择交接，下一轮改由 ``new_agent`` 执行。"""

    new_agent: Agent


@dataclass(frozen=True, slots=True)
class NextStepTransfer:
    """Source Agent 已结束，下一轮改由 ``new_agent`` 执行。"""

    new_agent: Agent


NextStep: TypeAlias = (
    NextStepFinalOutput
    | NextStepRunAgain
    | NextStepInterrupted
    | NextStepHandoff
    | NextStepTransfer
)


@dataclass(frozen=True, slots=True)
class RunnerStepState:
    """一次 Runner step 执行前或执行后的不可变边界状态。"""

    system: PromptMessage
    messages: tuple[PromptMessage, ...]
    tools: tuple[ToolSchema, ...]
    max_output_tokens: int | None
    run_items: tuple[RunItem, ...]
    response_format: JsonSchemaResponseFormat | None = None
    delta_run_items: tuple[RunItem, ...] = ()
    # 正常控制流显式携带上一 Model Step 的 usage，供本 Step preflight
    # 判断是否 compact。Run 累计 usage 只保留在 AgentRunner/RunResult。
    previous_step_usage: TokenUsage | None = None


@dataclass(frozen=True, slots=True)
class RunnerStepResult:
    """从 ``input_state`` 到 ``output_state`` 的一次完整转换记录。"""

    input_state: RunnerStepState
    model_response: ModelResponse
    new_items: tuple[RunItem, ...]
    output_state: RunnerStepState
    next_step: NextStep
    token_usage: TokenUsage | None = None
