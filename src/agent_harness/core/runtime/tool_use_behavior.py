"""Agent 如何消费 FunctionTool 结果的声明合同。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from agent_harness.core.runtime.function_tool import FunctionTool, ToolRunContext


@dataclass(frozen=True, slots=True)
class FunctionToolResult:
    """交给 tool_use_behavior 的 provider-neutral 工具执行事实。"""

    tool: FunctionTool[Any]
    output: Any
    arguments: str
    is_error: bool = False
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class ToolsToFinalOutputResult:
    is_final_output: bool = False
    final_output: Any | None = None


@dataclass(frozen=True, slots=True)
class StopAtTools:
    stop_at_tool_names: tuple[str, ...]


ToolsToFinalOutputFunction: TypeAlias = Callable[
    [ToolRunContext, tuple[FunctionToolResult, ...]],
    ToolsToFinalOutputResult,
]
ToolUseBehavior: TypeAlias = (
    Literal["run_llm_again", "stop_on_first_tool"]
    | StopAtTools
    | ToolsToFinalOutputFunction
)


NOT_FINAL_OUTPUT = ToolsToFinalOutputResult()
