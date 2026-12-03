"""FunctionTool 执行前检查与可替换拦截边界。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

from agent_harness.core.runtime.function_tool import (
    FunctionTool,
    ToolResult,
    ToolRunContext,
)
from agent_harness.llm import ModelToolCall


@dataclass(slots=True)
class ToolRunFunction:
    """一次 provider tool call 与其 FunctionTool，以及可选拦截结果。"""

    tool_call: ModelToolCall
    function_tool: FunctionTool[Any]
    intercepted_result: ToolResult | None = None


class ToolRunner:
    """默认不拦截；产品 runner 可在真实副作用前写入 intercepted_result。"""

    def check(
        self,
        tool_calls: tuple[ToolRunFunction, ...],
    ) -> tuple[ToolRunFunction, ...]:
        return tool_calls


ToolRunnerCreator: TypeAlias = Callable[[ToolRunContext], ToolRunner]


def default_tool_runner_creator(
    context: ToolRunContext,
) -> ToolRunner:
    del context
    return ToolRunner()
