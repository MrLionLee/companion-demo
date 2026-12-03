"""把一个 Agent 包装成 provider 可调用的 FunctionTool。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from agent_harness.core.runtime.agent import Agent
from agent_harness.core.runtime.function_tool import (
    FunctionTool,
    ToolResult,
    ToolRunContext,
)
from agent_harness.core.runtime.result import RunResult


class AgentToolArguments(BaseModel):
    """Task 7a 的最小 agent-as-tool 输入合同。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    input: str = Field(
        min_length=1,
        description="交给子 Agent 的任务或问题",
    )


AgentOutputExtractor: TypeAlias = Callable[[RunResult], Any]


def agent_as_tool(
    agent: Agent,
    *,
    tool_name: str,
    tool_description: str,
    max_turns: int | None,
    output_extractor: AgentOutputExtractor | None = None,
) -> FunctionTool[AgentToolArguments]:
    """创建一个启动独立 child Run、完成后返回 parent 的 FunctionTool。"""

    if max_turns is not None and max_turns < 1:
        raise ValueError("agent_as_tool max_turns must be at least 1")

    def invoke_agent(
        context: ToolRunContext,
        arguments: AgentToolArguments,
    ) -> Any:
        invoker = context.agent_tool_invoker
        if invoker is None:
            raise RuntimeError(
                "agent-as-tool requires ToolRunContext.agent_tool_invoker"
            )
        parent_item_id = context.tool_call_item_id
        if parent_item_id is None:
            raise RuntimeError(
                "agent-as-tool requires the current tool call item id"
            )
        if context.agent_tool_depth >= context.max_agent_tool_depth:
            return ToolResult(
                output="agent-as-tool 递归过深,已拒绝",
                is_error=True,
                error_type="agent_tool_depth_error",
            )

        result = invoker(
            agent=agent,
            original_input=arguments.input,
            parent_item_id=parent_item_id,
            max_turns=max_turns,
            tool_context=context.for_nested_agent(),
        )
        if not isinstance(result, RunResult):
            raise TypeError("AgentToolInvoker must return RunResult")
        if output_extractor is not None:
            return output_extractor(result)
        return result.final_output

    return FunctionTool(
        name=tool_name,
        description=tool_description,
        params_model=AgentToolArguments,
        on_invoke_tool=invoke_agent,
    )


__all__ = [
    "AgentOutputExtractor",
    "AgentToolArguments",
    "agent_as_tool",
]
