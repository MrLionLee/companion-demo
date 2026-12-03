"""Agent Runtime 的声明对象。

``tools`` 接受静态 ``FunctionTool`` 元组或同步 ``ToolResolver``。Runner 在
每个 model turn 前解析一次当前工具快照，再从同一快照投影 provider schema
并匹配真实调用。model 仍通过 ``AgentRunner.run()`` 注入，不藏进声明对象，
便于 deterministic fake 替换。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from agent_harness.core.runtime.function_tool import FunctionTool, ToolRunContext
from agent_harness.core.runtime.context_compaction import ContextCompactionConfig
from agent_harness.core.runtime.output_guardrail import OutputGuardrail
from agent_harness.core.runtime.tool_runner import (
    ToolRunnerCreator,
    default_tool_runner_creator,
)
from agent_harness.core.runtime.tool_use_behavior import ToolUseBehavior
from agent_harness.core.runtime.transfer import Transfer

if TYPE_CHECKING:
    from agent_harness.core.runtime.handoff import Handoff


ToolResolver: TypeAlias = Callable[
    [ToolRunContext],
    Sequence[FunctionTool[Any]],
]
AgentTools: TypeAlias = tuple[FunctionTool[Any], ...] | ToolResolver
ProjectMemoryContextResolver: TypeAlias = Callable[[ToolRunContext], str | None]
UserMemoryContextResolver: TypeAlias = Callable[[ToolRunContext], str | None]


@dataclass(frozen=True, slots=True)
class Agent:
    name: str
    instructions: str
    tools: AgentTools = ()
    tool_use_behavior: ToolUseBehavior = "run_llm_again"
    tool_runner_creator: ToolRunnerCreator = field(
        default=default_tool_runner_creator,
    )
    handoffs: tuple[Agent | Handoff, ...] = ()
    transfer: Transfer | None = None
    output_type: type[Any] | None = None
    # Some providers prioritize a structured final over native tool calls when
    # both tools and response_format are present. Runtime validation remains
    # active when this provider-side request hint is disabled.
    use_provider_response_format: bool = True
    output_guardrail: OutputGuardrail | None = None
    context_compaction_config: ContextCompactionConfig | None = None
    # Role declaration: resolve the project-memory block from run-local state.
    # The block is model input evidence, not a synthetic Tool call or RunItem.
    project_memory_context_resolver: ProjectMemoryContextResolver | None = None
    # Optional user memory is separate from the companion's bound Wiki.
    user_memory_context_resolver: UserMemoryContextResolver | None = None
    # Read once on entry to a model context and again after compaction.
    wiki_memory_context_resolver: Callable[[], str | None] | None = None

    def get_all_tools(
        self,
        context: ToolRunContext | None,
    ) -> tuple[FunctionTool[Any], ...]:
        """解析并校验当前 model turn 可见的 FunctionTool 快照。"""

        declared_tools = self.tools
        if callable(declared_tools):
            if context is None:
                raise ValueError(
                    "dynamic Agent.tools requires tool_context"
                )
            resolved_tools = tuple(declared_tools(context))
        else:
            resolved_tools = tuple(declared_tools)

        if any(
            not isinstance(tool, FunctionTool)
            for tool in resolved_tools
        ):
            raise ValueError(
                "Agent.tools must resolve to FunctionTool values"
            )
        return resolved_tools

    def get_project_memory_context(
        self,
        context: ToolRunContext | None,
    ) -> str | None:
        resolver = self.project_memory_context_resolver
        if resolver is None:
            return None
        if context is None:
            raise ValueError(
                "project-memory-enabled AgentRunner requires tool_context"
            )
        if not context.project_memory_enabled:
            return None
        value = resolver(context)
        if value is None:
            return None
        if not value.strip():
            raise ValueError("project memory context must be non-empty")
        return value

    def get_user_memory_context(
        self,
        context: ToolRunContext | None,
    ) -> str | None:
        resolver = self.user_memory_context_resolver
        if resolver is None:
            return None
        if context is None:
            raise ValueError(
                "user-memory-enabled AgentRunner requires tool_context"
            )
        if not context.user_memory_enabled:
            return None
        value = resolver(context)
        if value is None:
            return None
        if not value.strip():
            raise ValueError("user memory context must be non-empty")
        return value


@dataclass(frozen=True, slots=True)
class SingleAgent(Agent):
    """严格一次 Model Step 的 Agent 声明。

    它复用 Agent 的身份、Prompt、structured output 与 Runtime 观测合同，
    但不允许 Tool、Handoff、Transfer、业务 Context resolver 或二次压缩；
    output guardrail 只能接受或拒绝，不能要求 RunAgain。调用方必须使用
    ``AgentRunner.run_single()``，不能把它放入普通多 Step Agent loop。
    """

    def __post_init__(self) -> None:
        if callable(self.tools) or self.tools:
            raise ValueError("SingleAgent does not support tools")
        if self.handoffs:
            raise ValueError("SingleAgent does not support handoffs")
        if self.transfer is not None:
            raise ValueError("SingleAgent does not support transfer")
        if self.context_compaction_config is not None:
            raise ValueError(
                "SingleAgent does not support message compaction"
            )
        if self.project_memory_context_resolver is not None:
            raise ValueError(
                "SingleAgent does not support project memory context"
            )
        if self.user_memory_context_resolver is not None:
            raise ValueError(
                "SingleAgent does not support user memory context"
            )
        if self.wiki_memory_context_resolver is not None:
            raise ValueError("SingleAgent does not support Wiki memory context")
