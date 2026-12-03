"""FunctionTool 的声明、严格参数校验与真实调用合同。"""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from agent_harness.core.runtime.capability import CapabilityCatalog
from agent_harness.core.runtime.errors import ToolArgumentsError
from agent_harness.core.runtime.schema import ensure_strict_json_schema
from agent_harness.llm import PromptMessage, ToolSchema

if TYPE_CHECKING:
    # 保留用户级记忆开关字段形状，便于上层宿主按需扩展，默认关闭。
    UserWikiSyncResult = Any
    from agent_harness.core.runtime.agent import SingleAgent, Agent
    from agent_harness.core.runtime.result import RunResult, SingleAgentResult


ToolArgumentsT = TypeVar("ToolArgumentsT", bound=BaseModel)


class AgentToolInvoker(Protocol):
    """由调用方注入的 nested AgentRunner 执行端口。"""

    def __call__(
        self,
        *,
        agent: Agent,
        original_input: str,
        parent_item_id: str,
        max_turns: int | None,
        tool_context: ToolRunContext,
        max_output_tokens: int | None = None,
    ) -> RunResult: ...


class SingleAgentInvoker(Protocol):
    """Runtime lifecycle one-shot Agent 的执行端口，不建立 Tool parent。"""

    def __call__(
        self,
        *,
        agent: SingleAgent,
        original_input: PromptMessage,
        owner_step: int,
        max_output_tokens: int | None = None,
    ) -> SingleAgentResult: ...


def _format_validation_error(error: ValidationError) -> str:
    details: list[str] = []
    for item in error.errors(
        include_url=False,
        include_context=False,
        include_input=False,
    ):
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        details.append(f"{location}: {item['msg']}")
    return "; ".join(details)


@dataclass(frozen=True, slots=True)
class ToolRunContext:
    """不暴露给模型、只由 Runtime 注入给 executor 的 run-local 上下文。"""

    workspace_root: str
    user_id: str | None = None
    # Project memory is a per-public-Run product policy.  When disabled, the
    # Runtime neither injects its catalog nor exposes its write/forget tools.
    project_memory_enabled: bool = True
    project_memory_write_allowed: bool = True
    # Public server 在 AgentRunner 前完成 canonical -> Session overlay；
    # Agent/Tool 只能消费这份当次同步结果，不能自行写 canonical Wiki。
    user_memory_enabled: bool = True
    user_memory_sync: UserWikiSyncResult | None = None
    plugin_state: dict[str, Any] | None = None
    # 仅在压缩时读取已落盘的 Runtime 来源，兼容旧的无 name 提醒；普通步骤不扫描历史 journal。
    runtime_context_history_resolver: Callable[[], tuple[PromptMessage, ...]] | None = None
    agent_tool_invoker: AgentToolInvoker | None = None
    single_agent_invoker: SingleAgentInvoker | None = None
    tool_call_item_id: str | None = None
    agent_tool_depth: int = 0
    max_agent_tool_depth: int = 3

    def __post_init__(self) -> None:
        if self.agent_tool_depth < 0:
            raise ValueError("agent_tool_depth must be non-negative")
        if self.max_agent_tool_depth < 1:
            raise ValueError("max_agent_tool_depth must be at least 1")
        if self.agent_tool_depth > self.max_agent_tool_depth:
            raise ValueError(
                "agent_tool_depth cannot exceed max_agent_tool_depth"
            )

    def for_nested_agent(self) -> ToolRunContext:
        """派生独立 child context，同时保留共享 workspace 与执行端口。"""

        if self.agent_tool_depth >= self.max_agent_tool_depth:
            raise ValueError("agent-as-tool depth limit reached")
        return replace(
            self,
            tool_call_item_id=None,
            agent_tool_depth=self.agent_tool_depth + 1,
        )


@dataclass(frozen=True, slots=True)
class ToolResult:
    """FunctionTool 的 provider-neutral 执行结果。"""

    output: Any
    is_error: bool = False
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class ToolInterrupted:
    """声明 FunctionTool 必须等待外部交互结果，Runner 不得执行它。"""


@dataclass(frozen=True, slots=True)
class ToolApprovalRequired:
    """声明 FunctionTool 执行前必须获得外部批准（工具审批门）。

    与 ToolInterrupted 的区别：批准后仍由 Runner 自己执行并照常记账；
    拒绝则写入一条错误结果回灌模型。外部永远不代替 Runner 产生工具结果。
    """


@dataclass(frozen=True, slots=True)
class FunctionTool(Generic[ToolArgumentsT]):
    """一份 Python 声明同时驱动 provider schema、validation 与 invoke。"""

    name: str
    description: str
    params_model: type[ToolArgumentsT]
    on_invoke_tool: Callable[
        [ToolRunContext, ToolArgumentsT],
        Any | ToolResult,
    ]
    sequence_priority: int | None = None
    tool_mode: ToolInterrupted | ToolApprovalRequired | None = None
    capability_catalog: CapabilityCatalog = field(
        default_factory=CapabilityCatalog,
    )

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("FunctionTool.name must be non-empty")
        if self.params_model.model_config.get("extra") != "forbid":
            raise ValueError(
                "FunctionTool.params_model must set extra='forbid'"
            )
        if self.sequence_priority is not None and not (
            1 <= self.sequence_priority <= 100
        ):
            raise ValueError(
                "FunctionTool.sequence_priority must be between 1 and 100"
            )

    def tool_schema(self) -> ToolSchema:
        parameters = deepcopy(self.params_model.model_json_schema())
        ensure_strict_json_schema(parameters)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def validate_arguments(self, raw_arguments: str) -> ToolArgumentsT:
        try:
            payload = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as exc:
            raise ToolArgumentsError(
                f"tool {self.name!r} arguments are not valid JSON: {exc.msg}",
                error_type="json_parse_error",
            ) from exc

        try:
            return self.params_model.model_validate(payload, strict=True)
        except ValidationError as exc:
            expected_fields = sorted(self.params_model.model_fields)
            received_fields = (
                sorted(str(key) for key in payload)
                if isinstance(payload, dict)
                else [f"<{type(payload).__name__}>"]
            )
            raise ToolArgumentsError(
                f"tool {self.name!r} arguments failed runtime validation: "
                f"{_format_validation_error(exc)}; expected fields: "
                f"{expected_fields}; received fields: {received_fields}. "
                "Reissue the call using only this tool's advertised schema; "
                "do not reuse fields from another tool.",
                error_type="validation_error",
            ) from exc

    def invoke(
        self,
        context: ToolRunContext,
        raw_arguments: str,
    ) -> ToolResult:
        try:
            arguments = self.validate_arguments(raw_arguments)
        except ToolArgumentsError as exc:
            return ToolResult(
                output=str(exc),
                is_error=True,
                error_type=exc.error_type,
            )

        try:
            result = self.on_invoke_tool(context, arguments)
        except Exception as exc:  # noqa: BLE001 - 转成可回灌的工具错误
            return ToolResult(
                output=str(exc),
                is_error=True,
                error_type="tool_exception",
            )

        if isinstance(result, ToolResult):
            return result
        return ToolResult(output=result)
