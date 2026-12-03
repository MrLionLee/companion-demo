"""Canonical RunItem 事实与唯一创建入口。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from agent_harness.core.runtime.agent import Agent
from agent_harness.core.runtime.capability import (
    CapabilityCatalog,
    render_runtime_context_reminder,
)
from agent_harness.llm import ModelToolCall, PromptMessage, TokenUsage, ToolSchema


RunItemOrigin: TypeAlias = Literal["input", "generated", "lifecycle"]
AgentInvocationKind: TypeAlias = Literal["standard", "runtime_preflight"]
RuntimeInputReason: TypeAlias = Literal[
    "initial",
    "context_reminder",
    "context_compaction",
    "output_guardrail",
    "transfer",
    "external_event",
]
ContextInjectionReason: TypeAlias = Literal[
    "cold_context",
    "post_compact",
    "catalog_refresh",
    "step_snapshot",
]


@dataclass(frozen=True, slots=True)
class RunItemBase:
    item_id: str
    agent_id: str
    agent_name: str
    origin: RunItemOrigin


@dataclass(frozen=True, slots=True)
class AgentStartItem(RunItemBase):
    agent: Agent
    raw_message: PromptMessage
    # 跨 public Run 的对话只作为本次 activation 的 provider context。
    # 它不是本 Run 再次发生的 UserInput / ModelGeneration 事件。
    context_messages: tuple[PromptMessage, ...] = ()
    # 与 context_messages 绑定的上一笔单次 Model call usage。它只为本次
    # activation 的第一个 pre-model preview 服务，不属于 Run 累计计费。
    context_usage: TokenUsage | None = None
    previous_id: str | None = None
    invocation_kind: AgentInvocationKind = "standard"
    owner_run_id: str | None = None
    owner_step: int | None = None
    type: Literal["agent_start_item"] = field(
        default="agent_start_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class UserInputItem(RunItemBase):
    raw_message: PromptMessage
    input_id: str | None = None  # 可选宿主提交标识，用于落盘后回执/恢复去重；不进入模型消息。
    type: Literal["user_input_item"] = field(
        default="user_input_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class RuntimeInputItem(RunItemBase):
    """Runtime 生成的输入或完整 pre-model context checkpoint。

    ``system/messages/tool_schemas`` 非空时，这个 Item 是下一次 LLM 调用的
    完整输入真相；``raw_message`` 是其中 Runtime 生成的 user-role message。
    其他 reason 仍可只承载一条 Runtime instruction，并在下一个 checkpoint
    中进入完整 messages。
    """

    raw_message: PromptMessage
    reason: RuntimeInputReason
    # context_reminder 的 raw message 是 provider 真正消费的 canonical
    # 动态上下文；以下字段只提供同源 typed projection，其他 reason 留空。
    capability_catalog: CapabilityCatalog | None = None
    capability_context: str | None = None
    project_memory_context: str | None = None
    user_memory_context: str | None = None
    wiki_memory_context: str | None = None
    injection_reason: ContextInjectionReason | None = None
    system: PromptMessage | None = None
    messages: tuple[PromptMessage, ...] | None = None
    tool_schemas: tuple[ToolSchema, ...] | None = None
    usage_source_model_item_id: str | None = None
    compactor_invocation_id: str | None = None
    summary_item_id: str | None = None
    compacted_message_count: int | None = None
    retained_message_count: int | None = None
    compaction_mode: Literal["within_run", "within_one_turn"] | None = None
    compaction_trigger: Literal["request_preflight"] | None = None
    type: Literal["runtime_input_item"] = field(
        default="runtime_input_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ModelGenerationItem(RunItemBase):
    raw_message: PromptMessage
    runtime_context_item_id: str
    finish_reason: str
    token_usage: TokenUsage | None = None
    type: Literal["model_generation_item"] = field(
        default="model_generation_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ToolCallItem(RunItemBase):
    raw_item: ModelToolCall
    requires_interaction: bool = False
    type: Literal["tool_call_item"] = field(
        default="tool_call_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ToolCallOutput:
    call_id: str
    name: str
    arguments: str
    output: Any
    is_error: bool = False
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCallOutputItem(RunItemBase):
    raw_item: ToolCallOutput
    raw_message: PromptMessage
    type: Literal["tool_call_output_item"] = field(
        default="tool_call_output_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class HandoffCallItem(RunItemBase):
    raw_item: ModelToolCall
    type: Literal["handoff_call_item"] = field(
        default="handoff_call_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class HandoffOutputItem(RunItemBase):
    target_agent_name: str
    target_agent: Agent | None
    raw_item: ToolCallOutput
    raw_message: PromptMessage
    type: Literal["handoff_output_item"] = field(
        default="handoff_output_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class HandoffInputItem(RunItemBase):
    raw_message: tuple[PromptMessage, ...]
    type: Literal["handoff_input_item"] = field(
        default="handoff_input_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class AgentEndItem(RunItemBase):
    end_type: Literal["final_output", "handoff", "transfer"] = (
        "final_output"
    )
    output: Any = None
    type: Literal["agent_end_item"] = field(
        default="agent_end_item",
        init=False,
    )


@dataclass(frozen=True, slots=True)
class FlowTransferItem(RunItemBase):
    target_agent: Agent
    source_output: Any
    type: Literal["flow_transfer_item"] = field(
        default="flow_transfer_item",
        init=False,
    )


RunItem: TypeAlias = (
    AgentStartItem
    | UserInputItem
    | RuntimeInputItem
    | ModelGenerationItem
    | ToolCallItem
    | ToolCallOutputItem
    | HandoffCallItem
    | HandoffOutputItem
    | HandoffInputItem
    | FlowTransferItem
    | AgentEndItem
)


@dataclass(slots=True)
class _RunItemCreator:
    """Runner 内部工厂：为一个 run 产生 canonical Item 与稳定 ID。"""

    run_id: str
    _next_index: int = field(default=0, init=False, repr=False)
    _active_agent_ids: dict[int, str] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @classmethod
    def from_run_items(
        cls,
        *,
        run_id: str,
        run_items: tuple[RunItem, ...],
        current_agent: Agent,
    ) -> _RunItemCreator:
        """从已完成的 canonical history 恢复 item 序号与当前 activation。"""

        validate_run_item_sequence(run_id=run_id, run_items=run_items)
        latest_start = next(
            (
                item
                for item in reversed(run_items)
                if isinstance(item, AgentStartItem)
            ),
            None,
        )
        if latest_start is None:
            raise ValueError("run_items must contain an AgentStart item")
        if latest_start.agent_name != current_agent.name:
            raise ValueError(
                "resume agent must match the latest activation: "
                f"expected {latest_start.agent_name!r}, "
                f"got {current_agent.name!r}"
            )

        creator = cls(run_id=run_id)
        creator._next_index = len(run_items)
        for item in run_items:
            if isinstance(item, AgentStartItem):
                creator._active_agent_ids[id(item.agent)] = item.agent_id
        creator._active_agent_ids[id(current_agent)] = latest_start.agent_id
        return creator

    def _next_item_id(self) -> str:
        item_id = f"{self.run_id}.{self._next_index}"
        self._next_index += 1
        return item_id

    def _active_agent_id(self, agent: Agent) -> str:
        try:
            return self._active_agent_ids[id(agent)]
        except KeyError as exc:
            raise RuntimeError(
                f"agent {agent.name!r} must start before creating run items"
            ) from exc

    def create_agent_start(
        self,
        agent: Agent,
        *,
        context_messages: tuple[PromptMessage, ...] = (),
        context_usage: TokenUsage | None = None,
        previous_id: str | None = None,
        invocation_kind: AgentInvocationKind = "standard",
        owner_run_id: str | None = None,
        owner_step: int | None = None,
    ) -> AgentStartItem:
        if any(
            message.get("role") not in {"user", "assistant", "tool"}
            for message in context_messages
        ):
            raise ValueError(
                "AgentStart context_messages only supports user/assistant/tool"
            )
        if context_usage is not None and not context_messages:
            raise ValueError(
                "AgentStart context_usage requires context_messages"
            )
        if invocation_kind == "runtime_preflight":
            if previous_id is not None:
                raise ValueError(
                    "runtime_preflight invocation must not use previous_id"
                )
            if not owner_run_id:
                raise ValueError(
                    "runtime_preflight invocation requires owner_run_id"
                )
            if owner_run_id == self.run_id:
                raise ValueError(
                    "runtime_preflight invocation must differ from owner run"
                )
            if (
                isinstance(owner_step, bool)
                or not isinstance(owner_step, int)
                or owner_step < 1
            ):
                raise ValueError(
                    "runtime_preflight invocation requires owner_step >= 1"
                )
        elif owner_run_id is not None or owner_step is not None:
            raise ValueError(
                "standard invocation must not declare runtime owner fields"
            )
        item_id = self._next_item_id()
        self._active_agent_ids[id(agent)] = item_id
        return AgentStartItem(
            item_id=item_id,
            agent_id=item_id,
            agent_name=agent.name,
            origin="lifecycle",
            agent=agent,
            raw_message={
                "role": "system",
                "content": agent.instructions,
            },
            context_messages=deepcopy(context_messages),
            context_usage=context_usage,
            previous_id=previous_id,
            invocation_kind=invocation_kind,
            owner_run_id=owner_run_id,
            owner_step=owner_step,
        )

    def create_user_input(
        self,
        agent: Agent,
        message: PromptMessage,
        input_id: str | None = None,
    ) -> UserInputItem:
        return UserInputItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="input",
            raw_message=deepcopy(message),
            input_id=input_id,
        )

    def create_runtime_input(
        self,
        agent: Agent,
        message: PromptMessage,
        *,
        reason: RuntimeInputReason,
        capability_catalog: CapabilityCatalog | None = None,
        capability_context: str | None = None,
        project_memory_context: str | None = None,
        user_memory_context: str | None = None,
        wiki_memory_context: str | None = None,
        injection_reason: ContextInjectionReason | None = None,
        system: PromptMessage | None = None,
        messages: tuple[PromptMessage, ...] | None = None,
        tool_schemas: tuple[ToolSchema, ...] | None = None,
        usage_source_model_item_id: str | None = None,
        compactor_invocation_id: str | None = None,
        summary_item_id: str | None = None,
        compacted_message_count: int | None = None,
        retained_message_count: int | None = None,
        compaction_mode: Literal["within_run", "within_one_turn"] | None = None,
        compaction_trigger: Literal["request_preflight"] | None = None,
    ) -> RuntimeInputItem:
        if message.get("role") != "user":
            raise ValueError("RuntimeInput raw_message role must be 'user'")
        context_values = (
            capability_catalog,
            capability_context,
            project_memory_context,
            user_memory_context,
            wiki_memory_context,
        )
        if reason == "context_reminder":
            if capability_catalog is None or capability_context is None:
                raise ValueError(
                    "context_reminder requires capability catalog and context"
                )
            expected_content = render_runtime_context_reminder(
                capability_context, project_memory_context, user_memory_context, wiki_memory_context,
            )
            if message.get("content") != expected_content:
                raise ValueError(
                    "context_reminder raw_message must match its typed blocks"
                )
            if injection_reason is None:
                injection_reason = "cold_context"
        elif injection_reason is not None:
            raise ValueError(
                "only context_reminder may declare an injection reason"
            )
        elif any(value is not None for value in context_values):
            raise ValueError(
                "only context_reminder may carry dynamic context snapshots"
            )
        exact_context_values = (system, messages, tool_schemas)
        if any(value is not None for value in exact_context_values):
            if any(value is None for value in exact_context_values):
                raise ValueError(
                    "complete Runtime Context requires system, messages, and tool_schemas"
                )
            assert system is not None
            assert messages is not None
            if system.get("role") != "system":
                raise ValueError("Runtime Context system must use system role")
            if not messages:
                raise ValueError("Runtime Context messages must be non-empty")
            if any(item.get("role") == "system" for item in messages):
                raise ValueError(
                    "Runtime Context messages must not contain system role"
                )
            if message not in messages:
                raise ValueError(
                    "Runtime Context messages must include its Runtime message"
                )
        if compaction_trigger is not None and (compaction_trigger != "request_preflight" or injection_reason != "post_compact"):
            raise ValueError("request preflight trigger requires post_compact checkpoint")
        required_compaction_values = (
            compactor_invocation_id,
            summary_item_id,
            compacted_message_count,
            retained_message_count,
            compaction_mode,
        )
        if injection_reason == "post_compact":
            if any(value is None for value in required_compaction_values):
                raise ValueError(
                    "Runtime Context compaction provenance must be complete"
                )
            if reason != "context_reminder" or injection_reason != "post_compact":
                raise ValueError(
                    "compaction provenance belongs to post_compact context_reminder"
                )
            if system is None or messages is None or tool_schemas is None:
                raise ValueError(
                    "post_compact Runtime Context requires an exact model context"
                )
            if (
                not isinstance(compacted_message_count, int)
                or compacted_message_count < 1
                or not isinstance(retained_message_count, int)
                or retained_message_count < 0
            ):
                raise ValueError(
                    "Runtime Context compaction counts must be non-negative"
                )
        elif usage_source_model_item_id is not None or any(
            value is not None for value in required_compaction_values
        ):
            raise ValueError(
                "compaction provenance belongs to post_compact context_reminder"
            )
        return RuntimeInputItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="generated",
            raw_message=deepcopy(message),
            reason=reason,
            capability_catalog=deepcopy(capability_catalog),
            capability_context=capability_context,
            project_memory_context=project_memory_context,
            user_memory_context=user_memory_context,
            wiki_memory_context=wiki_memory_context,
            injection_reason=injection_reason,
            system=deepcopy(system),
            messages=deepcopy(messages),
            tool_schemas=deepcopy(tool_schemas),
            usage_source_model_item_id=usage_source_model_item_id,
            compactor_invocation_id=compactor_invocation_id,
            summary_item_id=summary_item_id,
            compacted_message_count=compacted_message_count,
            retained_message_count=retained_message_count,
            compaction_mode=compaction_mode,
            compaction_trigger=compaction_trigger,
        )

    def create_model_generation(
        self,
        agent: Agent,
        message: PromptMessage,
        token_usage: TokenUsage | None,
        *,
        finish_reason: str,
        runtime_context_item_id: str,
    ) -> ModelGenerationItem:
        if not finish_reason:
            raise ValueError("ModelGeneration finish_reason must be non-empty")
        if not runtime_context_item_id.strip():
            raise ValueError(
                "ModelGeneration runtime_context_item_id must be non-empty"
            )
        return ModelGenerationItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="generated",
            raw_message=deepcopy(message),
            runtime_context_item_id=runtime_context_item_id,
            finish_reason=finish_reason,
            token_usage=token_usage,
        )

    def create_tool_call(
        self,
        agent: Agent,
        tool_call: ModelToolCall,
        *,
        requires_interaction: bool = False,
    ) -> ToolCallItem:
        return ToolCallItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="generated",
            raw_item=deepcopy(tool_call),
            requires_interaction=requires_interaction,
        )

    def create_tool_call_output(
        self,
        agent: Agent,
        tool_call: ModelToolCall,
        *,
        output: Any,
        is_error: bool,
        error_type: str | None,
        message: PromptMessage,
        origin: RunItemOrigin = "generated",
    ) -> ToolCallOutputItem:
        return ToolCallOutputItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin=origin,
            raw_item=ToolCallOutput(
                call_id=tool_call.id,
                name=tool_call.name,
                arguments=tool_call.arguments,
                output=deepcopy(output),
                is_error=is_error,
                error_type=error_type,
            ),
            raw_message=deepcopy(message),
        )

    def create_handoff_call(
        self,
        agent: Agent,
        tool_call: ModelToolCall,
    ) -> HandoffCallItem:
        return HandoffCallItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="generated",
            raw_item=deepcopy(tool_call),
        )

    def create_handoff_output(
        self,
        source_agent: Agent,
        target_agent: Agent | None,
        tool_call: ModelToolCall,
        *,
        target_agent_name: str,
        output: Any,
        message: PromptMessage,
    ) -> HandoffOutputItem:
        if not target_agent_name.strip():
            raise ValueError("handoff target_agent_name must be non-empty")
        if (
            target_agent is not None
            and target_agent.name != target_agent_name
        ):
            raise ValueError(
                "handoff target_agent_name must match target_agent.name"
            )
        return HandoffOutputItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(source_agent),
            agent_name=source_agent.name,
            origin="generated",
            target_agent_name=target_agent_name,
            target_agent=target_agent,
            raw_item=ToolCallOutput(
                call_id=tool_call.id,
                name=tool_call.name,
                arguments=tool_call.arguments,
                output=deepcopy(output),
            ),
            raw_message=deepcopy(message),
        )

    def create_handoff_input(
        self,
        agent: Agent,
        messages: tuple[PromptMessage, ...],
    ) -> HandoffInputItem:
        return HandoffInputItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="generated",
            raw_message=deepcopy(messages),
        )

    def create_flow_transfer(
        self,
        source_agent: Agent,
        target_agent: Agent,
        source_output: Any,
    ) -> FlowTransferItem:
        return FlowTransferItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(source_agent),
            agent_name=source_agent.name,
            origin="lifecycle",
            target_agent=target_agent,
            source_output=deepcopy(source_output),
        )

    def create_agent_end(
        self,
        agent: Agent,
        output: Any,
        *,
        end_type: Literal["final_output", "handoff", "transfer"] = (
            "final_output"
        ),
    ) -> AgentEndItem:
        return AgentEndItem(
            item_id=self._next_item_id(),
            agent_id=self._active_agent_id(agent),
            agent_name=agent.name,
            origin="lifecycle",
            end_type=end_type,
            output=output,
        )


def validate_run_item_sequence(
    *,
    run_id: str,
    run_items: tuple[RunItem, ...],
) -> None:
    """验证 canonical RunItems 的连续 ID 与 Agent activation 归属。"""

    if not run_id:
        raise ValueError("run_id must be non-empty")
    if not run_items:
        raise ValueError("run_items must be non-empty")
    if not isinstance(run_items[0], AgentStartItem):
        raise ValueError("run_items must begin with an AgentStart item")

    activations: dict[str, str] = {}
    agent_starts: dict[str, AgentStartItem] = {}
    runtime_input_items: dict[str, RuntimeInputItem] = {}
    canonical_input_agents: set[str] = set()
    latest_runtime_context: dict[str, str] = {}
    model_generation_item_ids: set[str] = set()
    tool_calls: dict[tuple[str, str], ToolCallItem] = {}
    completed_tool_calls: set[tuple[str, str]] = set()
    for index, item in enumerate(run_items):
        expected_item_id = f"{run_id}.{index}"
        if item.item_id != expected_item_id:
            raise ValueError(
                "run item ids must be contiguous: "
                f"expected {expected_item_id!r}, got {item.item_id!r}"
            )
        if not item.agent_name:
            raise ValueError("run item agent_name must be non-empty")

        if isinstance(item, AgentStartItem):
            if item.origin != "lifecycle":
                raise ValueError("AgentStart origin must be 'lifecycle'")
            if item.agent_id != item.item_id:
                raise ValueError(
                    "AgentStart agent_id must equal its item_id"
                )
            if item.agent.name != item.agent_name:
                raise ValueError(
                    "AgentStart agent reference must match agent_name"
                )
            if any(
                message.get("role") not in {"user", "assistant", "tool"}
                for message in item.context_messages
            ):
                raise ValueError(
                    "AgentStart context_messages only supports user/assistant/tool"
                )
            if item.context_usage is not None and not item.context_messages:
                raise ValueError(
                    "AgentStart context_usage requires context_messages"
                )
            if item.invocation_kind == "runtime_preflight":
                if item.previous_id is not None:
                    raise ValueError(
                        "runtime_preflight AgentStart must not use previous_id"
                    )
                if not item.owner_run_id:
                    raise ValueError(
                        "runtime_preflight AgentStart requires owner_run_id"
                    )
                if item.owner_run_id == run_id:
                    raise ValueError(
                        "runtime_preflight owner must differ from invocation run"
                    )
                if (
                    isinstance(item.owner_step, bool)
                    or not isinstance(item.owner_step, int)
                    or item.owner_step < 1
                ):
                    raise ValueError(
                        "runtime_preflight AgentStart requires owner_step >= 1"
                    )
            elif (
                item.invocation_kind != "standard"
                or item.owner_run_id is not None
                or item.owner_step is not None
            ):
                raise ValueError(
                    "standard AgentStart must not declare runtime owner fields"
                )
            activations[item.agent_id] = item.agent_name
            agent_starts[item.agent_id] = item
            continue

        activation_name = activations.get(item.agent_id)
        if activation_name is None:
            raise ValueError(
                "run item references unknown agent activation: "
                f"{item.agent_id!r}"
            )
        if activation_name != item.agent_name:
            raise ValueError(
                "run item agent_name does not match its activation: "
                f"expected {activation_name!r}, got {item.agent_name!r}"
            )

        if isinstance(item, UserInputItem):
            canonical_input_agents.add(item.agent_id)
            if item.origin != "input":
                raise ValueError(
                    "UserInput origin must be 'input'"
                )
        elif isinstance(item, RuntimeInputItem):
            if item.reason in {"initial","external_event","context_compaction"}:canonical_input_agents.add(item.agent_id)
            if item.origin != "generated":
                raise ValueError("RuntimeInput origin must be 'generated'")
            if item.raw_message.get("role") != "user":
                raise ValueError("RuntimeInput raw_message role must be 'user'")
            context_values = (
                item.capability_catalog,
                item.capability_context,
                item.project_memory_context,
                item.user_memory_context,
                item.wiki_memory_context,
            )
            runtime_input_items[item.item_id] = item
            exact_context_values = (
                item.system,
                item.messages,
                item.tool_schemas,
            )
            if any(value is not None for value in exact_context_values):
                if any(value is None for value in exact_context_values):
                    raise ValueError(
                        "Runtime Context requires system, messages, and tool_schemas"
                    )
                assert item.system is not None
                assert item.messages is not None
                if item.system.get("role") != "system":
                    raise ValueError(
                        "Runtime Context system must use system role"
                    )
                if not item.messages:
                    raise ValueError(
                        "Runtime Context messages must be non-empty"
                    )
                if any(
                    message.get("role") == "system"
                    for message in item.messages
                ):
                    raise ValueError(
                        "Runtime Context messages must not contain system"
                    )
                if item.raw_message not in item.messages:
                    raise ValueError(
                        "Runtime Context messages must include its Runtime message"
                    )
                latest_runtime_context[item.agent_id] = item.item_id
            if item.reason == "context_reminder":
                if (
                    item.capability_catalog is None
                    or item.capability_context is None
                ):
                    raise ValueError(
                        "context_reminder requires typed context snapshots"
                    )
                expected_content = render_runtime_context_reminder(
                    item.capability_context, item.project_memory_context,
                    item.user_memory_context, item.wiki_memory_context,
                )
                if item.raw_message.get("content") != expected_content:
                    raise ValueError(
                        "context_reminder raw_message must match its typed blocks"
                    )
                if (
                    item.injection_reason is not None
                    and item.injection_reason not in {
                        "cold_context",
                        "post_compact",
                        "catalog_refresh",
                        "step_snapshot",
                    }
                ):
                    raise ValueError(
                        "context_reminder requires a valid injection reason"
                    )
            elif item.injection_reason is not None:
                raise ValueError(
                    "only context_reminder may declare an injection reason"
                )
            elif any(value is not None for value in context_values):
                raise ValueError(
                    "only context_reminder may carry dynamic context snapshots"
                )
            if item.compaction_trigger is not None and (item.compaction_trigger!="request_preflight" or item.injection_reason!="post_compact"):
                raise ValueError("invalid request preflight compaction trigger")
            if item.compaction_trigger=="request_preflight" and item.agent_id not in canonical_input_agents:
                raise ValueError("request preflight compaction requires canonical current input")
            required_compaction_values = (
                item.compactor_invocation_id,
                item.summary_item_id,
                item.compacted_message_count,
                item.retained_message_count,
                item.compaction_mode,
            )
            if item.injection_reason == "post_compact":
                if any(value is None for value in required_compaction_values):
                    raise ValueError(
                        "Runtime Context compaction provenance must be complete"
                    )
                if (
                    item.reason != "context_reminder"
                    or item.injection_reason != "post_compact"
                ):
                    raise ValueError(
                        "compaction provenance requires post_compact context_reminder"
                    )
                if item.system is None or item.messages is None:
                    raise ValueError(
                        "post_compact Runtime Context requires exact model context"
                    )
                if (
                    item.usage_source_model_item_id is not None
                    and item.usage_source_model_item_id
                    not in model_generation_item_ids
                ):
                    raise ValueError(
                        "Runtime Context compaction source must be a preceding ModelGeneration"
                    )
                if (
                    item.usage_source_model_item_id is None
                    and agent_starts[item.agent_id].context_usage is None
                    and item.compaction_trigger != "request_preflight"
                ):
                    raise ValueError(
                        "cross-Run compaction requires AgentStart context_usage"
                    )
                if (
                    not item.compactor_invocation_id
                    or not item.summary_item_id
                ):
                    raise ValueError(
                        "Runtime Context compaction identities must be non-empty"
                    )
                if (
                    not isinstance(item.compacted_message_count, int)
                    or item.compacted_message_count < 1
                    or not isinstance(item.retained_message_count, int)
                    or item.retained_message_count < 0
                ):
                    raise ValueError(
                        "Runtime Context compaction counts must be non-negative"
                    )
            elif item.usage_source_model_item_id is not None or any(
                value is not None for value in required_compaction_values
            ):
                raise ValueError(
                    "compaction provenance requires post_compact context_reminder"
                )
        elif isinstance(item, ModelGenerationItem):
            model_generation_item_ids.add(item.item_id)
            if item.origin != "generated":
                raise ValueError(
                    "ModelGeneration origin must be 'generated'"
                )
            if not item.finish_reason:
                raise ValueError(
                    "ModelGeneration finish_reason must be non-empty"
                )
            context_item = runtime_input_items.get(item.runtime_context_item_id)
            if context_item is None:
                raise ValueError(
                    "ModelGeneration requires a preceding referenced RuntimeInput"
                )
            if context_item.agent_id != item.agent_id:
                raise ValueError(
                    "ModelGeneration Runtime Context must belong to the same Agent activation"
                )
            if latest_runtime_context.get(item.agent_id) != item.runtime_context_item_id:
                raise ValueError(
                    "ModelGeneration must reference the latest Runtime Context checkpoint"
                )
            if context_item.reason not in {"initial", "context_reminder", "context_compaction"}:
                raise ValueError(
                    "ModelGeneration may only reference initial, context_reminder or context_compaction RuntimeInput"
                )
        elif isinstance(
            item,
            (
                ToolCallItem,
                HandoffCallItem,
                HandoffOutputItem,
                HandoffInputItem,
            ),
        ):
            if item.origin != "generated":
                raise ValueError(
                    f"{item.type} origin must be 'generated'"
                )
        elif isinstance(item, ToolCallOutputItem):
            if item.origin not in ("input", "generated"):
                raise ValueError(
                    "ToolCallOutput origin must be 'input' or 'generated'"
                )
        elif isinstance(item, (FlowTransferItem, AgentEndItem)):
            if item.origin != "lifecycle":
                raise ValueError(
                    f"{item.type} origin must be 'lifecycle'"
                )

        if isinstance(item, ToolCallItem):
            call_key = (item.agent_id, item.raw_item.id)
            if call_key in tool_calls:
                raise ValueError(
                    "tool call ids must be unique within an Agent activation: "
                    f"{item.raw_item.id!r}"
                )
            tool_calls[call_key] = item
        elif isinstance(item, ToolCallOutputItem):
            raw_output = item.raw_item
            call_key = (item.agent_id, raw_output.call_id)
            call_item = tool_calls.get(call_key)
            if call_item is None:
                raise ValueError(
                    "ToolCallOutput requires a preceding matching ToolCall: "
                    f"{raw_output.call_id!r}"
                )
            if call_key in completed_tool_calls:
                raise ValueError(
                    "ToolCall cannot have more than one ToolCallOutput: "
                    f"{raw_output.call_id!r}"
                )
            raw_call = call_item.raw_item
            if (
                raw_call.name != raw_output.name
                or raw_call.arguments != raw_output.arguments
            ):
                raise ValueError(
                    "ToolCallOutput name and arguments must match ToolCall"
                )
            if item.origin == "input" and not call_item.requires_interaction:
                raise ValueError(
                    "input ToolCallOutput requires an interrupted ToolCall"
                )
            completed_tool_calls.add(call_key)

        if isinstance(item, HandoffOutputItem):
            if (
                item.target_agent is not None
                and item.target_agent.name != item.target_agent_name
            ):
                raise ValueError(
                    "HandoffOutput target Agent must match target name"
                )
