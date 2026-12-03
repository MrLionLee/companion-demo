"""支持 final、FunctionTool、模型 handoff 与代码 transfer 的 AgentRunner。"""

from __future__ import annotations

import json
from itertools import count
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal

from agent_harness.core.runtime.agent import SingleAgent, Agent
from agent_harness.core.runtime.capability import (
    CapabilityCatalog,
    RUNTIME_CONTEXT_NAME,
    merge_capability_catalogs,
    render_capability_context,
    render_runtime_context_reminder,
    wiki_memory_from_runtime_message,
)
from agent_harness.core.runtime.errors import (
    MaxTurnsExceededError,
    ModelBehaviorError,
    ModelContentFilterError,
    ModelOutputTruncatedError,
    ModelProviderError,
    OutputGuardrailError,
    ToolArgumentsError,
)
from agent_harness.core.runtime.function_tool import (
    FunctionTool,
    ToolApprovalRequired,
    ToolInterrupted,
    ToolResult,
    ToolRunContext,
)
from agent_harness.core.runtime.handoff import Handoff, handoff
from agent_harness.core.runtime.hooks import RunHooks
from agent_harness.core.runtime.items import (
    ContextInjectionReason,
    RunItem,
    RunItemOrigin,
    _RunItemCreator,
    AgentEndItem,
    AgentStartItem,
    HandoffCallItem,
    ModelGenerationItem,
    RuntimeInputItem,
    ToolCallItem,
    ToolCallOutputItem,
    UserInputItem,
)
from agent_harness.core.runtime.interruption import (
    InterruptionResponse,
    ToolApprovalResponse,
    ToolInterruptionResponse,
)
from agent_harness.core.runtime.journal import RunItemJournal
from agent_harness.core.runtime.message_projection import (
    project_conversation_context,
    project_model_input,
)
from agent_harness.core.runtime.async_compaction import AsyncCompactionSession
from agent_harness.core.runtime.context_compaction import (
    CompactionWindow,
    MessageSummaryRequest,
    create_compacted_message_view,
    select_compaction_window,
    without_runtime_context,
)
from agent_harness.core.runtime.output import AgentOutputSchema
from agent_harness.core.runtime.output_guardrail import GuardrailFunctionOutput
from agent_harness.core.runtime.observability import (
    ObservationClock,
    ObservationPoint,
    OperationStatus,
    RunObserver,
    RunObservationSession,
    observation_error_type,
)
from agent_harness.core.runtime.result import (
    RunInput,
    RunResult,
    RunResultInterrupted,
    SingleAgentResult,
)
from agent_harness.core.runtime.steps import (
    NextStepFinalOutput,
    NextStepHandoff,
    NextStepInterrupted,
    NextStepRunAgain,
    NextStepTransfer,
    RunnerStepResult,
    RunnerStepState,
)
from agent_harness.core.runtime.tool_runner import (
    ToolRunFunction,
    ToolRunner,
)
from agent_harness.core.runtime.tool_use_behavior import (
    FunctionToolResult,
    NOT_FINAL_OUTPUT,
    StopAtTools,
    ToolsToFinalOutputResult,
)
from agent_harness.core.runtime.transfer import (
    TransferInputData,
    TransferOutputData,
)
from agent_harness.llm import (
    JsonSchemaResponseFormat,
    ModelCallable,
    ModelResponse,
    ModelToolCall,
    PromptMessage,
    TokenUsage,
    ToolSchema,
)


_MULTIPLE_HANDOFFS_CANCELED_MESSAGE = (
    "Multiple handoffs detected, ignoring this one."
)
_HANDOFF_INTERRUPTED_TOOL_CANCELED_MESSAGE = (
    "Tool call canceled because handoff takes priority."
)


@dataclass(frozen=True, slots=True)
class _PendingCompaction:
    """Private preflight result merged into the next Runtime Context Item."""

    summary: str
    recent_messages: tuple[PromptMessage, ...]
    usage_source_model_item_id: str | None
    compactor_invocation_id: str
    summary_item_id: str
    compacted_message_count: int
    retained_message_count: int
    mode: Literal["within_run", "within_one_turn"]
    projected_messages: tuple[PromptMessage, ...] | None = None
    compaction_trigger: str | None = None
_STRUCTURED_OUTPUT_CORRECTION_MARKER = (
    '<runtime-guard type="structured-output">'
)
_MAX_STRUCTURED_OUTPUT_CORRECTIONS = 4


@dataclass(frozen=True, slots=True)
class ToolRunUnknown:
    """一次无法匹配已声明 FunctionTool 的 provider tool call。"""

    tool_call: ModelToolCall


@dataclass(frozen=True, slots=True)
class ToolRunHandoff:
    """一次已匹配当前 Agent handoff 声明的 provider tool call。"""

    tool_call: ModelToolCall
    handoff: Handoff


@dataclass(frozen=True, slots=True)
class ProcessedResponse:
    """把 provider 原始 tool calls 分类成 Runtime 可执行计划。"""

    handoffs: tuple[ToolRunHandoff, ...]
    functions: tuple[ToolRunFunction, ...]
    unknown_tools: tuple[ToolRunUnknown, ...] = ()

    def has_tools_to_run(self) -> bool:
        return bool(self.handoffs or self.functions or self.unknown_tools)


def _assistant_prompt_message(response: ModelResponse) -> PromptMessage:
    message: PromptMessage = {
        "role": "assistant",
        "content": response.message.content,
    }
    if response.message.tool_calls:
        message["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                },
            }
            for tool_call in response.message.tool_calls
        ]
    return message


def _tool_output_content(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return json.dumps(
            output,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        return str(output)


def _add_token_usage(
    previous: TokenUsage | None,
    current: TokenUsage | None,
) -> TokenUsage | None:
    if previous is None:
        return current
    if current is None:
        return previous
    return TokenUsage(
        prompt_tokens=previous.prompt_tokens + current.prompt_tokens,
        completion_tokens=(
            previous.completion_tokens + current.completion_tokens
        ),
        total_tokens=previous.total_tokens + current.total_tokens,
    )


class AgentRunner:
    """让 canonical items 驱动每轮消息、工具执行与最终结果。"""

    @staticmethod
    def _create_runner_step_state(
        *,
        run_items: tuple[RunItem, ...],
        tools: tuple[ToolSchema, ...],
        max_output_tokens: int | None,
        response_format: JsonSchemaResponseFormat | None,
        delta_run_items: tuple[RunItem, ...] = (),
        previous_step_usage: TokenUsage | None = None,
    ) -> RunnerStepState:
        """由 canonical items 创建 Runner step 的边界状态。"""

        system, messages = project_model_input(run_items)
        return RunnerStepState(
            system=system,
            messages=messages,
            tools=tools,
            max_output_tokens=max_output_tokens,
            run_items=run_items,
            response_format=response_format,
            delta_run_items=delta_run_items,
            previous_step_usage=previous_step_usage,
        )

    @staticmethod
    def _resolve_runtime_context(
        *,
        agent: Agent,
        tool_context: ToolRunContext | None,
    ) -> tuple[
        tuple[FunctionTool[Any], ...],
        CapabilityCatalog,
        str,
        str | None,
        str | None,
    ]:
        """从同一工具快照生成本 Step 的动态 Runtime Context。"""

        current_tools = agent.get_all_tools(tool_context)
        capability_catalog = merge_capability_catalogs(
            tuple(tool.capability_catalog for tool in current_tools)
        )
        capability_context = render_capability_context(
            capability_catalog
        )
        project_memory_context = agent.get_project_memory_context(
            tool_context
        )
        user_memory_context = agent.get_user_memory_context(tool_context)
        return (
            current_tools,
            capability_catalog,
            capability_context,
            project_memory_context,
            user_memory_context,
        )

    @staticmethod
    def _runtime_context_message(
        *,
        capability_context: str,
        project_memory_context: str | None,
        user_memory_context: str | None,
        wiki_memory_context: str | None = None,
    ) -> PromptMessage:
        return {
            "role": "user",
            "name": RUNTIME_CONTEXT_NAME,
            "content": render_runtime_context_reminder(
                capability_context, project_memory_context, user_memory_context, wiki_memory_context,
            ),
        }

    @staticmethod
    def build_runtime_context_message(
        agent: Agent, tool_context: ToolRunContext,
    ) -> PromptMessage:
        """同源解析当前工具与记忆目录，供主动压缩重组；不执行工具或生成 RunItem。"""

        _, _, capability_context, project_memory_context, user_memory_context = (
            AgentRunner._resolve_runtime_context(agent=agent, tool_context=tool_context)
        )
        return AgentRunner._runtime_context_message(
            capability_context=capability_context,
            project_memory_context=project_memory_context,
            user_memory_context=user_memory_context,
            wiki_memory_context=agent.wiki_memory_context_resolver() if agent.wiki_memory_context_resolver else None,
        )

    @staticmethod
    def _record_completed_step(
        *,
        step_result: RunnerStepResult,
        run_item_journal: RunItemJournal | None,
        run_hooks: RunHooks,
    ) -> None:
        """先提交完整 delta checkpoint，再发布 Runner step 观察事件。"""

        if (
            step_result.output_state.delta_run_items
            != step_result.new_items
        ):
            raise AssertionError(
                "completed step delta must equal new_items"
            )
        if run_item_journal is not None:
            run_item_journal.append(
                step_result.output_state.delta_run_items
            )
        run_hooks.on_runner_step(step_result)

    @staticmethod
    def _restore_token_usage(
        run_items: tuple[RunItem, ...],
    ) -> TokenUsage | None:
        cumulative_usage: TokenUsage | None = None
        for item in run_items:
            if isinstance(item, ModelGenerationItem):
                cumulative_usage = _add_token_usage(
                    cumulative_usage,
                    item.token_usage,
                )
        return cumulative_usage

    @staticmethod
    def _latest_model_usage(
        run_items: tuple[RunItem, ...],
    ) -> TokenUsage | None:
        """恢复边界专用；正常 Step 直接携带 previous_step_usage。"""

        for item in reversed(run_items):
            if isinstance(item, ModelGenerationItem):
                return item.token_usage
        return None

    @staticmethod
    def _next_model_step_number(
        run_items: tuple[RunItem, ...],
        *,
        active_agent_id: str,
    ) -> int:
        """返回当前 Agent activation 即将执行的绝对 Model Step 序号。"""

        return 1 + sum(
            isinstance(item, ModelGenerationItem)
            and item.agent_id == active_agent_id
            and item.origin == "generated"
            for item in run_items
        )

    @staticmethod
    def _latest_agent_start(
        run_items: tuple[RunItem, ...],
    ) -> AgentStartItem:
        for item in reversed(run_items):
            if isinstance(item, AgentStartItem):
                return item
        raise ValueError("run_items must contain an AgentStart item")

    @staticmethod
    def _maybe_compact_before_model_step(
        *,
        current_agent: Agent,
        input_state: RunnerStepState,
        tool_context: ToolRunContext | None,
        owner_step: int,
        compaction_session: AsyncCompactionSession | None = None,
    ) -> _PendingCompaction | None:
        """发起下一 Model Step 前，按已完成上一 Step 的 usage 决定压缩。

        只有 Runner 已经处理完上一 Step 的 Model output、全部 Tool calls /
        outputs，并决定 ``RunAgain`` 后，控制流才会再次到达这里。Final、
        Interrupted 或 terminal error 都会先返回，因此不会在未完成的 Step
        中间插入 compaction。
        """

        config = current_agent.context_compaction_config
        if config is None:
            return None

        active_start = AgentRunner._latest_agent_start(
            input_state.run_items
        )
        previous_step_model_index: int | None = None
        previous_step_model: ModelGenerationItem | None = None
        latest_compaction_index: int | None = None
        latest_compaction_context: RuntimeInputItem | None = None
        for index, item in enumerate(input_state.run_items):
            if item.agent_id != active_start.agent_id:
                continue
            if isinstance(item, ModelGenerationItem):
                previous_step_model_index = index
                previous_step_model = item
            elif (
                isinstance(item, RuntimeInputItem)
                and item.injection_reason == "post_compact"
                and item.compactor_invocation_id is not None
            ):
                latest_compaction_index = index
                latest_compaction_context = item

        if (
            previous_step_model_index is not None
            and latest_compaction_index is not None
            and latest_compaction_index > previous_step_model_index
        ):
            return None
        if compaction_session is not None and config.async_enabled:
            usage = input_state.previous_step_usage
            if not compaction_session.in_flight and (
                usage is None or usage.total_tokens < config.compress_token_threshold
            ):
                return None
            if tool_context is None:
                raise RuntimeError("message compaction requires ToolRunContext")
            runtime_messages = tuple(
                item.raw_message for item in input_state.run_items
                if isinstance(item, RuntimeInputItem)
                and item.agent_id == active_start.agent_id
                and item.reason == "context_reminder"
            )
            if tool_context.runtime_context_history_resolver is not None:
                runtime_messages += tool_context.runtime_context_history_resolver()
            messages = without_runtime_context(input_state.messages, runtime_messages)
            applied = compaction_session.advance(
                config=config, agent_id=active_start.agent_id,
                messages=messages, total_tokens=usage.total_tokens if usage else None,
                owner_step=owner_step, tool_context=tool_context,
                usage_source_model_item_id=previous_step_model.item_id if previous_step_model else None,
            )
            if applied is None:
                return None
            return _PendingCompaction(
                summary=applied.result.summary,
                recent_messages=applied.recent_messages,
                usage_source_model_item_id=applied.usage_source_model_item_id,
                compactor_invocation_id=applied.result.invocation_id,
                summary_item_id=applied.result.model_item_id,
                compacted_message_count=applied.compacted_message_count,
                retained_message_count=len(applied.recent_messages),
                mode="within_one_turn",
            )
        previous_step_usage = input_state.previous_step_usage
        if (
            previous_step_usage is None
            or previous_step_usage.total_tokens
            < config.compress_token_threshold
        ):
            return None
        if tool_context is None:
            raise RuntimeError(
                "message compaction requires ToolRunContext"
            )
        latest_human = next(
            (
                item
                for item in reversed(input_state.run_items)
                if (isinstance(item, UserInputItem) or (isinstance(item, RuntimeInputItem) and item.reason == "external_event"))
                and item.agent_id == active_start.agent_id
            ),
            None,
        )
        if latest_human is None:
            raise ValueError(
                "message compaction requires a canonical Human Input"
            )
        # Catalog / Memory blocks are regenerated after compaction. They must
        # never enter the conversation summary as if they were dialogue truth.
        known_runtime = tuple(
            item.raw_message for item in input_state.run_items
            if isinstance(item, RuntimeInputItem) and item.reason == "context_reminder"
        )
        if tool_context.runtime_context_history_resolver is not None:
            known_runtime += tool_context.runtime_context_history_resolver()
        conversation_messages = list(without_runtime_context(input_state.messages, known_runtime))
        if latest_human.raw_message in conversation_messages:
            window = select_compaction_window(
                tuple(conversation_messages),
                latest_human_message=latest_human.raw_message,
            )
        else:
            # A within-one-turn compaction replaces the canonical Human Input
            # with a Runtime-owned summary. A later rolling compaction must use
            # that exact post_compact checkpoint as its provenance anchor,
            # rather than requiring the already-compacted Human message again.
            compacted_messages = (
                without_runtime_context(latest_compaction_context.messages or (), known_runtime)
                if latest_compaction_context is not None
                else None
            )
            if (
                not compacted_messages
                or not conversation_messages
                or compacted_messages[0] != conversation_messages[0]
            ):
                raise ValueError(
                    "model message view must contain the latest Human Input "
                    "or its exact post_compact summary"
                )
            window = CompactionWindow(
                history=deepcopy(tuple(conversation_messages)),
                recent=(),
                mode="within_one_turn",
            )
        summary_result = config.summarize(
            MessageSummaryRequest(
                messages=window.history,
                owner_step=owner_step,
                tool_context=tool_context,
            )
        )
        return _PendingCompaction(
            summary=summary_result.summary,
            recent_messages=window.recent,
            usage_source_model_item_id=(
                previous_step_model.item_id
                if previous_step_model is not None
                else None
            ),
            compactor_invocation_id=summary_result.invocation_id,
            summary_item_id=summary_result.model_item_id,
            compacted_message_count=len(window.history),
            retained_message_count=len(window.recent),
            mode=window.mode,
        )

    @staticmethod
    def _create_runtime_context_checkpoint(
        *,
        creator: _RunItemCreator,
        current_agent: Agent,
        input_state: RunnerStepState,
        current_tool_schemas: tuple[ToolSchema, ...],
        capability_catalog: CapabilityCatalog,
        capability_context: str,
        project_memory_context: str | None,
        user_memory_context: str | None,
        compaction: _PendingCompaction | None,
        run_item_journal: RunItemJournal | None,
        run_hooks: RunHooks,
    ) -> tuple[RunnerStepState, RuntimeInputItem]:
        """Atomically persist the exact input of the next Main Model Step."""

        active_start = AgentRunner._latest_agent_start(input_state.run_items)
        previous_context = next(
            (
                item
                for item in reversed(input_state.run_items)
                if isinstance(item, RuntimeInputItem)
                and item.agent_id == active_start.agent_id
                and item.reason == "context_reminder"
            ),
            None,
        )
        context_blocks = dict(
            capability_context=capability_context,
            project_memory_context=project_memory_context,
            user_memory_context=user_memory_context,
        )
        wiki_memory_context = None
        resolve_wiki = current_agent.wiki_memory_context_resolver
        if resolve_wiki is not None:
            if compaction is not None:
                wiki_memory_context = resolve_wiki()
            else:
                # A persisted overview is still in the transcript. Reuse that
                # reminder if identical, but don't copy Wiki text into a delta.
                history = (previous_context.raw_message,) if previous_context is not None else reversed(input_state.messages)
                for message in history:
                    existing = wiki_memory_from_runtime_message(message)
                    if existing is not None:
                        if message == AgentRunner._runtime_context_message(**context_blocks, wiki_memory_context=existing):
                            wiki_memory_context = existing
                        break
                else:
                    if previous_context is None:
                        wiki_memory_context = resolve_wiki()
        runtime_message = AgentRunner._runtime_context_message(
            **context_blocks, wiki_memory_context=wiki_memory_context,
        )
        injection_reason: ContextInjectionReason

        if compaction is not None:
            if compaction.projected_messages is not None:
                messages=(runtime_message,*(message for message in compaction.projected_messages
                    if message.get('name') != RUNTIME_CONTEXT_NAME and message != runtime_message))
            else:
                messages = create_compacted_message_view(
                    summary=compaction.summary,
                    runtime_context_message=runtime_message,
                    recent_messages=compaction.recent_messages,
                )
            injection_reason = "post_compact"
        else:
            mutable_messages = list(deepcopy(input_state.messages))
            if previous_context is not None:
                # 刷新只追加，不改写模型已经见过的消息；相同提醒不重复追加。
                if runtime_message != previous_context.raw_message:
                    mutable_messages.append(deepcopy(runtime_message))
            elif runtime_message not in mutable_messages:
                latest_human = next(
                    (
                        item
                        for item in reversed(input_state.run_items)
                        if (isinstance(item, UserInputItem) or (isinstance(item, RuntimeInputItem) and item.reason == "external_event"))
                        and item.agent_id == active_start.agent_id
                    ),
                    None,
                )
                insert_at = 0
                if latest_human is not None:
                    insert_at = next(
                        (
                            index
                            for index in range(
                                len(mutable_messages) - 1,
                                -1,
                                -1,
                            )
                            if mutable_messages[index]
                            == latest_human.raw_message
                        ),
                        len(mutable_messages),
                    )
                mutable_messages.insert(insert_at, deepcopy(runtime_message))
            messages = tuple(mutable_messages)
            if previous_context is None:
                injection_reason = "cold_context"
            elif (
                previous_context.capability_catalog != capability_catalog
                or previous_context.capability_context != capability_context
                or previous_context.project_memory_context
                != project_memory_context
                or previous_context.user_memory_context != user_memory_context
            ):
                injection_reason = "catalog_refresh"
            else:
                injection_reason = "step_snapshot"

        context_item = creator.create_runtime_input(
            current_agent,
            runtime_message,
            reason="context_reminder",
            capability_catalog=capability_catalog,
            capability_context=capability_context,
            project_memory_context=project_memory_context,
            user_memory_context=user_memory_context,
            wiki_memory_context=wiki_memory_context,
            injection_reason=injection_reason,
            system=input_state.system,
            messages=messages,
            tool_schemas=current_tool_schemas,
            usage_source_model_item_id=(
                compaction.usage_source_model_item_id
                if compaction is not None
                else None
            ),
            compactor_invocation_id=(
                compaction.compactor_invocation_id
                if compaction is not None
                else None
            ),
            summary_item_id=(
                compaction.summary_item_id
                if compaction is not None
                else None
            ),
            compacted_message_count=(
                compaction.compacted_message_count
                if compaction is not None
                else None
            ),
            retained_message_count=(
                compaction.retained_message_count
                if compaction is not None
                else None
            ),
            compaction_trigger=compaction.compaction_trigger if compaction else None,
            compaction_mode=(
                compaction.mode if compaction is not None else None
            ),
        )
        run_hooks.on_run_item(context_item)
        if run_item_journal is not None:
            run_item_journal.append((context_item,))
        return AgentRunner._create_runner_step_state(
            run_items=(*input_state.run_items, context_item),
            tools=current_tool_schemas,
            max_output_tokens=input_state.max_output_tokens,
            response_format=input_state.response_format,
            delta_run_items=(context_item,),
            previous_step_usage=(
                None if compaction is not None
                else input_state.previous_step_usage
            ),
        ), context_item

    @staticmethod
    def _restore_handled_tool_call_ids(
        run_items: tuple[RunItem, ...],
        *,
        active_agent_id: str,
    ) -> set[str]:
        """恢复当前 activation 已经认领的 provider call ids。"""

        return {
            item.raw_item.id
            for item in run_items
            if item.agent_id == active_agent_id
            and isinstance(item, (ToolCallItem, HandoffCallItem))
        }

    @staticmethod
    def _find_unresolved_tool_calls(
        run_items: tuple[RunItem, ...],
        *,
        active_agent_id: str,
    ) -> tuple[ToolCallItem, ...]:
        """返回当前 activation 尚未出现匹配 ToolOutput 的 canonical calls。"""

        completed_call_ids = {
            item.raw_item.call_id
            for item in run_items
            if item.agent_id == active_agent_id
            and isinstance(item, ToolCallOutputItem)
        }
        return tuple(
            item
            for item in run_items
            if item.agent_id == active_agent_id
            and isinstance(item, ToolCallItem)
            and item.raw_item.id not in completed_call_ids
        )

    @staticmethod
    def _prepare_interrupted_tool_runs(
        tool_runs: tuple[ToolRunFunction, ...],
    ) -> tuple[ToolRunFunction, ...]:
        """无效参数先形成普通 validation feedback，不把坏请求交给人。"""

        prepared: list[ToolRunFunction] = []
        for tool_run in tool_runs:
            if (
                isinstance(tool_run.function_tool.tool_mode, (ToolInterrupted, ToolApprovalRequired))
                and tool_run.intercepted_result is None
            ):
                try:
                    tool_run.function_tool.validate_arguments(
                        tool_run.tool_call.arguments
                    )
                except ToolArgumentsError as exc:
                    tool_run = replace(
                        tool_run,
                        intercepted_result=ToolResult(
                            output=str(exc),
                            is_error=True,
                            error_type=exc.error_type,
                        ),
                    )
            prepared.append(tool_run)
        return tuple(prepared)

    @staticmethod
    def _requires_interaction(tool_run: ToolRunFunction) -> bool:
        return (
            isinstance(tool_run.function_tool.tool_mode, (ToolInterrupted, ToolApprovalRequired))
            and tool_run.intercepted_result is None
        )

    @staticmethod
    def _apply_interruption_responses(
        *,
        creator: _RunItemCreator,
        current_agent: Agent,
        input_state: RunnerStepState,
        pending_calls: tuple[ToolCallItem, ...],
        responses: tuple[InterruptionResponse, ...],
        tool_context: ToolRunContext | None,
        run_hooks: RunHooks,
        run_item_journal: RunItemJournal | None,
        turn: int,
        run_observation: RunObservationSession,
    ) -> RunnerStepState:
        """把外部结果校验为 canonical input items，再允许下一次 LLM。"""

        response_by_id: dict[str, InterruptionResponse] = {}
        for response in responses:
            if response.call_id in response_by_id:
                raise ValueError(
                    "interruption responses contain duplicate call id: "
                    f"{response.call_id!r}"
                )
            response_by_id[response.call_id] = response

        pending_ids = tuple(item.raw_item.id for item in pending_calls)
        if set(response_by_id) != set(pending_ids):
            raise ValueError(
                "interruption responses must exactly match pending call ids: "
                f"expected {list(pending_ids)!r}, "
                f"got {list(response_by_id)!r}"
            )

        current_tools = current_agent.get_all_tools(tool_context)
        current_tools_by_name = {tool.name: tool for tool in current_tools}
        response_items: list[RunItem] = []
        for call_item in pending_calls:
            raw_call = call_item.raw_item
            current_tool = current_tools_by_name.get(raw_call.name)
            if (
                current_tool is None
                or not isinstance(current_tool.tool_mode, (ToolInterrupted, ToolApprovalRequired))
            ):
                raise ValueError(
                    "pending interrupted call requires a matching current "
                    f"ToolInterrupted declaration: {raw_call.name!r}"
                )
            try:
                current_tool.validate_arguments(raw_call.arguments)
            except ToolArgumentsError as exc:
                raise ValueError(
                    "persisted interrupted call no longer satisfies its "
                    f"current argument contract: {raw_call.id!r}"
                ) from exc

            response = response_by_id[raw_call.id]
            origin: RunItemOrigin
            if isinstance(current_tool.tool_mode, ToolApprovalRequired):
                # 工具审批门：批准 → Runner 自己执行并照常记账；
                # 拒绝 → 错误结果回灌模型。外部只给裁决，不给工具结果。
                if not isinstance(response, ToolApprovalResponse):
                    raise ValueError(
                        "approval-gated tool call requires ToolApprovalResponse: "
                        f"{raw_call.id!r}"
                    )
                if response.approved:
                    if tool_context is None:
                        raise AssertionError(
                            "approval-gated tool requires tool_context"
                        )
                    tool_result = AgentRunner._invoke_function_tool(
                        tool_run=ToolRunFunction(
                            tool_call=raw_call,
                            function_tool=current_tool,
                        ),
                        tool_context=tool_context,
                        tool_call_item_id=call_item.item_id,
                        agent_name=current_agent.name,
                        turn=turn,
                        run_observation=run_observation,
                    )
                    origin = "generated"
                else:
                    reason = f"：{response.reason}" if response.reason else "。"
                    tool_result = ToolResult(
                        output=f"用户拒绝了这次操作{reason}",
                        is_error=True,
                        error_type="approval_rejected",
                    )
                    origin = "input"
            else:
                if not isinstance(response, ToolInterruptionResponse):
                    raise ValueError(
                        "interrupted tool call requires ToolInterruptionResponse: "
                        f"{raw_call.id!r}"
                    )
                tool_result = ToolResult(
                    output=response.output,
                    is_error=response.is_error,
                    error_type=response.error_type,
                )
                origin = "input"
            tool_message: PromptMessage = {
                "role": "tool",
                "tool_call_id": raw_call.id,
                "content": _tool_output_content(tool_result.output),
            }
            output_item = creator.create_tool_call_output(
                current_agent,
                raw_call,
                output=tool_result.output,
                is_error=tool_result.is_error,
                error_type=tool_result.error_type,
                message=tool_message,
                origin=origin,
            )
            run_hooks.on_run_item(output_item)
            response_items.append(output_item)

        new_items = tuple(response_items)
        if run_item_journal is not None:
            run_item_journal.append(new_items)
        return AgentRunner._create_runner_step_state(
            run_items=(*input_state.run_items, *new_items),
            tools=input_state.tools,
            max_output_tokens=input_state.max_output_tokens,
            response_format=input_state.response_format,
            delta_run_items=new_items,
            previous_step_usage=input_state.previous_step_usage,
        )

    @staticmethod
    def _get_handoffs(agent: Agent) -> tuple[Handoff, ...]:
        """把简写 target Agent 归一成可投影、可执行的 Handoff。"""

        normalized: list[Handoff] = []
        for declared_handoff in agent.handoffs:
            if isinstance(declared_handoff, Handoff):
                normalized.append(declared_handoff)
            elif isinstance(declared_handoff, Agent):
                normalized.append(handoff(declared_handoff))
            else:
                raise ValueError(
                    "Agent.handoffs must contain Handoff or Agent values"
                )

        handoff_names = tuple(item.tool_name for item in normalized)
        if len(set(handoff_names)) != len(handoff_names):
            raise ValueError(
                f"agent {agent.name!r} declares duplicate handoff tool names"
            )
        return tuple(normalized)

    @staticmethod
    def _process_model_response(
        *,
        tools: tuple[FunctionTool[Any], ...],
        handoffs: tuple[Handoff, ...],
        response: ModelResponse,
    ) -> ProcessedResponse:
        handoff_map = {item.tool_name: item for item in handoffs}
        function_map = {tool.name: tool for tool in tools}
        run_handoffs: list[ToolRunHandoff] = []
        functions: list[ToolRunFunction] = []
        unknown_tools: list[ToolRunUnknown] = []
        for tool_call in response.message.tool_calls:
            declared_handoff = handoff_map.get(tool_call.name)
            if declared_handoff is not None:
                run_handoffs.append(
                    ToolRunHandoff(
                        tool_call=tool_call,
                        handoff=declared_handoff,
                    )
                )
                continue
            function_tool = function_map.get(tool_call.name)
            if function_tool is None:
                unknown_tools.append(
                    ToolRunUnknown(tool_call=tool_call)
                )
                continue
            functions.append(
                ToolRunFunction(
                    tool_call=tool_call,
                    function_tool=function_tool,
                )
            )
        return ProcessedResponse(
            handoffs=tuple(run_handoffs),
            functions=tuple(functions),
            unknown_tools=tuple(unknown_tools),
        )

    @staticmethod
    def _prepare_request_context(*, preparation, creator, agent, input_state, owner_step,
                                 tool_context, run_item_journal, run_hooks):
        if preparation is None:return input_state
        if hasattr(preparation,'configure_output'):input_state=preparation.configure_output(input_state)
        prepared=preparation.prepare(input_state,owner_step)
        if prepared is not None:
            _,catalog,capability,project,user=AgentRunner._resolve_runtime_context(agent=agent,tool_context=tool_context)
            pending=_PendingCompaction(summary=prepared.summary,recent_messages=(),
                usage_source_model_item_id=None,compactor_invocation_id=prepared.invocation_id,
                summary_item_id=prepared.model_item_id,compacted_message_count=prepared.source_count,
                retained_message_count=len(prepared.messages),mode="within_run",
                projected_messages=prepared.messages,compaction_trigger="request_preflight")
            input_state,_=AgentRunner._create_runtime_context_checkpoint(creator=creator,current_agent=agent,
                input_state=input_state,current_tool_schemas=input_state.tools,capability_catalog=catalog,
                capability_context=capability,project_memory_context=project,user_memory_context=user,
                compaction=pending,run_item_journal=run_item_journal,run_hooks=run_hooks)
        if hasattr(preparation,'configure_output_final'):input_state=preparation.configure_output_final(input_state)
        elif prepared is not None and hasattr(preparation,'configure_output'):input_state=preparation.configure_output(input_state)
        if prepared is not None:preparation.validate(input_state,stage="runner_after_checkpoint")
        return input_state

    @staticmethod
    def _call_model(
        *,
        model: ModelCallable,
        input_state: RunnerStepState,
        current_agent: Agent,
        turn: int,
        run_observation: RunObservationSession,
    ) -> tuple[ModelResponse, ObservationPoint | None]:
        model_messages = (
            input_state.system,
            *input_state.messages,
        )
        started = run_observation.begin_operation()
        try:
            if input_state.response_format is None:
                response = model(
                    model_messages,
                    tools=input_state.tools,
                    max_tokens=input_state.max_output_tokens,
                )
            else:
                response = model(
                    model_messages,
                    tools=input_state.tools,
                    max_tokens=input_state.max_output_tokens,
                    response_format=input_state.response_format,
                )
        except Exception as exc:  # noqa: BLE001 - normalize provider seam
            provider_error = ModelProviderError(str(exc))
            run_observation.record_operation(
                started=started,
                kind="model",
                name="chat",
                agent_name=current_agent.name,
                turn=turn,
                status="error",
                error_type=provider_error.exit_type,
            )
            raise provider_error from exc
        return response, started

    @staticmethod
    def _prepare_agent(
        *,
        agent: Agent,
        tool_context: ToolRunContext | None,
    ) -> tuple[ToolRunner | None, AgentOutputSchema | None]:
        """校验一个 Agent activation，并准备它自己的运行合同。"""

        if not callable(agent.tools):
            agent.get_all_tools(None)
        has_tool_declaration = callable(agent.tools) or bool(agent.tools)
        requires_run_context = (
            has_tool_declaration
            or agent.project_memory_context_resolver is not None
            or agent.user_memory_context_resolver is not None
            or agent.wiki_memory_context_resolver is not None
        )
        if requires_run_context and tool_context is None:
            raise ValueError(
                "tool/context-enabled AgentRunner requires tool_context"
            )
        AgentRunner._get_handoffs(agent)
        tool_runner: ToolRunner | None = None
        if has_tool_declaration:
            if tool_context is None:
                raise AssertionError(
                    "tool_context preflight must run before tool runner"
                )
            tool_runner = agent.tool_runner_creator(tool_context)
            if not isinstance(tool_runner, ToolRunner):
                raise ValueError(
                    "agent.tool_runner_creator must return ToolRunner"
                )

        output_schema = (
            AgentOutputSchema(agent.output_type)
            if agent.output_type not in (None, str)
            else None
        )
        return tool_runner, output_schema

    @staticmethod
    def _create_transfer_step(
        *,
        creator: _RunItemCreator,
        current_agent: Agent,
        final_output: Any,
        new_items: tuple[RunItem, ...],
        input_state: RunnerStepState,
        model_response: ModelResponse,
        cumulative_usage: TokenUsage | None,
        tool_context: ToolRunContext | None,
        run_hooks: RunHooks,
    ) -> tuple[
        RunnerStepResult,
        Agent,
        ToolRunner | None,
        AgentOutputSchema | None,
    ] | None:
        """把任意来源的 Agent final 统一转成 transfer step。"""

        transfer = current_agent.transfer
        if transfer is None:
            return None
        transfer_output = transfer.run(
            TransferInputData(
                previous_agent=current_agent,
                previous_agent_output=final_output,
            )
        )
        AgentRunner._validate_transfer_output(transfer_output)
        target_agent = transfer_output.target_agent
        target_tool_runner, target_output_schema = AgentRunner._prepare_agent(
            agent=target_agent,
            tool_context=tool_context,
        )

        transfer_item = creator.create_flow_transfer(
            current_agent,
            target_agent,
            final_output,
        )
        run_hooks.on_run_item(transfer_item)
        source_end_item = creator.create_agent_end(
            current_agent,
            None,
            end_type="transfer",
        )
        run_hooks.on_run_item(source_end_item)
        target_start_item = creator.create_agent_start(
            target_agent,
            previous_id=transfer_item.item_id,
        )
        run_hooks.on_run_item(target_start_item)
        target_input_item = creator.create_runtime_input(
            target_agent,
            transfer_output.target_agent_input_message,
            reason="transfer",
        )
        run_hooks.on_run_item(target_input_item)

        transfer_step_items: tuple[RunItem, ...] = (
            *new_items,
            transfer_item,
            source_end_item,
            target_start_item,
            target_input_item,
        )
        transfer_run_items = (
            *input_state.run_items,
            *transfer_step_items,
        )
        target_response_format = (
            target_output_schema.response_format()
            if target_output_schema is not None
            and target_agent.use_provider_response_format
            else None
        )
        output_state = AgentRunner._create_runner_step_state(
            run_items=transfer_run_items,
            tools=(),
            max_output_tokens=input_state.max_output_tokens,
            response_format=target_response_format,
            delta_run_items=transfer_step_items,
            previous_step_usage=model_response.usage,
        )
        step_result = RunnerStepResult(
            input_state=input_state,
            model_response=model_response,
            new_items=transfer_step_items,
            output_state=output_state,
            next_step=NextStepTransfer(new_agent=target_agent),
            token_usage=model_response.usage,
        )
        return (
            step_result,
            target_agent,
            target_tool_runner,
            target_output_schema,
        )

    @staticmethod
    def _create_handoff_step(
        *,
        creator: _RunItemCreator,
        current_agent: Agent,
        model_item: ModelGenerationItem,
        run_handoffs: tuple[ToolRunHandoff, ...],
        completed_tool_items: tuple[RunItem, ...],
        input_state: RunnerStepState,
        model_response: ModelResponse,
        cumulative_usage: TokenUsage | None,
        tool_context: ToolRunContext | None,
        run_hooks: RunHooks,
    ) -> tuple[
        RunnerStepResult,
        Agent,
        ToolRunner | None,
        AgentOutputSchema | None,
    ]:
        """在已完成工具事实后，取消额外 handoffs 并切换 target。"""

        if not run_handoffs:
            raise ValueError("handoff step requires at least one handoff")

        canceled_step_items: list[RunItem] = []
        for canceled_handoff in run_handoffs[1:]:
            canceled_tool_call = canceled_handoff.tool_call
            canceled_call_item = creator.create_handoff_call(
                current_agent,
                canceled_tool_call,
            )
            run_hooks.on_run_item(canceled_call_item)
            canceled_output_message: PromptMessage = {
                "role": "tool",
                "tool_call_id": canceled_tool_call.id,
                "content": _MULTIPLE_HANDOFFS_CANCELED_MESSAGE,
            }
            canceled_output_item = creator.create_handoff_output(
                current_agent,
                None,
                canceled_tool_call,
                target_agent_name=canceled_handoff.handoff.agent_name,
                output=_MULTIPLE_HANDOFFS_CANCELED_MESSAGE,
                message=canceled_output_message,
            )
            run_hooks.on_run_item(canceled_output_item)
            canceled_step_items.extend(
                (canceled_call_item, canceled_output_item)
            )

        run_handoff = run_handoffs[0]
        tool_call = run_handoff.tool_call
        handoff_call_item = creator.create_handoff_call(
            current_agent,
            tool_call,
        )
        run_hooks.on_run_item(handoff_call_item)

        target_agent = run_handoff.handoff.invoke(tool_call.arguments)
        target_tool_runner, target_output_schema = AgentRunner._prepare_agent(
            agent=target_agent,
            tool_context=tool_context,
        )
        handoff_message = run_handoff.handoff.get_transfer_message(
            target_agent
        )
        handoff_output_message: PromptMessage = {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": handoff_message,
        }
        handoff_output_item = creator.create_handoff_output(
            current_agent,
            target_agent,
            tool_call,
            target_agent_name=run_handoff.handoff.agent_name,
            output=handoff_message,
            message=handoff_output_message,
        )
        run_hooks.on_run_item(handoff_output_item)

        source_end_item = creator.create_agent_end(
            current_agent,
            None,
            end_type="handoff",
        )
        run_hooks.on_run_item(source_end_item)
        target_start_item = creator.create_agent_start(
            target_agent,
            previous_id=handoff_output_item.item_id,
        )
        run_hooks.on_run_item(target_start_item)

        source_handoff_items: tuple[RunItem, ...] = (
            model_item,
            *completed_tool_items,
            *canceled_step_items,
            handoff_call_item,
            handoff_output_item,
        )
        _, projected_messages = project_model_input(
            (
                *input_state.run_items,
                *source_handoff_items,
            )
        )
        target_input_item = creator.create_handoff_input(
            target_agent,
            projected_messages,
        )
        run_hooks.on_run_item(target_input_item)

        handoff_step_items: tuple[RunItem, ...] = (
            model_item,
            *completed_tool_items,
            *canceled_step_items,
            handoff_call_item,
            handoff_output_item,
            source_end_item,
            target_start_item,
            target_input_item,
        )
        handoff_run_items = (
            *input_state.run_items,
            *handoff_step_items,
        )
        target_response_format = (
            target_output_schema.response_format()
            if target_output_schema is not None
            and target_agent.use_provider_response_format
            else None
        )
        output_state = AgentRunner._create_runner_step_state(
            run_items=handoff_run_items,
            tools=(),
            max_output_tokens=input_state.max_output_tokens,
            response_format=target_response_format,
            delta_run_items=handoff_step_items,
            previous_step_usage=model_response.usage,
        )
        step_result = RunnerStepResult(
            input_state=input_state,
            model_response=model_response,
            new_items=handoff_step_items,
            output_state=output_state,
            next_step=NextStepHandoff(new_agent=target_agent),
            token_usage=model_response.usage,
        )
        return (
            step_result,
            target_agent,
            target_tool_runner,
            target_output_schema,
        )

    @staticmethod
    def _check_output_guardrail(
        *,
        agent: Agent,
        candidate_output: Any,
    ) -> GuardrailFunctionOutput:
        """让 Agent policy 接受 final，或要求当前 Agent 继续。"""

        output_guardrail = agent.output_guardrail
        if output_guardrail is None:
            return GuardrailFunctionOutput(
                final_output=candidate_output,
            )
        return output_guardrail.run(agent, candidate_output)

    @staticmethod
    def _create_guardrail_run_again_step(
        *,
        creator: _RunItemCreator,
        current_agent: Agent,
        guardrail_output: GuardrailFunctionOutput,
        new_items: tuple[RunItem, ...],
        input_state: RunnerStepState,
        model_response: ModelResponse,
        cumulative_usage: TokenUsage | None,
        run_hooks: RunHooks,
    ) -> RunnerStepResult:
        """把 guardrail correction 变成 RuntimeInput + RunAgain。"""

        correction_message = guardrail_output.message
        if correction_message is None:
            raise AssertionError(
                "continuing output guardrail was validated with a message"
            )
        correction_item = creator.create_runtime_input(
            current_agent,
            correction_message,
            reason="output_guardrail",
        )
        run_hooks.on_run_item(correction_item)
        guardrail_step_items: tuple[RunItem, ...] = (
            *new_items,
            correction_item,
        )
        guardrail_run_items = (
            *input_state.run_items,
            *guardrail_step_items,
        )
        output_state = AgentRunner._create_runner_step_state(
            run_items=guardrail_run_items,
            tools=input_state.tools,
            max_output_tokens=input_state.max_output_tokens,
            response_format=input_state.response_format,
            delta_run_items=guardrail_step_items,
            previous_step_usage=model_response.usage,
        )
        return RunnerStepResult(
            input_state=input_state,
            model_response=model_response,
            new_items=guardrail_step_items,
            output_state=output_state,
            next_step=NextStepRunAgain(),
            token_usage=model_response.usage,
        )

    @staticmethod
    def _structured_output_correction_count(
        *,
        run_items: tuple[RunItem, ...],
        active_agent_id: str,
    ) -> int:
        """Count consecutive structured-final corrections since native tool use.

        Some models emit a plain-text continuation before resuming with native
        tool calls. A successful tool-call step proves that the correction was
        consumed as continuation guidance, so it must reset the bounded final
        correction budget. Otherwise a long tool-using Run can exhaust the
        budget well before it actually attempts its final structured value.
        """

        count = 0
        for item in reversed(run_items):
            if item.agent_id != active_agent_id:
                continue
            if isinstance(item, (ToolCallItem, ToolCallOutputItem)):
                break
            if (
                isinstance(item, RuntimeInputItem)
                and item.reason == "output_guardrail"
                and _STRUCTURED_OUTPUT_CORRECTION_MARKER
                in str(item.raw_message.get("content", ""))
            ):
                count += 1
        return count

    @staticmethod
    def _structured_output_correction(
        *,
        error: ModelBehaviorError,
        attempt: int,
    ) -> GuardrailFunctionOutput:
        """要求模型选择原生 tool_calls，或返回 response_format final。"""

        return GuardrailFunctionOutput(
            continue_run_current_agent=True,
            message={
                "role": "user",
                "content": (
                    f"{_STRUCTURED_OUTPUT_CORRECTION_MARKER}\n"
                    f"Correction attempt {attempt}/{_MAX_STRUCTURED_OUTPUT_CORRECTIONS}.\n"
                    f"Runtime validation error: {error}\n"
                    "The previous assistant response was recorded, but it "
                    "was not a valid final value for this Step. Choose "
                    "exactly one next action:\n"
                    "1. If work remains, issue native tool_calls using the "
                    "available tool schemas. Never serialize tool-call "
                    "markup inside assistant content.\n"
                    "2. If work is complete, return exactly one JSON value "
                    "matching response_format, with no Markdown fence, "
                    "prefix, suffix, or commentary.\n"
                    "</runtime-guard>"
                ),
            },
        )

    @staticmethod
    def _validate_transfer_output(
        output: TransferOutputData,
    ) -> None:
        if not isinstance(output.target_agent, Agent):
            raise TypeError(
                "TransferOutputData.target_agent must be Agent"
            )
        message = output.target_agent_input_message
        if message.get("role") != "user":
            raise ValueError(
                "Task 5a transfer input must be one user message"
            )
        if not isinstance(message.get("content"), str):
            raise ValueError(
                "Task 5a transfer input requires string content"
            )
        unsupported_keys = set(message) - {"role", "content"}
        if unsupported_keys:
            raise ValueError(
                "Task 5a transfer input only supports role/content, got "
                f"{sorted(unsupported_keys)!r}"
            )

    @staticmethod
    def _check_for_final_output_from_tools(
        *,
        agent: Agent,
        tool_context: ToolRunContext,
        tool_results: tuple[FunctionToolResult, ...],
    ) -> ToolsToFinalOutputResult:
        """按 Agent 声明判断工具结果是继续回灌，还是直接成为 final。"""

        if not tool_results:
            return NOT_FINAL_OUTPUT
        behavior = agent.tool_use_behavior
        if behavior == "run_llm_again":
            return NOT_FINAL_OUTPUT
        if behavior == "stop_on_first_tool":
            return ToolsToFinalOutputResult(
                is_final_output=True,
                final_output=tool_results[0].output,
            )
        if isinstance(behavior, StopAtTools):
            for result in tool_results:
                if result.tool.name in behavior.stop_at_tool_names:
                    return ToolsToFinalOutputResult(
                        is_final_output=True,
                        final_output=result.output,
                    )
            return NOT_FINAL_OUTPUT
        if callable(behavior):
            return behavior(tool_context, tool_results)
        raise ValueError(
            f"invalid tool_use_behavior for agent {agent.name!r}: "
            f"{behavior!r}"
        )

    @staticmethod
    def _claim_tool_call_ids(
        *,
        tool_calls: tuple[ModelToolCall, ...],
        handled_tool_call_ids: set[str],
    ) -> None:
        """整批声明 call id；任一重复时不得开始本批工具副作用。"""

        batch_ids: set[str] = set()
        for tool_call in tool_calls:
            if (
                tool_call.id in handled_tool_call_ids
                or tool_call.id in batch_ids
            ):
                raise ModelBehaviorError(
                    "model reused tool call id within run: "
                    f"{tool_call.id!r}"
                )
            batch_ids.add(tool_call.id)
        handled_tool_call_ids.update(batch_ids)

    @staticmethod
    def _invoke_function_tool(
        *,
        tool_run: ToolRunFunction,
        tool_context: ToolRunContext,
        tool_call_item_id: str,
        agent_name: str,
        turn: int,
        run_observation: RunObservationSession,
    ) -> ToolResult:
        """执行一次已通过 ToolRunner preflight 的工具调用。"""

        started = run_observation.begin_operation()
        try:
            if tool_run.intercepted_result is not None:
                result = tool_run.intercepted_result
            else:
                result = tool_run.function_tool.invoke(
                    replace(
                        tool_context,
                        tool_call_item_id=tool_call_item_id,
                    ),
                    tool_run.tool_call.arguments,
                )
        except Exception:
            run_observation.record_operation(
                started=started,
                kind="tool",
                name=tool_run.function_tool.name,
                agent_name=agent_name,
                turn=turn,
                call_id=tool_run.tool_call.id,
                item_id=tool_call_item_id,
                status="error",
                error_type="internal_error",
            )
            raise
        run_observation.record_operation(
            started=started,
            kind="tool",
            name=tool_run.function_tool.name,
            agent_name=agent_name,
            turn=turn,
            call_id=tool_run.tool_call.id,
            item_id=tool_call_item_id,
            status="error" if result.is_error else "ok",
            error_type=(
                result.error_type or "tool_error"
                if result.is_error
                else None
            ),
        )
        return result

    @staticmethod
    def _execute_function_tools(
        *,
        tool_runs: tuple[ToolRunFunction, ...],
        tool_context: ToolRunContext,
        tool_call_item_ids: dict[str, str],
        agent_name: str,
        turn: int,
        run_observation: RunObservationSession,
    ) -> tuple[tuple[ToolRunFunction, ToolResult], ...]:
        """先并行无 priority 工具，再按 priority 从高到低顺序执行。

        executor 的真实完成顺序只属于调度层。返回值重新按 provider call
        顺序排列，让 canonical outputs、tool_use_behavior 与下一轮 LLM
        messages 使用同一个稳定配对顺序。
        """

        parallel_tools = tuple(
            tool_run
            for tool_run in tool_runs
            if tool_run.function_tool.sequence_priority is None
        )
        sequential_tools = tuple(
            sorted(
                (
                    tool_run
                    for tool_run in tool_runs
                    if tool_run.function_tool.sequence_priority is not None
                ),
                key=lambda tool_run: (
                    tool_run.function_tool.sequence_priority or 0
                ),
                reverse=True,
            )
        )
        results_by_call_id: dict[str, ToolResult] = {}

        if len(parallel_tools) == 1:
            only_tool = parallel_tools[0]
            results_by_call_id[only_tool.tool_call.id] = (
                AgentRunner._invoke_function_tool(
                    tool_run=only_tool,
                    tool_context=tool_context,
                    tool_call_item_id=tool_call_item_ids[
                        only_tool.tool_call.id
                    ],
                    agent_name=agent_name,
                    turn=turn,
                    run_observation=run_observation,
                )
            )
        elif parallel_tools:
            with ThreadPoolExecutor(
                max_workers=len(parallel_tools),
                thread_name_prefix="agent-tool",
            ) as executor:
                futures_by_call_id = {
                    tool_run.tool_call.id: executor.submit(
                        AgentRunner._invoke_function_tool,
                        tool_run=tool_run,
                        tool_context=tool_context,
                        tool_call_item_id=tool_call_item_ids[
                            tool_run.tool_call.id
                        ],
                        agent_name=agent_name,
                        turn=turn,
                        run_observation=run_observation,
                    )
                    for tool_run in parallel_tools
                }
                for tool_run in parallel_tools:
                    call_id = tool_run.tool_call.id
                    results_by_call_id[call_id] = (
                        futures_by_call_id[call_id].result()
                    )

        for tool_run in sequential_tools:
            results_by_call_id[tool_run.tool_call.id] = (
                AgentRunner._invoke_function_tool(
                    tool_run=tool_run,
                    tool_context=tool_context,
                    tool_call_item_id=tool_call_item_ids[
                        tool_run.tool_call.id
                    ],
                    agent_name=agent_name,
                    turn=turn,
                    run_observation=run_observation,
                )
            )

        return tuple(
            (tool_run, results_by_call_id[tool_run.tool_call.id])
            for tool_run in tool_runs
        )

    @staticmethod
    def run(
        *,
        agent: Agent,
        original_input: RunInput,
        interruption_responses: tuple[InterruptionResponse, ...] = (),
        model: ModelCallable,
        run_hooks: RunHooks,
        run_id: str,
        max_turns: int | None,
        max_output_tokens: int | None,
        tool_context: ToolRunContext | None = None,
        previous_id: str | None = None,
        conversation_context: tuple[PromptMessage, ...] = (),
        previous_context_usage: TokenUsage | None = None,
        run_item_journal: RunItemJournal | None = None,
        run_observer: RunObserver | None = None,
        observation_clock: ObservationClock | None = None,
        request_context_preparation=None,
    ) -> RunResult:
        """执行一次 Runner invocation，并在旁路记录 measurement/envelope。"""

        if isinstance(agent, SingleAgent):
            raise TypeError(
                "SingleAgent must execute through AgentRunner.run_single()"
            )

        observation = RunObservationSession(
            run_id=run_id,
            parent_item_id=previous_id,
            agent_name=agent.name,
            observer=run_observer,
            clock=observation_clock,
        )
        observation.start()
        compaction_session = AsyncCompactionSession()
        try:
            result = AgentRunner._run(
                agent=agent,
                original_input=original_input,
                interruption_responses=interruption_responses,
                model=model,
                run_hooks=run_hooks,
                run_id=run_id,
                max_turns=max_turns,
                max_output_tokens=max_output_tokens,
                tool_context=tool_context,
                previous_id=previous_id,
                conversation_context=conversation_context,
                previous_context_usage=previous_context_usage,
                run_item_journal=run_item_journal,
                run_observation=observation,
                compaction_session=compaction_session,
                request_context_preparation=request_context_preparation,
            )
        except Exception as error:
            observation.finish(
                status="failed",
                error_type=observation_error_type(error),
            )
            raise
        finally:
            compaction_session.close()
        if isinstance(result.run_result_type, RunResultInterrupted):
            observation.finish(status="interrupted", error_type=None)
        else:
            observation.finish(status="completed", error_type=None)
        return result

    @staticmethod
    def run_single(
        *,
        agent: SingleAgent,
        original_input: PromptMessage,
        model: ModelCallable,
        run_hooks: RunHooks,
        run_id: str,
        owner_run_id: str | None = None,
        owner_step: int | None = None,
        max_output_tokens: int | None,
        run_item_journal: RunItemJournal | None = None,
        run_observer: RunObserver | None = None,
        observation_clock: ObservationClock | None = None,
        request_context_preparation=None,
    ) -> SingleAgentResult:
        """执行一次无 Tool 的 SingleAgent；显式 owner 仅用于 Runtime 子调用。"""

        if original_input.get("role") != "user":
            raise ValueError("SingleAgent input must use user role")
        if not isinstance(original_input.get("content"), str):
            raise ValueError("SingleAgent input requires string content")
        unsupported_input_keys = set(original_input) - {"role", "content"}
        if unsupported_input_keys:
            raise ValueError(
                "SingleAgent input only supports role/content, got "
                f"{sorted(unsupported_input_keys)!r}"
            )
        runtime_owned = owner_run_id is not None
        if runtime_owned and not owner_run_id:
            raise ValueError("SingleAgent requires non-empty owner_run_id")
        if not runtime_owned and owner_step is not None:
            raise ValueError("SingleAgent owner_step requires owner_run_id")
        if owner_run_id == run_id:
            raise ValueError(
                "SingleAgent invocation must differ from owner_run_id"
            )
        if runtime_owned and (
            isinstance(owner_step, bool)
            or not isinstance(owner_step, int)
            or owner_step < 1
        ):
            raise ValueError("SingleAgent requires owner_step >= 1")
        if (
            run_item_journal is not None
            and run_item_journal.run_id != run_id
        ):
            raise ValueError(
                "run_item_journal.run_id must match SingleAgent run_id"
            )

        observation = RunObservationSession(
            run_id=run_id,
            parent_item_id=None,
            agent_name=agent.name,
            observer=run_observer,
            clock=observation_clock,
        )
        observation.start()
        creator = _RunItemCreator(run_id=run_id)
        start_item = creator.create_agent_start(
            agent,
            invocation_kind="runtime_preflight" if runtime_owned else "standard",
            owner_run_id=owner_run_id,
            owner_step=owner_step,
        )
        input_item = creator.create_runtime_input(
            agent,
            original_input,
            reason="context_compaction" if runtime_owned else "initial",
            system=start_item.raw_message,
            messages=(original_input,),
            tool_schemas=(),
        )
        run_hooks.on_run_item(start_item)
        run_hooks.on_run_item(input_item)
        initial_items: tuple[RunItem, ...] = (start_item, input_item)
        if run_item_journal is not None:
            run_item_journal.append(initial_items)

        _, output_schema = AgentRunner._prepare_agent(
            agent=agent,
            tool_context=None,
        )
        response_format = (
            output_schema.response_format()
            if output_schema is not None
            and agent.use_provider_response_format
            else None
        )
        input_state = AgentRunner._create_runner_step_state(
            run_items=initial_items,
            tools=(),
            max_output_tokens=max_output_tokens,
            response_format=response_format,
        )

        try:
            try:
                input_state=AgentRunner._prepare_request_context(preparation=request_context_preparation,
                    creator=creator,agent=agent,input_state=input_state,owner_step=1,tool_context=None,
                    run_item_journal=run_item_journal,run_hooks=run_hooks)
                run_hooks.on_before_model_step(input_state)
                model_response, model_started = AgentRunner._call_model(
                    model=model,
                    input_state=input_state,
                    current_agent=agent,
                    turn=1,
                    run_observation=observation,
                )
            except ModelProviderError as error:
                run_hooks.on_run_error(input_state, error, None)
                raise
            model_item = creator.create_model_generation(
                agent,
                _assistant_prompt_message(model_response),
                model_response.usage,
                finish_reason=model_response.finish_reason,
                runtime_context_item_id=next(item.item_id for item in reversed(input_state.run_items) if isinstance(item,RuntimeInputItem) and item.system is not None),
            )
            model_status: OperationStatus = (
                "error"
                if model_response.finish_reason
                in {"content_filter", "length"}
                else "ok"
            )
            run_observation_error = (
                model_response.finish_reason
                if model_status == "error"
                else None
            )
            observation.record_operation(
                started=model_started,
                kind="model",
                name="chat",
                agent_name=agent.name,
                turn=1,
                item_id=model_item.item_id,
                status=model_status,
                error_type=run_observation_error,
                token_usage=model_response.usage,
            )
            run_hooks.on_run_item(model_item)
            run_hooks.on_model_response(
                input_state,
                model_response,
                model_item,
            )

            behavior_error: (
                ModelBehaviorError
                | ModelContentFilterError
                | ModelOutputTruncatedError
                | None
            ) = None
            if model_response.finish_reason == "content_filter":
                behavior_error = ModelContentFilterError(
                    "single-step model output was blocked by content_filter"
                )
            elif model_response.finish_reason == "length":
                behavior_error = ModelOutputTruncatedError(
                    "single-step model output was truncated"
                )
            elif model_response.message.tool_calls:
                behavior_error = ModelBehaviorError(
                    "SingleAgent must not request tools"
                )
            elif model_response.finish_reason != "stop":
                behavior_error = ModelBehaviorError(
                    "SingleAgent requires finish_reason='stop'"
                )
            elif model_response.message.content is None:
                behavior_error = ModelBehaviorError(
                    "SingleAgent requires non-null content"
                )
            if behavior_error is not None:
                if run_item_journal is not None:
                    run_item_journal.append((model_item,))
                run_hooks.on_run_error(
                    input_state,
                    behavior_error,
                    model_item,
                )
                raise behavior_error

            raw_output = model_response.message.content
            if raw_output is None:
                raise AssertionError("single-step content was validated")
            try:
                final_output = (
                    raw_output
                    if output_schema is None
                    else output_schema.validate_json(raw_output)
                )
            except ModelBehaviorError as error:
                if run_item_journal is not None:
                    run_item_journal.append((model_item,))
                run_hooks.on_run_error(input_state, error, model_item)
                raise
            try:
                guardrail_output = AgentRunner._check_output_guardrail(
                    agent=agent,
                    candidate_output=final_output,
                )
            except Exception as exc:  # noqa: BLE001 - normalize policy seam
                guardrail_name = (
                    agent.output_guardrail.get_name()
                    if agent.output_guardrail is not None
                    else "<missing>"
                )
                guardrail_error = OutputGuardrailError(
                    f"output guardrail {guardrail_name!r} failed: {exc}"
                )
                guardrail_error.__cause__ = exc
                if run_item_journal is not None:
                    run_item_journal.append((model_item,))
                run_hooks.on_run_error(
                    input_state,
                    guardrail_error,
                    model_item,
                )
                raise guardrail_error from exc
            if guardrail_output.continue_run_current_agent:
                single_guardrail_error = ModelBehaviorError(
                    "SingleAgent output guardrail must not request RunAgain"
                )
                if run_item_journal is not None:
                    run_item_journal.append((model_item,))
                run_hooks.on_run_error(
                    input_state,
                    single_guardrail_error,
                    model_item,
                )
                raise single_guardrail_error
            final_output = guardrail_output.final_output
            if final_output is None:
                raise AssertionError("accepted SingleAgent output is required")
            end_item = creator.create_agent_end(agent, final_output)
            run_hooks.on_run_item(end_item)
            final_items: tuple[RunItem, ...] = (model_item, end_item)
            output_state = AgentRunner._create_runner_step_state(
                run_items=(*initial_items, *final_items),
                tools=(),
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                delta_run_items=final_items,
                previous_step_usage=model_response.usage,
            )
            step_result = RunnerStepResult(
                input_state=input_state,
                model_response=model_response,
                new_items=final_items,
                output_state=output_state,
                next_step=NextStepFinalOutput(output=final_output),
                token_usage=model_response.usage,
            )
            AgentRunner._record_completed_step(
                step_result=step_result,
                run_item_journal=run_item_journal,
                run_hooks=run_hooks,
            )
        except Exception as error:
            observation.finish(
                status="failed",
                error_type=observation_error_type(error),
            )
            raise

        observation.finish(status="completed", error_type=None)
        return SingleAgentResult(
            invocation_id=run_id,
            original_input=original_input,
            run_items=output_state.run_items,
            final_output=final_output,
            last_agent=agent,
            token_usage=model_response.usage,
            model_item_id=model_item.item_id,
        )

    @staticmethod
    def _run(
        *,
        agent: Agent,
        original_input: RunInput,
        interruption_responses: tuple[InterruptionResponse, ...] = (),
        model: ModelCallable,
        run_hooks: RunHooks,
        run_id: str,
        max_turns: int | None,
        max_output_tokens: int | None,
        tool_context: ToolRunContext | None = None,
        previous_id: str | None = None,
        conversation_context: tuple[PromptMessage, ...] = (),
        previous_context_usage: TokenUsage | None = None,
        run_item_journal: RunItemJournal | None = None,
        run_observation: RunObservationSession,
        compaction_session: AsyncCompactionSession | None = None,
        request_context_preparation=None,
    ) -> RunResult:
        if not run_id:
            raise ValueError("run_id must be non-empty")
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if (
            run_item_journal is not None
            and run_item_journal.run_id != run_id
        ):
            raise ValueError(
                "run_item_journal.run_id must match AgentRunner run_id"
            )
        current_agent = agent
        tool_runner, output_schema = AgentRunner._prepare_agent(
            agent=current_agent,
            tool_context=tool_context,
        )
        response_format = (
            output_schema.response_format()
            if output_schema is not None
            and current_agent.use_provider_response_format
            else None
        )

        if isinstance(original_input, (str, dict)):
            if interruption_responses:
                raise ValueError(
                    "interruption responses require resumed run items"
                )
            if isinstance(original_input, dict):
                if original_input.get("role") != "user" or not isinstance(original_input.get("content"), (str, list)):
                    raise ValueError("user input message must have role=user and str|list content")
                user_message: PromptMessage = {"role": "user", "content": original_input["content"]}
                if isinstance(original_input.get("name"), str):
                    user_message["name"] = original_input["name"]
            else:
                user_message = {"role": "user", "content": original_input}
            creator = _RunItemCreator(run_id=run_id)
            start_item = creator.create_agent_start(
                current_agent,
                context_messages=conversation_context,
                context_usage=previous_context_usage,
                previous_id=previous_id,
            )
            run_hooks.on_run_item(start_item)
            user_item = (
                creator.create_runtime_input(current_agent, user_message, reason="external_event")
                if user_message.get("name") else creator.create_user_input(current_agent, user_message)
            )
            run_hooks.on_run_item(user_item)
            initial_items: tuple[RunItem, ...] = (
                start_item,
                user_item,
            )
            if run_item_journal is not None:
                run_item_journal.append(initial_items)
            input_state = AgentRunner._create_runner_step_state(
                run_items=initial_items,
                tools=(),
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                previous_step_usage=previous_context_usage,
            )
            cumulative_usage: TokenUsage | None = None
            handled_tool_call_ids: set[str] = set()
        else:
            if previous_context_usage is not None:
                raise ValueError(
                    "previous_context_usage cannot be supplied when resuming "
                    "run items"
                )
            if conversation_context:
                raise ValueError(
                    "conversation_context cannot be supplied when resuming "
                    "run items"
                )
            if previous_id is not None:
                raise ValueError(
                    "previous_id cannot be supplied when resuming run items"
                )
            restored_items = tuple(original_input)
            creator = _RunItemCreator.from_run_items(
                run_id=run_id,
                run_items=restored_items,
                current_agent=current_agent,
            )
            if (
                isinstance(restored_items[-1], AgentEndItem)
                and restored_items[-1].end_type == "final_output"
            ):
                raise ValueError("cannot resume a completed run")
            latest_start = AgentRunner._latest_agent_start(restored_items)
            cumulative_usage = AgentRunner._restore_token_usage(
                restored_items
            )
            handled_tool_call_ids = (
                AgentRunner._restore_handled_tool_call_ids(
                    restored_items,
                    active_agent_id=latest_start.agent_id,
                )
            )
            input_state = AgentRunner._create_runner_step_state(
                run_items=restored_items,
                tools=(),
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                previous_step_usage=(
                    AgentRunner._latest_model_usage(restored_items)
                    or latest_start.context_usage
                ),
            )

            unresolved_calls = AgentRunner._find_unresolved_tool_calls(
                restored_items,
                active_agent_id=latest_start.agent_id,
            )
            invalid_unresolved = tuple(
                item
                for item in unresolved_calls
                if not item.requires_interaction
            )
            if invalid_unresolved:
                raise ValueError(
                    "cannot resume unresolved non-interrupted tool calls: "
                    f"{[item.raw_item.id for item in invalid_unresolved]!r}"
                )
            pending_calls = tuple(
                item
                for item in unresolved_calls
                if item.requires_interaction
            )
            if pending_calls and not interruption_responses:
                return RunResult(
                    original_input=original_input,
                    run_items=restored_items,
                    final_output=None,
                    last_agent=current_agent,
                    token_usage=cumulative_usage,
                    turns=0,
                    conversation_context=project_conversation_context(
                        restored_items
                    ),
                    context_usage=(
                        AgentRunner._latest_model_usage(restored_items)
                        or latest_start.context_usage
                    ),
                    run_result_type=RunResultInterrupted(
                        tool_calls=pending_calls
                    ),
                )
            if not pending_calls and interruption_responses:
                raise ValueError(
                    "interruption responses were supplied without pending "
                    "interrupted tool calls"
                )
            if pending_calls:
                input_state = AgentRunner._apply_interruption_responses(
                    creator=creator,
                    current_agent=current_agent,
                    input_state=input_state,
                    pending_calls=pending_calls,
                    responses=interruption_responses,
                    tool_context=tool_context,
                    run_hooks=run_hooks,
                    run_item_journal=run_item_journal,
                    turn=0,
                    run_observation=run_observation,
                )

        # None 明确表示由宿主策略/用户停止控制，不用巨大整数假装无限。
        for turn in count(1) if max_turns is None else range(1, max_turns + 1):
            run_hooks.on_before_model_step(input_state)
            (
                current_tools,
                current_capability_catalog,
                capability_context,
                project_memory_context,
                user_memory_context,
            ) = AgentRunner._resolve_runtime_context(
                agent=current_agent,
                tool_context=tool_context,
            )
            current_handoffs = AgentRunner._get_handoffs(current_agent)
            function_names = {tool.name for tool in current_tools}
            handoff_names = {
                declared_handoff.tool_name
                for declared_handoff in current_handoffs
            }
            overlapping_names = function_names & handoff_names
            if overlapping_names:
                raise ValueError(
                    f"agent {current_agent.name!r} declares FunctionTool and "
                    "Handoff with the same name: "
                    f"{sorted(overlapping_names)!r}"
                )
            current_tool_schemas = (
                *(
                    tool.tool_schema()
                    for tool in current_tools
                ),
                *(
                    declared_handoff.tool_schema()
                    for declared_handoff in current_handoffs
                ),
            )
            if current_tool_schemas != input_state.tools:
                input_state = replace(
                    input_state,
                    tools=current_tool_schemas,
                )
            active_start = AgentRunner._latest_agent_start(
                input_state.run_items
            )
            model_step_number = AgentRunner._next_model_step_number(
                input_state.run_items,
                active_agent_id=active_start.agent_id,
            )
            # 统一 Main Model Step preflight：上一 Step 已完整结束后，
            # 每一次 _call_model() 前都先读取 previous_step_usage；Final /
            # Interrupted 已在进入本循环前 return。
            pending_compaction = AgentRunner._maybe_compact_before_model_step(
                current_agent=current_agent,
                input_state=input_state,
                tool_context=tool_context,
                owner_step=model_step_number,
                compaction_session=compaction_session,
            )
            if pending_compaction is not None:
                # 摘要调用期间项目记忆可能更新；压缩完成后再从当前声明重组目录。
                current_tools, current_capability_catalog, capability_context, project_memory_context, user_memory_context = (
                    AgentRunner._resolve_runtime_context(agent=current_agent, tool_context=tool_context)
                )
                refreshed_names = [tool.name for tool in current_tools]
                if len(set(refreshed_names)) != len(refreshed_names) or set(refreshed_names) & handoff_names:
                    raise ValueError("refreshed tools contain duplicate or handoff-conflicting names")
                current_tool_schemas = (
                    *(tool.tool_schema() for tool in current_tools),
                    *(declared.tool_schema() for declared in current_handoffs),
                )
            input_state, runtime_context_item = (
                AgentRunner._create_runtime_context_checkpoint(
                    creator=creator,
                    current_agent=current_agent,
                    input_state=input_state,
                    current_tool_schemas=current_tool_schemas,
                    capability_catalog=current_capability_catalog,
                    capability_context=capability_context,
                    project_memory_context=project_memory_context,
                    user_memory_context=user_memory_context,
                    compaction=pending_compaction,
                    run_item_journal=run_item_journal,
                    run_hooks=run_hooks,
                )
            )
            try:
                # 摘要也可能消耗宿主预算，压缩后的边界再次检查。
                input_state=AgentRunner._prepare_request_context(preparation=request_context_preparation,
                    creator=creator,agent=current_agent,input_state=input_state,owner_step=model_step_number,tool_context=tool_context,
                    run_item_journal=run_item_journal,run_hooks=run_hooks)
                run_hooks.on_before_model_step(input_state)
                run_hooks.on_before_model_request(input_state, model_step_number=model_step_number,
                                                  after_compaction=pending_compaction is not None)
                model_response, model_started = AgentRunner._call_model(
                    model=model,
                    input_state=input_state,
                    current_agent=current_agent,
                    turn=turn,
                    run_observation=run_observation,
                )
            except ModelProviderError as provider_error:
                run_hooks.on_run_error(input_state, provider_error, None)
                raise
            assistant_message = _assistant_prompt_message(model_response)
            model_item = creator.create_model_generation(
                current_agent,
                assistant_message,
                model_response.usage,
                finish_reason=model_response.finish_reason,
                runtime_context_item_id=next(item.item_id for item in reversed(input_state.run_items) if isinstance(item,RuntimeInputItem) and item.system is not None),
            )
            if model_response.finish_reason in {"content_filter", "length"}:
                model_status: OperationStatus = "error"
                model_error_type = model_response.finish_reason
            else:
                model_status = "ok"
                model_error_type = None
            run_observation.record_operation(
                started=model_started,
                kind="model",
                name="chat",
                agent_name=current_agent.name,
                turn=turn,
                item_id=model_item.item_id,
                status=model_status,
                error_type=model_error_type,
                token_usage=model_response.usage,
            )
            run_hooks.on_run_item(model_item)
            run_hooks.on_model_response(
                input_state,
                model_response,
                model_item,
            )
            cumulative_usage = _add_token_usage(
                cumulative_usage,
                model_response.usage,
            )

            if model_response.finish_reason == "content_filter":
                content_filter_error = ModelContentFilterError(
                    "model output was blocked by finish_reason="
                    "'content_filter'"
                )
                run_hooks.on_run_error(
                    input_state,
                    content_filter_error,
                    model_item,
                )
                raise content_filter_error
            if model_response.finish_reason == "length":
                truncated_error = ModelOutputTruncatedError(
                    "model output was truncated by finish_reason='length'"
                )
                run_hooks.on_run_error(
                    input_state,
                    truncated_error,
                    model_item,
                )
                raise truncated_error

            has_tool_calls = bool(model_response.message.tool_calls)
            if has_tool_calls:
                if (
                    not current_tools
                    and not current_handoffs
                    and not callable(current_agent.tools)
                ):
                    unsupported_tool_error = ModelBehaviorError(
                        "direct-final AgentRunner does not support "
                        "model tool calls"
                    )
                    run_hooks.on_run_error(
                        input_state,
                        unsupported_tool_error,
                        model_item,
                    )
                    raise unsupported_tool_error
                if model_response.finish_reason != "tool_calls":
                    tool_finish_error = ModelBehaviorError(
                        "model returned tool calls but finish_reason was "
                        f"{model_response.finish_reason!r}"
                    )
                    run_hooks.on_run_error(
                        input_state,
                        tool_finish_error,
                        model_item,
                    )
                    raise tool_finish_error
            else:
                if model_response.finish_reason != "stop":
                    finish_reason_error = ModelBehaviorError(
                        "direct-final AgentRunner requires "
                        "finish_reason='stop', "
                        f"got {model_response.finish_reason!r}"
                    )
                    run_hooks.on_run_error(
                        input_state,
                        finish_reason_error,
                        model_item,
                    )
                    raise finish_reason_error
                if model_response.message.content is None:
                    missing_content_error = ModelBehaviorError(
                        "direct-final AgentRunner requires non-null "
                        "assistant content"
                    )
                    run_hooks.on_run_error(
                        input_state,
                        missing_content_error,
                        model_item,
                    )
                    raise missing_content_error

            if has_tool_calls:
                processed_response = AgentRunner._process_model_response(
                    tools=current_tools,
                    handoffs=current_handoffs,
                    response=model_response,
                )
                classified_call_count = (
                    len(processed_response.handoffs)
                    + len(processed_response.functions)
                    + len(processed_response.unknown_tools)
                )
                if classified_call_count < 1:
                    raise ModelBehaviorError(
                        "model requested tool execution but no tool call "
                        "was classified"
                    )
                if not processed_response.has_tools_to_run():
                    raise ModelBehaviorError(
                        "model requested tool execution but no runnable "
                        "tool was classified"
                    )
                response_tool_calls = tuple(
                    model_response.message.tool_calls
                )
                AgentRunner._claim_tool_call_ids(
                    tool_calls=response_tool_calls,
                    handled_tool_call_ids=handled_tool_call_ids,
                )

                if (
                    processed_response.unknown_tools
                    and processed_response.functions
                ):
                    raise ModelBehaviorError(
                        "Task 4 slice 4b does not support multiple tool "
                        "calls when any call is unknown"
                    )

                if len(processed_response.unknown_tools) > 1:
                    raise ModelBehaviorError(
                        "AgentRunner supports at most one unknown tool call "
                        "per model response"
                    )

                if processed_response.functions:
                    if tool_context is None:
                        raise AssertionError(
                            "tool_context preflight must run before tools"
                        )
                    if tool_runner is None:
                        raise AssertionError(
                            "tool runner preflight must run before tools"
                        )
                    checked_functions = tool_runner.check(
                        processed_response.functions,
                    )
                    if len(checked_functions) != len(
                        processed_response.functions
                    ):
                        raise ModelBehaviorError(
                            "ToolRunner must preserve the classified "
                            "tool call count"
                        )
                    if tuple(
                        tool_run.tool_call.id
                        for tool_run in checked_functions
                    ) != tuple(
                        tool_run.tool_call.id
                        for tool_run in processed_response.functions
                    ):
                        raise ModelBehaviorError(
                            "ToolRunner must preserve the classified "
                            "tool call order"
                        )
                    checked_functions = (
                        AgentRunner._prepare_interrupted_tool_runs(
                            checked_functions
                        )
                    )
                else:
                    checked_functions = ()

                tool_step_items_list: list[RunItem] = [model_item]
                function_results: list[FunctionToolResult] = []

                if checked_functions:
                    if tool_context is None:
                        raise AssertionError(
                            "tool_context preflight must run before execution"
                        )
                    tool_call_item_ids: dict[str, str] = {}
                    tool_call_items_by_id: dict[str, ToolCallItem] = {}
                    for tool_run in checked_functions:
                        requires_interaction = (
                            AgentRunner._requires_interaction(tool_run)
                        )
                        tool_call_item = creator.create_tool_call(
                            current_agent,
                            tool_run.tool_call,
                            requires_interaction=requires_interaction,
                        )
                        run_hooks.on_run_item(tool_call_item)
                        tool_step_items_list.append(tool_call_item)
                        tool_call_item_ids[tool_run.tool_call.id] = (
                            tool_call_item.item_id
                        )
                        tool_call_items_by_id[tool_run.tool_call.id] = (
                            tool_call_item
                        )

                    interrupted_functions = tuple(
                        tool_run
                        for tool_run in checked_functions
                        if AgentRunner._requires_interaction(tool_run)
                    )
                    executable_functions = tuple(
                        tool_run
                        for tool_run in checked_functions
                        if not AgentRunner._requires_interaction(tool_run)
                    )

                    executed_tools = AgentRunner._execute_function_tools(
                        tool_runs=executable_functions,
                        tool_context=tool_context,
                        tool_call_item_ids=tool_call_item_ids,
                        agent_name=current_agent.name,
                        turn=turn,
                        run_observation=run_observation,
                    )
                    for tool_run, tool_result in executed_tools:
                        tool_call = tool_run.tool_call
                        tool_message: PromptMessage = {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": _tool_output_content(
                                tool_result.output
                            ),
                        }
                        tool_output_item = creator.create_tool_call_output(
                            current_agent,
                            tool_call,
                            output=tool_result.output,
                            is_error=tool_result.is_error,
                            error_type=tool_result.error_type,
                            message=tool_message,
                        )
                        run_hooks.on_run_item(tool_output_item)
                        tool_step_items_list.append(tool_output_item)
                        function_results.append(
                            FunctionToolResult(
                                tool=tool_run.function_tool,
                                output=tool_result.output,
                                arguments=tool_call.arguments,
                                is_error=tool_result.is_error,
                                error_type=tool_result.error_type,
                            )
                        )

                    if processed_response.handoffs:
                        for tool_run in interrupted_functions:
                            tool_call = tool_run.tool_call
                            canceled_message: PromptMessage = {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": (
                                    _HANDOFF_INTERRUPTED_TOOL_CANCELED_MESSAGE
                                ),
                            }
                            canceled_item = creator.create_tool_call_output(
                                current_agent,
                                tool_call,
                                output=(
                                    _HANDOFF_INTERRUPTED_TOOL_CANCELED_MESSAGE
                                ),
                                is_error=True,
                                error_type="tool_canceled",
                                message=canceled_message,
                            )
                            run_hooks.on_run_item(canceled_item)
                            tool_step_items_list.append(canceled_item)

                    if interrupted_functions and not processed_response.handoffs:
                        interrupted_calls = tuple(
                            tool_call_items_by_id[tool_run.tool_call.id]
                            for tool_run in interrupted_functions
                        )
                        interrupted_step_items = tuple(tool_step_items_list)
                        interrupted_run_items = (
                            *input_state.run_items,
                            *interrupted_step_items,
                        )
                        interrupted_output_state = (
                            AgentRunner._create_runner_step_state(
                                run_items=interrupted_run_items,
                                tools=input_state.tools,
                                max_output_tokens=(
                                    input_state.max_output_tokens
                                ),
                                response_format=input_state.response_format,
                                delta_run_items=interrupted_step_items,
                                previous_step_usage=model_response.usage,
                            )
                        )
                        interrupted_next_step = NextStepInterrupted(
                            tool_calls=interrupted_calls
                        )
                        interrupted_step = RunnerStepResult(
                            input_state=input_state,
                            model_response=model_response,
                            new_items=interrupted_step_items,
                            output_state=interrupted_output_state,
                            next_step=interrupted_next_step,
                            token_usage=model_response.usage,
                        )
                        AgentRunner._record_completed_step(
                            step_result=interrupted_step,
                            run_item_journal=run_item_journal,
                            run_hooks=run_hooks,
                        )
                        return RunResult(
                            original_input=original_input,
                            run_items=interrupted_run_items,
                            final_output=None,
                            last_agent=current_agent,
                            token_usage=cumulative_usage,
                            turns=turn,
                            conversation_context=project_conversation_context(
                                interrupted_run_items
                            ),
                            context_usage=model_response.usage,
                            run_result_type=RunResultInterrupted(
                                tool_calls=interrupted_calls
                            ),
                        )
                elif processed_response.unknown_tools:
                    unknown_tool = processed_response.unknown_tools[0]
                    tool_call = unknown_tool.tool_call
                    tool_call_item = creator.create_tool_call(
                        current_agent,
                        tool_call,
                    )
                    run_hooks.on_run_item(tool_call_item)
                    tool_result = ToolResult(
                        output=f"tool call {tool_call.name} not found",
                        is_error=True,
                        error_type="unknown_tool",
                    )
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": _tool_output_content(tool_result.output),
                    }
                    tool_output_item = creator.create_tool_call_output(
                        current_agent,
                        tool_call,
                        output=tool_result.output,
                        is_error=tool_result.is_error,
                        error_type=tool_result.error_type,
                        message=tool_message,
                    )
                    run_hooks.on_run_item(tool_output_item)
                    tool_step_items_list.extend(
                        (tool_call_item, tool_output_item)
                    )

                tool_step_items = tuple(tool_step_items_list)

                if processed_response.handoffs:
                    (
                        step_result,
                        current_agent,
                        tool_runner,
                        output_schema,
                    ) = AgentRunner._create_handoff_step(
                        creator=creator,
                        current_agent=current_agent,
                        model_item=model_item,
                        run_handoffs=processed_response.handoffs,
                        completed_tool_items=tool_step_items[1:],
                        input_state=input_state,
                        model_response=model_response,
                        cumulative_usage=cumulative_usage,
                        tool_context=tool_context,
                        run_hooks=run_hooks,
                    )
                    AgentRunner._record_completed_step(
                        step_result=step_result,
                        run_item_journal=run_item_journal,
                        run_hooks=run_hooks,
                    )
                    handled_tool_call_ids = set()
                    input_state = step_result.output_state
                    continue

                tool_final = NOT_FINAL_OUTPUT
                if function_results:
                    if tool_context is None:
                        raise AssertionError(
                            "tool_context preflight must run before behavior"
                        )
                    tool_final = (
                        AgentRunner._check_for_final_output_from_tools(
                            agent=current_agent,
                            tool_context=tool_context,
                            tool_results=tuple(function_results),
                        )
                    )

                if tool_final.is_final_output:
                    if tool_final.final_output is None:
                        raise ModelBehaviorError(
                            "tool_use_behavior returned final without output"
                        )
                    guardrail_output = (
                        AgentRunner._check_output_guardrail(
                            agent=current_agent,
                            candidate_output=tool_final.final_output,
                        )
                    )
                    if guardrail_output.continue_run_current_agent:
                        step_result = (
                            AgentRunner._create_guardrail_run_again_step(
                                creator=creator,
                                current_agent=current_agent,
                                guardrail_output=guardrail_output,
                                new_items=tool_step_items,
                                input_state=input_state,
                                model_response=model_response,
                                cumulative_usage=cumulative_usage,
                                run_hooks=run_hooks,
                            )
                        )
                        AgentRunner._record_completed_step(
                            step_result=step_result,
                            run_item_journal=run_item_journal,
                            run_hooks=run_hooks,
                        )
                        input_state = step_result.output_state
                        continue
                    final_output = guardrail_output.final_output
                    if final_output is None:
                        raise AssertionError(
                            "accepted output guardrail was validated with output"
                        )
                    transfer_transition = AgentRunner._create_transfer_step(
                        creator=creator,
                        current_agent=current_agent,
                        final_output=final_output,
                        new_items=tool_step_items,
                        input_state=input_state,
                        model_response=model_response,
                        cumulative_usage=cumulative_usage,
                        tool_context=tool_context,
                        run_hooks=run_hooks,
                    )
                    if transfer_transition is not None:
                        (
                            step_result,
                            current_agent,
                            tool_runner,
                            output_schema,
                        ) = transfer_transition
                        AgentRunner._record_completed_step(
                            step_result=step_result,
                            run_item_journal=run_item_journal,
                            run_hooks=run_hooks,
                        )
                        handled_tool_call_ids = set()
                        input_state = step_result.output_state
                        continue

                    end_item = creator.create_agent_end(
                        current_agent,
                        final_output,
                    )
                    run_hooks.on_run_item(end_item)
                    new_items: tuple[RunItem, ...] = (
                        *tool_step_items,
                        end_item,
                    )
                    run_items = (
                        *input_state.run_items,
                        *new_items,
                    )
                    next_step = NextStepFinalOutput(
                        output=final_output,
                    )
                    output_state = AgentRunner._create_runner_step_state(
                        run_items=run_items,
                        tools=input_state.tools,
                        max_output_tokens=input_state.max_output_tokens,
                        response_format=input_state.response_format,
                        delta_run_items=new_items,
                        previous_step_usage=model_response.usage,
                    )
                    step_result = RunnerStepResult(
                        input_state=input_state,
                        model_response=model_response,
                        new_items=new_items,
                        output_state=output_state,
                        next_step=next_step,
                        token_usage=model_response.usage,
                    )
                    AgentRunner._record_completed_step(
                        step_result=step_result,
                        run_item_journal=run_item_journal,
                        run_hooks=run_hooks,
                    )
                    return RunResult(
                        original_input=original_input,
                        run_items=run_items,
                        final_output=final_output,
                        last_agent=current_agent,
                        token_usage=cumulative_usage,
                        turns=turn,
                        conversation_context=project_conversation_context(
                            run_items
                        ),
                        context_usage=model_response.usage,
                    )

                new_items = tool_step_items
                tool_run_items = (
                    *input_state.run_items,
                    *new_items,
                )
                output_state = AgentRunner._create_runner_step_state(
                    run_items=tool_run_items,
                    tools=input_state.tools,
                    max_output_tokens=input_state.max_output_tokens,
                    response_format=input_state.response_format,
                    delta_run_items=new_items,
                    previous_step_usage=model_response.usage,
                )
                step_result = RunnerStepResult(
                    input_state=input_state,
                    model_response=model_response,
                    new_items=new_items,
                    output_state=output_state,
                    next_step=NextStepRunAgain(),
                    token_usage=model_response.usage,
                )
                AgentRunner._record_completed_step(
                    step_result=step_result,
                    run_item_journal=run_item_journal,
                    run_hooks=run_hooks,
                )
                input_state = output_state
                continue

            raw_output = model_response.message.content
            if raw_output is None:
                raise AssertionError(
                    "non-null final content was checked before item creation"
                )
            if output_schema is None:
                final_output = raw_output
            else:
                try:
                    final_output = output_schema.validate_json(raw_output)
                except ModelBehaviorError as exc:
                    correction_count = (
                        AgentRunner._structured_output_correction_count(
                            run_items=input_state.run_items,
                            active_agent_id=model_item.agent_id,
                        )
                    )
                    if correction_count < _MAX_STRUCTURED_OUTPUT_CORRECTIONS:
                        step_result = (
                            AgentRunner._create_guardrail_run_again_step(
                                creator=creator,
                                current_agent=current_agent,
                                guardrail_output=(
                                    AgentRunner._structured_output_correction(
                                        error=exc,
                                        attempt=correction_count + 1,
                                    )
                                ),
                                new_items=(model_item,),
                                input_state=input_state,
                                model_response=model_response,
                                cumulative_usage=cumulative_usage,
                                run_hooks=run_hooks,
                            )
                        )
                        AgentRunner._record_completed_step(
                            step_result=step_result,
                            run_item_journal=run_item_journal,
                            run_hooks=run_hooks,
                        )
                        input_state = step_result.output_state
                        continue
                    # 该 ModelGeneration 已真实发生。超过 bounded correction
                    # budget 后不再循环，但必须先写 canonical RunItems 供回溯。
                    if run_item_journal is not None:
                        run_item_journal.append((model_item,))
                    run_hooks.on_run_error(
                        input_state,
                        exc,
                        model_item,
                    )
                    raise

            try:
                guardrail_output = AgentRunner._check_output_guardrail(
                    agent=current_agent,
                    candidate_output=final_output,
                )
            except Exception as exc:  # noqa: BLE001 - normalize policy seam
                guardrail_name = (
                    current_agent.output_guardrail.get_name()
                    if current_agent.output_guardrail is not None
                    else "<missing>"
                )
                guardrail_error = OutputGuardrailError(
                    f"output guardrail {guardrail_name!r} failed: {exc}"
                )
                guardrail_error.__cause__ = exc
                run_hooks.on_run_error(
                    input_state,
                    guardrail_error,
                    model_item,
                )
                raise guardrail_error from exc
            if guardrail_output.continue_run_current_agent:
                step_result = (
                    AgentRunner._create_guardrail_run_again_step(
                        creator=creator,
                        current_agent=current_agent,
                        guardrail_output=guardrail_output,
                        new_items=(model_item,),
                        input_state=input_state,
                        model_response=model_response,
                        cumulative_usage=cumulative_usage,
                        run_hooks=run_hooks,
                    )
                )
                AgentRunner._record_completed_step(
                    step_result=step_result,
                    run_item_journal=run_item_journal,
                    run_hooks=run_hooks,
                )
                input_state = step_result.output_state
                continue
            final_output = guardrail_output.final_output
            if final_output is None:
                raise AssertionError(
                    "accepted output guardrail was validated with output"
                )

            transfer_transition = AgentRunner._create_transfer_step(
                creator=creator,
                current_agent=current_agent,
                final_output=final_output,
                new_items=(model_item,),
                input_state=input_state,
                model_response=model_response,
                cumulative_usage=cumulative_usage,
                tool_context=tool_context,
                run_hooks=run_hooks,
            )
            if transfer_transition is not None:
                (
                    step_result,
                    current_agent,
                    tool_runner,
                    output_schema,
                ) = transfer_transition
                AgentRunner._record_completed_step(
                    step_result=step_result,
                    run_item_journal=run_item_journal,
                    run_hooks=run_hooks,
                )
                handled_tool_call_ids = set()
                input_state = step_result.output_state
                continue

            end_item = creator.create_agent_end(
                current_agent,
                final_output,
            )
            run_hooks.on_run_item(end_item)

            final_step_items: tuple[RunItem, ...] = (
                model_item,
                end_item,
            )
            run_items = (
                *input_state.run_items,
                *final_step_items,
            )
            next_step = NextStepFinalOutput(output=final_output)
            output_state = AgentRunner._create_runner_step_state(
                run_items=run_items,
                tools=input_state.tools,
                max_output_tokens=input_state.max_output_tokens,
                response_format=input_state.response_format,
                delta_run_items=final_step_items,
                previous_step_usage=model_response.usage,
            )
            step_result = RunnerStepResult(
                input_state=input_state,
                model_response=model_response,
                new_items=final_step_items,
                output_state=output_state,
                next_step=next_step,
                token_usage=model_response.usage,
            )
            AgentRunner._record_completed_step(
                step_result=step_result,
                run_item_journal=run_item_journal,
                run_hooks=run_hooks,
            )

            return RunResult(
                original_input=original_input,
                run_items=run_items,
                final_output=final_output,
                last_agent=current_agent,
                token_usage=cumulative_usage,
                turns=turn,
                conversation_context=project_conversation_context(run_items),
                context_usage=model_response.usage,
            )

        max_turns_error = MaxTurnsExceededError(
            f"AgentRunner exceeded max_turns={max_turns} "
            "before producing final output"
        )
        run_hooks.on_run_error(input_state, max_turns_error, None)
        raise max_turns_error
