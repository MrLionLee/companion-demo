"""RunItem 的可替换持久化端口与本地 JSONL 适配器。"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias, cast

from agent_harness.core.runtime.agent import Agent
from agent_harness.core.runtime.capability import (
    CapabilityCatalog,
    PluginCatalogEntry,
    SkillCatalogEntry,
)
from agent_harness.core.runtime.items import (
    AgentInvocationKind,
    ContextInjectionReason,
    RunItem,
    RunItemOrigin,
    AgentEndItem,
    AgentStartItem,
    FlowTransferItem,
    HandoffCallItem,
    HandoffInputItem,
    HandoffOutputItem,
    ModelGenerationItem,
    RuntimeInputItem,
    ToolCallItem,
    ToolCallOutput,
    ToolCallOutputItem,
    UserInputItem,
    validate_run_item_sequence,
)
from agent_harness.core.runtime.output import serialize_final_output
from agent_harness.llm import ModelToolCall, PromptMessage, TokenUsage, ToolSchema


_JOURNAL_VERSION = 4
_BASE_ITEM_KEYS = {
    "type",
    "item_id",
    "agent_id",
    "agent_name",
    "origin",
}

AgentResolver: TypeAlias = Callable[[str], Agent]


class RunItemJournal(Protocol):
    """Runner 只依赖的增量 checkpoint 端口。"""

    run_id: str

    def append(self, items: tuple[RunItem, ...]) -> None:
        """幂等追加一个已经完成的 canonical item batch。"""

    def load(self, agent_resolver: AgentResolver) -> tuple[RunItem, ...]:
        """读取完整 RunItems，并用当前代码声明恢复 Agent 引用。"""


def _expect_keys(
    value: dict[str, Any],
    *,
    expected: set[str],
    label: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} has invalid fields: expected {sorted(expected)!r}, "
            f"got {sorted(actual)!r}"
        )


def _require_object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in value
    ):
        raise ValueError(f"{label} must be a JSON object")
    return cast(dict[str, Any], value)


def _require_string(
    value: Any,
    *,
    label: str,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{label} must be non-empty")
    return value


def _require_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _decode_context_injection_reason(
    value: Any,
) -> ContextInjectionReason | None:
    if value is None:
        return None
    if value not in {
        "cold_context",
        "post_compact",
        "catalog_refresh",
        "step_snapshot",
    }:
        raise ValueError("runtime_input_item.injection_reason is invalid")
    return cast(ContextInjectionReason, value)


def _decode_compaction_mode(
    value: Any,
) -> Literal["within_run", "within_one_turn"] | None:
    if value is None:
        return None
    if value not in {"within_run", "within_one_turn"}:
        raise ValueError("runtime_input_item.compaction_mode is invalid")
    return cast(Literal["within_run", "within_one_turn"], value)


def _json_value(value: Any, *, label: str) -> Any:
    """把 typed output 转成 JSON value；不对未知对象偷偷 stringify。"""

    normalized = serialize_final_output(value)
    if normalized is None or isinstance(normalized, (str, bool, int)):
        return normalized
    if isinstance(normalized, float):
        if not math.isfinite(normalized):
            raise ValueError(f"{label} must not contain NaN or Infinity")
        return normalized
    if isinstance(normalized, (list, tuple)):
        return [
            _json_value(item, label=f"{label}[]")
            for item in normalized
        ]
    if isinstance(normalized, dict):
        result: dict[str, Any] = {}
        for key, item in normalized.items():
            if not isinstance(key, str):
                raise ValueError(f"{label} object keys must be strings")
            result[key] = _json_value(
                item,
                label=f"{label}.{key}",
            )
        return result
    raise ValueError(
        f"{label} contains unsupported value {type(normalized).__name__}"
    )


def _serialize_prompt_message(message: PromptMessage) -> dict[str, Any]:
    serialized = _json_value(message, label="raw_message")
    if not isinstance(serialized, dict):
        raise ValueError("raw_message must serialize to a JSON object")
    return cast(dict[str, Any], serialized)


def _serialize_model_tool_call(call: ModelToolCall) -> dict[str, str]:
    return {
        "id": call.id,
        "name": call.name,
        "arguments": call.arguments,
    }


def _serialize_tool_output(output: ToolCallOutput) -> dict[str, Any]:
    return {
        "call_id": output.call_id,
        "name": output.name,
        "arguments": output.arguments,
        "output": _json_value(output.output, label="tool output"),
        "is_error": output.is_error,
        "error_type": output.error_type,
    }


def _serialize_token_usage(
    usage: TokenUsage | None,
) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _serialize_capability_catalog(
    catalog: CapabilityCatalog,
) -> dict[str, Any]:
    return {
        "skills": [
            {
                "name": entry.name,
                "description": entry.description,
                "requires_plugins": list(entry.requires_plugins),
                "enable_mode": entry.enable_mode,
            }
            for entry in catalog.skills
        ],
        "plugins": [
            {
                "name": entry.name,
                "description": entry.description,
                "enabled": entry.enabled,
                "required_inputs": list(entry.required_inputs),
                "tool_names": list(entry.tool_names),
                "linked_skill_names": list(entry.linked_skill_names),
            }
            for entry in catalog.plugins
        ],
    }


def _serialize_item(item: RunItem) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": item.type,
        "item_id": item.item_id,
        "agent_id": item.agent_id,
        "agent_name": item.agent_name,
        "origin": item.origin,
    }
    if isinstance(item, AgentStartItem):
        payload.update(
            {
                "agent_ref": item.agent.name,
                "raw_message": _serialize_prompt_message(
                    item.raw_message
                ),
                "context_messages": [
                    _serialize_prompt_message(message)
                    for message in item.context_messages
                ],
                "context_usage": _serialize_token_usage(
                    item.context_usage
                ),
                "previous_id": item.previous_id,
            }
        )
        if item.invocation_kind != "standard":
            payload.update(
                {
                    "invocation_kind": item.invocation_kind,
                    "owner_run_id": item.owner_run_id,
                    "owner_step": item.owner_step,
                }
            )
    elif isinstance(item, UserInputItem):
        payload["raw_message"] = _serialize_prompt_message(
            item.raw_message
        )
        if item.input_id is not None:
            payload["input_id"] = item.input_id
    elif isinstance(item, RuntimeInputItem):
        payload.update(
            {
                "raw_message": _serialize_prompt_message(
                    item.raw_message
                ),
                "reason": item.reason,
            }
        )
        if item.capability_catalog is not None:
            payload["capability_catalog"] = _serialize_capability_catalog(
                item.capability_catalog
            )
        if item.capability_context is not None:
            payload["capability_context"] = item.capability_context
        if item.project_memory_context is not None:
            payload["project_memory_context"] = item.project_memory_context
        if item.user_memory_context is not None:
            payload["user_memory_context"] = item.user_memory_context
        if item.wiki_memory_context is not None:
            payload["wiki_memory_context"] = item.wiki_memory_context
        if item.injection_reason is not None:
            payload["injection_reason"] = item.injection_reason
        if item.system is not None:
            payload["system"] = _serialize_prompt_message(item.system)
            payload["messages"] = [
                _serialize_prompt_message(message)
                for message in item.messages or ()
            ]
            payload["tool_schemas"] = _json_value(
                item.tool_schemas or (),
                label="runtime_input_item.tool_schemas",
            )
        if item.compaction_mode is not None:
            payload.update(
                {
                    "usage_source_model_item_id": (
                        item.usage_source_model_item_id
                    ),
                    "compactor_invocation_id": (
                        item.compactor_invocation_id
                    ),
                    "summary_item_id": item.summary_item_id,
                    "compacted_message_count": (
                        item.compacted_message_count
                    ),
                    "retained_message_count": item.retained_message_count,
                    "compaction_mode": item.compaction_mode,
                    **({"compaction_trigger": item.compaction_trigger} if item.compaction_trigger else {}),
                }
            )
    elif isinstance(item, ModelGenerationItem):
        payload.update(
            {
                "raw_message": _serialize_prompt_message(
                    item.raw_message
                ),
                "runtime_context_item_id": item.runtime_context_item_id,
                "finish_reason": item.finish_reason,
                "token_usage": _serialize_token_usage(item.token_usage),
            }
        )
    elif isinstance(item, ToolCallItem):
        payload.update(
            {
                "raw_item": _serialize_model_tool_call(item.raw_item),
                "requires_interaction": item.requires_interaction,
            }
        )
    elif isinstance(item, HandoffCallItem):
        payload["raw_item"] = _serialize_model_tool_call(item.raw_item)
    elif isinstance(item, ToolCallOutputItem):
        payload.update(
            {
                "raw_item": _serialize_tool_output(item.raw_item),
                "raw_message": _serialize_prompt_message(
                    item.raw_message
                ),
            }
        )
    elif isinstance(item, HandoffOutputItem):
        payload.update(
            {
                "target_agent_name": item.target_agent_name,
                "target_agent_ref": (
                    item.target_agent.name
                    if item.target_agent is not None
                    else None
                ),
                "raw_item": _serialize_tool_output(item.raw_item),
                "raw_message": _serialize_prompt_message(
                    item.raw_message
                ),
            }
        )
    elif isinstance(item, HandoffInputItem):
        payload["raw_message"] = [
            _serialize_prompt_message(message)
            for message in item.raw_message
        ]
    elif isinstance(item, FlowTransferItem):
        payload.update(
            {
                "target_agent_ref": item.target_agent.name,
                "source_output": _json_value(
                    item.source_output,
                    label="transfer source_output",
                ),
            }
        )
    elif isinstance(item, AgentEndItem):
        payload.update(
            {
                "end_type": item.end_type,
                "output": _json_value(
                    item.output,
                    label="agent end output",
                ),
            }
        )
    else:
        raise TypeError(f"unsupported RunItem type: {type(item).__name__}")
    return payload


def _decode_prompt_message(
    value: Any,
    *,
    label: str,
    expected_role: str | None = None,
) -> PromptMessage:
    message = _require_object(value, label=label)
    allowed_keys = {"role", "content", "tool_calls", "tool_call_id", "name"}
    extra_keys = set(message) - allowed_keys
    if extra_keys:
        raise ValueError(
            f"{label} has unsupported fields: {sorted(extra_keys)!r}"
        )
    role = _require_string(message.get("role"), label=f"{label}.role")
    if "name" in message:
        _require_string(message["name"], label=f"{label}.name")
    if role not in {"system", "user", "assistant", "tool"}:
        raise ValueError(f"{label}.role is invalid: {role!r}")
    if expected_role is not None and role != expected_role:
        raise ValueError(
            f"{label}.role must be {expected_role!r}, got {role!r}"
        )
    content = message.get("content")
    if "content" in message and not (content is None or isinstance(content, str)):
        # 用户消息允许多模态列表：每段是 {type: text, text} 或 {type: image_url, image_url: {url}}
        if role != "user" or not isinstance(content, list) or not all(
            isinstance(part, dict) and part.get("type") in {"text", "image_url"} for part in content
        ):
            raise ValueError(f"{label}.content must be string, null, or a user multimodal list")
    if "tool_call_id" in message:
        _require_string(
            message["tool_call_id"],
            label=f"{label}.tool_call_id",
        )
    if "tool_calls" in message:
        tool_calls = message["tool_calls"]
        if not isinstance(tool_calls, list):
            raise ValueError(f"{label}.tool_calls must be an array")
        for index, raw_call in enumerate(tool_calls):
            call_label = f"{label}.tool_calls[{index}]"
            call = _require_object(raw_call, label=call_label)
            _expect_keys(
                call,
                expected={"id", "type", "function"},
                label=call_label,
            )
            _require_string(call["id"], label=f"{call_label}.id")
            if call["type"] != "function":
                raise ValueError(f"{call_label}.type must be 'function'")
            function = _require_object(
                call["function"],
                label=f"{call_label}.function",
            )
            _expect_keys(
                function,
                expected={"name", "arguments"},
                label=f"{call_label}.function",
            )
            _require_string(
                function["name"],
                label=f"{call_label}.function.name",
            )
            _require_string(
                function["arguments"],
                label=f"{call_label}.function.arguments",
                allow_empty=True,
            )
    return cast(PromptMessage, deepcopy(message))


def _decode_model_tool_call(value: Any, *, label: str) -> ModelToolCall:
    raw_call = _require_object(value, label=label)
    _expect_keys(
        raw_call,
        expected={"id", "name", "arguments"},
        label=label,
    )
    return ModelToolCall(
        id=_require_string(raw_call["id"], label=f"{label}.id"),
        name=_require_string(raw_call["name"], label=f"{label}.name"),
        arguments=_require_string(
            raw_call["arguments"],
            label=f"{label}.arguments",
            allow_empty=True,
        ),
    )


def _decode_tool_output(value: Any, *, label: str) -> ToolCallOutput:
    raw_output = _require_object(value, label=label)
    _expect_keys(
        raw_output,
        expected={
            "call_id",
            "name",
            "arguments",
            "output",
            "is_error",
            "error_type",
        },
        label=label,
    )
    is_error = raw_output["is_error"]
    if not isinstance(is_error, bool):
        raise ValueError(f"{label}.is_error must be boolean")
    error_type = raw_output["error_type"]
    if error_type is not None and not isinstance(error_type, str):
        raise ValueError(f"{label}.error_type must be string or null")
    return ToolCallOutput(
        call_id=_require_string(
            raw_output["call_id"],
            label=f"{label}.call_id",
        ),
        name=_require_string(raw_output["name"], label=f"{label}.name"),
        arguments=_require_string(
            raw_output["arguments"],
            label=f"{label}.arguments",
            allow_empty=True,
        ),
        output=deepcopy(raw_output["output"]),
        is_error=is_error,
        error_type=error_type,
    )


def _decode_token_usage(value: Any, *, label: str) -> TokenUsage | None:
    if value is None:
        return None
    raw_usage = _require_object(value, label=label)
    _expect_keys(
        raw_usage,
        expected={"prompt_tokens", "completion_tokens", "total_tokens"},
        label=label,
    )
    counts: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = raw_usage[key]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{label}.{key} must be a non-negative integer")
        counts[key] = count
    return TokenUsage(
        prompt_tokens=counts["prompt_tokens"],
        completion_tokens=counts["completion_tokens"],
        total_tokens=counts["total_tokens"],
    )


def _decode_string_array(value: Any, *, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return tuple(
        _require_string(item, label=f"{label}[{index}]")
        for index, item in enumerate(value)
    )


def _decode_tool_schemas(value: Any) -> tuple[ToolSchema, ...]:
    if not isinstance(value, list):
        raise ValueError("runtime_input_item.tool_schemas must be an array")
    return tuple(
        deepcopy(
            _require_object(
                schema,
                label=f"runtime_input_item.tool_schemas[{index}]",
            )
        )
        for index, schema in enumerate(value)
    )


def _decode_capability_catalog(value: Any) -> CapabilityCatalog:
    catalog = _require_object(
        value,
        label="runtime_input_item.capability_catalog",
    )
    _expect_keys(
        catalog,
        expected={"skills", "plugins"},
        label="runtime_input_item.capability_catalog",
    )
    raw_skills = catalog["skills"]
    raw_plugins = catalog["plugins"]
    if not isinstance(raw_skills, list):
        raise ValueError("capability_catalog.skills must be an array")
    if not isinstance(raw_plugins, list):
        raise ValueError("capability_catalog.plugins must be an array")

    skills: list[SkillCatalogEntry] = []
    for index, value_item in enumerate(raw_skills):
        label = f"capability_catalog.skills[{index}]"
        item = _require_object(value_item, label=label)
        _expect_keys(
            item,
            expected={
                "name",
                "description",
                "requires_plugins",
                "enable_mode",
            },
            label=label,
        )
        skills.append(
            SkillCatalogEntry(
                name=_require_string(item["name"], label=f"{label}.name"),
                description=_require_string(
                    item["description"],
                    label=f"{label}.description",
                    allow_empty=True,
                ),
                requires_plugins=_decode_string_array(
                    item["requires_plugins"],
                    label=f"{label}.requires_plugins",
                ),
                enable_mode=_require_string(
                    item["enable_mode"],
                    label=f"{label}.enable_mode",
                ),
            )
        )

    plugins: list[PluginCatalogEntry] = []
    for index, value_item in enumerate(raw_plugins):
        label = f"capability_catalog.plugins[{index}]"
        item = _require_object(value_item, label=label)
        expected_keys = {
            "name",
            "description",
            "enabled",
            "required_inputs",
            "tool_names",
            "linked_skill_names",
        }
        _expect_keys(item, expected=expected_keys, label=label)
        enabled = item["enabled"]
        if not isinstance(enabled, bool):
            raise ValueError(f"{label}.enabled must be boolean")
        plugins.append(
            PluginCatalogEntry(
                name=_require_string(item["name"], label=f"{label}.name"),
                description=_require_string(
                    item["description"],
                    label=f"{label}.description",
                    allow_empty=True,
                ),
                enabled=enabled,
                required_inputs=_decode_string_array(
                    item["required_inputs"],
                    label=f"{label}.required_inputs",
                ),
                tool_names=_decode_string_array(
                    item["tool_names"],
                    label=f"{label}.tool_names",
                ),
                linked_skill_names=_decode_string_array(
                    item["linked_skill_names"],
                    label=f"{label}.linked_skill_names",
                ),
            )
        )

    return CapabilityCatalog(
        skills=tuple(skills),
        plugins=tuple(plugins),
    )


def _resolve_agent(
    name: str,
    *,
    resolver: AgentResolver,
    cache: dict[str, Agent],
) -> Agent:
    cached = cache.get(name)
    if cached is not None:
        return cached
    try:
        agent = resolver(name)
    except Exception as exc:  # noqa: BLE001 - journal boundary wraps resolver
        raise ValueError(f"cannot resolve agent {name!r}") from exc
    if not isinstance(agent, Agent):
        raise ValueError(f"agent resolver returned non-Agent for {name!r}")
    if agent.name != name:
        raise ValueError(
            "agent resolver returned a mismatched declaration: "
            f"expected {name!r}, got {agent.name!r}"
        )
    cache[name] = agent
    return agent


def _decode_common(
    payload: dict[str, Any],
) -> tuple[str, str, str, RunItemOrigin]:
    item_id = _require_string(payload["item_id"], label="item.item_id")
    agent_id = _require_string(payload["agent_id"], label="item.agent_id")
    agent_name = _require_string(
        payload["agent_name"],
        label="item.agent_name",
    )
    origin = payload["origin"]
    if origin not in {"input", "generated", "lifecycle"}:
        raise ValueError(f"item.origin is invalid: {origin!r}")
    return item_id, agent_id, agent_name, cast(RunItemOrigin, origin)


def _deserialize_item(
    payload: dict[str, Any],
    *,
    resolver: AgentResolver,
    agent_cache: dict[str, Agent],
) -> RunItem:
    item_type = _require_string(payload.get("type"), label="item.type")
    common = _decode_common(payload)
    item_id, agent_id, agent_name, origin = common

    if item_type == "agent_start_item":
        standard_keys = _BASE_ITEM_KEYS | {
            "agent_ref",
            "raw_message",
            "context_messages",
            "context_usage",
            "previous_id",
        }
        runtime_preflight_keys = standard_keys | {
            "invocation_kind",
            "owner_run_id",
            "owner_step",
        }
        invocation_kind = payload.get("invocation_kind", "standard")
        if invocation_kind not in {"standard", "runtime_preflight"}:
            raise ValueError("AgentStart invocation_kind is invalid")
        _expect_keys(
            payload,
            expected=(
                runtime_preflight_keys
                if invocation_kind == "runtime_preflight"
                else standard_keys
            ),
            label=item_type,
        )
        agent_ref = _require_string(
            payload["agent_ref"],
            label="agent_start_item.agent_ref",
        )
        if agent_ref != agent_name:
            raise ValueError("AgentStart agent_ref must match agent_name")
        previous_id = payload["previous_id"]
        if previous_id is not None and not isinstance(previous_id, str):
            raise ValueError("AgentStart previous_id must be string or null")
        owner_run_id = (
            _require_string(
                payload["owner_run_id"],
                label="agent_start_item.owner_run_id",
            )
            if invocation_kind == "runtime_preflight"
            else None
        )
        owner_step = (
            _require_int(
                payload["owner_step"],
                label="agent_start_item.owner_step",
            )
            if invocation_kind == "runtime_preflight"
            else None
        )
        raw_context = payload["context_messages"]
        if not isinstance(raw_context, list):
            raise ValueError(
                "agent_start_item.context_messages must be an array"
            )
        context_messages = tuple(
            _decode_prompt_message(
                message,
                label=f"agent_start_item.context_messages[{index}]",
            )
            for index, message in enumerate(raw_context)
        )
        if any(
            message.get("role") not in {"user", "assistant", "tool"}
            for message in context_messages
        ):
            raise ValueError(
                "agent_start_item.context_messages only supports "
                "user/assistant/tool"
            )
        return AgentStartItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            agent=_resolve_agent(
                agent_ref,
                resolver=resolver,
                cache=agent_cache,
            ),
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="agent_start_item.raw_message",
                expected_role="system",
            ),
            context_messages=context_messages,
            context_usage=_decode_token_usage(
                payload["context_usage"],
                label="agent_start_item.context_usage",
            ),
            previous_id=previous_id,
            invocation_kind=cast(AgentInvocationKind, invocation_kind),
            owner_run_id=owner_run_id,
            owner_step=owner_step,
        )

    if item_type == "user_input_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS | {"raw_message"} | ({"input_id"} if "input_id" in payload else set()),
            label=item_type,
        )
        return UserInputItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            input_id=_require_string(payload["input_id"], label="user_input_item.input_id") if "input_id" in payload else None,
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="user_input_item.raw_message",
                expected_role="user",
            ),
        )

    if item_type == "runtime_input_item":
        base_keys = _BASE_ITEM_KEYS | {"raw_message", "reason"}
        context_keys = base_keys | {
            "capability_catalog",
            "capability_context",
        }
        project_context_keys = context_keys | {
            "project_memory_context"
        }
        user_context_keys = context_keys | {
            "user_memory_context"
        }
        all_context_keys = project_context_keys | {
            "user_memory_context"
        }
        allowed_shapes = {
            frozenset(base_keys),
            frozenset(context_keys),
            frozenset(project_context_keys),
            frozenset(user_context_keys),
            frozenset(all_context_keys),
        }
        allowed_shapes |= {
            shape | {"wiki_memory_context"} for shape in tuple(allowed_shapes)
            if "capability_context" in shape
        }
        allowed_shapes |= {
            shape | {"injection_reason"}
            for shape in tuple(allowed_shapes)
        }
        exact_context_keys = {"system", "messages", "tool_schemas"}
        exact_context_shapes = {
            shape | exact_context_keys for shape in allowed_shapes
        }
        compaction_keys = {
            "usage_source_model_item_id",
            "compactor_invocation_id",
            "summary_item_id",
            "compacted_message_count",
            "retained_message_count",
            "compaction_mode",
        }
        compaction_shapes = {
            shape | compaction_keys for shape in exact_context_shapes
        }
        compaction_shapes |= {shape | {"compaction_trigger"} for shape in tuple(compaction_shapes)}
        if frozenset(payload) not in (
            allowed_shapes | exact_context_shapes | compaction_shapes
        ):
            raise ValueError(
                f"{item_type} has invalid fields: got {sorted(payload)!r}"
            )
        reason = payload["reason"]
        if reason not in {
            "initial",
            "context_reminder",
            "context_compaction",
            "output_guardrail",
            "transfer",
            "external_event",
        }:
            raise ValueError(
                "runtime_input_item.reason must be initial, context_reminder, "
                "context_compaction, output_guardrail, transfer, or external_event"
            )
        raw_messages = payload.get("messages")
        messages = (
            tuple(
                _decode_prompt_message(
                    message,
                    label=f"runtime_input_item.messages[{index}]",
                )
                for index, message in enumerate(raw_messages)
            )
            if isinstance(raw_messages, list)
            else None
        )
        if "messages" in payload and messages is None:
            raise ValueError("runtime_input_item.messages must be an array")
        return RuntimeInputItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="runtime_input_item.raw_message",
                expected_role="user",
            ),
            reason=reason,
            capability_catalog=(
                _decode_capability_catalog(payload["capability_catalog"])
                if "capability_catalog" in payload
                else None
            ),
            capability_context=(
                _require_string(
                    payload["capability_context"],
                    label="runtime_input_item.capability_context",
                )
                if "capability_context" in payload
                else None
            ),
            project_memory_context=(
                _require_string(
                    payload["project_memory_context"],
                    label="runtime_input_item.project_memory_context",
                )
                if "project_memory_context" in payload
                else None
            ),
            user_memory_context=(
                _require_string(
                    payload["user_memory_context"],
                    label="runtime_input_item.user_memory_context",
                )
                if "user_memory_context" in payload
                else None
            ),
            wiki_memory_context=(
                _require_string(payload["wiki_memory_context"], label="runtime_input_item.wiki_memory_context")
                if "wiki_memory_context" in payload else None
            ),
            injection_reason=_decode_context_injection_reason(
                payload.get("injection_reason")
            ),
            system=(
                _decode_prompt_message(
                    payload["system"],
                    label="runtime_input_item.system",
                    expected_role="system",
                )
                if "system" in payload
                else None
            ),
            messages=messages,
            tool_schemas=(
                _decode_tool_schemas(payload["tool_schemas"])
                if "tool_schemas" in payload
                else None
            ),
            usage_source_model_item_id=(
                (
                    None
                    if payload["usage_source_model_item_id"] is None
                    else _require_string(
                        payload["usage_source_model_item_id"],
                        label=(
                            "runtime_input_item.usage_source_model_item_id"
                        ),
                    )
                )
                if "usage_source_model_item_id" in payload
                else None
            ),
            compactor_invocation_id=(
                _require_string(
                    payload["compactor_invocation_id"],
                    label="runtime_input_item.compactor_invocation_id",
                )
                if "compactor_invocation_id" in payload
                else None
            ),
            summary_item_id=(
                _require_string(
                    payload["summary_item_id"],
                    label="runtime_input_item.summary_item_id",
                )
                if "summary_item_id" in payload
                else None
            ),
            compacted_message_count=(
                _require_int(
                    payload["compacted_message_count"],
                    label="runtime_input_item.compacted_message_count",
                )
                if "compacted_message_count" in payload
                else None
            ),
            retained_message_count=(
                _require_int(
                    payload["retained_message_count"],
                    label="runtime_input_item.retained_message_count",
                )
                if "retained_message_count" in payload
                else None
            ),
            compaction_trigger=payload.get("compaction_trigger"),
            compaction_mode=(
                _decode_compaction_mode(payload.get("compaction_mode"))
                if "compaction_mode" in payload
                else None
            ),
        )

    if item_type == "model_generation_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS
            | {
                "raw_message",
                "finish_reason",
                "token_usage",
                "runtime_context_item_id",
            },
            label=item_type,
        )
        return ModelGenerationItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="model_generation_item.raw_message",
                expected_role="assistant",
            ),
            runtime_context_item_id=_require_string(
                payload["runtime_context_item_id"],
                label="model_generation_item.runtime_context_item_id",
            ),
            finish_reason=_require_string(
                payload["finish_reason"],
                label="model_generation_item.finish_reason",
            ),
            token_usage=_decode_token_usage(
                payload["token_usage"],
                label="model_generation_item.token_usage",
            ),
        )

    if item_type in {"tool_call_item", "handoff_call_item"}:
        if item_type == "tool_call_item":
            current_keys = _BASE_ITEM_KEYS | {
                "raw_item",
                "requires_interaction",
            }
            _expect_keys(
                payload,
                expected=current_keys,
                label=item_type,
            )
            requires_interaction = payload["requires_interaction"]
            if not isinstance(requires_interaction, bool):
                raise ValueError(
                    "tool_call_item.requires_interaction must be a boolean"
                )
        else:
            _expect_keys(
                payload,
                expected=_BASE_ITEM_KEYS | {"raw_item"},
                label=item_type,
            )
            requires_interaction = False
        raw_call = _decode_model_tool_call(
            payload["raw_item"],
            label=f"{item_type}.raw_item",
        )
        if item_type == "tool_call_item":
            return ToolCallItem(
                item_id=item_id,
                agent_id=agent_id,
                agent_name=agent_name,
                origin=origin,
                raw_item=raw_call,
                requires_interaction=requires_interaction,
            )
        return HandoffCallItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            raw_item=raw_call,
        )

    if item_type == "tool_call_output_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS | {"raw_item", "raw_message"},
            label=item_type,
        )
        return ToolCallOutputItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            raw_item=_decode_tool_output(
                payload["raw_item"],
                label="tool_call_output_item.raw_item",
            ),
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="tool_call_output_item.raw_message",
                expected_role="tool",
            ),
        )

    if item_type == "handoff_output_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS
            | {
                "target_agent_name",
                "target_agent_ref",
                "raw_item",
                "raw_message",
            },
            label=item_type,
        )
        target_name = _require_string(
            payload["target_agent_name"],
            label="handoff_output_item.target_agent_name",
        )
        target_ref = payload["target_agent_ref"]
        target_agent: Agent | None = None
        if target_ref is not None:
            target_ref_name = _require_string(
                target_ref,
                label="handoff_output_item.target_agent_ref",
            )
            if target_ref_name != target_name:
                raise ValueError(
                    "HandoffOutput target ref must match target name"
                )
            target_agent = _resolve_agent(
                target_ref_name,
                resolver=resolver,
                cache=agent_cache,
            )
        return HandoffOutputItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            target_agent_name=target_name,
            target_agent=target_agent,
            raw_item=_decode_tool_output(
                payload["raw_item"],
                label="handoff_output_item.raw_item",
            ),
            raw_message=_decode_prompt_message(
                payload["raw_message"],
                label="handoff_output_item.raw_message",
                expected_role="tool",
            ),
        )

    if item_type == "handoff_input_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS | {"raw_message"},
            label=item_type,
        )
        raw_messages = payload["raw_message"]
        if not isinstance(raw_messages, list):
            raise ValueError("handoff_input_item.raw_message must be an array")
        return HandoffInputItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            raw_message=tuple(
                _decode_prompt_message(
                    message,
                    label=f"handoff_input_item.raw_message[{index}]",
                )
                for index, message in enumerate(raw_messages)
            ),
        )

    if item_type == "flow_transfer_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS
            | {"target_agent_ref", "source_output"},
            label=item_type,
        )
        target_ref = _require_string(
            payload["target_agent_ref"],
            label="flow_transfer_item.target_agent_ref",
        )
        return FlowTransferItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            target_agent=_resolve_agent(
                target_ref,
                resolver=resolver,
                cache=agent_cache,
            ),
            source_output=deepcopy(payload["source_output"]),
        )

    if item_type == "agent_end_item":
        _expect_keys(
            payload,
            expected=_BASE_ITEM_KEYS | {"end_type", "output"},
            label=item_type,
        )
        end_type = payload["end_type"]
        if end_type not in {"final_output", "handoff", "transfer"}:
            raise ValueError(f"agent_end_item.end_type is invalid: {end_type!r}")
        return AgentEndItem(
            item_id=item_id,
            agent_id=agent_id,
            agent_name=agent_name,
            origin=origin,
            end_type=end_type,
            output=deepcopy(payload["output"]),
        )

    raise ValueError(f"unsupported persisted RunItem type: {item_type!r}")


def _placeholder_agent(agent_name: str) -> Agent:
    return Agent(name=agent_name, instructions="")


def _deserialize_items(
    serialized_items: tuple[dict[str, Any], ...],
    *,
    run_id: str,
    resolver: AgentResolver,
) -> tuple[RunItem, ...]:
    agent_cache: dict[str, Agent] = {}
    items = tuple(
        _deserialize_item(
            payload,
            resolver=resolver,
            agent_cache=agent_cache,
        )
        for payload in serialized_items
    )
    if items:
        validate_run_item_sequence(run_id=run_id, run_items=items)
    return items


def _item_index(item_id: str, *, run_id: str) -> int:
    prefix = f"{run_id}."
    if not item_id.startswith(prefix):
        raise ValueError(
            f"journal item {item_id!r} does not belong to run {run_id!r}"
        )
    suffix = item_id[len(prefix) :]
    if not suffix.isdigit():
        raise ValueError(f"journal item id has invalid index: {item_id!r}")
    index = int(suffix)
    if item_id != f"{run_id}.{index}":
        raise ValueError(f"journal item id is not canonical: {item_id!r}")
    return index


class JsonlRunItemJournal:
    """每个完整 step 写一行，进程重启后用 Agent resolver 复原声明。"""

    __slots__ = ("path", "run_id")

    def __init__(self, *, path: str | Path, run_id: str) -> None:
        if not run_id:
            raise ValueError("journal run_id must be non-empty")
        self.path = Path(path)
        self.run_id = run_id

    def _read_serialized_items(self) -> tuple[dict[str, Any], ...]:
        if not self.path.exists():
            return ()

        serialized_items: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(
                        f"journal line {line_number} must not be empty"
                    )
                try:
                    raw_record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"journal line {line_number} contains malformed JSON"
                    ) from exc
                record = _require_object(
                    raw_record,
                    label=f"journal line {line_number}",
                )
                _expect_keys(
                    record,
                    expected={"version", "run_id", "items"},
                    label=f"journal line {line_number}",
                )
                if record["version"] != _JOURNAL_VERSION:
                    raise ValueError(
                        f"journal line {line_number} has unsupported version"
                    )
                record_run_id = _require_string(
                    record["run_id"],
                    label=f"journal line {line_number}.run_id",
                )
                if record_run_id != self.run_id:
                    raise ValueError(
                        f"persisted run_id {record_run_id!r} does not match "
                        f"journal run_id {self.run_id!r}"
                    )
                raw_items = record["items"]
                if not isinstance(raw_items, list) or not raw_items:
                    raise ValueError(
                        f"journal line {line_number}.items must be non-empty"
                    )
                serialized_items.extend(
                    _require_object(
                        raw_item,
                        label=f"journal line {line_number}.items[{index}]",
                    )
                    for index, raw_item in enumerate(raw_items)
                )

        serialized_tuple = tuple(serialized_items)
        _deserialize_items(
            serialized_tuple,
            run_id=self.run_id,
            resolver=_placeholder_agent,
        )
        return serialized_tuple

    def read_serialized_items(self) -> tuple[dict[str, Any], ...]:
        """原样读取已校验的 JSON payload，供观测与 Eval 派生消费。"""

        return tuple(
            deepcopy(item) for item in self._read_serialized_items()
        )

    def append(self, items: tuple[RunItem, ...]) -> None:
        if not items:
            return
        incoming = tuple(_serialize_item(item) for item in items)
        persisted = self._read_serialized_items()
        new_items: list[dict[str, Any]] = []
        previous_index = -1

        for payload in incoming:
            item_id = _require_string(
                payload["item_id"],
                label="journal append item_id",
            )
            index = _item_index(item_id, run_id=self.run_id)
            if index <= previous_index:
                raise ValueError(
                    "journal append items must use increasing item ids"
                )
            previous_index = index

            if index < len(persisted):
                if payload != persisted[index]:
                    raise ValueError(
                        f"journal item {item_id!r} conflicts with persisted item"
                    )
                continue

            expected_index = len(persisted) + len(new_items)
            if index != expected_index:
                raise ValueError(
                    "journal item ids must be contiguous: "
                    f"expected {self.run_id}.{expected_index!s}, "
                    f"got {item_id!r}"
                )
            new_items.append(payload)

        if not new_items:
            return

        _deserialize_items(
            (*persisted, *new_items),
            run_id=self.run_id,
            resolver=_placeholder_agent,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "version": _JOURNAL_VERSION,
            "run_id": self.run_id,
            "items": new_items,
        }
        line = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(f"{line}\n")
            stream.flush()
            os.fsync(stream.fileno())

    def load(self, agent_resolver: AgentResolver) -> tuple[RunItem, ...]:
        """读取完整 RunItems，并把 Agent 名称绑定到当前代码声明。"""

        serialized_items = self._read_serialized_items()
        return _deserialize_items(
            serialized_items,
            run_id=self.run_id,
            resolver=agent_resolver,
        )


__all__ = [
    "AgentResolver",
    "JsonlRunItemJournal",
    "RunItemJournal",
]
