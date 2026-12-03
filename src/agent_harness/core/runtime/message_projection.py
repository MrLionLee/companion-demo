"""从 canonical RunItems 派生当前 Agent 的模型消息。"""

from __future__ import annotations

import json
from copy import deepcopy

from agent_harness.core.runtime.items import (
    RunItem,
    AgentStartItem,
    HandoffInputItem,
    HandoffOutputItem,
    ModelGenerationItem,
    RuntimeInputItem,
    ToolCallOutputItem,
    UserInputItem,
)
from agent_harness.llm import PromptMessage


def _complete_inherited_tool_history(
    context: tuple[PromptMessage, ...],
) -> tuple[PromptMessage, ...]:
    """仅闭合上次 activation 遗留的调用；本次尚在执行/审批的调用不经过这里。

    旧 max_turns/停止可能在审批调用没有结果时保存了上下文。下一条 user 消息
    不能直接接在 tool_calls 后面。已有消息与结果原样保留，缺失结果明确标为
    历史中断、执行未知，不代执行、重放或假装成功。原输入仍在 AgentStart，
    修复后的模型视图由 Runner 的 Runtime checkpoint 持久保存。
    """

    messages: list[PromptMessage] = []
    pending: dict[str, str] = {}

    def close_pending() -> None:
        for call_id, name in pending.items():
            messages.append({
                "role": "tool", "tool_call_id": call_id,
                "content": json.dumps({
                    "error": "previous_run_incomplete", "tool": name,
                    "message": "上一轮已结束，但该调用没有已保存的工具结果，执行情况未知。不能当作已成功，也不要自动重放旧调用；请先核对实际状态，再继续用户任务。",
                }, ensure_ascii=False),
            })
        pending.clear()

    for message in deepcopy(context):
        if message.get("role") == "tool":
            pending.pop(message.get("tool_call_id", ""), None)
        else:
            close_pending()
        messages.append(message)
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or ():
                pending[call["id"]] = call["function"]["name"]
    close_pending()
    return tuple(messages)


def project_model_input(
    run_items: tuple[RunItem, ...],
) -> tuple[PromptMessage, tuple[PromptMessage, ...]]:
    """投影最后一次 Agent 激活后的 ``system`` 与对话消息。"""

    active_start_index: int | None = None
    for index in range(len(run_items) - 1, -1, -1):
        if isinstance(run_items[index], AgentStartItem):
            active_start_index = index
            break

    if active_start_index is None:
        raise ValueError(
            "run_items must contain AgentStartItem before model input"
        )

    active_start = run_items[active_start_index]
    if not isinstance(active_start, AgentStartItem):
        raise AssertionError("active start index must contain AgentStart")

    # activation context 是上一轮 transcript 对本轮 provider request 的输入，
    # 不是本轮重新发生的 UserInput / ModelGeneration。
    system = deepcopy(active_start.raw_message)
    messages: list[PromptMessage] = list(_complete_inherited_tool_history(active_start.context_messages))
    for item in run_items[active_start_index + 1 :]:
        if (
            isinstance(item, RuntimeInputItem)
            and item.system is not None
            and item.messages is not None
        ):
            # Runtime Context 是下一次 provider 调用的完整输入 checkpoint，
            # 它原子替换当前 model view。
            system = deepcopy(item.system)
            messages = list(deepcopy(item.messages))
            continue

        if isinstance(item, HandoffInputItem):
            if item.agent_id != active_start.agent_id:
                raise ValueError(
                    "message-bearing RunItem must belong to active Agent"
                )
            messages.extend(deepcopy(item.raw_message))
            continue

        if isinstance(
            item,
            (
                UserInputItem,
                RuntimeInputItem,
                ModelGenerationItem,
                ToolCallOutputItem,
                HandoffOutputItem,
            ),
        ):
            if item.agent_id != active_start.agent_id:
                raise ValueError(
                    "message-bearing RunItem must belong to active Agent"
                )
            messages.append(deepcopy(item.raw_message))

    return system, tuple(messages)


def project_conversation_context(
    run_items: tuple[RunItem, ...],
) -> tuple[PromptMessage, ...]:
    """完整继承当前模型消息视图；只有压缩 checkpoint 可以替换历史。

    保留工具调用与结果、运行时提醒、多模态 content 和消息附加字段。
    历史悬空调用仅补充中断/执行未知状态，已有消息和旧 RunItem 不删改。
    project_model_input 已处理压缩后的 exact view，不在 Run 边界再次筛选。
    """

    _, messages = project_model_input(run_items)
    return messages
