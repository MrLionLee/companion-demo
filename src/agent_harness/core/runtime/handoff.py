"""模型决定 handoff 的 provider schema 与 target 解析合同。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from agent_harness.core.runtime.schema import ensure_strict_json_schema
from agent_harness.llm import ToolSchema

if TYPE_CHECKING:
    from agent_harness.core.runtime.agent import Agent


HandoffFunction: TypeAlias = Callable[[str], "Agent"]


@dataclass(frozen=True, slots=True)
class Handoff:
    """把一个 provider function call 解析成新的 Agent activation。"""

    tool_name: str
    tool_description: str
    input_json_schema: dict[str, Any]
    on_invoke_handoff: HandoffFunction
    agent_name: str

    def __post_init__(self) -> None:
        if not self.tool_name.strip():
            raise ValueError("Handoff.tool_name must be non-empty")
        if not self.agent_name.strip():
            raise ValueError("Handoff.agent_name must be non-empty")
        strict_schema = deepcopy(self.input_json_schema)
        if strict_schema == {}:
            strict_schema = {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            }
        ensure_strict_json_schema(strict_schema)
        object.__setattr__(self, "input_json_schema", strict_schema)

    def tool_schema(self) -> ToolSchema:
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.tool_description,
                "parameters": deepcopy(self.input_json_schema),
            },
        }

    def invoke(self, raw_arguments: str) -> Agent:
        from agent_harness.core.runtime.agent import Agent

        target_agent = self.on_invoke_handoff(raw_arguments)
        if not isinstance(target_agent, Agent):
            raise TypeError("Handoff.on_invoke_handoff must return Agent")
        if target_agent.name != self.agent_name:
            raise ValueError(
                "Handoff target name changed between declaration and invoke: "
                f"{self.agent_name!r} != {target_agent.name!r}"
            )
        return target_agent

    @staticmethod
    def get_transfer_message(target_agent: Agent) -> str:
        return f"已转交给 {target_agent.name}"


def handoff(agent: Agent) -> Handoff:
    """把一个静态 target Agent 转成模型可调用的 handoff 声明。"""

    return Handoff(
        tool_name=f"to_{agent.name}",
        tool_description=(
            f"把当前任务转交给 {agent.name}。"
            f"需求清楚、应由 {agent.name} 接手时调用。"
        ),
        input_json_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        on_invoke_handoff=lambda raw_arguments: agent,
        agent_name=agent.name,
    )


__all__ = ["Handoff", "HandoffFunction", "handoff"]
