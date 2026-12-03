"""Agent final 候选值的同步校验与继续运行合同。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from agent_harness.llm import PromptMessage

if TYPE_CHECKING:
    from agent_harness.core.runtime.agent import Agent


@dataclass(frozen=True, slots=True)
class GuardrailFunctionOutput:
    """接受 final，或生成一条 Runtime correction 让当前 Agent 再跑。"""

    final_output: Any | None = None
    continue_run_current_agent: bool = False
    message: PromptMessage | None = None


OutputGuardrailFunction: TypeAlias = Callable[
    ["Agent", Any],
    GuardrailFunctionOutput,
]


@dataclass(frozen=True, slots=True)
class OutputGuardrail:
    """同步 MVP 的最小 output guardrail wrapper。"""

    guardrail_function: OutputGuardrailFunction
    name: str | None = None

    def get_name(self) -> str:
        return self.name or self.guardrail_function.__name__

    def run(
        self,
        agent: "Agent",
        agent_output: Any,
    ) -> GuardrailFunctionOutput:
        if not callable(self.guardrail_function):
            raise TypeError("guardrail_function must be callable")
        output = self.guardrail_function(agent, agent_output)
        if not isinstance(output, GuardrailFunctionOutput):
            raise TypeError(
                "guardrail_function must return GuardrailFunctionOutput"
            )

        if output.continue_run_current_agent:
            if output.final_output is not None:
                raise ValueError(
                    "continuing output guardrail cannot also return final_output"
                )
            message = output.message
            if message is None:
                raise ValueError(
                    "continuing output guardrail requires a Runtime message"
                )
            if message.get("role") != "user":
                raise ValueError(
                    "output guardrail correction must use role='user'"
                )
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    "output guardrail correction requires non-empty content"
                )
            unsupported_keys = set(message) - {"role", "content"}
            if unsupported_keys:
                raise ValueError(
                    "output guardrail correction only supports role/content, "
                    f"got {sorted(unsupported_keys)!r}"
                )
        else:
            if output.final_output is None:
                raise ValueError(
                    "accepted output guardrail requires final_output"
                )
            if output.final_output is not agent_output:
                raise ValueError(
                    "MVP output guardrail must preserve the validated "
                    "candidate output"
                )
            if output.message is not None:
                raise ValueError(
                    "accepted output guardrail cannot return a correction"
                )
        return output
