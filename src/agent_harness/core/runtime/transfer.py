"""代码决定的 Agent transfer 合同。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from agent_harness.llm import PromptMessage

if TYPE_CHECKING:
    from agent_harness.core.runtime.agent import Agent


@dataclass(frozen=True, slots=True)
class TransferInputData:
    """Source Agent 正常完成后交给代码侧 transfer 的输入。"""

    previous_agent: Agent
    previous_agent_output: Any


@dataclass(frozen=True, slots=True)
class TransferOutputData:
    """代码选择的 Target Agent 及其全新模型输入。"""

    target_agent: Agent
    target_agent_input_message: PromptMessage


TransferFunction: TypeAlias = Callable[
    [TransferInputData],
    TransferOutputData,
]


@dataclass(frozen=True, slots=True)
class Transfer:
    """同步 Runtime 的最小 transfer wrapper。"""

    transfer_function: TransferFunction
    name: str | None = None

    def run(self, input_data: TransferInputData) -> TransferOutputData:
        if not callable(self.transfer_function):
            raise TypeError("transfer_function must be callable")
        output = self.transfer_function(input_data)
        if not isinstance(output, TransferOutputData):
            raise TypeError(
                "transfer_function must return TransferOutputData"
            )
        return output
