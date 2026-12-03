"""人在环 tool 的外部恢复输入合同。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolInterruptionResponse:
    """人类或外部系统为一个暂停中的 tool call 提供结果。"""

    call_id: str
    output: Any
    is_error: bool = False
    error_type: str | None = None

    def __post_init__(self) -> None:
        if not self.call_id:
            raise ValueError(
                "ToolInterruptionResponse.call_id must be non-empty"
            )
        if self.is_error and not self.error_type:
            raise ValueError(
                "failed ToolInterruptionResponse requires error_type"
            )
        if not self.is_error and self.error_type is not None:
            raise ValueError(
                "successful ToolInterruptionResponse cannot have error_type"
            )


@dataclass(frozen=True, slots=True)
class ToolApprovalResponse:
    """人类对一个审批门工具调用的裁决。"""

    call_id: str
    approved: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.call_id:
            raise ValueError("ToolApprovalResponse.call_id must be non-empty")


InterruptionResponse = ToolInterruptionResponse | ToolApprovalResponse
