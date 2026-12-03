"""Agent Runtime 的显式失败类型。"""

from typing import Literal, TypeAlias


RunExitType: TypeAlias = Literal[
    "runner_error",
    "max_turns",
    "paused",
    "provider_error",
    "content_filter",
    "length",
    "output_guardrail",
    "model_behavior",
    "tool_arguments",
]


class AgentRunnerError(RuntimeError):
    """AgentRunner 可识别、可观察的基础错误。"""

    exit_type: RunExitType = "runner_error"


class MaxTurnsExceededError(AgentRunnerError):
    """Runner 在预算内没有到达 final 或 interrupted。"""

    exit_type: RunExitType = "max_turns"


class RunPausedError(AgentRunnerError):
    """宿主策略在已持久化的步骤边界暂停执行，允许下一次真人输入接续。"""

    exit_type: RunExitType = "paused"


class ModelProviderError(AgentRunnerError):
    """Provider 调用在产生规范化 ``ModelResponse`` 前失败。"""

    exit_type: RunExitType = "provider_error"


class ModelContentFilterError(AgentRunnerError):
    """Provider 明确以 ``content_filter`` 阻止模型输出。"""

    exit_type: RunExitType = "content_filter"


class ModelOutputTruncatedError(AgentRunnerError):
    """Provider 以 ``length`` 结束，模型输出不是完整 final。"""

    exit_type: RunExitType = "length"


class OutputGuardrailError(AgentRunnerError):
    """Output guardrail 自身执行失败或违反 guardrail 合同。"""

    exit_type: RunExitType = "output_guardrail"


class ModelBehaviorError(AgentRunnerError):
    """模型返回值违反当前 Agent 声明的输出合同。"""

    exit_type: RunExitType = "model_behavior"


class ToolArgumentsError(AgentRunnerError):
    """模型给出的 FunctionTool 参数无法通过 Runtime 合同。"""

    exit_type: RunExitType = "tool_arguments"

    def __init__(
        self,
        message: str,
        *,
        error_type: Literal["json_parse_error", "validation_error"],
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
