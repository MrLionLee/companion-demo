"""Canonical Runtime 的最小副作用端口。"""

from __future__ import annotations

from agent_harness.core.runtime.errors import AgentRunnerError
from agent_harness.core.runtime.items import RunItem, ModelGenerationItem
from agent_harness.core.runtime.steps import RunnerStepResult, RunnerStepState
from agent_harness.llm import ModelResponse


class RunHooks:
    """默认 no-op；消费者按需覆盖 item 或 Runner step 观察点。"""

    def on_before_model_step(self, input_state: RunnerStepState) -> None:
        """已持久化边界上的 preflight；宿主可检查预算/暂停，不执行工具或生成 RunItem。

        自动压缩前后均可触发，同一步重复调用须幂等；审批结果已落盘后也经过这里。
        """

        pass

    def on_before_model_request(self, input_state: RunnerStepState, *, model_step_number: int, after_compaction: bool) -> None:
        """主 Runner 的模型请求准入点：当前工具批次与可选压缩均已落盘。"""

        pass

    def on_run_item(self, item: RunItem) -> None:
        pass

    def on_model_response(
        self,
        input_state: RunnerStepState,
        response: ModelResponse,
        item: ModelGenerationItem,
    ) -> None:
        """观察 provider raw response；发生 output validation 前也会触发。"""

        pass

    def on_runner_step(self, result: RunnerStepResult) -> None:
        pass

    def on_run_error(
        self,
        input_state: RunnerStepState,
        error: AgentRunnerError,
        model_item: ModelGenerationItem | None,
    ) -> None:
        """观察 typed exit；异常随后仍抛给调用方。"""

        pass
__all__ = ["RunHooks"]
