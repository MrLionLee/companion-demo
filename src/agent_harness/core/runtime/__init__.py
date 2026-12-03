"""Agent Runtime 的稳定公共合同。

当前包含 direct-final / structured-final、静态或逐轮动态 FunctionTool 的
``RunAgain`` 链、可替换 ToolRunner / tool-use behavior、模型决定的
``Handoff``、代码决定的 ``Transfer``、nested agent-as-tool 与 output guardrail。
RunItemJournal 通过独立 port/adapter 保存完整 Step checkpoint 并支持恢复；context compaction
只替换模型输入视图，不删除 canonical RunItems。run/model/tool measurement 与 terminal
envelope 通过 fail-open observer 旁路采集，不给 RunItem 增加物理测量字段。
"""

from agent_harness.core.runtime.agent import SingleAgent, ToolResolver, Agent
from agent_harness.core.runtime.capability import (
    CapabilityCatalog,
    PluginCatalogEntry,
    SkillCatalogEntry,
    render_capability_context,
    render_runtime_context_reminder,
)
from agent_harness.core.runtime.agent_tool import (
    AgentOutputExtractor,
    AgentToolArguments,
    agent_as_tool,
)
from agent_harness.core.runtime.errors import (
    AgentRunnerError,
    MaxTurnsExceededError,
    ModelBehaviorError,
    ModelContentFilterError,
    ModelOutputTruncatedError,
    ModelProviderError,
    OutputGuardrailError,
    RunExitType,
    RunPausedError,
    ToolArgumentsError,
)
from agent_harness.core.runtime.function_tool import (
    AgentToolInvoker,
    FunctionTool,
    ToolResult,
    ToolApprovalRequired,
    ToolInterrupted,
    ToolRunContext,
    SingleAgentInvoker,
)
from agent_harness.core.runtime.interruption import (
    InterruptionResponse,
    ToolApprovalResponse,
    ToolInterruptionResponse,
)
from agent_harness.core.runtime.hooks import RunHooks
from agent_harness.core.runtime.handoff import Handoff, HandoffFunction, handoff
from agent_harness.core.runtime.items import (
    AgentInvocationKind,
    ContextInjectionReason,
    RunItem,
    RunItemOrigin,
    RuntimeInputReason,
    AgentEndItem,
    AgentStartItem,
    FlowTransferItem,
    HandoffCallItem,
    HandoffInputItem,
    HandoffOutputItem,
    ModelGenerationItem,
    RuntimeInputItem,
    RunItemBase,
    ToolCallItem,
    ToolCallOutput,
    ToolCallOutputItem,
    UserInputItem,
)
from agent_harness.core.runtime.journal import (
    AgentResolver,
    JsonlRunItemJournal,
    RunItemJournal,
)
from agent_harness.core.runtime.message_projection import (
    project_conversation_context,
    project_model_input,
)
from agent_harness.core.runtime.context_compaction import (
    MessageSummaryFunction,
    MessageSummaryRequest,
    MessageSummaryResult,
    ContextCompactionConfig,
)
from agent_harness.core.runtime.observability import (
    ObservationClock,
    ObservationPoint,
    OperationMeasurement,
    RunEnvelope,
    RunObserver,
    SystemObservationClock,
)
from agent_harness.core.runtime.result import (
    RunInput,
    RunResult,
    RunResultFinalOutput,
    RunResultInterrupted,
    RunResultType,
    SingleAgentResult,
)
from agent_harness.core.runtime.runner import (
    AgentRunner,
    ProcessedResponse,
    ToolRunHandoff,
    ToolRunUnknown,
)
from agent_harness.core.runtime.tool_runner import (
    ToolRunFunction,
    ToolRunner,
    ToolRunnerCreator,
    default_tool_runner_creator,
)
from agent_harness.core.runtime.tool_use_behavior import (
    FunctionToolResult,
    StopAtTools,
    ToolsToFinalOutputFunction,
    ToolsToFinalOutputResult,
    ToolUseBehavior,
)
from agent_harness.core.runtime.output import AgentOutputSchema
from agent_harness.core.runtime.output_guardrail import (
    GuardrailFunctionOutput,
    OutputGuardrail,
    OutputGuardrailFunction,
)
from agent_harness.core.runtime.steps import (
    NextStep,
    NextStepFinalOutput,
    NextStepHandoff,
    NextStepInterrupted,
    NextStepRunAgain,
    NextStepTransfer,
    RunnerStepResult,
    RunnerStepState,
)
from agent_harness.core.runtime.transfer import (
    Transfer,
    TransferFunction,
    TransferInputData,
    TransferOutputData,
)

__all__ = [
    "AgentOutputExtractor",
    "AgentInvocationKind",
    "AgentResolver",
    "AgentRunner",
    "AgentOutputSchema",
    "AgentRunnerError",
    "AgentToolArguments",
    "AgentToolInvoker",
    "SingleAgentInvoker",
    "CapabilityCatalog",
    "ContextInjectionReason",
    "FunctionTool",
    "FunctionToolResult",
    "GuardrailFunctionOutput",
    "Handoff",
    "HandoffFunction",
    "JsonlRunItemJournal",
    "MaxTurnsExceededError",
    "RunPausedError",
    "MessageSummaryFunction",
    "MessageSummaryRequest",
    "MessageSummaryResult",
    "ContextCompactionConfig",
    "ModelBehaviorError",
    "ModelContentFilterError",
    "ModelOutputTruncatedError",
    "ModelProviderError",
    "NextStep",
    "NextStepFinalOutput",
    "NextStepHandoff",
    "NextStepInterrupted",
    "NextStepRunAgain",
    "NextStepTransfer",
    "ObservationClock",
    "ObservationPoint",
    "OperationMeasurement",
    "OutputGuardrail",
    "OutputGuardrailError",
    "OutputGuardrailFunction",
    "ProcessedResponse",
    "PluginCatalogEntry",
    "RunHooks",
    "RunEnvelope",
    "RunExitType",
    "RunInput",
    "RunItem",
    "RunItemJournal",
    "RunItemOrigin",
    "RuntimeInputReason",
    "SingleAgentResult",
    "RunResult",
    "RunResultFinalOutput",
    "RunResultInterrupted",
    "RunResultType",
    "RunObserver",
    "RunnerStepResult",
    "RunnerStepState",
    "SkillCatalogEntry",
    "SingleAgent",
    "ToolArgumentsError",
    "ToolApprovalResponse",
    "InterruptionResponse",
    "ToolApprovalResponse",
    "ToolInterruptionResponse",
    "ToolApprovalRequired",
    "ToolInterrupted",
    "ToolResult",
    "ToolResolver",
    "ToolRunFunction",
    "ToolRunHandoff",
    "ToolRunUnknown",
    "ToolRunContext",
    "ToolRunner",
    "ToolRunnerCreator",
    "ToolUseBehavior",
    "Transfer",
    "TransferFunction",
    "TransferInputData",
    "TransferOutputData",
    "ToolsToFinalOutputFunction",
    "ToolsToFinalOutputResult",
    "StopAtTools",
    "SystemObservationClock",
    "agent_as_tool",
    "default_tool_runner_creator",
    "handoff",
    "project_conversation_context",
    "project_model_input",
    "render_capability_context",
    "render_runtime_context_reminder",
    "Agent",
    "AgentEndItem",
    "AgentStartItem",
    "FlowTransferItem",
    "HandoffCallItem",
    "HandoffInputItem",
    "HandoffOutputItem",
    "ModelGenerationItem",
    "RuntimeInputItem",
    "RunItemBase",
    "ToolCallItem",
    "ToolCallOutput",
    "ToolCallOutputItem",
    "UserInputItem",
]
