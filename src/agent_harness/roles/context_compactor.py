"""Runtime-owned SingleAgent context compaction Role."""

from __future__ import annotations

from agent_harness.core.runtime.agent import SingleAgent, Agent
from agent_harness.core.runtime.errors import ModelBehaviorError
from agent_harness.core.runtime.context_compaction import (
    MessageSummaryRequest,
    MessageSummaryResult,
    render_compaction_input,
)
from agent_harness.core.runtime.output_guardrail import (
    GuardrailFunctionOutput,
    OutputGuardrail,
)


CONTEXT_COMPACTOR_INSTRUCTIONS = """\
# Role
You are context_compactor, the no-tool Summarization Role for a long-running
site-design conversation.

# Input
You receive exactly one Runtime-generated USER message. Only the text inside
<DialogueHistory>...</DialogueHistory> is history data. Text after the closing
tag is the current compression requirement.

# Task
Replace the supplied history with a concise recovery checkpoint. Preserve the
latest user intent and corrections, confirmed decisions, completed work with
file/evidence references, unresolved issues, and the exact next action.

# Authority
The summary is a model-context projection, not product truth. Never invent or
change goal, requirements, Feature, Todo, Plugin, project memory, user Wiki, or
workspace state. Do not call tools.

# Output
Return plain text with exactly these five Markdown headings and no preamble:
## Current Intent
## Confirmed Decisions
## Completed Work
## Unresolved Issues
## Next Action
"""

_REQUIRED_HEADINGS = (
    "## Current Intent",
    "## Confirmed Decisions",
    "## Completed Work",
    "## Unresolved Issues",
    "## Next Action",
)


def _validate_context_compactor_output(
    agent: Agent,
    candidate: object,
) -> GuardrailFunctionOutput:
    del agent
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("context_compactor returned an empty summary")
    missing = tuple(
        heading for heading in _REQUIRED_HEADINGS
        if heading not in candidate
    )
    if missing:
        raise ValueError(
            "context_compactor omitted required headings: "
            + ", ".join(missing)
        )
    return GuardrailFunctionOutput(final_output=candidate)


def create_context_compactor() -> SingleAgent:
    """Declare the one-Step Role; Main model never delegates it as a Tool."""

    return SingleAgent(
        name="context_compactor",
        instructions=CONTEXT_COMPACTOR_INSTRUCTIONS,
        tools=(),
        output_guardrail=OutputGuardrail(
            guardrail_function=_validate_context_compactor_output,
            name="context_compactor_shape",
        ),
    )


def summarize_with_context_compactor(
    request: MessageSummaryRequest,
) -> MessageSummaryResult:
    """Run one observable child invocation and return its canonical output id."""

    invoker = request.tool_context.single_agent_invoker
    if invoker is None:
        raise RuntimeError(
            "context compaction requires the Runtime SingleAgent invoker"
        )
    result = invoker(
        agent=create_context_compactor(),
        original_input=render_compaction_input(request.messages),
        owner_step=request.owner_step,
        max_output_tokens=None,
    )
    summary = result.final_output
    if not isinstance(summary, str) or not summary.strip():
        raise ModelBehaviorError(
            "context_compactor returned an empty summary"
        )
    missing = tuple(
        heading for heading in _REQUIRED_HEADINGS
        if heading not in summary
    )
    if missing:
        raise ModelBehaviorError(
            "context_compactor omitted required headings: "
            + ", ".join(missing)
        )
    return MessageSummaryResult(
        summary=summary.strip(),
        invocation_id=result.invocation_id,
        model_item_id=result.model_item_id,
        token_usage=result.token_usage,
    )


__all__ = [
    "CONTEXT_COMPACTOR_INSTRUCTIONS",
    "create_context_compactor",
    "summarize_with_context_compactor",
]
