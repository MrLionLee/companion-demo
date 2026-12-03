"""Run-owned background compaction with a fixed prefix and a live tail.

The worker only produces a summary. The Runner alone validates and applies it
at a model-input boundary, using the existing durable Runtime checkpoint.
"""
from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass

from agent_harness.core.runtime.context_compaction import (
    CompactionWindow, ContextCompactionConfig, MessageSummaryRequest,
    MessageSummaryResult,
)
from agent_harness.core.runtime.function_tool import ToolRunContext
from agent_harness.llm import PromptMessage

logger = logging.getLogger(__name__)


def select_rolling_window(
    messages: tuple[PromptMessage, ...], keep_turns: int,
) -> CompactionWindow | None:
    """Keep complete assistant turns and every item after the cut together.

    A tool batch is complete only when all its declared call ids have outputs.
    An unfinished final batch always remains in the tail.
    """
    starts: list[int] = []
    incomplete: int | None = None
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            index += 1
            continue
        start = index
        pending = {str(call.get("id")) for call in message.get("tool_calls") or ()}
        index += 1
        while index < len(messages) and pending:
            follower = messages[index]
            if follower.get("role") == "assistant":
                break
            if follower.get("role") == "tool":
                pending.discard(str(follower.get("tool_call_id")))
            index += 1
        if pending:
            incomplete = start if incomplete is None else min(incomplete, start)
        else:
            starts.append(start)
    if len(starts) > keep_turns:
        cut = starts[-keep_turns]
        if incomplete is not None:
            cut = min(cut, incomplete)
    elif incomplete is not None:
        cut = incomplete
    else:
        # A single large input/turn may already exceed the budget.
        cut = len(messages)
    if cut <= 0:
        return None
    return CompactionWindow(
        history=deepcopy(messages[:cut]), recent=deepcopy(messages[cut:]),
        mode="within_one_turn",
    )


@dataclass(frozen=True, slots=True)
class AppliedCompaction:
    result: MessageSummaryResult
    recent_messages: tuple[PromptMessage, ...]
    usage_source_model_item_id: str | None
    compacted_message_count: int


@dataclass(frozen=True, slots=True)
class _Flight:
    agent_id: str
    prefix: tuple[PromptMessage, ...]
    future: Future[MessageSummaryResult]
    usage_source_model_item_id: str | None


class AsyncCompactionSession:
    """One single-flight worker per Runner invocation, never shared globally.

    No callback mutates a message view or writes the parent journal. If the Run
    ends before another input boundary, keep its complete view and join the
    worker before returning; do not mutate an ended Run or orphan a model call.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = None
        self._flight: _Flight | None = None
        self._agent_id: str | None = None
        self._failures = 0
        self._closed = False

    @property
    def in_flight(self) -> bool:
        return self._flight is not None

    def _take(
        self, agent_id: str, messages: tuple[PromptMessage, ...], *, wait: bool,
    ) -> AppliedCompaction | None:
        flight = self._flight
        if flight is None or (not wait and not flight.future.done()):
            return None
        try:
            result = flight.future.result()
            if not isinstance(result, MessageSummaryResult) or not result.summary.strip():
                raise ValueError("background compactor returned an invalid summary")
            if not result.invocation_id or not result.model_item_id:
                raise ValueError("background compactor returned no provenance")
        except Exception as error:
            if flight.agent_id == agent_id:
                self._failures += 1
            logger.warning("Background compaction failed (%s); original context retained", type(error).__name__)
            return None
        finally:
            self._flight = None
        prefix = flight.prefix
        if flight.agent_id != agent_id or messages[:len(prefix)] != prefix:
            logger.info("Discarding stale background summary; current context retained")
            return None
        self._failures = 0
        # Slice the CURRENT view, never the tail captured when the task began.
        return AppliedCompaction(
            result=result, recent_messages=deepcopy(messages[len(prefix):]),
            usage_source_model_item_id=flight.usage_source_model_item_id,
            compacted_message_count=len(prefix),
        )

    def advance(
        self, *, config: ContextCompactionConfig, agent_id: str,
        messages: tuple[PromptMessage, ...], total_tokens: int | None,
        owner_step: int, tool_context: ToolRunContext,
        usage_source_model_item_id: str | None,
    ) -> AppliedCompaction | None:
        if self._closed:
            raise RuntimeError("compaction session is closed")
        if self._agent_id != agent_id:
            self._agent_id = agent_id
            self._failures = 0
        had_flight = self._flight is not None
        applied = self._take(agent_id, messages, wait=False)
        if applied is not None:
            return applied  # Old usage no longer describes the compacted view.
        if total_tokens is None or total_tokens < config.compress_token_threshold:
            return None
        if self._flight is None and not had_flight and self._failures < config.max_consecutive_failures:
            window = select_rolling_window(messages, config.keep_recent_turns)
            if window is None:
                return None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="context-compactor")
            prefix = deepcopy(window.history)
            request = MessageSummaryRequest(
                messages=deepcopy(prefix), owner_step=owner_step, tool_context=tool_context,
            )
            future = self._executor.submit(config.summarize, request)
            self._flight = _Flight(agent_id, prefix, future, usage_source_model_item_id)
        if self._flight is not None and total_tokens >= config.compaction_ceiling:
            return self._take(agent_id, messages, wait=True)
        return None

    def close(self) -> None:
        self._closed = True
        if self._executor is not None:
            # A running API call cannot be force-cancelled safely. Join it so
            # the owning Run does not return with an orphaned child invocation.
            self._executor.shutdown(wait=True, cancel_futures=True)
        if self._flight is not None:
            try:
                self._flight.future.result()
            except Exception as error:
                logger.warning("Compactor cleanup (%s); complete context retained", type(error).__name__)
            self._flight = None
