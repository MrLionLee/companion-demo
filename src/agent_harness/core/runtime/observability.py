"""AgentRunner 的最小测量合同与 fail-open 观察端口。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from agent_harness.core.runtime.errors import AgentRunnerError
from agent_harness.llm import TokenUsage


OperationKind = Literal["run", "model", "tool"]
OperationStatus = Literal["ok", "error", "interrupted"]
RunStatus = Literal["running", "completed", "failed", "interrupted"]

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ObservationPoint:
    """同一时刻的墙钟与单调时钟读数。"""

    unix_time_ns: int
    monotonic_ns: int


class ObservationClock(Protocol):
    def now(self) -> ObservationPoint:
        """返回一个用于时间戳与 duration 的一致采样点。"""


class SystemObservationClock:
    def now(self) -> ObservationPoint:
        return ObservationPoint(
            unix_time_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
        )


@dataclass(frozen=True, slots=True)
class OperationMeasurement:
    """一次 run/model/tool 物理操作的最小测量，不保存内容 payload。"""

    run_id: str
    kind: OperationKind
    name: str
    agent_name: str
    turn: int | None
    call_id: str | None
    item_id: str | None
    started_at_unix_ns: int
    ended_at_unix_ns: int
    duration_ns: int
    status: OperationStatus
    error_type: str | None
    token_usage: TokenUsage | None


@dataclass(frozen=True, slots=True)
class RunEnvelope:
    """一次 Runner invocation 对逻辑 run 状态的更新。"""

    run_id: str
    parent_run_id: str | None
    parent_item_id: str | None
    status: RunStatus
    observed_at_unix_ns: int
    error_type: str | None


class RunObserver:
    """默认 no-op；实现方只能观察，不能拥有 Runner 控制权。"""

    def on_run_envelope(self, envelope: RunEnvelope) -> None:
        pass

    def on_operation(self, measurement: OperationMeasurement) -> None:
        pass


def _parent_run_id(parent_item_id: str | None) -> str | None:
    if parent_item_id is None or "." not in parent_item_id:
        return None
    run_id, item_index = parent_item_id.rsplit(".", 1)
    if not run_id or not item_index.isdigit():
        return None
    return run_id


def observation_error_type(error: Exception) -> str:
    if isinstance(error, AgentRunnerError):
        return error.exit_type
    return "internal_error"


class RunObservationSession:
    """为一次 ``AgentRunner.run`` 调用计时并隔离 observer 故障。"""

    __slots__ = (
        "_agent_name",
        "_clock",
        "_observer",
        "_observer_enabled",
        "_parent_item_id",
        "_parent_run_id",
        "_run_id",
        "_started",
    )

    def __init__(
        self,
        *,
        run_id: str,
        parent_item_id: str | None,
        agent_name: str,
        observer: RunObserver | None,
        clock: ObservationClock | None,
    ) -> None:
        self._run_id = run_id
        self._parent_item_id = parent_item_id
        self._parent_run_id = _parent_run_id(parent_item_id)
        self._agent_name = agent_name
        self._observer = observer or RunObserver()
        self._observer_enabled = True
        self._clock = clock or SystemObservationClock()
        self._started: ObservationPoint | None = None

    def _safe_now(self) -> ObservationPoint | None:
        try:
            return self._clock.now()
        except Exception:  # noqa: BLE001 - 观察时钟不得控制主流程
            _LOGGER.exception("observation clock failed")
            return None

    def _safe_emit(self, callback: Callable[[], None]) -> None:
        if not self._observer_enabled:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001 - observer 必须 fail-open
            self._observer_enabled = False
            _LOGGER.exception("run observer failed")

    def start(self) -> None:
        point = self._safe_now()
        self._started = point
        if point is None:
            return
        envelope = RunEnvelope(
            run_id=self._run_id,
            parent_run_id=self._parent_run_id,
            parent_item_id=self._parent_item_id,
            status="running",
            observed_at_unix_ns=point.unix_time_ns,
            error_type=None,
        )
        self._safe_emit(
            lambda: self._observer.on_run_envelope(envelope)
        )

    def begin_operation(self) -> ObservationPoint | None:
        return self._safe_now()

    def record_operation(
        self,
        *,
        started: ObservationPoint | None,
        kind: OperationKind,
        name: str,
        agent_name: str,
        turn: int | None,
        status: OperationStatus,
        error_type: str | None = None,
        token_usage: TokenUsage | None = None,
        call_id: str | None = None,
        item_id: str | None = None,
    ) -> None:
        if started is None:
            return
        ended = self._safe_now()
        if ended is None:
            return
        measurement = OperationMeasurement(
            run_id=self._run_id,
            kind=kind,
            name=name,
            agent_name=agent_name,
            turn=turn,
            call_id=call_id,
            item_id=item_id,
            started_at_unix_ns=started.unix_time_ns,
            ended_at_unix_ns=ended.unix_time_ns,
            duration_ns=max(0, ended.monotonic_ns - started.monotonic_ns),
            status=status,
            error_type=error_type,
            token_usage=token_usage,
        )
        self._safe_emit(
            lambda: self._observer.on_operation(measurement)
        )

    def finish(
        self,
        *,
        status: Literal["completed", "failed", "interrupted"],
        error_type: str | None,
    ) -> None:
        if self._started is None:
            return
        ended = self._safe_now()
        if ended is None:
            return
        operation_status: OperationStatus
        if status == "completed":
            operation_status = "ok"
        elif status == "interrupted":
            operation_status = "interrupted"
        else:
            operation_status = "error"
        duration_ns = max(
            0,
            ended.monotonic_ns - self._started.monotonic_ns,
        )
        measurement = OperationMeasurement(
            run_id=self._run_id,
            kind="run",
            name="invoke_agent",
            agent_name=self._agent_name,
            turn=None,
            call_id=None,
            item_id=None,
            started_at_unix_ns=self._started.unix_time_ns,
            ended_at_unix_ns=ended.unix_time_ns,
            duration_ns=duration_ns,
            status=operation_status,
            error_type=error_type,
            token_usage=None,
        )
        envelope = RunEnvelope(
            run_id=self._run_id,
            parent_run_id=self._parent_run_id,
            parent_item_id=self._parent_item_id,
            status=status,
            observed_at_unix_ns=ended.unix_time_ns,
            error_type=error_type,
        )
        self._safe_emit(
            lambda: self._observer.on_operation(measurement)
        )
        self._safe_emit(
            lambda: self._observer.on_run_envelope(envelope)
        )


__all__ = [
    "ObservationClock",
    "ObservationPoint",
    "OperationMeasurement",
    "RunEnvelope",
    "RunObserver",
    "RunObservationSession",
    "SystemObservationClock",
    "observation_error_type",
]
