"""Execution protocol types, failure taxonomy, and executor interfaces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from NepTrain import NepTrainError
from NepTrain.config.schema import ExecutionTarget


class ExecutionError(RuntimeError, NepTrainError):
    """Transient or recoverable transport/scheduler execution error."""


class PermanentExecutionError(ExecutionError):
    """Non-recoverable task, bundle, or result-validation error."""


class SubmissionDeferred(ExecutionError):
    """Raised when the scheduler temporarily throttles new submissions."""


def classify_failure_kind(detail: str) -> str:
    """Classify worker/scheduler error text into a structured failure kind."""
    lower = detail.lower()
    if any(
        token in lower
        for token in (
            "out of memory",
            "out_of_memory",
            "oom",
            "cannot allocate memory",
            "memoryerror",
            "cuda out of memory",
        )
    ):
        return "out_of_memory"
    if any(token in lower for token in ("timeout", "time limit", "timed out")):
        return "timeout"
    if any(token in lower for token in ("cancelled", "canceled", "sigterm", "sigkill")):
        return "cancelled"
    if any(
        token in lower
        for token in ("not converged", "electronic convergence", "non_convergence", "nelm")
    ):
        return "non_convergence"
    if any(
        token in lower
        for token in ("no cuda", "cuda unavailable", "device allocation", "gpu unavailable")
    ):
        return "device_allocation_failure"
    return "execution_failure"


@dataclass(frozen=True)
class TaskHandle:
    task_id: str
    executor: str
    target_name: str
    local_bundle: str
    remote_bundle: str | None = None
    job_id: str | None = None
    pid: int | None = None
    host: str | None = None
    memory_tier: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "TaskHandle":
        return cls(
            task_id=str(data["task_id"]),
            executor=str(data["executor"]),
            target_name=str(data["target_name"]),
            local_bundle=str(data["local_bundle"]),
            remote_bundle=str(data["remote_bundle"]) if data.get("remote_bundle") else None,
            job_id=str(data["job_id"]) if data.get("job_id") is not None else None,
            pid=int(data["pid"]) if data.get("pid") is not None else None,
            host=str(data["host"]) if data.get("host") else None,
            memory_tier=int(data.get("memory_tier", 0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class TaskStatus:
    """Normalized execution state: running | completed | failed | cancelled | cancelling | unknown."""

    state: str
    detail: str = ""
    failure_kind: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in {"completed", "failed", "cancelled"}


class TaskExecutor(Protocol):
    target: ExecutionTarget

    def launch(
        self,
        bundle_dir: Path,
        *,
        worker_command: str,
        memory_tier: int = 0,
        job_name: str | None = None,
    ) -> TaskHandle: ...

    def inspect(self, handle: TaskHandle) -> TaskStatus: ...

    def inspect_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]: ...

    def collect(self, handle: TaskHandle) -> Path: ...

    def collect_many(self, handles: Sequence[TaskHandle]) -> dict[str, Path]: ...

    def cancel(self, handle: TaskHandle) -> TaskStatus: ...

    def cancel_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]: ...
