"""Inspect and collect already submitted stage tasks on a single target."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .execution_protocol import ExecutionHandle, ExecutionStatus, PermanentExecutionError, StageExecutor


_MAX_PARALLEL_OBSERVATIONS = 4


class BatchResponseError(RuntimeError):
    """An executor returned an unusable batch response."""


@dataclass
class TaskObservation:
    task: dict[str, Any]
    executor: StageExecutor
    handle: ExecutionHandle
    status: ExecutionStatus
    result: Path | PermanentExecutionError | None = None


def inspect_tasks(
    tasks: Sequence[dict[str, Any]],
    executor_for: Callable[[dict[str, Any]], StageExecutor],
    *,
    parallel: bool = False,
) -> list[TaskObservation]:
    """Inspect handles on one target without collecting results or editing the tasks.

    Parameters
    ----------
    tasks : sequence of dict
        Saved tasks with compatible launch settings and an execution handle.
    executor_for : callable
        Resolve the executor for a saved task.
    parallel : bool, optional
        Allow concurrent single-job inspections with a separate executor per task.

    Returns
    -------
    list of TaskObservation
        Observations in input order, with their executors available for collection.
    """
    if not tasks:
        return []
    executor = executor_for(tasks[0])
    handles = [ExecutionHandle.from_mapping(task["handle"]) for task in tasks]
    inspect_many = getattr(executor, "inspect_many", None)
    if callable(inspect_many):
        statuses = tuple(inspect_many(handles))
        if len(statuses) != len(tasks):
            raise BatchResponseError("batch executor returned the wrong number of inspection results")
        return [
            TaskObservation(task, executor, handle, status)
            for task, handle, status in zip(tasks, handles, statuses, strict=True)
        ]

    def inspect_one(task, handle):
        worker = executor_for(task) if parallel else executor
        return TaskObservation(task, worker, handle, worker.inspect(handle))

    if parallel:
        with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_OBSERVATIONS, len(tasks))) as pool:
            return list(pool.map(inspect_one, tasks, handles))
    return list(map(inspect_one, tasks, handles))


def collect_completed(observations: Sequence[TaskObservation]) -> None:
    """Attach local result paths or permanent validation errors to completed tasks.

    Parameters
    ----------
    observations : sequence of TaskObservation
        Results of inspecting a single target. Collection uses the original
        executor for each handle when the target lacks batch support.

    Raises
    ------
    ExecutionError
        If the transfer must be retried. The controller keeps the saved handles.
    BatchResponseError
        If the executor returns an invalid result or an incomplete batch.
    """
    completed = [
        item for item in observations
        if item.status.state not in {"failed", "cancelled", "running", "unknown"}
    ]
    if not completed:
        return
    collect_many = getattr(completed[0].executor, "collect_many", None)
    if callable(collect_many):
        results = collect_many([item.handle for item in completed])
        if len(results) != len(completed):
            raise BatchResponseError("batch executor returned the wrong number of collection results")
        for item, result in zip(completed, results, strict=True):
            if not isinstance(result, (Path, PermanentExecutionError)):
                raise BatchResponseError("batch executor returned an invalid collection result")
            item.result = result
        return

    def collect_one(item):
        try:
            item.result = item.executor.collect(item.handle)
        except PermanentExecutionError as error:
            item.result = error

    with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_OBSERVATIONS, len(completed))) as pool:
        # Consume results so transient transfer errors reach the controller.
        list(pool.map(collect_one, completed))
