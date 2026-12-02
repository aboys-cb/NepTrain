"""Task executors for process (local/SSH) and Slurm (local/SSH) targets."""

from __future__ import annotations

from NepTrain.config.schema import ExecutionTarget
from .process import ProcessExecutor
from .slurm import SlurmExecutor


def build_executor(target: ExecutionTarget, *, workflow_id: str = "default"):
    """Instantiate the matching executor for an ExecutionTarget."""
    if target.executor == "slurm":
        return SlurmExecutor(target, workflow_id=workflow_id)
    return ProcessExecutor(target, workflow_id=workflow_id)


__all__ = ["ProcessExecutor", "SlurmExecutor", "build_executor"]
