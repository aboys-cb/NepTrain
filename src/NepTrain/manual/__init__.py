"""Thin standalone task runner built directly on NepTrain.runtime and NepTrain.backends."""

from __future__ import annotations

from .runner import (
    ManualTaskError,
    ManualTaskResult,
    cancel_manual_operation,
    inspect_manual_operation,
    manual_operation_logs,
    run_manual_label,
    run_manual_md,
    run_manual_train,
    run_manual_worker,
    wait_manual_operation,
)

__all__ = [
    "ManualTaskError",
    "ManualTaskResult",
    "cancel_manual_operation",
    "inspect_manual_operation",
    "manual_operation_logs",
    "run_manual_label",
    "run_manual_md",
    "run_manual_train",
    "run_manual_worker",
    "wait_manual_operation",
]
