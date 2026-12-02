"""Declarative backend registry and scientific adapter implementations."""

from __future__ import annotations

from .registry import (
    BackendRegistry,
    LabelingBackendSpec,
    MdBackendSpec,
    TrainingBackendSpec,
    registry,
)

__all__ = [
    "BackendRegistry",
    "LabelingBackendSpec",
    "MdBackendSpec",
    "TrainingBackendSpec",
    "registry",
]
