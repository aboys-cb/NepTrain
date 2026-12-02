"""NepTrain: composable NEP training, MD, labeling, selection, and active-learning workflows."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("NepTrain")
except PackageNotFoundError:
    __version__ = "0+unknown"


class NepTrainError(Exception):
    """Base class for domain errors reported directly to users."""


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ProjectConfig": ("NepTrain.config", "ProjectConfig"),
    "load_project_config": ("NepTrain.config", "load_project_config"),
    "registry": ("NepTrain.backends", "registry"),
    "train": ("NepTrain.manual", "run_manual_train"),
    "run_md": ("NepTrain.manual", "run_manual_md"),
    "label": ("NepTrain.manual", "run_manual_label"),
    "select": ("NepTrain.scientific.select", "select_structures"),
    "perturb": ("NepTrain.scientific.perturb", "perturb"),
    "WorkflowWorkspace": ("NepTrain.workflow", "WorkflowWorkspace"),
    "WorkflowController": ("NepTrain.workflow", "WorkflowController"),
    "prepare_workflow": ("NepTrain.workflow", "prepare_workflow"),
    "start_workflow": ("NepTrain.workflow", "start_workflow"),
    "resume_workflow": ("NepTrain.workflow", "resume_workflow"),
    "accept_workflow_candidate": ("NepTrain.workflow", "accept_workflow_candidate"),
    "inspect_workflow_status": ("NepTrain.workflow", "inspect_workflow_status"),
}


def __getattr__(name: str):
    try:
        module_name, attr = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module 'NepTrain' has no attribute {name!r}") from error
    value = getattr(import_module(module_name), attr)
    globals()[name] = value
    return value


__all__ = ["NepTrainError", "__version__", *_LAZY_EXPORTS]
