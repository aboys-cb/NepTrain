"""Locking and crash recovery for durable workflow state."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path
import shutil
from typing import Any, Iterator

from .persistence import atomic_write_json
from .workflow_workspace import WorkflowConfigError, WorkflowError, WorkflowWorkspace, read_workflow_json


@contextmanager
def workflow_lock(output_dir: Path) -> Iterator[None]:
    """Serialize scheduler side effects and manifest updates per workflow."""

    try:
        lock_path = WorkflowWorkspace.locate(output_dir).manifest_lock
    except FileNotFoundError:
        lock_path = output_dir / ".workflow-manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def controller_action_lock(root: str | Path, *, preview: bool) -> Iterator[None]:
    """Serialize competing controller actions through worker startup."""
    try:
        workspace = WorkflowWorkspace.locate(root)
    except FileNotFoundError as error:
        manifest = Path(root).expanduser().resolve() / ".neptrain/manifest.json"
        raise WorkflowError(f"prepared workflow manifest does not exist: {manifest}") from error
    path = workspace.internal_dir / ".control.lock"
    if preview and not path.exists():
        yield
        return
    with path.open("r+" if preview else "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise WorkflowError("workflow is already running or another controller action is in progress") from error
        yield


def _copy_restart_metadata(source: Path, target: Path) -> None:
    try:
        target.hardlink_to(source)  # These three files are replaced atomically by their writers.
    except OSError:
        shutil.copy2(source, target)


def _recover_restart_checkpoint(workspace: WorkflowWorkspace, *, preview: bool = False) -> None:
    """Restore before launch, leaving the original backups intact until all replacements succeed."""
    pending = workspace.restart_checkpoint
    staging = pending.with_name(".restart-staging")
    if pending.exists():
        if preview:
            raise WorkflowError("An interrupted restart must be recovered. Run workflow resume or repeat the restart without --dry-run.")
        paths = (workspace.manifest, workspace.ledger, workspace.controller_file)
        for path in paths:
            backup = pending / path.name
            if backup.is_file() == (pending / (path.name + ".absent")).is_file():
                raise WorkflowError(f"Restart checkpoint is incomplete: {backup}. Restore it before continuing.")
        staging.mkdir(mode=0o700, exist_ok=True)
        scratch = staging / "restore.tmp"
        for path in paths:
            backup = pending / path.name
            if backup.is_file():
                scratch.unlink(missing_ok=True)
                _copy_restart_metadata(backup, scratch)
                scratch.replace(path)
            else:
                path.unlink(missing_ok=True)
        pending.rename(staging / "before")
    if not preview and staging.exists():
        shutil.rmtree(staging)


@contextmanager
def restart_checkpoint(
    workspace: WorkflowWorkspace, *, generation: int, from_stage: str, task_scope: str
) -> Iterator[None]:
    """Publish the manifest, scientific ledger and controller state together.

    Parameters
    ----------
    workspace : WorkflowWorkspace
        Stopped workflow with the manifest and controller locks held.
    generation : int
        Generation whose stage records will be reopened.
    from_stage, task_scope : str
        Restart choices reported by status while the commit is pending.

    Notes
    -----
    Renaming the pending directory commits the revision. A process that exits
    before this rename leaves the previous files available for recovery.
    """
    pending = workspace.restart_checkpoint
    staging = pending.with_name(".restart-staging")
    staging.mkdir(mode=0o700)
    before = staging / "before"
    before.mkdir(mode=0o700)
    try:
        for path in (workspace.manifest, workspace.ledger, workspace.controller_file):
            if path.is_file():
                _copy_restart_metadata(path, before / path.name)
            else:
                (before / (path.name + ".absent")).touch()
        atomic_write_json(before / "restart.json", {
            "generation": generation, "from_stage": from_stage, "task_scope": task_scope,
        })
        before.rename(pending)
        yield
        pending.rename(before)
    except BaseException:
        _recover_restart_checkpoint(workspace)
        raise
    shutil.rmtree(staging, ignore_errors=True)


@contextmanager
def stopped_workflow_lock(root: Path, *, preview: bool = False) -> Iterator[WorkflowWorkspace]:
    """Guard manifest and controller state together against all other writers."""
    workspace = WorkflowWorkspace.locate(root)
    with ExitStack() as stack:
        for path in (workspace.manifest_lock, workspace.controller_lock):
            if preview and not path.exists():
                continue
            handle = stack.enter_context(path.open("r+" if preview else "a+"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise WorkflowConfigError(
                    "Workflow is running or busy. Stop the controller with "
                    "workflow stop --keep-jobs before changing workflow state."
                ) from error
        _recover_restart_checkpoint(workspace, preview=preview)
        yield workspace


def read_restart_checkpoint(workspace: WorkflowWorkspace) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Read the restart intent and previous manifest while publication is pending."""
    pending = workspace.restart_checkpoint
    if not pending.is_dir():
        return None
    try:
        intent = read_workflow_json(pending / "restart.json", role="restart checkpoint")
        original = read_workflow_json(pending / "manifest.json", role="committed workflow manifest")
    except WorkflowError:
        if not pending.exists():  # Publication finished during this read.
            return None
        raise
    return intent, original
