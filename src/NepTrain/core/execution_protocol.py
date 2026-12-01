"""Execution settings, saved handles, and the portable stage executor contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import shlex
from typing import Any, Mapping, Protocol

from NepTrain import NepTrainError
from .slurm import normalized_time_limit


class ExecutionError(RuntimeError, NepTrainError):
    """Raised when a stage cannot be transported, launched, or collected."""


class PermanentExecutionError(ExecutionError):
    """Raised when retrying the same execution operation cannot succeed."""


class SubmissionDeferred(ExecutionError):
    """Raised when a scheduler temporarily refuses additional submissions."""


def _slurm_memory_mebibytes(value: str, *, name: str) -> int:
    match = re.fullmatch(r"([1-9][0-9]*)([MGT]?)", value.upper())
    if match is None:
        raise ExecutionError(
            f"execution target {name}.memory_ladder values must be positive "
            "Slurm memory sizes such as 4G"
        )
    amount = int(match.group(1))
    scale = {"": 1, "M": 1, "G": 1024, "T": 1024**2}[
        match.group(2)
    ]
    return amount * scale


@dataclass(frozen=True)
class ExecutionTarget:
    """One named place where a stage can run."""

    name: str
    executor: str
    host: str | None = None
    work_root: str | None = None
    command: str = "neptrain"
    setup_script: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str = "01:00:00"
    cpus_per_task: int | None = None
    gpus_per_node: int | None = None
    directives: tuple[str, ...] = ()
    memory_ladder: tuple[str, ...] = ()
    labeling_resource_path: str | None = None
    environment: Mapping[str, str] = field(default_factory=dict)
    tasks_per_job: int = 1
    mpi_ranks: int | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Serialize the launcher, omitting default packing fields to preserve task IDs."""
        value = asdict(self)
        if self.tasks_per_job == 1:
            del value["tasks_per_job"]
        if self.mpi_ranks is None:
            del value["mpi_ranks"]
        return value

    @classmethod
    def from_mapping(cls, name: str, value: Mapping[str, Any]) -> "ExecutionTarget":
        """Validate and normalize one project execution target.

        Parameters
        ----------
        name : str
            Target name referenced by stage and sampling routes.
        value : mapping
            Process or Slurm settings from the project configuration.

        Returns
        -------
        ExecutionTarget
            Launcher settings used to prepare an immutable task bundle.

        Raises
        ------
        ExecutionError
            If the launcher, resources, or remote paths violate target policy.
        """
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ExecutionError(f"invalid execution target name: {name}")
        executor = str(value.get("executor", value.get("type", "process")))
        if executor not in {"process", "slurm"}:
            raise ExecutionError(
                f"execution target {name}.executor must be process or slurm"
            )
        command = str(value.get("command", "neptrain"))
        command_tokens = shlex.split(command)
        if not command_tokens or "=" in command_tokens[0]:
            raise ExecutionError(
                f"execution target {name}.command must start with an executable; "
                "put environment variables under environment"
            )
        host = value.get("host")
        work_root = value.get("work_root")
        if host and not re.fullmatch(r"[A-Za-z0-9_.@-]+", str(host)):
            raise ExecutionError(f"execution target {name} has an unsafe SSH host")
        if host and not work_root:
            raise ExecutionError(
                f"remote execution target {name} requires work_root"
            )
        if work_root and not re.fullmatch(r"(?:/|~/)[A-Za-z0-9_./-]+", str(work_root)):
            raise ExecutionError(
                f"execution target {name}.work_root must be a safe absolute path or start with ~/"
            )
        if work_root and ".." in Path(str(work_root).removeprefix("~/")).parts:
            raise ExecutionError(
                f"execution target {name}.work_root cannot contain parent traversal"
            )
        for field_name in ("partition", "qos", "time", "setup_script"):
            raw = value.get(field_name)
            if raw is not None and any(character in str(raw) for character in "\r\n"):
                raise ExecutionError(
                    f"execution target {name}.{field_name} cannot contain newlines"
                )
        for field_name in ("partition", "qos"):
            raw = value.get(field_name)
            if raw is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", str(raw)):
                raise ExecutionError(
                    f"execution target {name}.{field_name} contains unsafe characters"
                )
        try:
            time_limit = normalized_time_limit(value.get("time", "01:00:00"))
        except ValueError as error:
            raise ExecutionError(
                f"execution target {name}.time is invalid"
            ) from error
        if executor == "slurm" and not value.get("partition"):
            raise ExecutionError(
                f"Slurm execution target {name} requires partition"
            )
        width = value.get("tasks_per_job", 1)
        ranks = value.get("mpi_ranks")
        for field_name in ("tasks_per_job", "mpi_ranks"):
            if field_name in value:
                number = value[field_name]
                if type(number) is not int or number < 1 or executor != "slurm":
                    raise ExecutionError(f"{name}.{field_name} requires Slurm and a positive integer")
        cpus = value.get("cpus_per_task")
        gpus = value.get("gpus_per_node")
        if cpus is not None and int(cpus) < 1:
            raise ExecutionError(f"execution target {name} has invalid cpus_per_task")
        if gpus is not None and int(gpus) < 0:
            raise ExecutionError(f"execution target {name} has invalid gpus_per_node")
        labeling_resource_path = value.get("labeling_resource_path")
        if labeling_resource_path is not None and any(
            character in str(labeling_resource_path) for character in "\r\n"
        ):
            raise ExecutionError(
                f"execution target {name}.labeling_resource_path cannot "
                "contain newlines"
            )
        if labeling_resource_path is not None:
            resource_text = str(labeling_resource_path)
            if not (
                Path(resource_text).is_absolute()
                or resource_text.startswith("~/")
            ):
                raise ExecutionError(
                    f"execution target {name}.labeling_resource_path must be "
                    "absolute or start with ~/"
                )
            if ".." in Path(resource_text.removeprefix("~/")).parts:
                raise ExecutionError(
                    f"execution target {name}.labeling_resource_path cannot "
                    "contain parent traversal"
                )
        environment = dict(value.get("environment", {}))
        invalid_environment = [
            str(key)
            for key in environment
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key))
        ]
        if invalid_environment:
            raise ExecutionError(
                f"execution target {name} has invalid environment keys: "
                + ", ".join(invalid_environment)
            )
        directives = tuple(str(item) for item in value.get("directives", []))
        if any(
            "\n" in item
            or "\r" in item
            or not item.removeprefix("#SBATCH ").startswith("--")
            for item in directives
        ):
            raise ExecutionError(
                f"execution target {name} directives must be single-line Slurm --options"
            )
        memory_ladder = tuple(
            str(item) for item in value.get("memory_ladder", [])
        )
        if memory_ladder:
            if executor != "slurm":
                raise ExecutionError(
                    f"execution target {name}.memory_ladder requires Slurm"
                )
            if any(
                item.removeprefix("#SBATCH ").startswith("--mem")
                for item in directives
            ):
                raise ExecutionError(
                    f"execution target {name}.memory_ladder cannot be combined "
                    "with a --mem directive"
                )
            memory_values = [
                _slurm_memory_mebibytes(item, name=name)
                for item in memory_ladder
            ]
            if any(
                current <= previous
                for previous, current in zip(
                    memory_values, memory_values[1:], strict=False
                )
            ):
                raise ExecutionError(
                    f"execution target {name}.memory_ladder must be strictly increasing"
                )
        return cls(
            name=name,
            executor=executor,
            host=str(host) if host else None,
            work_root=str(work_root) if work_root else None,
            command=command,
            setup_script=str(value["setup_script"])
            if value.get("setup_script")
            else None,
            partition=str(value["partition"]) if value.get("partition") else None,
            qos=str(value["qos"]) if value.get("qos") else None,
            time=time_limit,
            cpus_per_task=int(cpus) if cpus is not None else None,
            gpus_per_node=int(gpus) if gpus is not None else None,
            directives=directives,
            tasks_per_job=width,
            mpi_ranks=ranks,
            memory_ladder=memory_ladder,
            labeling_resource_path=(
                str(labeling_resource_path)
                if labeling_resource_path is not None
                else None
            ),
            environment={
                str(key): str(item)
                for key, item in environment.items()
            },
        )


@dataclass(frozen=True)
class StageTask:
    """Identity and local bundle of a prepared workflow stage or shard."""

    task_id: str
    workflow_id: str
    generation: int
    stage: str
    target: str
    bundle: Path

    @property
    def descriptor(self) -> Path:
        return self.bundle / "task.json"


@dataclass(frozen=True)
class ExecutionHandle:
    """Persistent task identity and executor-specific job location."""

    task_id: str
    target: str
    executor: str
    execution_id: str
    local_bundle: str
    remote_bundle: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ExecutionHandle":
        return cls(
            task_id=str(value["task_id"]),
            target=str(value["target"]),
            executor=str(value["executor"]),
            execution_id=str(value["execution_id"]),
            local_bundle=str(value["local_bundle"]),
            remote_bundle=str(value["remote_bundle"])
            if value.get("remote_bundle")
            else None,
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class ExecutionStatus:
    """State of a submitted job, with optional scheduler or worker evidence."""

    state: str
    detail: str = ""
    failure_kind: str | None = None

    @property
    def terminal(self) -> bool:
        return self.state in {"completed", "failed", "cancelled"}


class StageExecutor(Protocol):
    """Operations supported by every process or scheduler execution backend."""

    def launch(self, task: StageTask) -> ExecutionHandle: ...

    def inspect(self, handle: ExecutionHandle) -> ExecutionStatus: ...

    def collect(self, handle: ExecutionHandle) -> Path: ...

    def cancel(self, handle: ExecutionHandle) -> ExecutionStatus: ...
