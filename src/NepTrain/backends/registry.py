"""Declarative capability registry for training, MD, and labeling backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any

from NepTrain import NepTrainError


class BackendRegistryError(ValueError, NepTrainError):
    """Raised when an unknown backend is requested."""


@dataclass(frozen=True)
class TrainingBackendSpec:
    name: str
    supports_spin: bool = True
    supports_test_file: bool = False
    supports_finetune: bool = False
    supports_restart_checkpoint: bool = False
    required_binaries: tuple[str, ...] = ()
    required_python_modules: tuple[str, ...] = ()
    runner: Callable[..., Any] | None = None


@dataclass(frozen=True)
class MdBackendSpec:
    name: str
    supports_spin: bool = True
    pressure_unit: str = "gpa"  # "gpa" (GPUMD) or "bar" (LAMMPS metal)
    pressure_scale_from_gpa: float = 1.0
    required_binaries: tuple[str, ...] = ()
    required_python_modules: tuple[str, ...] = ()
    runner: Callable[..., Any] | None = None

    def convert_pressure_from_gpa(self, pressure_gpa: float) -> float:
        return float(pressure_gpa) * self.pressure_scale_from_gpa


@dataclass(frozen=True)
class LabelingBackendSpec:
    name: str
    kind: str  # "dft" | "teacher" | "toy"
    supports_spin: bool = True
    requires_manifest: bool = False
    default_manifest_filename: str | None = None
    default_input_filename: str | None = None
    default_structures_per_job: int = 1
    required_binaries: tuple[str, ...] = ()
    required_python_modules: tuple[str, ...] = ()
    runner: Callable[..., Any] | None = None


class BackendRegistry:
    """Single source of truth for backend capabilities and dispatch."""

    def __init__(self) -> None:
        self._training: dict[str, TrainingBackendSpec] = {}
        self._md: dict[str, MdBackendSpec] = {}
        self._labeling: dict[str, LabelingBackendSpec] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        self.register_training(
            TrainingBackendSpec(
                name="gpumd",
                supports_spin=True,
                supports_test_file=True,
                supports_finetune=False,
                supports_restart_checkpoint=True,
                required_binaries=("nep",),
            )
        )
        self.register_training(
            TrainingBackendSpec(
                name="torchnep",
                supports_spin=True,
                supports_test_file=False,
                supports_finetune=True,
                supports_restart_checkpoint=True,
                required_python_modules=("torch", "torchnep"),
            )
        )
        self.register_training(
            TrainingBackendSpec(
                name="toy",
                supports_spin=True,
                supports_test_file=False,
                supports_finetune=False,
                supports_restart_checkpoint=False,
            )
        )

        self.register_md(
            MdBackendSpec(
                name="gpumd",
                supports_spin=True,
                pressure_unit="gpa",
                pressure_scale_from_gpa=1.0,
                required_binaries=("gpumd",),
            )
        )
        self.register_md(
            MdBackendSpec(
                name="lammps",
                supports_spin=True,
                pressure_unit="bar",
                pressure_scale_from_gpa=10000.0,  # 1 GPa == 10,000 bar (units metal)
                required_binaries=("lmp",),
            )
        )
        self.register_md(
            MdBackendSpec(
                name="toy",
                supports_spin=True,
                pressure_unit="gpa",
                pressure_scale_from_gpa=1.0,
            )
        )

        self.register_labeling(
            LabelingBackendSpec(
                name="vasp",
                kind="dft",
                supports_spin=True,
                requires_manifest=True,
                default_manifest_filename="vasp-resources.json",
                default_input_filename="INCAR",
                default_structures_per_job=1,
                required_binaries=("vasp_std",),
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="abacus",
                kind="dft",
                supports_spin=True,
                requires_manifest=True,
                default_manifest_filename="abacus-resources.json",
                default_input_filename="INPUT",
                default_structures_per_job=1,
                required_binaries=("abacus",),
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="mace",
                kind="teacher",
                supports_spin=False,
                default_structures_per_job=64,
                required_python_modules=("mace",),
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="deepmd",
                kind="teacher",
                supports_spin=False,
                default_structures_per_job=64,
                required_python_modules=("deepmd",),
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="tace",
                kind="teacher",
                supports_spin=True,
                default_structures_per_job=64,
                required_python_modules=("tace",),
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="model",
                kind="teacher",
                supports_spin=True,
                default_structures_per_job=64,
            )
        )
        self.register_labeling(
            LabelingBackendSpec(
                name="toy",
                kind="toy",
                supports_spin=True,
                default_structures_per_job=8,
            )
        )

    def register_training(self, spec: TrainingBackendSpec) -> None:
        self._training[spec.name] = spec

    def register_md(self, spec: MdBackendSpec) -> None:
        self._md[spec.name] = spec

    def register_labeling(self, spec: LabelingBackendSpec) -> None:
        self._labeling[spec.name] = spec

    def training(self, name: str) -> TrainingBackendSpec:
        try:
            return self._training[name]
        except KeyError as error:
            raise BackendRegistryError(f"unsupported training backend: {name!r}") from error

    def md(self, name: str) -> MdBackendSpec:
        try:
            return self._md[name]
        except KeyError as error:
            raise BackendRegistryError(f"unsupported MD backend: {name!r}") from error

    def labeling(self, name: str) -> LabelingBackendSpec:
        try:
            return self._labeling[name]
        except KeyError as error:
            raise BackendRegistryError(f"unsupported labeling backend: {name!r}") from error

    @property
    def training_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._training))

    @property
    def md_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._md))

    @property
    def labeling_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._labeling))


registry = BackendRegistry()
