"""Pure scientific data contracts, descriptors, FPS, coverage, prediction, and reporting."""

from __future__ import annotations

from .composition import reduced_composition
from .data import (
    STRUCTURE_ID_VERSION,
    ScientificDataError,
    bind_labeled_frames_to_inputs,
    dft_protocol_id,
    dft_protocol_ids,
    known_labeled_structure_ids,
    reference_energy,
    reference_forces,
    structure_id,
    validate_labeled_frame,
    validate_labeled_frames,
)
from .descriptors import (
    DESCRIPTOR_REDUCTIONS,
    ELEMENTWISE_MEAN_STD,
    GLOBAL_MEAN,
    DescriptorCalculator,
    Nep3Calculator,
    descriptor_elements,
    reduce_atomic_descriptors,
    resolve_backend,
)
from .fps import (
    HierarchicalFPSResult,
    adaptive_novelty_threshold,
    farthest_point_sampling,
    hierarchical_farthest_point_sampling,
)
from .perturb import perturb
from .prediction import PREDICTION_METRIC_BASIS, ParitySeries, compare_predictions
from .reporting import (
    ReportArtifacts,
    build_evaluation_report,
    build_parity_report,
    build_selection_pca_report,
    build_training_parity_reports,
    build_training_report,
)
from .select import SelectionError, SelectionResult, select_from_files, select_structures
from .spin import MFORCE_KEY, SPIN_KEY, validate_spin_dataset, write_spin_extxyz
from .structures import StructureReadError, read_structures
from .xyz import extxyz_offsets, iread_extxyz, read_atoms, read_extxyz_at, write_extxyz

__all__ = [
    "DESCRIPTOR_REDUCTIONS",
    "DescriptorCalculator",
    "ELEMENTWISE_MEAN_STD",
    "GLOBAL_MEAN",
    "HierarchicalFPSResult",
    "MFORCE_KEY",
    "Nep3Calculator",
    "PREDICTION_METRIC_BASIS",
    "ParitySeries",
    "ReportArtifacts",
    "SPIN_KEY",
    "STRUCTURE_ID_VERSION",
    "ScientificDataError",
    "SelectionError",
    "SelectionResult",
    "StructureReadError",
    "adaptive_novelty_threshold",
    "bind_labeled_frames_to_inputs",
    "build_evaluation_report",
    "build_parity_report",
    "build_selection_pca_report",
    "build_training_parity_reports",
    "build_training_report",
    "compare_predictions",
    "descriptor_elements",
    "dft_protocol_id",
    "dft_protocol_ids",
    "extxyz_offsets",
    "farthest_point_sampling",
    "hierarchical_farthest_point_sampling",
    "iread_extxyz",
    "known_labeled_structure_ids",
    "perturb",
    "read_atoms",
    "read_extxyz_at",
    "read_structures",
    "reduce_atomic_descriptors",
    "reduced_composition",
    "reference_energy",
    "reference_forces",
    "resolve_backend",
    "select_from_files",
    "select_structures",
    "structure_id",
    "validate_labeled_frame",
    "validate_labeled_frames",
    "validate_spin_dataset",
    "write_extxyz",
    "write_spin_extxyz",
]
