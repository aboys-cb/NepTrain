<div align="center">
<strong>English</strong> | <a href="README.md">简体中文</a>
</div>

# NepTrain examples

To create a project from scratch, the main README has complete recipes for initialization, seed labeling and workflow startup. [Quick starts](../README.md#workflow-quickstart)

Choose a route by labeling source. Do not infer which script to run from the
source-tree layout.

| Goal | Example | Label source | External programs |
|---|---|---|---|
| Active learning with VASP | [`workflow-vasp-slurm`](workflow-vasp-slurm/README.en.md) | VASP single-point calculations | TorchNEP, GPUMD, VASP, Slurm |
| Active learning with ABACUS | [`workflow-abacus-slurm`](workflow-abacus-slurm/README.en.md) | ABACUS single-point calculations | TorchNEP, GPUMD, ABACUS, Slurm |
| Distillation from DPA-3/DPA-4 | [`distillation-deepmd`](distillation-deepmd/README.en.md) | DeepMD/DPA teacher | TorchNEP, DeePMD-kit, optionally GPUMD |
| Distillation from MACE | [`distillation-mace`](distillation-mace/README.en.md) | MACE teacher | TorchNEP, MACE, optionally GPUMD |
| Distillation from TACE | [`distillation-tace`](distillation-tace/README.en.md) | TACE teacher | TorchNEP, TACE, optionally GPUMD |

Recommended learning order:

1. Run the standalone labeling command and confirm that the backend produces
   energy, forces, and virial.
2. Run the student smoke training and confirm that the training backend reads
   the labels.
3. Run one workflow generation with the supplied `project.yaml`.
4. Replace the tutorial data, short MD run, and smoke `nep.in` with production
   settings.

These examples teach the software path; they do not supply production-ready potentials.

## Coverage and limits

| Configuration | System and sampling | What it teaches |
|---|---|---|
| VASP `project.yaml` | Periodic Al, GPUMD NPT | Slurm targets, pinned POTCAR, same-backend seed labels |
| VASP `project-lammps.yaml` | Periodic Al, LAMMPS NPT | Switching MD backends |
| ABACUS `project.yaml` | Periodic Al, GPUMD NPT | Plane waves, pinned UPF, backend replacement |
| [ABACUS DeltaSpin](workflow-abacus-deltaspin/README.en.md) | Periodic bcc Fe, GPUMD TSPIN NVT or NPT | LCAO constrained moments, magnetic-force labels and spin training |
| MACE / TACE | Periodic Al, GPUMD NPT | Teacher invocation, hashes, and provenance |
| DeepMD / DPA | Single water molecule in vacuum, GPUMD NVT | Multiple elements, model head, fixed-volume molecular labels |

All example projects use `schema_version: 9`; test data are optional. DFT seeds are unlabeled until
processed with the same backend and inputs used later. No EMT/DFT mixing is part of the tutorial.
Set `pressure_gpa` in GPa for both engines. NepTrain renders `{{ pressure }}` in GPa for GPUMD and converts it to bar for LAMMPS with `units metal`.
The isolated molecule remains NVT. Short trajectories verify interfaces, not equilibration.
Temperature, coupling parameters, timesteps, and acceptance thresholds need system-specific validation.

These cases do not establish scientific acceptance for alloy defects, phase transitions, or large
magnetic training campaigns. Local tests cover YAML, generators, template rendering, and stage contracts;
real backend runs require configured software and resources as described in each tutorial.

## Inspecting results

Start with `neptrain workflow status <workflow-directory>` for the current stage,
the latest three new-label evaluations, convergence requirements, and plot paths.
Use `--details` for all evaluations and optional test diagnostics, or `--jobs`
for grouped tasks. Job progress uses the controller's cached observations; check their timestamps.

Example result paths are relative to the workflow directory, named by `workflow.id` under the project directory by default.
Under `generations/<number>/`, inspect `01_train/plots/` for loss and parity plots, `03_select/plots/selection-pca.png` for the
candidate and selected distributions, and `05_evaluate/plots/evaluation-parity.png` for
predictions on new labels before training on them. Native TorchNEP parity uses
the final epoch, which may differ from the activated best model. With no valid
plot data, only a report explaining the reason is written. JSON is for scripts
and provenance; status and PNG are the usual human-facing views.
