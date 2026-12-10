<div align="center">
<strong>English</strong> | <a href="README.md">简体中文</a>
</div>

# Run one NepTrain workflow generation from VASP

To create a project from scratch, the main README has complete recipes for initialization, seed labeling and workflow startup. [Quick starts](../../README.md#workflow-quickstart)

This tutorial is for first-time NepTrain users on Slurm. It exercises a real:

```text
seed data → student training → GPUMD sampling → FPS → VASP labeling
          → pre-training accuracy assessment → dataset merge → next generation or final training
```

The example uses Al and VASP for real labels on newly selected structures. The
repository cannot distribute VASP or POTCAR files. You need a working
`vasp_std` and licensed PAW_PBE resources.

## 1. Enter the example and install the environment

From the repository root:

```bash
cd examples/workflow-vasp-slurm
python -m pip install -e '../..[torchnep]'
```

Install from this checkout so NepTrain matches the supplied placeholder templates. Use the same source revision on MD worker nodes. The `gpumd-npt.in` file is rendered by NepTrain; do not pass it directly to GPUMD.

Training nodes must run `neptrain` and TorchNEP, MD nodes must run `gpumd`, and
labeling nodes must run `vasp_std`. Record the conda/module setup for each node
type and put it in `env-training.sh`, `env-gpumd.sh`, and `env-vasp.sh`.

## 2. Inspect the included seed structures

```bash
ls seed-train.xyz seed-validation.xyz structures/al.xyz
```

The example includes `seed-train.xyz` (24 frames), `seed-validation.xyz` (4 optional test frames),
and `structures/al.xyz`. It creates no energy, force, virial, or EMT labels. Step 6 labels the
seeds with the same backend, inputs, and resource directory used by the workflow.

## 3. Choose labeling resources

Set `labeling.resource_path` in project.yaml. The example selects Al/POTCAR. Edit `labeling.resources.Al` for another variant.

## 4. Configure the cluster

Open `project.yaml` and replace:

1. `REPLACE_GPU_PARTITION` with the training and GPUMD partition.
2. `REPLACE_CPU_PARTITION` with the VASP partition.
3. Set the resource root as described above.
4. The placeholder conda/module commands in all three `env-*.sh` files.

The example launches VASP with `NEPTRAIN_VASP_COMMAND: srun vasp_std`. Change
only that value if your cluster uses another launcher.

The supplied `INCAR` contains `KSPACING = 0.25` and `KGAMMA = True`, so
`kpoint_mode: auto` preserves these settings. Continue only when this produces
no output:

```bash
grep -R "REPLACE" project.yaml env-*.sh
```

## 5. Check the runtime prerequisites

Finish replacing resource paths, partitions, and setup commands before submitting
any job. The full `doctor --project` input check runs after the seed labeling below;
`train.xyz` does not exist yet. The next single-structure calculation tests the actual backend.

## 6. Label one structure first

Before starting the workflow, run a real backend smoke test:

```bash
neptrain label structures/al.xyz \
  --backend vasp \
  --project project.yaml \
  --target vasp \
  --wait \
  --output vasp-check.xyz
```

Verify all required labels:

```bash
python - <<'PY'
from ase.io import read
atoms = read("vasp-check.xyz")
print("energy:", atoms.get_potential_energy())
print("max |force|:", abs(atoms.get_forces()).max())
print("virial shape:", atoms.info["virial"].shape)
PY
```

If it fails, inspect `neptrain task logs <run_directory>` before proceeding.

Once the single-structure check passes, label the seeds with the same settings. Only the training set is required; an absent optional test set produces a warning and is skipped.

```bash
neptrain label seed-train.xyz --backend vasp --project project.yaml --target vasp --wait --output train.xyz
# Optional / 可选：
neptrain label seed-validation.xyz --backend vasp --project project.yaml --target vasp --wait --output validation.xyz
```

## 7. Start the workflow

```bash
neptrain workflow run project.yaml
neptrain workflow status vasp-tutorial-workflow --jobs
```

## 8. Inspect the completed generation

| Location | Contents |
|---|---|
| `generations/g001/02_explore/` | GPUMD trajectories and health report |
| `generations/g001/03_select/` | FPS selections, report, and `plots/selection-pca.png` |
| `generations/g001/04_label/labeled.xyz` | New VASP labels |
| `generations/g001/04_label/report.json` | Labeled counts and batch directories |
| `generations/g001/06_dataset/` | Merged training set |
| `generations/g001/01_train/` | Sampling model, `plots/training-convergence.png`, and `plots/training-parity-train.png` |
| `generations/g001/05_evaluate/` | Prediction error on new labels before training on them, plus `plots/evaluation-parity.png` |

The `evaluation:` configuration section controls optional diagnostics only and does not block progression. Acquisition accuracy thresholds live in
`workflow.convergence`; the example values are for the tutorial only. Final training requires accuracy,
production coverage, and the configured passing streak. Optional test reports are in `generations/g001/01_train/`.

The example sets `max_model_generations: 1`. A final `budget_exhausted` state
means the tutorial used its one-generation budget; it is not a Slurm or VASP
failure. Real failures appear in stage/job state and logs.

## 9. Convert it to a production project

- Expand seed coverage while preserving the same VASP theoretical level.
- Review `ENCUT`, pseudopotentials, k points, electronic convergence, and spin.
- Replace the 10–80-step NPT path with validated NPT sampling.
- Increase data volume, validation coverage, training size, and generations.
- Tune `structures_per_job`, `max_concurrent`, and Slurm resources.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `POTCAR version mismatch` | `titel` is incomplete | Copy the complete value from `grep -m1 TITEL` |
| `execution target ... FAIL` | Placeholder setup or partition remains | Remove every `REPLACE` value |
| VASP exits immediately | Module, license, or MPI launcher mismatch | Inspect task/stage logs |
| NaN trajectory | Unstable initial student or MD settings | Inspect `trajectory-health.json`; reduce timestep/temperature and improve seed data |

## NPT settings and validation limits

`gpumd-npt.in` uses isotropic `npt_scr`, target pressure 0 GPa, a rough elastic-modulus
parameter of 100 GPa, and thermostat/barostat coupling parameters of 100/1000 steps.
These are tutorial settings, not fitted material constants. The four-atom cell and 10–80
steps test file and stage handling; they cannot establish equilibration or a production model.
See the [GPUMD ensemble syntax](https://gpumd.org/gpumd/input_parameters/ensemble_standard.html).
The one-generation budget normally ends as `budget_exhausted`, not `complete`.

## Use ordinary LAMMPS NPT instead

`project-lammps.yaml`, `lammps-npt.in`, and `env-lammps.sh` reuse the same VASP data and
resources. Configure LAMMPS/NEPAdapters in the setup script and the partitions/paths in this
alternative YAML, then use `doctor --project project-lammps.yaml` and
`workflow run project-lammps.yaml --prepare-only`. Its output is
`vasp-lammps-tutorial-workflow`. Set `pressure_gpa` in GPa for both engines. NepTrain renders `{{ pressure }}` in GPa for GPUMD and converts it to bar for LAMMPS with `units metal`.

## Reuse this cluster for another material

From the new material directory, supply its own train.xyz and starting structures. Adjust material-specific training parameters and labeling settings as needed.

```bash
neptrain workflow init --from ../workflow-vasp-slurm/project.yaml
neptrain workflow run project.yaml
```
