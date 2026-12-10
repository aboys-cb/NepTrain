<div align="center">
<strong>English</strong> | <a href="README.md">简体中文</a>
</div>

# Run one NepTrain workflow generation from ABACUS

To create a project from scratch, the main README has complete recipes for initialization, seed labeling and workflow startup. [Quick starts](../../README.md#workflow-quickstart)

This tutorial is for first-time NepTrain users on Slurm. It exercises:

```text
seed data → student training → GPUMD sampling → FPS → ABACUS labeling
          → pre-training accuracy assessment → dataset merge → next generation or final training
```

The example uses Al with an ABACUS plane-wave basis. The repository does not
distribute ABACUS pseudopotentials; you need a working `abacus` executable and
the corresponding UPF file.

## 1. Enter the example and install the environment

```bash
cd examples/workflow-abacus-slurm
python -m pip install -e '../..[torchnep]'
```

Install from this checkout so NepTrain matches the supplied placeholder templates. Use the same source revision on MD worker nodes. The `gpumd-npt.in` file is rendered by NepTrain; do not pass it directly to GPUMD.

Training nodes need TorchNEP, MD nodes need GPUMD, and labeling nodes need
ABACUS. Put their conda/module setup in `env-training.sh`, `env-gpumd.sh`, and
`env-abacus.sh`.

## 2. Inspect the included seed structures

```bash
ls seed-train.xyz seed-validation.xyz structures/al.xyz
```

The example includes `seed-train.xyz` (24 frames), `seed-validation.xyz` (4 optional test frames),
and `structures/al.xyz`. It creates no energy, force, virial, or EMT labels. Step 6 labels the
seeds with the same backend, inputs, and resource directory used by the workflow.

## 3. Choose labeling resources

Set `labeling.resource_path` in project.yaml. A single matching UPF is selected automatically. For multiple choices, set `labeling.resources.Al`, for example `{pseudopotential: Al_ONCV_PBE.upf}`. Ordinary PW needs only the UPF. LCAO and constrained-spin PW also need a matching ORB for each element. A unique match is selected automatically.

## 4. Configure the cluster

In `project.yaml`, replace:

1. `REPLACE_GPU_PARTITION` with the training and GPUMD partition.
2. `REPLACE_CPU_PARTITION` with the ABACUS partition.
3. Set the resource root as described above.
4. Placeholder conda/module commands in the three `env-*.sh` files.

The example uses `NEPTRAIN_ABACUS_COMMAND: srun abacus`. Change that
environment variable if your cluster uses another launcher.

The supplied `INPUT` contains `kspacing 0.25`, so `kpoint_mode: auto` keeps it.
Continue only when this command has no output:

```bash
grep -R "REPLACE" project.yaml env-*.sh
```

## 5. Check the runtime prerequisites

Finish replacing resource paths, partitions, and setup commands before submitting
any job. The full `doctor --project` input check runs after the seed labeling below;
`train.xyz` does not exist yet. The next single-structure calculation tests the actual backend.

## 6. Label one structure first

```bash
neptrain label structures/al.xyz \
  --backend abacus \
  --project project.yaml \
  --target abacus \
  --wait \
  --output abacus-check.xyz
```

Check all required labels:

```bash
python - <<'PY'
from ase.io import read
atoms = read("abacus-check.xyz")
print("energy:", atoms.get_potential_energy())
print("max |force|:", abs(atoms.get_forces()).max())
print("virial shape:", atoms.info["virial"].shape)
PY
```

On failure, inspect `neptrain task logs <run_directory>`. Do not start the
workflow until standalone labeling succeeds.

Once the single-structure check passes, label the seeds with the same settings. Only the training set is required; an absent optional test set produces a warning and is skipped.

```bash
neptrain label seed-train.xyz --backend abacus --project project.yaml --target abacus --wait --output train.xyz
# Optional / 可选：
neptrain label seed-validation.xyz --backend abacus --project project.yaml --target abacus --wait --output validation.xyz
```

## 7. Start the workflow

```bash
neptrain workflow run project.yaml
neptrain workflow status abacus-tutorial-workflow --jobs
```

## 8. Inspect the completed generation

| Location | Contents |
|---|---|
| `generations/g001/02_explore/` | GPUMD trajectories and health report |
| `generations/g001/03_select/` | FPS results and `plots/selection-pca.png` |
| `generations/g001/04_label/labeled.xyz` | New ABACUS labels |
| `generations/g001/04_label/report.json` | Labeled counts and batch directories |
| `generations/g001/06_dataset/` | Merged training set |
| `generations/g001/01_train/` | Sampling model, `plots/training-convergence.png`, and `plots/training-parity-train.png` |
| `generations/g001/05_evaluate/` | Prediction error on new labels before training on them, plus `plots/evaluation-parity.png` |

The `evaluation:` configuration section controls optional diagnostics only and does not block progression. Acquisition accuracy thresholds live in
`workflow.convergence`; the example values are for the tutorial only. Final training requires accuracy,
production coverage, and the configured passing streak. Optional test reports are in `generations/g001/01_train/`.

A final `budget_exhausted` state means the example used its one-generation
budget. Determine real failures from stage/job states and logs.

## 9. Convert it to a production project

- Expand the training set with labels from the same ABACUS theoretical level.
- Pin UPF files for every element and ORB files for LCAO or constrained-spin PW.
- Review `ecutwfc`, k points, smearing, magnetism, and SCF convergence.
- Replace the 10–80-step NPT path with validated sampling.
- Increase data volume, validation coverage, training size, and generations.
- Tune Slurm resources and labeling concurrency.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `does not declare its element` | UPF lacks recognizable `element=` metadata | Use the correct ABACUS UPF and inspect it |
| `execution target ... FAIL` | Placeholder setup or partition remains | Remove every `REPLACE` value |
| ABACUS exits immediately | Module, MPI launcher, or INPUT mismatch | Inspect task/stage logs |
| NaN trajectory | Unstable student or MD settings | Inspect the health report; reduce timestep/temperature and improve seed data |

## NPT settings and validation limits

`gpumd-npt.in` uses isotropic `npt_scr`, target pressure 0 GPa, a rough elastic-modulus
parameter of 100 GPa, and thermostat/barostat coupling parameters of 100/1000 steps.
These are tutorial settings, not fitted material constants. The four-atom cell and 10–80
steps test file and stage handling; they cannot establish equilibration or a production model.
See the [GPUMD ensemble syntax](https://gpumd.org/gpumd/input_parameters/ensemble_standard.html).
The one-generation budget normally ends as `budget_exhausted`, not `complete`.

## Reuse this cluster for another material

From the new material directory, supply its own train.xyz and starting structures. Adjust material-specific training parameters and labeling settings as needed.

```bash
neptrain workflow init --from ../workflow-abacus-slurm/project.yaml
neptrain workflow run project.yaml
```
