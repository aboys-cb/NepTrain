<div align="center"><strong>English</strong> | <a href="README.md">简体中文</a></div>

# Fe DeltaSpin, LAMMPS NPT, and multiple routes

To create a project from scratch, the main README has complete recipes for initialization, seed labeling and workflow startup. [Quick starts](../../README.md#workflow-quickstart)

This example covers constrained moments, spin NPT, and independent route coverage using
16-atom bcc Fe. Collinear and canted starts are tutorial inputs, not an accepted Fe model.

You need a DeltaSpin-enabled `vasp_ncl`, TorchNEP supporting `spin_mode 1`, matching
NEPAdapters, and LAMMPS with USER-DYNSPIN and the NEP plugin. The local process target uses
your current compute allocation; do not launch it on a cluster login node. For Slurm targets,
see the [ordinary VASP tutorial](../workflow-vasp-slurm/README.en.md).

```bash
cd examples/workflow-vasp-deltaspin
python -m pip install -e '../..[torchnep]'
python make_candidates.py
```

Set labeling.resource_path to the POTCAR root in project.yaml. Configure the LAMMPS plugin and, if needed, `NEPTRAIN_VASP_COMMAND`.
The generator writes 12 unlabeled structures and `structures/fm.xyz` / `structures/canted.xyz`.
It supplies per-atom `spin:R:3` in mu_B, never fabricated energy, forces, or magnetic forces.
Review functional, SOC, k points, and moment definition in INCAR before using them consistently.
NepTrain fills `MAGMOM` and `M_DELTASPIN` from each frame's spin targets.

```bash
neptrain label structures/canted.xyz --backend vasp --project project.yaml --wait --output check.xyz
python - <<'PY'
from ase.io import read
from NepTrain.core.spin import validate_spin_dataset
frames = read('check.xyz', index=':')
print(validate_spin_dataset(frames, require_mforce=True))
print(frames[0].arrays['spin'])
print(frames[0].arrays['mforce'])
PY
neptrain label seed-train.xyz --backend vasp --project project.yaml --wait --output train.xyz
neptrain workflow run project.yaml
neptrain workflow status fe-deltaspin-workflow --jobs
```

No test dataset is required. `nep.in` explicitly selects Spin NEP Lite (`spin_mode 1`);
training and inference must support the same format. The `dynspin/glsd/npt` template uses
LAMMPS metal uses K and ps for temperature and time. Set `pressure_gpa` in GPa in the project. NepTrain converts this value to bar when rendering the LAMMPS template.

## Run the same structure with GPUMD

Once the workflow publishes its model, run these commands on a compute node with TSPIN-enabled GPUMD. They start from the canted Fe structure and write fixed-cell and zero-pressure trajectories.

```bash
neptrain md structures/canted.xyz --backend gpumd --spin --ensemble nvt --steps 100 --model fe-deltaspin-workflow/latest/nep.txt -o tspin-nvt.xyz
neptrain md structures/canted.xyz --backend gpumd --spin --ensemble npt --pressure-gpa 0 --steps 100 --model fe-deltaspin-workflow/latest/nep.txt -o tspin-npt.xyz
```

Inspect `generations/g001/04_label/` for spin/mforce labels and provenance, `generations/g001/05_evaluate/` for
pre-training E/F/M errors and `plots/evaluation-parity.png`, and `update/` for the enlarged dataset. Status explains missing
accuracy, passing streaks, or production coverage independently for both routes.
Also inspect `generations/g001/01_train/plots/training-convergence.png` and
`training-parity-train.png`, plus `generations/g001/03_select/plots/selection-pca.png`.

One generation, 10–80 MD steps, and illustrative thresholds only test the interface.
`budget_exhausted` is expected and does not mean DeltaSpin failed or the model is accepted.
Production requires broader structural and spin coverage, derivative/sign checks, consistent
moment definitions, and NPT stability validation. Automated tests cover configuration,
generation, and rendering; real VASP, LAMMPS, and spin training require validation in the configured compute environment.

## Reuse this cluster for another material

From the new material directory, supply its own train.xyz and starting structures. Adjust material-specific training parameters and labeling settings as needed.

```bash
neptrain workflow init --from ../workflow-vasp-deltaspin/project.yaml
neptrain workflow run project.yaml
```

## Create a GPUMD spin project on Slurm

From this example directory, create a separate Fe project. For NPT, use `--ensemble npt` and a fresh directory such as `Fe-npt`.

```bash
python make_candidates.py --output-dir Fe-nvt
cp nep.in Fe-nvt/nep.in
neptrain workflow init --profile slurm \
  --labeling-backend vasp --training-backend torchnep --md-backend gpumd \
  --spin --ensemble nvt --directory Fe-nvt
cd Fe-nvt
```

Set the GPU and CPU partitions and `labeling.resource_path` in `project.yaml`. Load TorchNEP and TSPIN-enabled GPUMD in `env-gpu.sh`, and the DeltaSpin VASP environment in `env-cpu.sh`.

```bash
neptrain label seed-train.xyz --project project.yaml --wait -o train.xyz
neptrain workflow run project.yaml -o run
neptrain workflow status run --jobs
```
