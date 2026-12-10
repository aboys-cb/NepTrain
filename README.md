[简体中文](README.zh-CN.md)

# NepTrain

NepTrain trains neuroevolution potentials (NEPs) through active learning. Run molecular dynamics, select structures, label them with DFT or a teacher model, and use the new data for the next training round. Each step can also run on its own.

[Slurm quick start](#workflow-quickstart) · [Example projects](examples/README.en.md) · [Standalone commands](https://neptrain.readthedocs.io/en/latest/command/manual.html)

## Install and try it locally

With Python 3.10 or later, install from source to run the examples below. The last command runs a small built-in workflow locally.

```bash
git clone https://github.com/aboys-cb/NepTrain.git
cd NepTrain
python -m pip install -e .
neptrain smoke --profile ordinary --workflow
```

For a TorchNEP recipe, install PyTorch for your hardware, then run `python -m pip install -e '.[torchnep]'`. [Installation guide](https://neptrain.readthedocs.io/en/latest/install/index.html)

<a id="workflow-quickstart"></a>

## Start a Slurm workflow

**1. Create a material project.** From the repository root, run one of the four recipes. Each generates seed structures and MD starting structures. `--directory` names the material directory.

<details open>
<summary>Al · VASP + TorchNEP + LAMMPS (NPT)</summary>

Requires `vasp_std` and LAMMPS with NEP support.

```bash
python examples/prepare_al_seed.py --output-dir Al-vasp
neptrain workflow init --profile slurm \
  --labeling-backend vasp --training-backend torchnep --md-backend lammps \
  --ensemble npt --directory Al-vasp
cd Al-vasp
```

</details>

<details>
<summary>Al · ABACUS + GPUMD NEP + GPUMD (NPT)</summary>

Uses ABACUS in plane-wave mode, `nep` for training and `gpumd` for MD.

```bash
python examples/prepare_al_seed.py --output-dir Al-abacus
neptrain workflow init --profile slurm \
  --labeling-backend abacus --training-backend gpumd --md-backend gpumd \
  --ensemble npt --directory Al-abacus
cd Al-abacus
```

</details>

<details>
<summary>Fe · VASP DeltaSpin + TorchNEP + GPUMD (NVT)</summary>

Requires a DeltaSpin-enabled `vasp_ncl` and GPUMD with TSPIN support. The generated `gpumd.in` uses `nvt_tspin` at 300 K with a fixed cell.

```bash
python examples/workflow-vasp-deltaspin/make_candidates.py --output-dir Fe-nvt
cp examples/workflow-vasp-deltaspin/nep.in Fe-nvt/nep.in
neptrain workflow init --profile slurm \
  --labeling-backend vasp --training-backend torchnep --md-backend gpumd \
  --spin --ensemble nvt --directory Fe-nvt
cd Fe-nvt
```

</details>

<details>
<summary>Fe · VASP DeltaSpin + TorchNEP + GPUMD (NPT)</summary>

Requires a DeltaSpin-enabled `vasp_ncl` and GPUMD with TSPIN support. The generated `gpumd.in` uses `npt_tspin` at 300 K and 0 GPa with isotropic pressure control.

```bash
python examples/workflow-vasp-deltaspin/make_candidates.py --output-dir Fe-npt
cp examples/workflow-vasp-deltaspin/nep.in Fe-npt/nep.in
neptrain workflow init --profile slurm \
  --labeling-backend vasp --training-backend torchnep --md-backend gpumd \
  --spin --ensemble npt --directory Fe-npt
cd Fe-npt
```

</details>

**2. Set up the cluster once.** In the material directory you just entered, edit these files:

- In `project.yaml`, set `execution.targets.gpu.partition` and `execution.targets.cpu.partition` to your Slurm partitions.
- In the same file, set `labeling.resource_path` to the directory containing the POTCAR or UPF files. A unique match is selected automatically. For multiple matches, choose the file in `labeling.resources`. Ordinary ABACUS PW needs a UPF per element. LCAO and constrained-spin PW also need an ORB.
- In `env-gpu.sh` and `env-cpu.sh`, activate NepTrain and load the executables for the corresponding target. These recipes train and run GPUMD on the GPU target, and run DFT and LAMMPS on the CPU target.

**3. Label the seeds and start the run.** If you already have a compatible labeled `train.xyz`, start at the second command. The default workflow runs one sampling generation.

```bash
neptrain label seed-train.xyz --project project.yaml --wait -o train.xyz
neptrain workflow run project.yaml -o run
neptrain workflow status run --jobs
```

Find the first published model at `run/latest/nep.txt`.

## Run a new material on the same cluster

In a new directory alongside `Al-vasp/`, place the new material’s labeled `train.xyz` and MD starting structures (`structures/`). Reuse the first project’s cluster settings. Check that your potentials and any custom training or spin inputs cover the new elements.

```bash
neptrain workflow init --from ../Al-vasp/project.yaml
neptrain workflow run project.yaml -o run
```

<a id="edit-running-workflow"></a>

## Change parameters during a run

Edit **`run/project.yaml`** and save. The controller rereads it at each stage step and job poll. For example, change `sampling.selection.max_selected` before selection to adjust the labeling budget, or change the labeling partition for future submissions. Neither change requires a restart. Jobs already in Slurm keep their submitted settings. [Retry jobs, repeat a stage or change the DFT protocol](https://neptrain.readthedocs.io/en/latest/command/workflow.html)

## More ways to use NepTrain

- Run `label`, `train`, `md` or `select` without a project. [Standalone commands](https://neptrain.readthedocs.io/en/latest/command/manual.html)
- Browse complete VASP, ABACUS, spin and MACE / DeepMD / TACE distillation projects. [Example projects](examples/README.en.md)
- [Full documentation](https://neptrain.readthedocs.io/en/latest/) · [PyPI](https://pypi.org/project/NepTrain/) · [Issue tracker](https://github.com/aboys-cb/NepTrain/issues)
