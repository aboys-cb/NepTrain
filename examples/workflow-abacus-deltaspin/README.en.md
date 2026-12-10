[简体中文](README.md)

# Label bcc Fe with ABACUS DeltaSpin

Label constrained noncollinear moments with ABACUS in the LCAO basis, train a spin potential with TorchNEP, then sample with GPUMD TSPIN. The example generates twelve 16-atom Fe structures spanning three lattice constants and four canting angles, plus ferromagnetic and canted MD starting structures. The seed `spin` vectors are target moments in μB.

## Create the project

Run from the NepTrain repository root. The supplied INPUT disables SOC. This recipe generates a fixed-cell `nvt_tspin` input. For isotropic NPT at 0 GPa, change `--ensemble nvt` to `--ensemble npt` during initialization to generate `npt_tspin`.

```bash
python examples/workflow-abacus-deltaspin/make_candidates.py --output-dir Fe-spin
cp examples/workflow-abacus-deltaspin/{INPUT,nep.in} Fe-spin/
neptrain workflow init --profile slurm \
  --labeling-backend abacus --training-backend torchnep --md-backend gpumd \
  --spin --ensemble nvt --directory Fe-spin
cd Fe-spin
```

## Label the seeds and start sampling

1. In `project.yaml`, set your CPU and GPU Slurm partitions. Point `labeling.resource_path` at the directory containing an Fe UPF and its matching numerical orbital (ORB). With multiple matches, set relative paths under `labeling.resources.Fe.pseudopotential` and `labeling.resources.Fe.orbital`.
2. In `env-cpu.sh`, load ABACUS with support for converged vector moments and magnetic-force output. In `env-gpu.sh`, load spin-capable TorchNEP and TSPIN-enabled GPUMD. Make NepTrain available on both targets.
3. Run the following commands in `Fe-spin/`. The first waits for labeling and writes converged `spin`, `mforce` (eV/μB), energy, atomic forces and virial to `train.xyz`.

```bash
neptrain label seed-train.xyz --project project.yaml --wait -o train.xyz
neptrain workflow run project.yaml -o run
neptrain workflow status run --jobs
```

The first published model is at `run/latest/nep.txt`. The small training set and short training schedule are for trying the workflow. Validate the potential before using it for materials calculations.
