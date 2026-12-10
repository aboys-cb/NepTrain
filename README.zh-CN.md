[English](README.md)

# NepTrain

NepTrain 用主动学习训练神经演化势（NEP）。从一批已标注结构出发，训练势函数，用分子动力学探索新构型，挑选结构交给 DFT 或已有模型标注，再用新数据训练下一轮。每一步也可以单独运行。

[Slurm 快速开始](#workflow-quickstart) · [示例项目](examples/README.md) · [独立命令](docs/source/command/manual.md)

## 安装与本地试跑

以下示例使用仓库里的脚本，需要 Python 3.10 或更新版本。最后一条命令用内置数据在本机试跑整个流程。

```bash
git clone https://github.com/aboys-cb/NepTrain.git
cd NepTrain
python -m pip install -e .
neptrain smoke --profile ordinary --workflow
```

选用 TorchNEP 时，先安装与硬件匹配的 PyTorch，再执行 `python -m pip install -e '.[torchnep]'`。[安装指南](docs/source/install/index.md)

<a id="workflow-quickstart"></a>

## 在 Slurm 上启动第一个流程

**1. 创建材料项目。** 在仓库根目录选下面一组命令执行。每组都会准备待标注结构和 MD 起始结构。`--directory` 指定材料目录名。

<details open>
<summary>Al · VASP + TorchNEP + LAMMPS (NPT)</summary>

需要 `vasp_std` 和支持 NEP 的 LAMMPS。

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

ABACUS 使用平面波基组，训练用 `nep`，MD 用 `gpumd`。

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

需要支持 DeltaSpin 的 `vasp_ncl` 和支持 TSPIN 的 GPUMD。生成的 `gpumd.in` 使用 `nvt_tspin`，在 300 K 固定晶胞采样。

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

需要支持 DeltaSpin 的 `vasp_ncl` 和支持 TSPIN 的 GPUMD。生成的 `gpumd.in` 使用 `npt_tspin`，在 300 K、0 GPa 下各向同性控压。

```bash
python examples/workflow-vasp-deltaspin/make_candidates.py --output-dir Fe-npt
cp examples/workflow-vasp-deltaspin/nep.in Fe-npt/nep.in
neptrain workflow init --profile slurm \
  --labeling-backend vasp --training-backend torchnep --md-backend gpumd \
  --spin --ensemble npt --directory Fe-npt
cd Fe-npt
```

</details>

**2. 填一次集群设置。** 在刚进入的材料目录中编辑以下文件。

- 在 `project.yaml` 中，把 `execution.targets.gpu.partition` 和 `execution.targets.cpu.partition` 改为实际分区名。
- 在同一文件里将 `labeling.resource_path` 指向赝势目录。每个元素只有一个匹配时程序自动选用，有多个时在 `labeling.resources` 里指定。VASP 用 POTCAR，ABACUS 普通 PW 每种元素需要 UPF，LCAO 和自旋约束 PW 还需要 ORB。
- 在 `env-gpu.sh` 和 `env-cpu.sh` 中激活 NepTrain，加载对应程序。这四个例子把训练和 GPUMD 放在 GPU 分区，把 DFT 和 LAMMPS 放在 CPU 分区。

**3. 标注种子结构并启动。** 如果已有按相同方法标注的 `train.xyz`，直接从第二条开始。默认跑一轮采样。

```bash
neptrain label seed-train.xyz --project project.yaml --wait -o train.xyz
neptrain workflow run project.yaml -o run
neptrain workflow status run --jobs
```

首个模型发布后可以在 `run/latest/nep.txt` 找到。

## 同一集群换材料

在与 `Al-vasp/` 同级的新材料目录中，放好新材料的 `train.xyz`（已标注）和 `structures/`（MD 起始结构），然后在新目录执行下面两条命令。分区和环境脚本沿用原项目。确认赝势、自定义训练输入和自旋设置适用于新元素。

```bash
neptrain workflow init --from ../Al-vasp/project.yaml
neptrain workflow run project.yaml -o run
```

<a id="edit-running-workflow"></a>

## 运行中改参数

直接修改 **`run/project.yaml`** 并保存。控制器在推进阶段或轮询作业时会重读它。比如在选样前改 `sampling.selection.max_selected`，本轮就按新上限选样。改标注分区后，新提交的作业走新分区。这两种情况都不用重启，已进队列的作业沿用提交时的设置。[重试失败作业、重算某一阶段或更换 DFT 设置](docs/source/command/workflow.md#修改运行中的项目配置)

## 更多用法

- 只做标注、训练、MD 或选样，可以在材料目录单独运行 `label`、`train`、`md` 或 `select`。[独立命令用法](docs/source/command/manual.md)
- 查看 VASP、ABACUS、自旋动力学，以及 MACE、DeepMD、TACE 蒸馏的完整项目。[示例目录](examples/README.md)
- [完整文档](https://neptrain.readthedocs.io/zh-cn/latest/) · [PyPI](https://pypi.org/project/NepTrain/) · [反馈问题](https://github.com/aboys-cb/NepTrain/issues)
