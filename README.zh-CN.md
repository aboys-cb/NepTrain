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

想直接运行完整项目，可复制[带结构和注释的 Fe 自旋示例](examples/workflow-abacus-deltaspin/README.md)，按其中标出的字段填写集群设置。

**1. 创建材料项目。** 在仓库根目录选下面一组命令执行。仓库已附待标注结构和 MD 初态。从空目录开始时复制示例输入即可。`--directory` 指定材料目录名。

<details open>
<summary>Al · VASP + TorchNEP + LAMMPS (NPT)</summary>

需要 `vasp_std` 和支持 NEP 的 LAMMPS。

```bash
mkdir Al-vasp
cp -R examples/workflow-vasp-slurm/{seed-train.xyz,structures} Al-vasp/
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
mkdir Al-abacus
cp -R examples/workflow-abacus-slurm/{seed-train.xyz,structures} Al-abacus/
neptrain workflow init --profile slurm \
  --labeling-backend abacus --training-backend gpumd --md-backend gpumd \
  --ensemble npt --directory Al-abacus
cd Al-abacus
```

</details>

<details>
<summary>Fe · ABACUS DeltaSpin + TorchNEP + GPUMD (NVT / NPT)</summary>

使用支持自旋约束的 ABACUS、Fe 的 UPF 和匹配的 ORB，以及支持 TSPIN 的 GPUMD。下面生成 NVT 输入。需要 NPT 时，把初始化命令的 `--ensemble nvt` 改为 `--ensemble npt`。

```bash
mkdir Fe-spin
cp -R examples/workflow-abacus-deltaspin/{seed-train.xyz,structures,INPUT,nep.in} Fe-spin/
neptrain workflow init --profile slurm \
  --labeling-backend abacus --training-backend torchnep --md-backend gpumd \
  --spin --ensemble nvt --directory Fe-spin
cd Fe-spin
```

</details>

**2. 填一次集群设置。** 在刚进入的材料目录中编辑以下文件。

- 在 `project.yaml` 中，把 `execution.targets.gpu.partition` 和 `execution.targets.cpu.partition` 改为实际分区名。
- 在同一文件里将 `labeling.resource_path` 指向赝势目录。每个元素只有一个匹配时程序自动选用，有多个时在 `labeling.resources` 里指定。VASP 用 POTCAR，ABACUS 普通 PW 每种元素需要 UPF，LCAO 和自旋约束 PW 还需要 ORB。
- 在 `env-gpu.sh` 和 `env-cpu.sh` 中激活 NepTrain，加载对应程序。这些例子把训练和 GPUMD 放在 GPU 分区，把 DFT 和 LAMMPS 放在 CPU 分区。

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
neptrain workflow init --from ../Al-vasp/run/project.yaml
neptrain workflow run project.yaml -o run
```

上例继承 `run/project.yaml` 当前保存的分区和选样上限。需要最初的设置时，把来源改成 `../Al-vasp/project.yaml`。项目内的环境脚本会复制到新材料目录。

<a id="edit-running-workflow"></a>

## 运行中改参数

直接修改 **`run/project.yaml`** 并保存。控制器在推进阶段或轮询作业时会重读它。比如在选样前改 `sampling.selection.max_selected`，本轮就按新上限选样。改标注分区后，新提交的作业走新分区。这两种情况都不用重启，已进队列的作业沿用提交时的设置。[重试失败作业、重算某一阶段或更换 DFT 设置](docs/source/command/workflow.md#修改运行中的项目配置)

## 更多用法

- 只做标注、训练、MD 或选样，可以在材料目录单独运行 `label`、`train`、`md` 或 `select`。[独立命令用法](docs/source/command/manual.md)
- 查看 VASP、ABACUS，以及 MACE、DeepMD、TACE 蒸馏的完整项目。[示例目录](examples/README.md)
- [完整文档](https://neptrain.readthedocs.io/zh-cn/latest/) · [PyPI](https://pypi.org/project/NepTrain/) · [反馈问题](https://github.com/aboys-cb/NepTrain/issues)
