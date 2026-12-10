<div align="center">
<a href="README.en.md">English</a> | <strong>简体中文</strong>
</div>

# 从 ABACUS 开始跑一代 NepTrain workflow

想从空目录自己建项目，可从主 README 复制包含 `workflow init`、种子标注和启动命令的完整例子。 [快速开始](../../README.zh-CN.md#workflow-quickstart)

这个教程面向第一次使用 NepTrain 的 Slurm 用户。完成后你会跑通：

```text
初始数据 → Student 训练 → GPUMD 采样 → FPS → ABACUS 标注
        → 训练前精度评估 → 合并数据 → 决定继续采样或最终训练
```

本例使用 Al 和 ABACUS 平面波基组。仓库不分发 ABACUS 赝势；你需要有可运行的
`abacus` 和对应的 UPF 文件。

## 1. 进入示例并安装环境

```bash
cd examples/workflow-abacus-slurm
python -m pip install -e '../..[torchnep]'
```

从当前源码安装，确保 NepTrain 与附带的占位符模板匹配；MD 计算节点也应使用同一
源码版本。`gpumd-npt.in` 由 NepTrain 渲染后运行，不要直接交给 GPUMD。

训练节点需要 TorchNEP，MD 节点需要 GPUMD，标注节点需要 ABACUS。把三类节点
使用的 conda/module 设置分别写入 `env-training.sh`、`env-gpumd.sh` 和
`env-abacus.sh`。

## 2. 生成未标注的种子结构

```bash
ls seed-train.xyz seed-validation.xyz structures/al.xyz
```

目录内已有 `seed-train.xyz`（24 帧）、`seed-validation.xyz`（4 帧可选测试结构）和
`structures/al.xyz`。此时没有能量、力和 virial 标签，也不会生成 EMT 标签。
第 6 步使用与 workflow 相同的后端、输入和资源目录标注种子，生成 `train.xyz`。

## 3. 选择标注资源

在 `project.yaml` 中填写 `labeling.resource_path`。唯一匹配的 UPF 会自动选用。有多个候选时，在 `labeling.resources.Al` 填 `{pseudopotential: Al_ONCV_PBE.upf}`。普通 PW 只需 UPF。LCAO 或带自旋约束的 PW 还需对应元素的 ORB，唯一匹配时自动选用。

## 4. 修改集群配置

打开 `project.yaml` 并替换：

1. `REPLACE_GPU_PARTITION`：训练和 GPUMD 分区。
2. `REPLACE_CPU_PARTITION`：ABACUS 分区。
3. 按上一步填写资源根目录。
4. 三个 `env-*.sh` 中的 conda/module 命令。

示例使用 `NEPTRAIN_ABACUS_COMMAND: srun abacus`。如果集群采用其它 launcher，
只修改这个环境变量。

`INPUT` 已包含 `kspacing 0.25`，所以 `kpoint_mode: auto` 会沿用它。检查是否
还有占位符：

```bash
grep -R "REPLACE" project.yaml env-*.sh
```

没有输出才继续。

## 5. 确认运行环境已补齐

先填写资源路径、分区和环境脚本，再提交下面的单结构标注。
完整的 `doctor --project` 检查放在种子标注之后；此时 `train.xyz` 尚未生成。
单结构计算负责确认真实后端可运行，不能只用命令存在或资源哈希正确代替。

## 6. 先标注一个结构

```bash
neptrain label structures/al.xyz \
  --backend abacus \
  --project project.yaml \
  --target abacus \
  --wait \
  --output abacus-check.xyz
```

成功后检查三类标签：

```bash
python - <<'PY'
from ase.io import read
atoms = read("abacus-check.xyz")
print("energy:", atoms.get_potential_energy())
print("max |force|:", abs(atoms.get_forces()).max())
print("virial shape:", atoms.info["virial"].shape)
PY
```

失败时用 `neptrain task logs <命令输出的 run_directory>` 查看 ABACUS 和 Slurm
日志。不要在独立标注失败时继续启动 workflow。

单结构通过后，用同一配置标注种子。只有训练集必需；未提供可选测试集时提示并跳过。

```bash
neptrain label seed-train.xyz --backend abacus --project project.yaml --target abacus --wait --output train.xyz
# Optional / 可选：
neptrain label seed-validation.xyz --backend abacus --project project.yaml --target abacus --wait --output validation.xyz
```

## 7. 启动流程

```bash
neptrain workflow run project.yaml
neptrain workflow status abacus-tutorial-workflow --jobs
```

## 8. 跑完检查什么

| 位置 | 内容 |
|---|---|
| `generations/g001/02_explore/` | GPUMD 轨迹和健康报告 |
| `generations/g001/03_select/` | FPS 结果和 `plots/selection-pca.png` |
| `generations/g001/04_label/labeled.xyz` | ABACUS 新标签 |
| `generations/g001/04_label/report.json` | 各批次标注数及运行目录 |
| `generations/g001/06_dataset/` | 合并后的训练集 |
| `generations/g001/01_train/` | 本代采样模型、`plots/training-convergence.png` 和 `plots/training-parity-train.png` |
| `generations/g001/05_evaluate/` | 新标签的训练前预测误差和 `plots/evaluation-parity.png` |

配置段 `evaluation:` 只控制辅助测试，不阻止流程继续；采样精度阈值在 `workflow.convergence` 中。
示例阈值仅供教程使用。只有精度、生产覆盖和连续达标要求都满足，才会进入最终训练。
辅助测试报告位于 `generations/g001/01_train/`。

示例只允许一代，所以最后的 `budget_exhausted` 表示教程预算用完，并不等于
ABACUS 失败。真正失败应结合 stage/job 状态和日志判断。

## 9. 换成正式项目

- 扩充同一 ABACUS 理论水平下的结构、应变和缺陷覆盖。
- 为所有元素固定 UPF；LCAO 和自旋约束 PW 还要固定 ORB。
- 检查 `ecutwfc`、k 点、smearing、磁性和 SCF 收敛设置。
- 将 10–80 步 NPT 换成经过目标体系验证的采样路径。
- 增加训练/验证规模和 workflow 代数。
- 按集群资源调整 Slurm target 与标注并发。

## 常见问题

| 现象 | 常见原因 | 处理 |
|---|---|---|
| `does not declare its element` | UPF 缺少可识别的 `element=` 元数据 | 使用正确的 ABACUS UPF 或检查文件 |
| `execution target ... FAIL` | setup script 或分区仍是占位值 | 清理全部 `REPLACE` |
| ABACUS job 很快退出 | module、MPI launcher 或 INPUT 不适配集群 | 查看 task/stage 日志 |
| 轨迹出现 NaN | 初始 Student 或 MD 参数不稳定 | 看健康报告，先缩短步长/温度并补初始数据 |

## NPT 设置与验证边界

`gpumd-npt.in` 使用各向同性 `npt_scr`，目标压强为 0 GPa；100 GPa 是用于压强耦合的
粗略弹性模量参数，温度/压强耦合参数分别为 100/1000 步。这些是教程设置，不是拟合的
材料参数。4 原子晶胞和 10–80 步只检查输入输出与流程，不能证明平衡或势函数可用于生产。
语法见 [GPUMD 系综文档](https://gpumd.org/gpumd/input_parameters/ensemble_standard.html)。
一代预算通常以 `budget_exhausted` 结束，不应预期得到 `complete`。

## 在这台集群上换材料

在新材料目录放好自己的 train.xyz 和起始结构。按新材料核对训练参数与标注设置。

```bash
neptrain workflow init --from ../workflow-abacus-slurm/project.yaml
neptrain workflow run project.yaml
```
