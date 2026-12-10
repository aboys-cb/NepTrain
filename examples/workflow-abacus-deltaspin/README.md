[English](README.en.md)

# 用 ABACUS DeltaSpin 标注 bcc Fe

用 ABACUS 的非共线 LCAO 自旋约束计算产生标注，交给 TorchNEP 训练自旋势，再用 GPUMD TSPIN 采样。示例准备 12 个 16 原子 Fe 构型，覆盖三种晶格常数和四种磁矩倾角，并生成铁磁和倾斜两种 MD 初态。种子中的 `spin` 是逐原子目标磁矩（μB）。

## 复制完整项目

从仓库根目录执行。目录内已经有带目标磁矩的 `seed-train.xyz`、两份 `structures/*.xyz`、ABACUS `INPUT`、TorchNEP `nep.in`、GPUMD `gpumd.in`、环境脚本和 `project.yaml`。默认是关闭 SOC 的 LCAO 标注和 300 K NVT 采样。

```bash
cp -R examples/workflow-abacus-deltaspin Fe-spin
cd Fe-spin
```

## 标注并启动采样

1. 在 `project.yaml` 中填写 CPU、GPU 的实际 Slurm 分区，并将 `labeling.resource_path` 指向含 Fe UPF 和配套数值轨道 ORB 的目录。有多个 Fe 文件时，在 `labeling.resources.Fe` 中填写 `pseudopotential` 和 `orbital` 的相对路径。
2. 在 `env-cpu.sh` 加载能输出收敛磁矩和磁性力的 ABACUS，在 `env-gpu.sh` 加载支持自旋模型的 TorchNEP 和 TSPIN 版 GPUMD。两端都需要能运行 NepTrain。
3. 从 `Fe-spin/` 执行以下命令。第一条等待标注结束，将收敛的 `spin`、`mforce`（eV/μB）、能量、原子力和 virial 写入 `train.xyz`。

```bash
neptrain label seed-train.xyz --project project.yaml --wait -o train.xyz
neptrain workflow run project.yaml -o run
neptrain workflow status run --jobs
```

首个模型发布在 `run/latest/nep.txt`。这里的训练集和步数用于试跑流程，材料计算需要单独验证模型精度。

如果要新建 NPT 项目，使用首页 Fe 示例的初始化命令，选择 `--ensemble npt`。[快速开始](../../README.zh-CN.md#workflow-quickstart)
