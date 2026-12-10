<div align="center">
<a href="README.en.md">English</a> | <strong>简体中文</strong>
</div>

# NepTrain 示例入口

想从空目录自己建项目，可从主 README 复制包含 `workflow init`、种子标注和启动命令的完整例子。 [快速开始](../README.zh-CN.md#workflow-quickstart)

第一次使用时，先按标注来源选择一条路线。不要从源码目录结构猜应该运行哪个
脚本。

| 目标 | 示例 | 标注来源 | 需要的外部程序 |
|---|---|---|---|
| 用 VASP 做主动学习 | [`workflow-vasp-slurm`](workflow-vasp-slurm/README.md) | VASP 单点计算 | TorchNEP、GPUMD、VASP、Slurm |
| 用 ABACUS 做主动学习 | [`workflow-abacus-slurm`](workflow-abacus-slurm/README.md) | ABACUS 单点计算 | TorchNEP、GPUMD、ABACUS、Slurm |
| 用 DPA-3/DPA-4 蒸馏 | [`distillation-deepmd`](distillation-deepmd/README.md) | DeepMD/DPA Teacher | TorchNEP、DeePMD-kit，可选 GPUMD |
| 用 MACE 蒸馏 | [`distillation-mace`](distillation-mace/README.md) | MACE Teacher | TorchNEP、MACE，可选 GPUMD |
| 用 TACE 蒸馏 | [`distillation-tace`](distillation-tace/README.md) | TACE Teacher | TorchNEP、TACE，可选 GPUMD |

建议按下面的顺序学习：

1. 先跑示例中的独立标注命令，确认标注后端能生成 energy、forces 和 virial。
2. 再跑 Student 冒烟训练，确认标签可以被训练后端读取。
3. 最后使用示例 `project.yaml` 跑一代 workflow。
4. 把教程数据、短 MD 步数和冒烟 `nep.in` 换成自己的正式设置。

示例用于学习接口，不提供可直接用于生产的势函数。VASP/ABACUS 的种子结构现在不带标签，
必须使用同一 DFT 后端和同一输入设置标注后再训练；不混合 EMT 与 DFT 标签。

## 选择有代表性的案例

| 案例/配置 | 体系 | 采样 | 主要学习内容 |
|---|---|---|---|
| VASP `project.yaml` | 周期 Al | GPUMD NPT | Slurm、多执行 target、固定 POTCAR、同源种子标注 |
| VASP `project-lammps.yaml` | 周期 Al | LAMMPS NPT | 相同标注与训练设置下切换 MD 后端 |
| ABACUS `project.yaml` | 周期 Al | GPUMD NPT | 平面波、UPF 来源与后端替换 |
| [ABACUS DeltaSpin](workflow-abacus-deltaspin/README.md) | 周期 bcc Fe | GPUMD TSPIN NVT 或 NPT | LCAO 磁矩约束、磁力标签和自旋训练 |
| MACE / TACE | 周期 Al | GPUMD NPT | 不同 Teacher 的调用、模型哈希与标签来源 |
| DeepMD / DPA | 真空盒单水分子 | GPUMD NVT | H/O 多元素、模型 head、固定盒分子标注 |

所有示例项目都使用 `schema_version: 9`，独立测试集可省略。项目中的 `pressure_gpa` 统一以 GPa 填写。渲染 `{{ pressure }}` 时，GPUMD 使用 GPa，LAMMPS 的 `units metal` 使用换算后的 bar。水分子真空盒保持 NVT，不对真空体积做 NPT。
短轨迹只检验接口，不代表 NPT/NVT 已平衡。温度、时间步长、耦合参数和收敛阈值必须按实际问题验证。

当前案例还不覆盖复杂合金缺陷、液体相变或大规模磁性训练的科学验收，不能从短教程推断这些能力已经验证。
本地检查覆盖所有 YAML、种子生成、模板替换和阶段契约；真实后端需用户在配好资源的环境中按教程运行。

## 查看结果

先用 `neptrain workflow status <工作流目录>` 看当前阶段、最近三轮新标签精度、
收敛条件与图表路径；`--details` 展开完整精度历史和可选 test，`--jobs` 展开任务分组。
作业进度来自 Controller 最近采集的记录，注意其更新时间。

每个案例的结果路径相对于工作流目录（默认在项目目录下，以 `workflow.id` 命名）。
在 `generations/<代号>/` 下，`01_train/plots/` 查看训练曲线和对角线图，`03_select/plots/selection-pca.png` 查看候选与选中结构分布，
`05_evaluate/plots/evaluation-parity.png` 查看新标签的训练前预测误差。TorchNEP 原生训练
对角线图来自最后一个 epoch，可能与启用的 best 模型不同。无有效绘图数据时只生成
说明原因的报告；JSON 用于脚本与追溯，日常看 status 和 PNG 即可。
