# 独立步骤

NepTrain 的训练、MD 和标注命令既可在本机运行，也可通过 `project.yaml` 中的
target 提交到 Slurm。上传、提交、等待和收集进度写到 stderr；最终结果默认是
适合人阅读的摘要。CLI 输出、帮助、通知和自动生成的运行报告统一使用英文；
本文保留中文解释，用户名称、路径及外部程序原始消息不会被翻译。

使用 `--project` 时，backend、模板、温度、压强和步数默认读取项目配置；命令行参数
只覆盖本次需要改变的值。MD 项目有多条 route 时，必须用 `--route <id>` 选定一条。
Slurm 任务默认提交后返回；需要等待产物再执行下一步时，加 `--wait` 或运行
`neptrain task wait <运行目录>`。

## 训练

已有项目时，`neptrain train train.xyz --project project.yaml` 使用 `training.config_path`、
`backend`、`test_path`、`response_path`、`device`、`torch_backend`、`precision` 和
`use_compile`。例如 `--no-compile` 会覆盖项目中的 `true`。
项目文件里的相对路径从 YAML 所在目录解析，命令行给出的相对路径从当前目录解析。

```bash
neptrain train train.xyz \
  --backend torchnep \
  --config nep.in \
  -o nep.txt
```

加入 target 后提交 GPU 作业：

```bash
neptrain train train.xyz \
  --backend torchnep \
  --config nep.in \
  --project project.yaml \
  --target v100 \
  -o nep.txt
```

训练图位于运行目录的 `jobs/000000/calculation/`，包括 `training-convergence.png`
和有有效训练器输出时的 `training-parity-train.png`；test 输出可用时另有
`training-parity-test.png`。TorchNEP 原生对角线图对应最后一个 epoch，可能与发布的
best 模型不同。使用远程 target 时，原始图表留在计算侧，可按 `remote.txt` 找到目录；
最终模型发布到 `-o` 指定的路径。

训练输入的 `virial` 按 GPUMD 行序列出 `xx xy xz yx yy yz zx zy zz`，单位为 eV/cell。
`neptrain label` 的输出可以直接用作 GPUMD 的 `train.xyz`。详见 [工作流数据约定](workflow.md)。

### TorchNEP 单节点多卡训练

当 `training.backend: torchnep` 且 `training.device: cuda` 时，NepTrain 根据任务内可见的 GPU 数选择训练入口：一张卡使用单设备训练，多张卡通过 torchrun 启动 `train_nep_sharded`，每卡一个 DDP 进程。独立 `neptrain train` 命令也使用同一规则。

Slurm 训练 target 设置 `gpus_per_node: 4`，并在 `directives` 中设置 `--nodes=1`、`--ntasks=1`，即可运行单节点四卡训练。环境脚本需准备好 PyTorch、TorchNEP 和 NCCL；提交脚本仍只启动一个 NepTrain worker，不要再用 torchrun 或多任务 srun 包裹整个 worker。当前入口不支持多节点训练。

`device: cuda:0` 显式选择一张可见 GPU；`device: cpu` 保持 CPU 训练。本机运行时可用 `CUDA_VISIBLE_DEVICES` 限制使用的卡；Slurm 作业应沿用调度器分配的可见设备。日志会明确打印单设备或 DDP 模式，不能只根据 TorchNEP 的可见设备列表判断是否多卡训练。

多卡接口中的 `batch` 和 `eval_batch` 是每个 rank 的批量。例如四卡、`batch 32` 通常对应总批量 128，末批可能不足。NepTrain 不自动缩放批量或学习率；切换卡数后，优化轨迹和训练结果不保证与单卡一致。

断点继续和跨代微调沿用原有 checkpoint 及模型输入。所有 rank 正常退出后，主 worker 才校验并发布模型、收集 checkpoint 和生成报告；任一 rank 失败都会让训练阶段失败，不发布部分结果。停止或取消任务仍使用 NepTrain 原有命令。

## 批量 MD

例如 `neptrain md starts.xyz --project project.yaml --route heating --maturity long_stable -o md.xyz`。
该命令对指定路线的每个温度运行一次 `long_stable` 对应的步数。省略 `--maturity` 时使用
`smoke_passed`。执行目标依次取 `--target`、`execution.sampling_route_targets`、
采样阶段目标和项目默认目标。`--pressure-gpa` 对所有后端使用 GPa；旧写法
`--pressure` 在 LAMMPS metal 中使用 bar，在 GPUMD 中使用 GPa。例如 LAMMPS 的
`--pressure 10000` 与 `--pressure-gpa 1` 等价，两者只能选一个。

```bash
neptrain md structures/ \
  --backend lammps \
  --model nep.txt \
  --temperature 300 500 700 \
  --steps 100000 \
  --project project.yaml \
  --max-concurrent 12 \
  -o trajectories.xyz
```

当 `execution.stage_targets.sampling` 指向 Slurm 时，每个“结构 × 温度”组合运行一条轨迹。它们共享本次命令的 `--steps`。`--max-concurrent` 限制同时运行的数组元素数，默认 20。若 target 配置 `tasks_per_job: 2`，每个数组元素最多同时跑两条轨迹。加上 `--wait` 后，命令等待所有轨迹成功，再按输入结构和温度顺序合并输出。

GPUMD 使用同一个命令面：

```bash
neptrain md structures/ \
  --backend gpumd \
  --model nep.txt \
  --temperature 300 500 700 \
  --ensemble npt \
  --pressure-gpa 0 \
  --steps 100000 \
  -o trajectories.xyz
```

不提供模板时会生成可直接运行的 NVE/NVT/NPT 输入。提供 `--template run.in` 时，
NepTrain 只替换 `{{ temperature }}` 等显式占位符，不限制系综类型，也不自动改写
温压、速度初始化、步数或 dump 设置。固定数值保持原样，具体命令是否合法由 GPUMD
检查。`--ensemble` 只选择内置默认输入；自定义模板决定实际系综。

例如，以下模板使用任务温度初始化速度，随后进行 NVE 采样：

```text
potential {{ model_file }}
velocity {{ temperature }} seed {{ seed }}
ensemble nve
time_step {{ timestep_fs }}
dump_xyz {{ dump_interval }} {{ trajectory_file }} force
run {{ steps }}
```

温度单位为 K，`{{ pressure }}` 为 GPa，`{{ timestep_fs }}` 为 fs（从任务时间步长
的 ps 换算）。完整变量和轨迹输出要求见 [工作流模板说明](workflow.md)。旧模板中
希望随任务变化的常量需要改成占位符，尤其是 `potential`、`velocity` 和 `run`；
原来的按参数位置自动覆盖行为已移除。

结构目录统一识别 `*.xyz`、`*.extxyz`、`*.vasp` 和 `POSCAR*`，按文件名排序读取；手动标注、工作流和 DFT 后端使用相同规则。

两种 backend 都会输出 `trajectory-health.json` 并标注稳定段、炸前帧和坏尾帧；
GPUMD 非零退出但已有完整 dump 帧时也会回收这些帧。

GPUMD 磁性采样需要支持自旋演化的 GPUMD、NEP-Spin 势和带 `spin:R:3` 的初始结构。
使用 `--spin --template run.in`，在模板内选择 TSPIN、GLSD 或其他可用积分器，并在
`dump_xyz` 中请求 `spin`。若同时请求 `mforce`，NepTrain 将预测磁力写为 `nep_mforce`，
供轨迹健康检查使用。`{{ spin_temperature }}` 默认取任务温度，可用 `--spin-temperature`
覆盖，适用于模板中需要显式传入自旋温度的命令。

以下 `run.in` 使用固定晶胞的 TSPIN 自旋晶格动力学。

```text
potential {{ model_file }}
velocity {{ temperature }} seed {{ seed }}
ensemble nvt_tspin {{ temperature }} {{ temperature }} 100 mass_factor 0.001 seed {{ seed }}
time_step 0.1
dump_xyz {{ dump_interval }} {{ trajectory_file }} force spin mforce
run {{ steps }}
```

```bash
neptrain md spin.xyz --backend gpumd --spin --model nep.txt \
  --template run.in --temperature 300 --steps 1000 -o spin-trajectory.xyz
```

## 手动采样

```bash
neptrain select trajectories.xyz \
  --base train.xyz \
  --nep nep.txt \
  --backend auto \
  --max-selected 64 \
  --min-novelty 0.01 \
  --out selected.xyz \
  --report selected.selection.json
```

手动命令使用层级 FPS：先按精确元素集合分组，再按组规模的平方根分配初始名额，
并在组内平衡轨迹来源、route、温度和压强。自动 workflow 使用条件锚点加全局
novelty 分配预算，详见 [工作流采样规则](workflow.md)。`--base` 中只有
元素集合相同的结构会参与对应组的 warm start。`--min-novelty` 是归一化描述符
空间中的严格阈值；精确重复点在阈值为 `0` 时也不会重复入选。

候选结构先按稳定的 structure ID 去重。提供 `--nep` 时通过 NEPAdapters 计算
NEP 描述符；未提供时使用 SOAP（需安装 `NepTrain[soap]`），可用 `--r-cut`、
`--n-max` 和 `--l-max` 调整参数。
需要先过滤异常短键时使用 `--filter 0.6`，并可通过 `--rejected-out` 单独保存被拒
结构。选择报告默认写在输出文件旁，也可由 `--report` 指定路径。

上述命令还在输出文件旁生成 `selected.selection-pca.png`：蓝色为过滤、去重后的
候选池，橙色为选中结构，两者共用 PCA 基底。图只帮助检查采样分布，不改变 FPS
选择结果。无有效绘图数据时，报告会说明原因；JSON 供程序和排查使用，日常先看 PNG。

## 批量标注

```bash
neptrain label selected.xyz \
  --backend vasp \
  --input-file INCAR \
  --resources /shared/potpaw_PBE \
  --potcar-manifest vasp-resources.json \
  --project project.yaml \
  --structures-per-job 1 \
  --max-concurrent 20 \
  --wait -o labeled.xyz
```

当项目的 `execution.stage_targets.labeling` 指向 Slurm 时，`--structures-per-job` 指定每个标注任务顺序计算的结构数，`--max-concurrent` 限制同时运行的数组元素数。命令行参数优先于项目的 `labeling` 配置。所有分片成功后，`--wait` 按输入顺序合并输出。本地 process 模式仍顺序计算。

`--resources` 只给出资源根目录，不足以锁定赝势版本。VASP 还必须提供
`--potcar-manifest`；ABACUS 必须提供 `--resource-manifest`。manifest 逐文件记录
相对路径和 SHA256，VASP 还记录精确 `TITEL`、family 和 release。例如：

```json
{
  "protocol": "neptrain.vasp-resources.v1",
  "family": "PBE",
  "release": "2025-01",
  "elements": {
    "Fe": {
      "path": "Fe_pv/POTCAR",
      "sha256": "<64 hex characters>",
      "titel": "PAW_PBE Fe_pv 02Aug2007"
    }
  }
}
```

本地 target 在 prepare 时校验真实文件；远程 target 必须在
`execution.targets.<name>.labeling_resource_path` 写目标机绝对路径，并先运行
`neptrain doctor --project project.yaml`。worker 在真正启动 VASP/ABACUS 前会再校验一次。
VASP 路径只接受 `Fe/POTCAR` 或 `Fe_pv/POTCAR` 这样的单层 setup 目录，并由
NepTrain 显式写入 ASE `setups`；不会校验 manifest 中的一个文件，却让 ASE
按默认规则读取另一个文件。
VASP 的 `ISPIN=2` 仍只生成普通 energy/force/virial 标签。带 DeltaSpin 扩展的 VASP 6
可通过 `LDELTASPIN=.TRUE.` 标注完整 `spin/mforce`，并支持 SOC；配置和 INCAR
写法见 [VASP DeltaSpin](vasp-deltaspin.md)。

ABACUS 自旋标注默认只对输入 `spin` 非零的原子写入 `sc 1 1 1`；三分量全零的原子写入 `sc 0 0 0`，允许其磁矩自由自洽。每帧可用 `spin_active:I:1` 显式覆盖：1 表示约束全部三分量（包括零目标），0 表示不约束（也可带非零初始磁矩）。不按元素名称或磁矩大小阈值判断。全零目标若需要约束，必须明确设置活动掩码；普通无约束计算应省略 `spin` 字段。

结果保留所有原子收敛后的磁矩和磁性力；未约束原子的约束乘子应为零，约束 RMS 只统计活动原子。输入掩码按 STRU 顺序保存在 `abacus-input.json`，不写入训练 XYZ。重新标注含感应磁矩的数据时应重新提供掩码，以免将非零感应磁矩当作约束目标。VASP DeltaSpin 使用相同的默认规则，显式 INCAR 掩码的优先级见 [VASP DeltaSpin](vasp-deltaspin.md)。

预训练或微调后的等变模型可以作为与 VASP/ABACUS 平级的 Label Adapter：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model mace-small.model \
  --model-name mace-mp-0-small \
  --runner 'neptrain model-worker mace' \
  --device cuda \
  --precision float32 \
  --project project.yaml \
  --target teacher-gpu \
  -o labeled.xyz
```

`model-worker mace` 的运行时由 `NepTrain[mace]` 提供，读取本地 MACE checkpoint。
它复用一个 ASE calculator 批量计算结构，将 ASE stress 转成
`virial = -stress × volume`，并保持结构顺序、晶胞和 PBC 不变。当前 MACE
runner 不输出磁力，所以明确拒绝含 `spin` 的输入。

DeepMD 使用同一个 runner 覆盖 DPA-3、DPA-4 和其它 DeepMD 模型：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model DPA-3.2-5M.pt \
  --model-name dpa-3.2-5m-omol25 \
  --runner 'neptrain model-worker deepmd --head OMol25' \
  --device cuda \
  --precision float32 \
  -o labeled.xyz
```

模型格式和后端由 DeePMD-kit 识别。多任务模型通过 runner 的 `--head` 选择
分支；DPA-4 仍使用这个 runner，只需把 `--model` 换成本地 `.pt2` 文件。
`model-worker deepmd` 的运行时由 `NepTrain[deepmd]` 提供；DPA-4 需要支持该格式的
DeePMD-kit 3.2 或更新版本。

TACE 使用官方 `tace-eval` 批量预测接口：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model TACE-OAM-7M.pt \
  --model-name TACE-OAM-7M \
  --runner 'neptrain model-worker tace --fidelity-index 0' \
  --device cuda \
  --precision float32 \
  -o labeled.xyz
```

TACE 先写临时预测 extxyz，NepTrain 再校验并归一化
`TACE_energy`、`TACE_forces` 和 stress/virial。含 `spin` 的输入还必须得到
`TACE_noncollinear_magnetic_forces`，否则任务失败，不会补零。

所有模型 runner 都遵守五参数协议：`--model`、`--input`、`--output`、
`--device` 和 `--precision`。runner 必须保持结构顺序，输出 `virial` 按 GPUMD 行序写出的 extxyz。
NepTrain 负责模型 hash、结构身份、energy/forces/virial、可选 spin/mforce
和最终原子发布；runner 失败或标签不完整时不会产生部分结果。完整示例见仓库的
`examples/distillation-mace/`、`examples/distillation-deepmd/` 和
`examples/distillation-tace/`。
`model-worker` 只承载 NepTrain 内部 runner 协议，不是需要用户单独学习的命令；
正常使用请始终从 `neptrain label` 进入。

任务提交后通过统一 task 命令管理：

```bash
neptrain task status runs/label-...
neptrain task logs runs/label-...
neptrain task wait runs/label-...
neptrain task retry runs/label-...
neptrain task cancel runs/label-...
```

- `status` 只做一次有界查询和收集，不会永久等待。
- `wait` 持续轮询到终态，并在状态变化时把进度写到 stderr。
- `cancel` 取消当前 Slurm attempt，不删除已完成且校验通过的 shard。
- 首次提交或重试时连接中断，可对同一运行目录执行 `task status` 核对回执。状态为 `submitting` 时，按提示运行 `task retry` 继续原提交。已经取得作业号的分片会继续跟踪。重算仅针对旧执行已终止且结果确认无效或缺失的分片。遇到存储读取错误时，待文件系统恢复后再试。
- `logs` 获取日志，不改变 operation 或 scheduler 状态。

作业从 `prepared/submitting/submitted/running/cancelling` 进入
`complete/failed/cancelled/damaged`。作业已从 `squeue` 消失时会继续查询
`sacct`；在有界 accounting grace 之后仍不可见才标记 `LOST` 并允许 retry，
不会无限显示 RUNNING。

新建异步任务默认保存在 `.neptrain-tasks/`，也可用 `--workdir` 命名。
`operation.json` 记录提交回执，各分片的输入与结果在 `tasks/<task-id>/`。
在共享文件系统上最后完成的 worker 发布输出；SSH target 由 `task status` 或
`task wait` 收集。已发布文件丢失时可用同一命令重新生成。重试会沿用已成功
分片的作业号，并按原输入顺序合并。对于独立选帧，`--min-distance` 与
`--min-novelty` 均为描述符新颖度，短键过滤系数使用 `--min-distance-factor`。

旧版手动任务仍按其原目录读取：

```text
label-50/
├── labeled.xyz -> ../50-labeled.xyz
├── operation.json
├── remote.txt
├── job.sbatch
├── logs/
└── jobs/
    └── 000000/
        ├── input.xyz
        ├── request.json
        ├── execution.json
        ├── result.json
        ├── labeled.xyz
        └── calculation/
```

根目录的 `labeled.xyz`、`trajectory.xyz` 或 `nep.txt` 始终直达合并后的最终
结果；`remote.txt` 记录跨平台任务的主机和真实计算路径。每个 array job 的
输入、状态和结果直接位于 `jobs/<index>/`，后端原始输出集中在其
`calculation/` 中。调度器输出统一放在 `logs/`。

提交后会立即显示任务状态、作业号、运行目录和下一条建议命令。脚本需要稳定的
机器输出时，给训练、MD、label 或 task 子命令加 `--json`：

```bash
neptrain label candidates.xyz --project project.yaml --target label --json
neptrain task status runs/label-... --json
```

上传、提交、排队、运行、收集和合并进度只写 stderr。`--json` 的 stdout 只有
一个对象；状态使用 `neptrain.manual-status.v1`，日志使用
`neptrain.manual-logs.v1`。字段 `state`、`completed`、`failed`、`total`、
`jobs`、`errors`、`result` 和 `next_action` 是面向脚本的接口。

全部 shard 校验通过后才发布最终输出。输出路径已存在时，创建新任务须显式指定 `--force` 才可替换。新任务发布到同一路径后，旧任务的 `task status` 和 `task wait` 将保留新结果。当前归属任务的输出若缺失，可用已验证的 shard 重建；若路径已有内容且与已发布哈希不符，会报告冲突。同一共享文件系统上的 array 可自动发布；跨平台任务用 `task status` 或 `task wait` 归档同步缺失的 shard 结果并发布。`task logs` 批量取回当前调度器日志。

平台程序默认从 `PATH` 查找。若平台要求 `srun vasp_std` 等命令，把
`NEPTRAIN_VASP_COMMAND`（或对应的 `NEPTRAIN_ABACUS_COMMAND`、
`NEPTRAIN_NEP_COMMAND`、`NEPTRAIN_GPUMD_COMMAND`）写入 target 的
`environment`。

`operation.json` 是手动任务身份、输入 manifest、shard 顺序和 attempt 列表的
权威；`jobs/<index>/execution.json` 只记录运行态，`result.json` 固定所属
operation、结构顺序和 artifact hash。最终文件只在全部 shard 均通过该契约后
原子发布。损坏 `execution.json`、缺少 `result.json` 或顺序不一致都会显示为
可诊断失败，不会把部分 `labeled.xyz` 当成完整结果。


本地和远程任务都会将准备时可读取的本地 setup 脚本打包。要使用更新后的脚本，请准备新任务。本地 process 目标与 workflow 使用相同的启动顺序。worker 先加载 setup 脚本，再应用 target 的 `environment`，最后执行配置的 `command`。
