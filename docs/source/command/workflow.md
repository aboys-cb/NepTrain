# 自动迭代

第一次运行建议先从标注后端对应的完整教程开始：

- [VASP + Slurm](https://github.com/aboys-cb/NepTrain/tree/master/examples/workflow-vasp-slurm)
- [VASP DeltaSpin](https://github.com/aboys-cb/NepTrain/tree/master/examples/workflow-vasp-deltaspin)
- [ABACUS + Slurm](https://github.com/aboys-cb/NepTrain/tree/master/examples/workflow-abacus-slurm)
- [DeepMD / DPA 蒸馏](https://github.com/aboys-cb/NepTrain/tree/master/examples/distillation-deepmd)
- [MACE 蒸馏](https://github.com/aboys-cb/NepTrain/tree/master/examples/distillation-mace)
- [TACE 蒸馏](https://github.com/aboys-cb/NepTrain/tree/master/examples/distillation-tace)

## 本地 smoke 验证

无需 GPU、Slurm 或 DFT 程序，可以先运行：

```bash
neptrain smoke --profile recovery --workflow --output ./outputs/workflow-smoke
```

`--workflow` 使用正式 `active_learning_v4` 适配器检查 10 个固定场景：未启用自动收敛、无辅助测试、测试路径不存在、空测试文件、测试重叠、测试误差超限、测试预测异常、MD 失败恢复、覆盖完成后继续累计达标轮数，以及有效标签不足。训练、MD 和预测使用确定性的本地替身，标注使用 Toy Teacher；它检查流程契约，不代表真实模型精度或集群运行验证。该组场景固定每代最多选 8 帧，`--max-selected` 只控制基础 smoke 和旧迭代 smoke。

命令输出一个 JSON，`workflow.passed` 和 `workflow.checks` 给出检查结果；详细记录位于 `workflow/workflow-smoke-report.json`，各场景目录保留 ledger、`science.json`、`result.json` 和 `notifications.txt`。通知仅生成文本，不向飞书发送。重复运行请更换输出目录，或显式使用 `--force` 替换这个 smoke 目录。

原有 `--iterations N` 保留为旧 Toy 迭代器的确定性与恢复检查，可与 `--workflow` 同时使用；单独通过旧迭代 smoke 不代表新版收敛流程已被覆盖。

## 创建项目

```bash
neptrain workflow init \
  --profile slurm \
  --ensemble npt \
  --dft-backend vasp \
  --directory fe-project
cd fe-project
neptrain doctor --project project.yaml
```

项目只接受 `schema_version: 8`。自动采样只读取 `sampling.routes`，不再接受
全局 `md.structures`、`md.template_path`、`sampling.conditions` 或
`sampling.progression`，也不在运行时迁移旧配置。

当前配置职责如下：

- `md`：选择 LAMMPS/GPUMD 和推理后端。
- `labeling`：选择 VASP、ABACUS 或微调后的等变 Teacher 模型。
- `sampling.routes`：每条采样路径显式绑定结构、模板和温度路径。
- `sampling.candidate_pool` / `sampling.selection`：可选的高级覆盖项。
- LAMMPS 模板：物理过程、`timestep`、阻尼、spin 积分参数和 dump 频率。
  内置模板使用 `{{ dump_interval }}`：短轨迹约保留 100 帧，长轨迹最多每
  1000 步输出一帧。自定义模板可以复用该变量，也可以显式固定间隔。
- `execution.targets.*.setup_script`：module、Python 环境和 LAMMPS plugin。

`workflow init` 只生成当前选择的 `lammps.in` 和标注后端输入。Spin 流程可使用
`--spin --dft-backend abacus` 或 `--spin --dft-backend vasp`；后者生成
[VASP DeltaSpin](vasp-deltaspin.md) INCAR。

最小 route 只需要：

```yaml
sampling:
  routes:
    - id: default
      structures: [./structures]
      template_path: ./lammps.in
      conditions:
        temperature_path: [300, 600, 900]
```

省略项采用一套固定默认值：压强为 `0`，全部温度都是生产温度，FPS 每轮最多
选择 `100` 个结构，炸前帧和坏尾帧分别为 `2` 和 `1`。默认递进策略为：

```yaml
progression:
  steps:
    smoke_passed: 10000
    short_stable: 40000
    long_stable: 160000
    production_ready: 640000
  replicas:
    smoke_passed: 1
    short_stable: 1
    long_stable: 2
    production_ready: 3
```

只有需要改变这些值时才写进项目。一个 workflow 也可以配置多条 route：

```yaml
sampling:
  routes:
    - id: route_a
      structures: [./structures/a.xyz]
      template_path: ./templates/a.in
      conditions:
        temperature_path: [300, 600, 900]
    - id: route_b
      structures: [./structures/b.xyz]
      template_path: ./templates/b.in
      conditions:
        temperature_path: [500, 1000, 1500]
```

一个 workflow 会调度全部 route。同一个结构可以显式出现在多条 route 中；
`route_id` 和内容指纹会隔离场景成熟度与恢复结果。高级 route 可以显式覆盖
`production_temperatures`、`pressure` 和整套 `progression`。

需要在飞书群中接收每轮完成和流程终态时，在 `project.yaml` 直接配置自定义
机器人：

```yaml
notifications:
  feishu:
    webhook: https://open.feishu.cn/open-apis/bot/v2/hook/REPLACE
    secret: REPLACE
    timeout_seconds: 5
```

`neptrain doctor --project project.yaml` 会真实发送一条测试消息。正式运行会在成功启动、恢复、阶段重算、主动暂停或停止时通知；消息明确区分保留作业和取消作业。正常恢复不会显示为停滞。外部中断与异常中断后的恢复分别报告，SIGKILL 或节点掉线等无法即时通知的中断会在下次恢复时识别。

飞书按代发送短卡片。标题标出 workflow 状态，副标题显示项目名。常规采样代用蓝色，部分结果和待处理事项用橙色，失败用红色，最终完成用绿色。正文优先展示异常、入选与标注数、新标签的训练前 RMSE，以及当前精度和生产覆盖的摘要。失败卡片给出阶段、原因和下一步，目录及上海时间放在底部。完整误差分组和诊断见 `workflow status --details`。最终训练与流程完成只发一条通知。

正常排队和短暂查询失败不发告警。SSH 或调度器查询持续失败至少 5 分钟才提醒一次，恢复查询后再通知一次；计算作业不会因此被判为失败。

待发送消息与投递记录保存在 `.neptrain/notifications.json`，HTTP 投递在后台完成，失败后最多尝试三次并退避重试。退出时最多继续启动发送请求 30 秒，已开始的请求受 HTTP 超时限制；未投递消息保留到下次启动或恢复。更正通知配置并恢复后，可重新尝试此前耗尽次数的消息。网络响应丢失时无法完全排除重复送达，因此不要把飞书消息当作执行任务的依据。

首次中途启用通知不会补发全部历史代；旧版已送达记录继续去重。损坏的通知文件会保留副本，恢复后以当前进度为基准，不批量重发历史报告。`workflow status` 分开展示通知是否启用、待发送、重试中、历史失败次数和最近成功时间。通知失败始终不改变 workflow 状态、退出码或科学 ledger。

Slurm 分析任务需要随候选池增长保留内存余量时，可以给独立 analysis target
配置有上限的内存阶梯：

```yaml
execution:
  stage_targets:
    analysis: analysis-cpu
  targets:
    analysis-cpu:
      executor: slurm
      partition: cpu
      cpus_per_task: 1
      memory_ladder: [4G, 8G, 16G]
```

第一次提交使用 4G。只有 `select` 因 Slurm OOM 失败时，Controller 才会自动创建
可追踪的新 attempt，并依次使用 8G、16G；达到最后一级仍失败时流程正常进入
`failed`，不会无限重试。不要同时在 `directives` 中再写 `--mem`。

TorchNEP 训练会按任务内可见 GPU 数自动启用单节点多卡 DDP；训练 target 只需申请相应的 `gpus_per_node`，保留 `--nodes=1` 和 `--ntasks=1`。批量语义、单卡选择和环境要求见[独立步骤中的训练说明](manual.md)。

在 Sai 的 GPU 分区运行 CPU LAMMPS 采样时，在现有 `execution` 配置中指定采样 target。例如，1 张卡随配 8 个逻辑 CPU，每个作业同时跑 2 条轨迹，每条用 4 个 MPI 进程：

```yaml
execution:
  stage_targets:
    sampling: md
  targets:
    md:
      executor: slurm
      partition: 16V100
      qos: rush-1o2gpu
      gpus_per_node: 1
      directives: ["--account=caep-xuben", "--nodes=1", "--ntasks=1"]
      setup_script: ./env-lammps.sh
      tasks_per_job: 2
      mpi_ranks: 4
```

在能运行 NepTrain 的 setup 脚本中加入 `module use /org/caep-xuben/share/makefiles` 和 `module load lammps/nep-cpu-release`。默认启动命令为 `mpirun -np 4 lmp …`。将 `mpi_ranks` 改为 2 后，每条用 `mpirun -np 2`；设为 1 时直接启动 `lmp`。如需指定程序，可通过 `NEPTRAIN_LMP_COMMAND` 和 `NEPTRAIN_MPIEXEC` 分别设置 LAMMPS 和 MPI 启动器。

`tasks_per_job` 是单个作业内的轨迹上限。超过上限的轨迹分到后续 Slurm 数组元素，末组有几条就跑几条。工作流为同组轨迹划分互不重叠的逻辑 CPU，每个 MPI 进程使用一个 OpenMP 线程。单节点实际分配的 CPU 数须能容纳本组轨迹；资源不足时作业会在启动 LAMMPS 前报错。在 Sai 此分区让调度器按卡分配 CPU，省略 `cpus_per_task`。两个参数都省略时沿用原采样启动方式。

默认情况下，全部 route 使用 `execution.stage_targets.sampling`。需要把某条
route 送到另一台 Slurm 平台时，只写例外映射：

```yaml
execution:
  stage_targets:
    training: train
    sampling: md-default
    labeling: label
    analysis: cpu
  sampling_route_targets:
    route_b: md-remote
```

NepTrain 只向 LAMMPS 模板注入 `temperature`、`pressure`、`steps`、`seed`、
`replica`、`model_file`、`structure_file` 和输出路径等变量，不管理
`plugin_path`，也不判断模板是 FIRE、NVT/NPT、spin MD、MC+MD 还是 chemical
swap。物理过程、阻尼、积分器和 spin 参数都由模板决定。

LAMMPS 运行期间，NepTrain 会按 `sampling.candidate_pool.health` 中的体积比和
最大原子力阈值生成官方 `fix halt` 检查；检查间隔不超过 100 步，也不会大于
当前 dump 间隔。触发后 LAMMPS 使用 soft halt 保留已经写出的完整帧，NepTrain
会读取 halt 的 fix ID 和停止步数，将结果记为 `trajectory_halt`，而不是因为进程
退出码为 0 就误判为完成。只有一个 `run {{ steps }}` 的既有自定义模板会自动插入
检查；包含多个主 `run` 的模板应在合适位置显式写一行 `{{ halt_commands }}`。
元素相关最小距离、mforce 和 spin 幅值仍由统一的轨迹健康检查在回收后判断，避免在
LAMMPS 输入中复制一套不等价的物理算法。把相应 health 阈值设为 `null` 可以关闭
该项检查。

可以按元素设置局域磁矩模长范围，单位为 μB。以下阈值仅作配置示例，应按体系和研究范围确定；检查每个原子的 `spin` 矢量模长，不使用总磁矩，也不从 `labeling.constrained_elements` 或 `spin_active` 推断过滤范围。

```yaml
sampling:
  candidate_pool:
    health:
      max_spin_magnitude: null
      spin_magnitude_by_element:
        Fe:
          min: 1.0
          max: 6.0
        Co:
          min: 0.5
          max: 3.5
```

`spin_magnitude_by_element` 不设置、设为 `null` 或空映射时，不增加按元素限制。某个元素一旦显式配置，它的范围替代该元素的全局磁矩上限；省略的 `min` / `max` 或 `null` 表示该侧无限制，边界值允许通过。未列出的元素仍受原有 `max_spin_magnitude` 上限约束（默认 20 μB），但没有下限。若只希望限制列出的元素，请像上例一样将全局上限设为 `null`；若不希望限制任何元素，则关闭全局上限并省略元素映射。

磁矩范围检查在轨迹回收后逐帧执行，包括全局上限和按元素设置的上下限。任一受限原子越界时，只将该帧标记为 `spin_filtered` 并排除出 FPS / DFT；后续恢复正常且通过其他健康检查的帧仍可使用，通常标记为 `recovered`，临近异常的合格帧标记为 `pre_failure`。非有限数值、原子严重重叠、体积或力越界仍会将异常帧及后续尾段隔离为 `bad_tail`；MD 未正常完成时也保留末尾隔离规则。可用帧不等于稳定轨迹：出现过异常的轨迹不会因过滤后剩余帧合格而获得稳定完成、采样递进或收敛所需的稳定性凭据。`trajectory-health.json` 分别记录进程完成情况、轨迹稳定性、可用和磁矩过滤帧数、首次异常详情以及首次严重失稳的位置和原因；`status` 和代完成通知也区分这些结果。缺少自旋数组时，报告会列出无法执行的限制，不会把缺失数据当作零磁矩。

选择 `md.backend: gpumd` 时，route 的 `template_path` 指向带占位符的 GPUMD
`run.in`。NepTrain 与 LAMMPS 使用相同的 `{{ name }}` 替换语法，不限制模板中的
系综类型，不按参数位置推断温压，也不插入或改写物理命令。升降温、非等向压强、
多个 `run` 阶段和固定数值都由模板控制；未知变量会在启动前报错。

两种 MD 后端均提供 `timestep_ps`（ps）和 `timestep_fs`（fs）占位符。仅显式引用时才填充；模板中写死的时间步长保持原样。内置 LAMMPS 模板使用 `timestep {{ timestep_ps }}`。任务接口的时间步长默认是 0.001 ps，命令行和工作流未另外设置时沿用此值。压力按所选软件和模板的原生单位直接填充，不做后端间转换。

GPUMD 模板可用变量：

- `temperature`（K）、`pressure`（GPa）、`steps`、`seed`。
- `spin_temperature`（K，工作流中取当前任务的温度）。
- `timestep_fs`（fs，由任务的 ps 时间步长换算）。
- `dump_interval`（按任务步数计算的建议输出间隔，只有显式引用才生效）。
- `replica`、`route_id`、`route_fingerprint`。
- `model_file`（`nep.txt`）、`structure_file`（`model.xyz`）、
  `trajectory_file`（`dump.xyz`）；这些是运行目录中准备或回收的固定文件名。

例如 `ensemble nvt_nhc 100 {{ temperature }} 100` 保留起始温度 100 K，只替换终止
温度。NPT 的压强占位符应放在希望受任务条件控制的分量上；其它分量及耦合常数保持
原样。工作流按 route 条件组织任务，因此需要模板显式引用相应温压变量，才能实际
施加这些条件。旧的纯数值模板仍按字面执行，不再自动更新温压、步数或种子。

模板须显式设置 `time_step`。在每个需要采样的 `run` 前使用
`dump_xyz {{ dump_interval }} {{ trajectory_file }} force`，将全体系轨迹写入单个
`dump.xyz`，供轨迹健康检查读取原子力。该轨迹须省略 `split` 和 `group` 选项。
旧模板中的 `dump_exyz` 写法需要迁移到 `dump_xyz`。
固定 dump 间隔不会自动缩短，须保证运行期间有完整帧输出。当前步号恢复沿用末次
`time_step`（缺失 Time 时还使用末次 dump 间隔）；变时间步长或变输出间隔的多阶段
轨迹尚不能保证恢复正确步号。GPUMD 与 LAMMPS 共用轨迹健康检查和失败窗口契约。

GPUMD 磁性工作流设置 `md.backend: gpumd` 和 `md.spin: true`，并在 route 的
`template_path` 指定磁性 `run.in`。积分器和物理参数由模板决定。起始结构须含
`spin:R:3`，采样用的 `dump_xyz` 须输出 `spin`；可同时输出 `mforce`，NepTrain
将其保存为 `nep_mforce`。参见 [TSPIN 示例](manual.md)。

每条 route 的 `conditions.temperature_path` 是有顺序的温度探路路径。例如
`[300, 500, 700, 900]` 会先验证 300 K，只有通过后才解锁 500 K。
默认全部温度都会跑到最长时长。显式设置 `production_temperatures` 后，未列入
其中的中间温度只做低成本 smoke 探路。

每个起始结构在未探测过的温度都先跑 smoke，通过本档轨迹健康与诊断检查、满足
replica 数量后，通常同时解锁下一个温度和当前生产温度的下一档时长。
不按已有训练集大小直接跳档；微扰结构起步与已有大量数据使用同一套规则。
初始训练集仍须包含有效标签，未标注的微扰结构需先完成标注。

当本轮新增标签通过全部已配置的精度检查，且某条轨迹至少有
`max(10, workflow.convergence.min_selected)` 个有效新标签、每项已配置 RMSE
均不超过上限的 80% 时，该轨迹才提供加速证据。一个场景最近一批轨迹全部通过、
且至少一条具有加速证据，才可从 smoke 直接进入 long，跳过 short。
同一起始结构、同一 route 和压强下，连续两个相邻温度均有这样的证据时，
下一代可额外开放一个相邻温度，但新温度仍只跑 smoke。
未配置 RMSE 上限、标签不足或缺少评估结果时，保持普通逐档递进。

同一结构和压强下，已经探索过的温度可在同一代继续采样。某温度发生真实失败时，
先在该温度重试一条独立轨迹，暂缓解锁路径上的新温度。有明确的 MD 停机或硬故障步数时，
重试时长取以下三项的最大值，上限为原任务时长：故障步加一个 smoke 时长、严格超过故障步数的 1.25 倍、故障步再加两个已知 dump 间隔。多副本规划取各失败副本所需时长的最大值。旧报告缺少 dump 间隔时仍保留前两项；故障步也未知时重试原时长。只有实际跑满的档位获得成熟度证据。例如 64 万步任务在 221100 步停机，smoke 为 1 万步、dump 间隔为 1000 步，下次单轨迹跑 276376 步，通过后只提供 long 档证据。

生产档的独立轨迹必须在同一个模型下通过，满足所需副本数后该温度退出后续迭代。
对 DFT 路线，零选样只有在每条已调度轨迹都具备相容的 DFT 标签覆盖时才显示 `coverage_complete`。覆盖不足时，状态会报告缺口轨迹数。旧记录缺少轨迹身份时显示覆盖无法核实。
其他路线的轨迹健康且该温度的剩余新颖度在阈值内时，没有入选帧也可通过本档。若选样预算不足且
仍有新颖结构，或入选帧均未获得可评价的标签，该副本记为待补证（`accepted: null`）。
已有成功副本保留，待补证副本不计入晋级。下一轮 FPS 可为该场景的每条新轨迹优先选一个
超过新颖度阈值的构型。多名额元素组最多用一半配额补证，其余继续按新颖度选择。
同一条轨迹有部分有效标签时，使用有效标签判断误差；MD 失稳仍按失败记录。

`progression.steps` 是积分步数，没有时间单位；物理时长等于步数乘模板中的时间步长。
`progression.replicas` 是该档需要的独立 MD 次数，每条轨迹从配置的起始结构重新出发，
使用独立随机种子，并非接着上一条轨迹续跑。默认时长为 10,000 / 40,000 / 160,000 /
640,000 步，对应 1 / 1 / 2 / 3 条独立轨迹；加速仅省略中间档，不改变这些数值。

FPS 独立决定哪些结构需要标注。只要本轮有新增有效 DFT 标签合入训练集，
就必须在下一采样代或最终训练轮重新训练，即使当前模型在这些标签上已经达标。
同一轮标签汇总后训练一次。零新增标签时，v4 的下一采样代或最终代核对完整训练集、
训练设置和上代已激活的模型来源。相符时复用模型和已有 checkpoint，同模型的生产副本继续累计。
训练模板按文件内容核对，设置包括 backend、随机种子、restart_steps、finetune_lr 与
finetune_lr_scale 等。TorchNEP 内部 Stage 2 的官方 `stage2_lr` 默认值为 `1e-3`，NepTrain 跨代 `finetune_from` 未配置学习率时以此作为基线；显式 `finetune_lr` 优先于显式 `finetune_lr_scale`。跨代微调仍是新训练任务，不等同于同一任务内切换 Stage 2。在允许修改后续采样策略的停止边界，可以在项目 YAML 调整这三个增量训练参数，下一个新建训练任务按新指纹重训。调度队列、QoS、核数等资源设置保留在任务包中。零标签复用只比较训练配置与数据；旧记录缺少当前格式的科学设置指纹时，首次仍训练。在 train 阶段的
`active-model-lineage.json` 中，`model_reused` 表明是否复用，`training_generation`
给出模型实际训练的代数。复用仍会执行 train 阶段的来源校验和已配置的辅助诊断。
新增标签不强制健康轨迹停留在原时长；没有新标签也不能凭空补充精度或加速证据。

### 重复失稳的判定和恢复

每个 route、起始结构、温度和压力组合单独跟踪。生存步数用每批编号最小的固定副本比较。首副本跑完而其他副本失败时，失败副本仍可建立故障基准；首副本保留为右删失，整批不计为一次可比的平台期失败。每个失败副本独立记录标签和同帧误差，同一故障签名按标签帧数合并平方误差和有符号压偏。第一次可定位的故障建立基准，记录模型 SHA256、时间步长、健康阈值指纹和 dump 间隔。完成轨迹只给出生存步数下界。达到原任务时长，或越过基准故障步的 1.25 倍且至少多跑两个 dump 间隔，才清除旧故障基准。时间步长、健康阈值或故障类型变化会重新计数。

相同故障签名在三个实际更新的不同模型上重复出现，仍未越过基准时，该条件进入 `paused_for_diagnosis`。复用模型的代数不增加计数。诊断报告区分以下几种情形：

- 连续两个模型在失稳前标签上的已配置 RMSE 均在上限的 1.2 倍以内，可提前暂停，优先检查积分步长、结构演化和健康阈值。
- 连续两次重训在各自同批失稳前标签上的最差归一化 RMSE 仍高于 1.2，且改善不超过 10%，优先检查训练权重、容量和 DFT 标签一致性。归一化分母为各指标配置的 RMSE 上限。
- 同批旧构型误差下降超过 10%，且当前又获得超出选帧与覆盖阈值的新颖失稳前标签时，最多观察到第五个不同模型。
- 提前暂停需要两轮合计至少三个不同构型以及能量、力的判据。体积失稳还需 virial 判据和同帧有符号压偏。压偏按每帧的 `trace(W_pred − W_DFT) / (3 V)` 换算为 GPa 后取平均，正号表示模型给出的构型压力较高。两帧标签或单个压偏值均不足以归因物理相变。

暂停保留该条件的成熟度，并锁住同一路径更高的未探索温度。其他已探索条件和独立路线仍可运行。可运行条件耗尽后状态为 `diagnosis_required`。从 `results/summary.md` 或 `workflow status --json` 取得场景 ID、失败步数、故障类型、帧路径和同帧误差。处理后运行 `neptrain workflow resume workflow --release-scenario ID`，可重复该选项释放多个条件。普通 resume 保留暂停；在此边界通过配置审查的健康阈值或动力学模板变更会重新判断受影响条件。

### 父子模型的跨温区检查

每个场景第一次获得有效标签时，将最多四个按每原子能量排序、等距选取的构型固定在 `update/regression-anchors.xyz`。后续只追加新场景。训练阶段对父模型已经学过的场景逐项比较父子模型 RMSE；新温度首次出现时留待下一次双方均已覆盖后比较。父模型已达标时，子模型的 RMSE 同时超过配置上限与父值的 1.15 倍才触发回退；父模型已超线时，子值超过父值的 1.35 倍触发回退。候选模型在配对标签上出现非有限预测也触发回退。父模型预测非有限时记录缺失对照，子模型在该锚点按配置的绝对上限检查。回退保留父模型、对应 checkpoint 和实际训练集。连续两次回退，或回退时父模型本身也存在无效预测，整条流程在提交 MD 前进入 `diagnosis_required`。查看该代的 `train/model-evaluation.json`，调整增量训练参数后执行 `workflow resume` 会重开原代的 train；训练指纹相同时继续等待。本轮合并数据继续供后续训练。锚点与训练集有重叠，适合监测遗忘；泛化精度仍看新标签的训练前误差。父子模型哈希、锚点误差、失稳前帧配对结果见 `train/model-evaluation.json`。

所有通过健康检查的 dump 帧都会参与全局选择。FPS 先按精确元素集合分组，只用
相同元素集合的当前 `train.xyz` 做 warm start；分配待补证名额后，组内优先选择 novelty 最大的构型，
距离相同才优先尚未覆盖的温压或采样类别。类别覆盖不再占用近重复帧的保底名额。已经学好的低温条件不会再被等额配满，
高温或新解锁条件可以取得大部分预算。FPS 使用结构级 NEP descriptor；可选择原有的
全原子平均，也可选择按元素规约的均值与标准差通道，但都不把它描述成逐原子局域
新颖度。

FPS 前同时检查训练标签的最终结构 ID 和已保存的 `neptrain_input_structure_id`，
并跨 route 去除相同计算输入。DFT 最终 Fe 磁矩的容差偏差及 Bi/O 感应磁矩不会让已标注
输入再次成为新候选；没有输入来源 ID 的旧数据仍按最终状态匹配。不同 Fe 自旋态不按
几何合并。不按固定 stride 抽帧，也不使用候选数量上限提前裁剪。

训练集合并保留标签一致的重复帧及各帧 `Weight`，因为重复可能用于有意调整训练权重。
同一最终结构的 E/F/virial/mforce 等标签超过现有一致性容差才报错；跨新旧集合也使用
相同检查。`duplicate_input_count`、`duplicate_labeled_count` 和 `duplicate_cross_count`
只记录一致重复，不表示删除数量。主动学习应在付费标注前排除已知输入，而不是靠合并
失败来拦截。
`sampling.selection.max_selected` 限制常规选样数。VASP/ABACUS 还可设置
`sampling.selection.max_extra_selected`（非负整数，默认 0）。例如常规 100、浮动最多 50，
`select` 在同一候选池中先选常规帧，再优先为尚无本轮请求的缺证条件和轨迹各选代表帧。
每次选中一帧都会更新剩余描述符距离；其余浮动名额回到全局 FPS，只有超过新颖度阈值才选。
最终清单一次交给 DFT，实际并发由 `labeling.max_concurrent` 和调度器决定。若只有 20 个
合格的额外构型，本轮就请求 120 帧。DFT 失败会记录，只用协议匹配的成功标签核销覆盖。
`select/selected-input.xyz` 按常规帧在前、浮动帧在后排列，`label/label-requests.json`
记录启用浮动时的输入及两部分计数。

需要按化学组成分配常规名额时，可在 `sampling.selection` 设置
`element_count_quotas`。键表示候选帧实际包含的不同元素数，值为预留的常规帧数。
例如，`max_selected: 300` 配合 `element_count_quotas: {1: 80}` 给单元素帧预留
80 个名额，其余元素数的候选共享 220 个。也可同时为多个元素数指定名额，总和须在
常规预算内。每个池先在内部按元素组合选样；用不完的名额回到仍有合格候选的池，
所有池都耗尽时可少选。浮动名额继续在同一次选帧中全局分配。配置启用后，
`selection-result.json` 的 `element_count_pools` 记录各池初始额度、常规与浮动实选数、
释放及接收的常规名额。省略配置时沿用原有 FPS 分配。

`scenario-maturity.json` 中每个 DFT 轨迹的 `md_completed`、`label_coverage` 和
`diagnostic_accepted` 分别记录 MD 完成情况、成功标签覆盖和模型误差。
覆盖保留原始帧的所有来源。相同物理输入共享精确标签；近邻共享要求兼容的元素配比、
相、磁序和应变分支。缺相或缺必要磁序时只允许精确匹配。

覆盖判定要求 DFT 后端和协议指纹均与当前项目匹配。指纹包含输入文件、赝势清单、k 点和约束设置。
旧标签可以继续用于训练。标签缺少指纹时，只有能校验标签文件和输入结构身份的匹配回执才可证明本轮标注采用了当前协议。
没有这项证据的训练帧不计入可信覆盖。候选帧仍参与选样，是否送标由新颖度和本轮预算决定。升级前已经完成的选样保留原覆盖记录。需要按新规则重新核算某个未完成代时，可从该代的 `select` 阶段重启。

当前试验规则要求超阈时间占比不超过 5%、最远距离不超过两倍阈值，并检查时间块、
连续分支和加载端点。全帧精确命中以外，须有首末时段不同来源的标签才记为覆盖。
无旧特征或无有效帧时保留未知。独立模型误差和当前模型足时长 MD 副本另行报告。
这些距离与分箱需在目标材料的留出标签上校准。

`novelty: auto` 只用当前 `train.xyz` 中的同元素结构拟合描述符
中心和逐特征尺度，再从训练集留一最近邻距离估计保守阈值。距离先做坐标差再平方，
避免平方范数相消使完全相同描述符出现虚假新颖度；不额外设置会吞掉微小自旋差异的
固定物理阈值。候选结构只使用该变换，
不参与尺度拟合；因此极端候选不会反向压低阈值。候选低于训练集已有分辨率时不送
DFT。若本轮一个结构也选不到，
workflow 会跳过空的 Label Adapter 任务和新标签误差计算，记录覆盖证据，而不是
报错或提交空的 VASP/ABACUS 作业。没有新标签不能补充精度达标证据；如果继续
下一采样代，仍会先执行 train，不会自动复用旧模型跳过训练。需要固定策略时，可显式设置
`selection_threshold` 和 `completion_threshold`。

多元素体系建议明确选择按元素规约：

```yaml
sampling:
  selection:
    descriptor_reduction: elementwise_mean_std
    max_selected: 100
    novelty: auto
```

`descriptor_reduction` 有两个值：

- `global_mean`：默认值，保留原有的全原子描述符平均；
- `elementwise_mean_std`：按稳定元素顺序拼接每种元素的描述符均值和标准差，
  避免少数元素或不同元素的变化在总平均中被冲淡。

候选结构、完整 `train.xyz`、自动 novelty 阈值与 FPS 使用同一种规约。切换规约后，
旧规约下的绝对 novelty 阈值不能直接复用；`novelty: auto` 会重新按当前训练集估计。

novelty 只回答“这个结构在描述符空间里是否值得送 DFT”，不能单独证明势函数精度
已经收敛。需要自动停止时，可让 workflow 检查本代采样模型在本轮新标签上的真实
误差；这些结构尚未加入该模型的训练集，因此可作为在线 acquisition canary：

```yaml
workflow:
  max_model_generations: 24
  convergence:
    acquisition_min_r2:
      energy_r2: 0.95
      force_r2: 0.95
      virial_r2: 0.90
    group_min_force_r2: 0.90
    min_selected: 50
    max_outlier_fraction: 0.05
    acquisition_max_rmse:
      energy_rmse: 0.01    # 可选的绝对误差安全上限，eV/atom
      force_rmse: 0.15     # eV/Å
      virial_rmse: 0.10    # eV/atom
    consecutive_generations: 1
```

这套判据只使用“本轮 FPS 选出的最远结构、DFT 标注之后、并入训练集之前”的旧模型
预测，避免拿训练过同一批结构的模型证明自己收敛。上例要求至少 50 个有效标签（省略 `min_selected` 时为 1，空标签不计入连续达标）；整批
Energy/Force/Virial 的 R²、每个元素的 Force R²、每个实际温压条件的 Force R² 都要
过线，同时三倍参考标准差之外的残差比例不能超过 `max_outlier_fraction`。对常量切片，
完全一致记为 R²=1，否则记为 0，避免未定义值被误判为通过。`acquisition_max_rmse`
是可选的绝对误差安全上限，适合与 R² 联用，防止高方差数据仅靠相关性过关。

这批结构本身已经是相对训练集的 FPS 最远点，因此默认一代通过即可；确实担心 DFT
样本波动时才把 `consecutive_generations` 调大。workflow 还要求所有生产温压条件已到
`production_ready`，因此低温的一次好结果不会提前终止高温探索。这里没有适用于所有
体系的固定阈值：上例是通用起点，声子、弹性或高精度热力学任务仍应使用面向目标性质
的独立验证集。能量和 virial 的 RMSE 单位为 `eV/atom`，力为 `eV/Å`。

`workflow.convergence.min_selected` 不能大于 `sampling.selection.max_selected`（选样上限省略时为 100）。配置校验会拒绝这种无法满足的收敛要求，并提示提高选样上限或降低最低标签数。

未配置 `workflow.convergence` 时，不会自动判定精度收敛，即使辅助测试误差很小也一样。
`coverage_exhausted` 只表示当前采样路径没有可调度任务；`budget_exhausted` 表示采样代数预算用尽。
两者都不是成功。生产覆盖已达标但采样精度或连续达标轮数不足时，
不会重新采样已经完成生产档的温度；若无其它待采样条件，流程报告采样任务已耗尽。
唯一的零标签收尾条件是：上一代实际通过配置的精度检查，本代全部采样轨迹稳定完成、
没有选出待标注帧、剩余新颖性在阈值内，并且全部生产温度覆盖达标。此时即使
`consecutive_generations` 尚未凑齐，也直接进入最终训练；状态保留上代精度通过次数，
明确标记本代未测得新标签误差。若上一代精度失败或没有精度证据，零标签不能收尾。

这里的“一代”严格绑定一个模型哈希。新建流程使用 `active_learning_v4`，采样代按
`train → explore → select → label → evaluate → update` 推进：先用上一代
合并后的完整训练集训练模型，或按上述条件复用已训练模型，再用它驱动本代 MD。Controller 会枚举该模型下所有已解锁
scenario attempt，并把它们作为独立 process/Slurm 任务一次性提交；全部进入终态后
再合并候选并执行 FPS。不同 route 可通过 `execution.sampling_route_targets`
送到不同平台。所有候选必须由同一个模型产生；候选池 manifest 和每个 extxyz 帧都会记录
`sampling_model_sha256`。旧模型轨迹不能混入新模型候选池。

采样判据通过后，本代仍会先合并最后一批 DFT 标签，但不会把已看过这些标签的模型
用于收敛判断。Controller 随后创建一个 `finalization` 代。新创建的终代先训练或复用最终模型，再用该模型对每个生产温度、起始结构和 route 单独跑一条 `short_stable` 时长的 MD。全部复验通过且最终模型通过激活检查后交付。复验失败的终代为 `rejected`，每条复验的模型、种子和结果可从终代 explore 阶段的 `final-model-checks.md` 或 JSON 查看。报告并列给出历史生产认证模型、步数和独立副本数，以及最终模型短轨迹的结果与路径；未写出轨迹时给出计算目录。已写入 ledger 的旧终代仍按原阶段序列恢复。
`complete` 只由这个终代产生。为保证最后一个采样代也能自动完成，准备 workflow 时会
在 `max_model_generations` 个采样预算之外预留一个终代；若采样预算用尽仍未通过，预留
代不会被误用作普通采样。

route 指纹由 route id、模板内容哈希、结构输入内容哈希、规范化 conditions 和
progression 共同生成。场景身份还包含具体结构哈希、温度和压强；每次尝试的身份
另包含采样模型哈希。
因此修改模板或 route 条件后不能复用旧结果；完全相同的配置和内容可以确定性恢复。

## DFT 磁矩约束元素

VASP DeltaSpin 和 ABACUS 自旋标注可以在项目中统一指定约束元素。例如 YIG 只约束 Fe：

```yaml
labeling:
  backend: abacus
  constrained_elements: [Fe]
```

`constrained_elements` 是非空、无重复的元素符号列表。列表中的原子三个磁矩分量都受约束，包括目标磁矩为零的原子；未列出的元素不施加约束，即使它们存在非零感应磁矩。目标数值仍来自每帧的 `spin:R:3`，这个字段不会修改磁矩，也不替代自旋 DFT 输入模板。

逐原子 `spin_active:I:1` 优先于元素列表，适用于同种元素只有部分位点受约束的情况。不设置元素列表时兼容原有行为：优先使用逐原子掩码；VASP 其次使用 INCAR 的 `DELTASPIN_ATOMS`；没有掩码时按输入磁矩是否严格非零判断，不设大小阈值。元素列表不从 `nep.in` 推断，训练模型的 `spin_dof_type`、`spin_env_type` 与 DFT 约束应分别按物理问题设置。

此设置同时用于 workflow 和 `neptrain label --project project.yaml`。DFT 输出保留实际约束掩码，LAMMPS 按原子 ID 传递它，GPUMD 按全体系 dump 的原子顺序传递它；若要改变已有结构的约束策略，也需修改或删除其 `spin_active`。未配置此字段的旧项目无需迁移，仍使用 schema 8。它改变物理标注设置，不属于队列或资源参数调整，已有 workflow 应按科学输入变更处理。

LAMMPS 和 GPUMD 输出的模型磁力保存为 `nep_mforce`，供轨迹健康检查使用。DFT 的 `mforce` 保存实际约束乘子。

新创建的 LAMMPS 采样任务组会把执行目标、资源请求和启动环境一致的轨迹合并为
Slurm job array。每条轨迹仍有独立的任务目录和日志。Controller 可按元素回收、
取消和重跑；若提交回执丢失，`workflow resume` 会先找回原作业。升级时已创建的
采样任务组沿用原提交方式。

## 第一性原理标注与 k 点

默认让用户输入文件管理 k 点：

```yaml
labeling:
  backend: vasp
  input_path: ./INCAR
  resource_path: /shared/potpaw_PBE
  potcar_manifest_path: ./vasp-resources.json
  kpoint_mode: auto
  structures_per_job: 1
  max_concurrent: 20
```

`auto` 会优先保留 VASP INCAR 中的 `KSPACING`/`KGAMMA`，或 ABACUS INPUT
中的 `kspacing`。输入中没有这些设置时，适配器才按默认参数生成网格。

`structures_per_job` 决定每个 VASP/ABACUS 调度任务包含多少个 FPS 选中结构；
`max_concurrent` 限制 workflow 已提交但尚未收集或记为终态失败的标注分片数，
包括仍在排队的分片。默认值分别为 `1` 和 `20`。例如 FPS 选中 100 个结构时，
默认生成 100 个单结构任务。Slurm target 首次最多提交 20 个分片，之后按可用名额
滚动补交。启动环境和资源请求一致的多个分片共享一次 array 提交，只有一个分片时
提交普通作业。若 Slurm 因队列配额或 array 大小限制拒绝整批，Controller 会缩小后续批次。
更新时已创建的标注任务组沿用原提交方式，新任务组开始使用 array。

每个 array 元素仍有自己的任务目录、`jobid_index` 和结果。提交前保存分片映射，
`workflow resume` 可通过提交端回执或 Slurm 记录恢复对应 job ID。若提交结果
暂时无法确认，Controller 等待确认，避免重复提交。`workflow stop` 按元素取消，
`workflow restart <目录> --generation N --from label --tasks failed` 可重跑失败或未完成的分片。

Controller 只合并正常完成并通过标签校验的结构。常规推进时，失败或取消的分片
会保存诊断并跳过；最终结果仍按原始 FPS 顺序写入 `selected-labels.xyz`。
如果本轮没有任何标注通过，workflow 会进入 `stalled`。

VASP 的 `potcar_manifest_path` 和 ABACUS 的 `resource_manifest_path` 是
必填 provenance。它们固定逐元素资源相对路径与 SHA256；VASP 还固定精确
`TITEL`、family 和 release。prepare 会先验证所有 sampling route 的元素覆盖，
本地 target 同时验证真实文件。远程资源库不打包上传，远程 labeling target
必须给出自己的绝对 `labeling_resource_path`，并用 `doctor` 在提交前逐文件验证。
manifest 中 `Fe/POTCAR` 或 `Fe_pv/POTCAR` 的 setup 目录会直接驱动 ASE 的
POTCAR 选择，校验路径和计算路径是同一个文件。

确实需要 NepTrain 接管时再显式配置：

```yaml
# 按间距设置
labeling:
  kpoint_mode: kspacing
  kspacing: 0.2
  gamma_centered: true

# 或按网格密度参数设置
labeling:
  kpoint_mode: kpoints
  kpoints: [4, 4, 4]
  gamma_centered: true
```

`kspacing` 和 `kpoints` 不能同时配置。手动命令保持同样规则：
`neptrain label --kspacing 0.2 ...` 或 `neptrain label --ka 4,4,4 ...`；
两者互斥。当前输入接口读取 INCAR/ABACUS INPUT 内的 k 点间距，不把同目录下
单独的 VASP `KPOINTS` 或 ABACUS `KPT` 文件作为自动 workflow 输入。

## 等变 Teacher 模型

当预训练或微调后的大模型直接替代 DFT 时，workflow stage 不变，只切换
Label Adapter：

```yaml
labeling:
  backend: model
  model_path: ./mace-small.model
  model_name: mace-mp-0-small
  runner: neptrain model-worker mace
  device: cuda
  precision: float32
```

`model_path` 会作为内容寻址输入进入 label task；`model_name`、模型 SHA256、
runner、device 和 precision 会写入 `label-provenance.json`；extxyz 帧本身保留
标签来源、后端、模型名称和模型 SHA256。runner 在
`execution.stage_targets.labeling` 指定的环境执行，因此 Teacher 框架的
PyTorch/CUDA 依赖不需要安装到 Controller 环境。

MACE 适配器由 `NepTrain[mace]` 提供，要求本地 checkpoint 文件和正体积周期
晶胞；它输出 energy、forces 和按 `-stress × volume` 转换的 virial。MACE
不输出磁力，所以这个 runner 不支持 spin workflow。

DeepMD 适配器由 `NepTrain[deepmd]` 提供。DPA-3 多任务模型可写成：

```yaml
labeling:
  backend: model
  model_path: ./DPA-3.2-5M.pt
  model_name: dpa-3.2-5m-omol25
  runner: neptrain model-worker deepmd --head OMol25
  device: cuda
  precision: float32
```

DPA-4 使用相同 runner 和本地 `.pt2` 模型；不新增 workflow backend。模型格式、
head 和推理后端由 DeePMD-kit 处理，NepTrain 仍按本地文件内容记录 SHA256。
当前 DPA-4 要求 DeePMD-kit 3.2 或更新版本。DeepMD runner 同样不生成
`mforce`，因此不支持 spin workflow。

TACE runner 复用官方 `tace-eval` 批量推理，并把它写出的预测 extxyz 归一成
NepTrain 标签：

```yaml
labeling:
  backend: model
  model_path: ./TACE-OAM-7M.pt
  model_name: TACE-OAM-7M
  runner: neptrain model-worker tace --fidelity-index 0
  device: cuda
  precision: float32
```

`--fidelity-index` 会写入传给 TACE 的临时输入结构；省略时保留模型或输入的默认
fidelity。NepTrain 要求模型至少输出 energy、forces，以及 stress 或 virial。
stress 会按 `-stress × volume` 转为 virial，TACE 直接输出的 virial 则原样保留。
普通 TACE checkpoint 不能标注 spin 数据；只有真实输出
`noncollinear_magnetic_forces` 的模型才会被映射为标准 `mforce`。

这里的 `model-worker` 是 label stage 的内部协议，不是独立产品入口；用户仍通过
`neptrain label` 或 workflow 启动标注。

这一路径在调度上完全替代 DFT，但报告会保留 `teacher_model` 来源，避免把蒸馏
标签误称为 DFT 标签。`evaluation.validation_path` 仅提供辅助测试报告，不决定流程是否继续或收敛。

## 准备和运行

```bash
neptrain workflow run project.yaml --prepare-only
neptrain workflow run workflow
```

第一条命令创建输入快照，并预览首轮各 route 的温度、结构数、副本数、MD 轨迹总数、每条步数及执行 target，同时列出每代常规和额外标注上限及精度收敛开关。标注上限用于核对预算，实际提交数由选样结果决定。对已启动的同一项目再次使用 `--prepare-only` 会显示当前状态和下一步。
不需要人工检查快照时，也可以直接运行
`neptrain workflow run project.yaml`，一次完成创建和启动。

输出目录默认使用 `workflow.id`。所有新建流程均按新版阶段顺序推进：

```text
train → explore → select → label → evaluate → update
```

训练、MD 和 labeling stage 使用与独立命令相同的 Adapter 和 execution target。
`train` 完成时检查模型产物和来源、启用模型，并生成可选的辅助测试报告。
新流程不再单独运行 `validate`。既有 `active_learning_v3` 目录仍保留其 `validate` 阶段，
`adaptive_v2` 目录继续保留原来的 `evaluate/diagnose/merge` stage 和路径；
新版本按 manifest 中已经固化的 protocol 读取，不会重命名或混写旧目录。

从项目 YAML 或运行目录首次启动都要求状态为 `prepared`。暂停、失败或中断后用 `resume`。在批处理脚本中，给 `run`、`resume` 或 `restart` 加 `--foreground` 可等待控制器退出并取得退出码。三条命令均支持用 `--poll-interval SECONDS` 覆盖本次轮询间隔（有限数，至少 0.2 秒）。只准备目录时单独使用 `--prepare-only`。

## 状态与恢复

```bash
neptrain workflow status workflow
neptrain workflow status workflow --jobs
neptrain workflow status workflow --details
neptrain workflow resume workflow
neptrain workflow restart workflow --generation 3 --from label --dry-run
neptrain workflow stop workflow
neptrain workflow extend workflow 15
```

`resume` 从已有记录继续执行。状态为 `stalled` 时，先检查该阶段日志并修正原因，再用 `restart --from STAGE --dry-run` 检查最近已开始代次的重算范围。可选的 `--generation N` 用于核对代数；代数不符或该代已经验收时命令会拒绝执行。确认预览后去掉 `--dry-run`。

```bash
# 保留已经成功的 DFT shard，只重试失败或未完成的 shard
neptrain workflow restart workflow \
  --generation 3 --from label --tasks failed --dry-run
neptrain workflow restart workflow \
  --generation 3 --from label --tasks failed

# 放弃本代已有的选择结果，从 select 开始全部重算
neptrain workflow restart workflow \
  --generation 3 --from select --tasks all
```

本代已有采样证据时，修改 `sampling.candidate_pool.health`（例如 Fe 磁矩范围）后可用 `workflow restart workflow --from explore --tasks all --dry-run` 预览。正式执行将保留训练、归档该代旧采样及下游记录，并按新阈值重新采样。从 `select` 或 `label` 重启会继续使用原候选池，不能借此采用新的健康阈值。其他字段的允许范围见下文“修改运行中的项目配置”。

暂停控制器（`stop --keep-jobs`）后，若当前代尚未准备任何采样任务，或上一代已完整结束，
可修改 route 的 `progression.steps`、改用一个新路径的采样模板，并调整候选健康阈值。
`resume` 记录配置更新并保留已有训练任务、标签和历史 ledger。模板须另存新路径；
直接覆盖旧模板仍按输入损坏拒绝。完整 route fingerprint 继续追踪实际输入，
另用 `maturity_fingerprint` 判断成熟度是否可沿用：仅修改简单 LAMMPS 模板中
`dump ... custom N ...`、`thermo N`、`dump_modify ID every N` 的正整数输出间隔时，
继承已有成熟度。历史 attempt ID、模板哈希和 route 指纹仍保留在各条证据中。
积分器、步长、控温控压、输出字段、初始结构、温度路径或 progression 改变时仍重置。
变量表达式、续行、多行引用等未明确支持的写法保守地按完整输入区分。
旧历史没有成熟度指纹时，原样输入仍正常继承，并在下一次正常 update 时补记指纹；
不能证明等价的旧模板变更不会自动继承。减少输出帧后，新轨迹仍须通过现有健康检查，
继承历史不表示新轨迹已验收。
已经存在采样候选池或未登记的采样任务时拒绝接纳这些编辑。

预览列出保留和重算的阶段、配置和输入文件变化，以及保留、待收集和需重提的任务数。对 `label` 或 `explore` 任务组，默认 `--tasks failed` 保留已验证结果，并尝试收集已完成但尚未取回的结果。正式重启以成功校验和收集的数量为准；需要重试的任务使用新 attempt。`--tasks all` 重建整组。重启点之前的阶段保留；旧执行记录及下游结果归档。仍在运行、清理或状态不明的作业会列出作业号和查询结果。

集群故障导致取消长期停留在 `COMPLETING`，或无法确认旧任务退出时，可以显式使用 `--force` 放弃旧 attempt。旧任务记录和文件保留用于排查，新任务使用递增的 attempt、新任务标识和独立目录，旧任务迟到的结果不再用于当前流程。`--tasks failed` 仍保留已经收集的成功结果。

```bash
# Preview recovery from a stuck training job after stopping the controller.
neptrain workflow restart workflow --generation 3 --from train --tasks all --force --dry-run
# Apply the same recovery plan.
neptrain workflow restart workflow --generation 3 --from train --tasks all --force
```

`--force` 不取消旧作业，也不保证释放其资源；它只解除对旧 attempt 的等待。仍须先停止主控制器，且不能绕过代次、阶段和科学输入校验。`--force --dry-run` 只查询并预览，不修改状态、不取消或提交作业。单独查看 `status --jobs` 仍使用缓存记录，不负责刷新 Slurm。

`--from` 使用该 generation 的 ledger 中实际记录的 stage 名。新
`active_learning_v4` 中 `evaluate` 表示“对新增标签评估旧模型”；旧
`adaptive_v2` 中 `evaluate` 仍表示“采样前模型验证”，新增标签评估仍叫
`diagnose`。CLI 不对这个有歧义的名称做猜测或静默转换，`--dry-run` 会列出实际
复用和重算的阶段。

日常查看用 `workflow status workflow`。默认核对记录的路径、已有大小信息及发布链接，读取小型配置和清单；历史训练集、模型和科学产物按元数据检查。怀疑文件被替换或内容损坏时，运行 `workflow status workflow --verify` 重新计算已记录的文件和目录依赖哈希。JSON 字段 `integrity_check` 分别为 `metadata` 和 `sha256`。状态页显示当前代次、数据集增长、近期采样评估及图片路径。以下为采样部分示意。

```text
NepTrain · Fe-spin
Path: /work/neptrain/Fe-spin
Status: Running | Generation 3/6 | Sampling
Controller heartbeat: 14:32:08 (8s ago) (not a job progress timestamp)

Sampling progress:
  default | P=0 (template pressure units)
    300 K Trajectories complete | Healthy trajectories 2/2 | Target: Long
    500 K In progress | Finished 0/4 | Running 3 | Queued 1 | Trajectory progress 1–9/10 ps (3/4 readable) | Target: Smoke
    700 K ○ Not started
```

控制器心跳与任务检查时间分别标注；Job 状态是控制器最近一次检查的缓存，status 不额外查询调度器。ps 来自本机可读轨迹或日志以及模板 timestep，不使用墙钟时间估算。并行轨迹显示可读进度范围和读取数量；文件暂不可见时说明时间不可读，不将缺失值当作零，也不以最快一条代表整批。执行结束、轨迹正常、已记录等级和生产覆盖分别展示；仅尝试过某温度不能显示为完成。生产覆盖是历代已完成的轨迹证据，不声称每个后续模型都重新通过该温度的长时验证；原始记录保留通过时的模型哈希。

精度主表使用新增结构的训练前预测误差，E/V 为 meV/atom、F 为 meV/Å、M 为 meV/μB。不同代次的评估结构不同，不打印升降百分比来暗示模型提升。最近评估的判据表列出当前值、配置阈值、最差元素与温压条件、异常残差比例、有效标签数和连续达标次数；生产覆盖缺口保留在收敛原因中。训练期间若能读取 loss.out，则显示最新有限训练记录及日志更新时间。

`--details` 展开所有已有评估和可选辅助 test（仅供参考，统一使用 meV 单位）；默认保留最新提示，但不展开 test 精度。图片路径直接显示在状态页；已完成阶段没有有效绘图数据时说明未出图原因。`--json` 保留完整机器可读数据，不要求普通用户阅读报告 JSON。

`--jobs` 按“代次 + 阶段 + attempt + 执行目标”压缩同一批任务，显示执行完成、运行、等待和失败计数。历史失败可能已由后续重试恢复；逐任务结构和检查时间保留在 `--json` 中。

`--json` 的 stdout 包含一个对象。状态使用 `neptrain.workflow-status.v1`。运行与恢复使用 `neptrain.workflow-control.v1`，包含 `workflow_id`、`project`、`manifest` 和 `action`。重启、停止、扩代分别使用 `neptrain.workflow-restart.v1`、`neptrain.workflow-stop.v1`、`neptrain.workflow-extend.v1`。命令或参数被拒绝时返回码为 2，错误对象 `neptrain.workflow-error.v1` 包含 `command` 和 `error`。前台控制器已经运行并到达终态时，控制对象通过 `controller_exit_code` 报告控制器退出码。

Controller 不依赖 Slurm `afterok`。失败后只重跑 ledger 中未完成的阶段；已完成
workflow 使用 `resume` 是安全 no-op。`workflow run` 接受项目 YAML 或 workflow
目录：对尚未启动的准备目录返回 `action: start`；`workflow resume` 用于暂停、
失败或中断后的恢复。

状态语义如下：

- `prepared`：只有不可变输入快照，下一步是 `workflow run`。
- `running`：Controller lock 存在且当前任务可观察。
- `degraded`：临时 SSH/scheduler 查询失败，Controller 保留原 handle 并重试；
  连接恢复后自动继续，不会把传输故障冒充为计算失败。只有 scheduler 明确返回
  失败、取消或确认任务丢失时，才进入 `failed`。
- `paused`：Controller 已停止或 PID/lock 不在，但远端工作和 current intent 保留。
- `failed` / `rejected`：执行失败或科学验收失败，可按记录创建新 attempt 恢复。
- `damaged`：已提交 artifact、ledger 或 publication 不满足 hash/身份契约。
  resume 只修复 hash 一致的冗余副本和可见投影；无法证明来源时在提交新任务前
  fail closed。
- `budget_exhausted`：模型代数预算耗尽，先 `workflow extend`，不是成功。
- `diagnosis_required`：有条件暂停待诊断，其余可调度任务已耗尽。
- `stalled`：当前执行不能通过普通 `resume` 继续；检查原因后可用
  `workflow restart --from ...` 明确选择重算位置，或者修改策略后新建 workflow。
- `restarting` 表示阶段重启正在进行；若显示 `restart_interrupted`，按状态页给出的原重启命令恢复检查点并重试。
- `complete`：采样精度和生产覆盖判据已通过，并完成最终训练与模型检查。

`workflow.max_model_generations` 是采样代预算，不包含自动预留的最终训练代，也不是
成功条件。辅助测试不阻止最终训练代完成。预算用尽但仍未收敛时状态为 `budget_exhausted`，
没有可调度采样任务时为 `coverage_exhausted`，都不会伪装成 `complete`。

`training.test_path` 和整个 `evaluation` 都可省略。前者供训练后端输出测试误差；后者的
`validation_path` 用于辅助测试，`max_rmse` 只是可选参考阈值，不会回填到采样收敛阈值。
辅助测试缺失、与训练集重叠、误差超限或预测失败，都不参与重训、模型启用、额外采样和收敛决策。
重叠帧数、参考阈值结果和告警会保留；未提供测试、预测失败或存在重叠时，`validation_accepted` 保持为空。
这两个可选数据集未配置、文件为空（包括仅含空白字符）或路径不存在时，跳过对应测试；已配置但不可用时提示，不阻塞准备、训练、任务打包或恢复。主训练数据、模型产物和新增标签仍必须有效；非空测试文件仍进行格式与标签校验；doctor 和准备流程发现格式损坏、标签缺失或不匹配时，也会提示并跳过该测试集。

TorchNEP 可在 `training.response_path` 配置配对监督 extxyz。打开 `nep.in` 的
`lambda_spin_response` 后，训练使用该文件计算第二阶段的响应损失。需要补入普通训练集的
完整标签可放在 `training.supplement_path`，仅追加主训练集中缺少的构型。两份输入随训练
任务保存，文件内容参与模型复用判断。运行中更新时用新文件路径，停止控制器并保留在跑的
作业，再恢复工作流，后续打包的任务读取新版本。

VASP DeltaSpin 和 ABACUS 标注在读取应力或 virial 表时统一张量方向。标注、训练、测试和验证 XYZ
数据集的 `virial` 都采用 GPUMD 行序 `xx xy xz yx yy yz zx zy zz`，单位是 eV/cell。
GPUMD 训练目录中的 `train.xyz` 和 `test.xyz` 直接使用相同内容。外部 ASE 列序文件须先转换成
行序再交给 NepTrain。使用 ASE 的 Python 接口检查时，可以用 `NepTrain.core.xyz.read_atoms`
读回按物理方向排列的 3×3 张量。
新版 GPUMD 的 `virial_*.out`（预测 9 列、参考 9 列，单位 eV/atom）
与旧版的 12 列都可生成 parity 报告。报告对比文件中的分量，不等同于训练器对混合六项／九项标签使用的损失。

默认停止 Controller，并取消当前 process 或 Slurm 作业：

```bash
neptrain workflow stop workflow
```

如果只想暂时退出 Controller，并让当前计算任务继续运行：

```bash
neptrain workflow stop workflow --keep-jobs
```

取消动作会记录到 workflow 历史；后续恢复会创建新的 stage attempt。
对 task group，已完成且通过校验的 shard 保留原 task id；只有未完成、取消或
缺失 shard 生成新 attempt。`--keep-jobs` 仅停止 Controller，下一次 resume
先重新观察原 job handle，不重复提交。作业已离开 `squeue` 时还会查询 accounting；
超过有界 grace 仍不存在才按 LOST 处理。

### 修改运行中的项目配置

调整 QoS、分区或并发数时，先停止主流程并保留计算任务，再编辑运行目录里的
`project.yaml`，最后恢复：

```bash
neptrain workflow stop workflow --keep-jobs
# Edit workflow/project.yaml, for example execution.targets.dft.qos.
neptrain workflow status workflow
neptrain workflow resume workflow
```

编辑运行目录内的 `project.yaml`，再用 `status` 查看待生效字段。未接纳的编辑不改变当前运行参数；配置写错时仍可查看已接受设置和作业记录，JSON 的 `config_error` 给出原因。`resume`、`restart` 和 `extend` 预检本次允许接纳的变更，并报告旧值、新值和生效范围。处于 `stalled` 状态时直接预览阶段重启，确认后用同一命令去掉 `--dry-run` 接纳修改和重启。

`workflow.convergence` 的 RMSE、R²、有效标签数、连续代数和生产覆盖判据也可按此流程调整，
但须在下一次精度 `evaluate`（旧协议为 `diagnose`）任务准备前停止 Controller。
例如当前代仍在 `label` 时，`stop --keep-jobs` 会保留正在运行的 DFT 作业；
编辑运行目录中的 `project.yaml` 后执行 `status` 预览、`resume` 接纳。
新判据只用于随后创建的精度评估任务；已经提交的标签和已完成的科学记录不重算、
不改写。配置变更有快照和审计记录。若只是放宽 RMSE 上限、降低 R² 下限或
降低有效标签数等，旧标准下已经通过的代次仍然有效，连续通过计数保留；
旧失败不会因放宽而追溯变成通过。只有新标准收紧了单代精度要求，才清零旧连续计数。
生产覆盖和要求连续多少代的调整会重新用于后续决策，但不清除单代精度通过证据。
若本代精度评估已经准备或完成，先让本代按旧判据结束，再在下一代评估前调整。

允许调整已有执行目标的 `qos`、`partition`、`time`、`cpus_per_task`、`gpus_per_node`、
`memory_ladder`，以及仅用于申请资源的 Slurm `directives`。这些资源修改用于随后提交的任务，
已提交或正在运行的作业保持原来的资源申请。主机、执行器以及执行目标的增删仍不支持直接修改。

已有执行目标的 `command`、`environment`、`setup_script` 路径和脚本内容，以及采样目标的 `tasks_per_job` 和 `mpi_ranks` 也可以修改。
恢复时会提示这些修改可能改变程序版本或数值环境，并保存新版本，无需手动维护哈希。
环境变量值在提示和变更记录中隐藏。新的启动设置只用于随后新建的任务包；已经准备、排队或
运行的任务保留其保存的启动设置，恢复不会自动重提这些作业，也不会重算历史结果。

启动脚本版本保存在 `.neptrain/launch-inputs/`，每个任务包还保存自己的 `target-setup.sh`。
主流程运行期间编辑原脚本不会改变当前主流程使用的版本；停止并恢复后才接受新版本。
旧版已提交作业可能仍直接引用原脚本，若该作业尚未开始，修改原文件可能改变它的启动环境；
检测到这种引用时会额外提示。新版不能改写调度器已经保存的旧脚本。

例如，希望 ABACUS 的 MPI 进程数跟随 Slurm 申请的任务数，可以在 setup 脚本中设置：

```bash
export NEPTRAIN_ABACUS_COMMAND="mpirun -np ${SLURM_NTASKS:-1} abacus"
```

再通过目标的 `directives: ["--ntasks=2"]` 申请两个任务。申请 GPU 数量本身不会修改硬编码的
`mpirun -np 1`；`--map-by` 等绑定选项仍需按平台设置。

`labeling.max_concurrent` 在恢复后作用于当前标注任务组：提高上限可继续补交任务；
降低上限不会取消已有作业，而是等在途任务降到上限以下再补交。
`labeling.structures_per_job` 只影响后续新建的标注任务组，不重新拆分当前任务。
`execution.poll_interval` 和通知配置在主流程恢复后生效；日志和变更记录中的飞书密钥及
webhook 会隐藏。

精度阈值可在下一次精度评估前、控制器停止时修改。已有计划首次开启收敛时会追加最终训练预留代。采样代已经决定进入最终训练后，系统会拒绝使该决定失效的更改，例如提高连续达标代数或收紧误差上限。需要按新要求重新采样时，可用已合并的训练集准备新流程。对不支持的变更，恢复命令会指出具体字段并拒绝整批编辑。
增加代数预算仍使用 `workflow extend`。模型、标签、输入模板和已完成结果继续严格检查哈希。

配置版本快照保存在 `.neptrain/configurations/`，manifest 保留已接受修改的历史。
旧 workflow 首次使用新版时，应在原配置尚未改动时执行 `stop --keep-jobs`，以保存比较基准。
如果旧流程已经修改且没有基准，需先恢复原配置再执行上述步骤；不会通过重写哈希把未知修改
直接当作有效配置。新建流程在 prepare 时自动保存基准。此功能不要求重建已有结果或升级流程协议。

每代目录直接对应用户关心的阶段：

```text
generations/0001/
├── train/
├── explore/
├── select/
├── label/
├── evaluate/
└── update/
```

旧 `active_learning_v3` workflow 保留 `validate/`，`adaptive_v2` workflow 仍使用原来的 `evaluate/diagnose/dataset` 目录；这些目录不会
自动迁移。一个 generation 内只使用其 ledger 已记录的那套 stage sequence。

训练模型、loss 和 stdout/stderr 等关键产物会发布到对应阶段目录；`calculation` 软链指向真实执行目录，便于直接排查。各阶段自动出图：

`train/training-convergence.png`：训练 loss 曲线。`train/training-parity-train.png`：训练集参考值与预测值的对角线图；训练器提供 test 输出时另有 `training-parity-test.png`。读取训练器的 `energy/force/virial/mforce_{train,test}.out`，不额外运行预测。TorchNEP 原生输出对应最后一个 epoch，图标题和报告会明确标注；它不一定是流程启用的 best 模型。

`evaluate/acquisition-parity.png`：本代采样模型对新标注结构的预测与参考值对比，这些结构尚未加入该模型的训练集。直接复用 evaluate 的预测结果。对角线图按可用数据展示 Energy、Force、Virial 和 magnetic force，包含理想对角线、RMSE 与绝对误差分布；能量和 virial 使用每原子单位。大数组只对显示点做确定性抽样，RMSE 仍使用全部有限数据。

`select/selection-pca.png`：蓝色表示排除训练集重叠、去重后的候选结构，橙色叠加本轮选中结构。使用筛选时已有的结构描述符，在同一个 PCA 基底中投影到 PC1/PC2，坐标轴标注解释方差。超过 20,000 个候选时，均匀抽样拟合 PCA 和绘制蓝色背景，全部选中结构仍会显示；报告保留全部候选的坐标和结构 ID。PCA 只用于显示，不改变 FPS 距离、筛选结果或收敛判断。独立 `neptrain select` 同样生成 `<输出文件去掉扩展名>.selection-pca.png`，背景为该命令过滤、去重后的候选池。

配置可选辅助测试集时，train 另有 `evaluation-parity.png`；配置参考阈值时还有 `evaluation-metrics.png`。这些辅助诊断不影响收敛，也不要求 test 必须存在。每张图都有对应 JSON 报告，记录来源、模型哈希（可用时）、点数和统计量；没有有效绘图数据时只输出注明原因的报告。

内部 job 也只保留一层输入和一层输出。job 名称已经包含代数、阶段、route、
attempt 和任务指纹，因此输出目录不再重复这些信息：

```text
.neptrain/jobs/g0001-md-default-.../
├── input/
├── output/
│   ├── log.lammps
│   ├── trajectory.xyz
│   ├── candidates.xyz
│   └── md-attempts.json
├── task.json
├── execution.json
└── result.json
```

训练的 `nep.txt`、`loss.out`、checkpoint 和训练日志同样直接位于该 job 的
`output/`。默认的单结构 VASP/ABACUS job 也把输入、原生输出、后端日志和
`selected-labels.xyz` 直接放在 `output/`；只有发生真实重试时才出现
`retry-0002/`。每代 `label/` 直接发布 `000001-Ce8Fe16` 等软链及最终合并文件，
不再增加 `teacher/`、`attempt-0001/` 或 `calculations/` 层。`input/` 也只携带当前阶段真正消费的文件：训练任务不再
复制 MD route，MD 和标注任务不再复制初始训练集及 validation 数据。

远端 task 使用内容寻址协议：本地先在临时目录完整生成 `task.json` 和全部输入，
校验 manifest 后打包；远端在独占 lock 下解包、复核 hash，再用一次 rename
发布，worker 不会看到半上传 bundle。结果先写到临时 `output`，完成后原子切换并
发布绑定 task id/spec hash 的 `result.json`；收集端只接受属于当前 workflow
instance 的完整结果。旧 workflow 目录删除后重新创建会得到新的随机
`instance_id`，即使配置相同也不能复用旧远端结果。

## 状态权威与目录恢复

- `.neptrain/manifest.json` 只固定 prepare 输入、计划和 workflow instance。
- `.neptrain/ledger.json` 是已提交科学阶段的唯一权威和 commit point。
- `.neptrain/controller.json` 只保存 attempt、current execution、job handle、
  取消与恢复 intent。
- job 内 `task.json` 是不可变输入；`execution.json` 是运行观察；
  `result.json` 是通过收集校验前的候选结果。
- `results/accepted/` 保存不可变发布；`results/current`、根部结果链接和
  `generations/*/calculation` 是相对链接投影，可由权威记录重建。

因此，删除可见链接不会丢失科学状态，`resume` 可修复。删除一个有 hash 冗余副本
的 stage artifact 时，resume 只会复制完全相同的已验证内容；找不到一致副本、
ledger 缺失、publication 唯一副本损坏或 artifact 路径逃出 workflow 时，状态保持
`damaged`，不会自动回退成 prepared 或启动下游阶段。要彻底重跑请创建新目录，
不要删除 `.neptrain` 或手工编辑 JSON 来“重置”。

## 新手检查清单

`workflow init` 生成的是待填写的项目。先补齐训练集、训练输入、route 结构、标注资源和环境，再运行 `doctor --project project.yaml`。重复 init 会提示已有文件；不要为继续使用项目而加 `--force`，该选项会覆盖生成的配置、模板、资源清单和环境脚本。

`doctor` 将独立问题汇总为 `FAIL`（必须修复）、`WARN`（提示）和 `OK`。缺少 test 或未启用自动收敛只提示。初始种子尚未标注时，先按对应案例完成独立标注，再检查整个项目。环境检查成功不代表 DFT、训练或 MD 已实际通过。

新项目统一使用 `active_learning_v4`，不再因为缺少 `workflow.convergence` 而切到旧流程。未设置阈值时，状态明确提示`Convergence checks are disabled`（未启用收敛检查）。已有工作目录继续使用其保存的阶段协议，不能通过删除或编辑内部记录迁移。

## 命令输出与恢复

`workflow run/resume/restart/stop/extend` 默认输出可读摘要；自动化脚本请显式加 `--json`，保持一个完整 JSON 文档。`status` 完成时列出实际存在的模型和训练集路径；尚未收敛时显示的是当前结果，不应视为验收通过。

`workflow extend workflow 15` 将采样总预算设为 15。原预算为 12 时新增 3 代；最终训练预留代单独计算。先停止控制器，要保留排队或运行的任务时使用 `workflow stop workflow --keep-jobs`。扩代 JSON 的 `previous_model_generations`、`total_model_generations` 和 `added_generations` 来自本次提交的预算变更，`config_changes` 包含同时接纳的其他修改。

失败时先查看状态页指出的日志和任务目录。环境故障修复后可用 `resume`；停滞时用阶段重启预览核对保留和重算范围。生产覆盖耗尽时，核对覆盖缺口与收敛阈值。需要改变已固定的初始结构或温度路径时，用新的输出目录准备流程并保留原目录的科学记录。
