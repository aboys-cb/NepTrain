<div align="center">
<a href="README.md">English</a> | <strong>简体中文</strong>
</div>

# NepTrain

NepTrain 是 NEP 模型生命周期的统一命令行工具。它既能独立运行训练、MD、结构
标注和采样，也能把同一套步骤组合成可恢复的主动学习 workflow。

```text
train → explore → select → label → evaluate → update
```

手动命令和自动 workflow 使用相同的训练、MD、Label Adapter 和执行 target；
workflow 只负责计划、状态推进和验收，不复制科学计算逻辑。Label Adapter 可以
是 VASP、ABACUS，也可以是已经微调并用于替代 DFT 的等变 Teacher 模型。

CLI 输出、帮助、通知及自动生成的项目和报告文案统一使用英文；README 和文档
保留中英文。用户填写的名称、路径和外部程序原始消息保持原样。

第一次使用可直接选择完整教程：

- [VASP + Slurm workflow](examples/workflow-vasp-slurm/README.md)
- [VASP DeltaSpin workflow](examples/workflow-vasp-deltaspin/README.md)
- [全部案例与覆盖范围](examples/README.md)，包括 LAMMPS 替代配置
- [ABACUS + Slurm workflow](examples/workflow-abacus-slurm/README.md)
- [DeepMD / DPA 蒸馏](examples/distillation-deepmd/README.md)
- [MACE 蒸馏](examples/distillation-mace/README.md)
- [TACE 蒸馏](examples/distillation-tace/README.md)

这些教程都从环境检查和独立标注开始，再进入一代采样流程，并说明跑完看
哪些日志、标签、provenance 和 PNG 图。

## 安装

```bash
pip install NepTrain
```

本仓库的 README、文档和案例对应当前源码。运行仓库案例时，请在仓库根目录
安装同一份源码；Controller 与计算节点也应使用相同版本：

```bash
python -m pip install -e .
# 需要 TorchNEP 时，在已安装合适 PyTorch 的环境中使用：
python -m pip install -e '.[torchnep]'
```

`pip install NepTrain` 安装的是发布版，可能尚未包含本仓库最新功能。

TorchNEP 训练需要安装与机器 CUDA 匹配的 PyTorch：

```bash
pip install torch
pip install 'NepTrain[torchnep]'
```

MACE Teacher 蒸馏标注需要安装：

```bash
pip install 'NepTrain[mace]'
```

DeepMD / DPA Teacher 蒸馏标注需要安装：

```bash
pip install 'NepTrain[deepmd]'
```

TACE Teacher 蒸馏需要从官方源码安装 TACE。本教程固定到已核对的接口版本：

```bash
pip install \
  'TACE @ git+https://github.com/xvzemin/tace.git@4b977dcc13ee87d8ba6cceba3ffb7abe43c087c8'
```

CUDA 12 环境可选安装 cuEquivariance 加速依赖：

```bash
pip install \
  'TACE[cueq12] @ git+https://github.com/xvzemin/tace.git@4b977dcc13ee87d8ba6cceba3ffb7abe43c087c8'
export TACE_USE_CUE=1
```

该加速配置面向 Ampere 或更新的 GPU；V100 不启用 `TACE_USE_CUE`，避免
`cudaErrorNoKernelImageForDevice`。

不提供 `--nep`、需要用 SOAP 做手动采样时安装：

```bash
pip install 'NepTrain[soap]'
```

GPUMD、LAMMPS、VASP 和 ABACUS 由用户或计算平台提供。使用 NEPAdapters LAMMPS plugin
时设置：

```bash
export LAMMPS_PLUGIN_PATH=/path/to/nepadapters/lib
```

NepTrain 只接受 `schema_version: 8`。旧版命令参数和旧配置不再兼容，
也不会被静默迁移。当前训练入口仍是 `neptrain train`；旧的顶层 `vasp/gpumd/nep`
命令分别由 `label/md/train` 统一入口替代。

## XYZ 数据与 virial 顺序

NepTrain 的 XYZ 数据集统一使用 GPUMD 行序，九个胞 virial 分量的单位为 eV/cell。
注释行写作 `virial="xx xy xz yx yy yz zx zy zz"`。`neptrain label` 导出的 XYZ 可以直接
拷贝为 GPUMD 的 `train.xyz`。用 ASE 导出的列序 virial 须先转换成行序再作为 NepTrain 输入。
在 Python 中可用 `NepTrain.core.xyz.read_atoms` 查看 3×3 张量。

## 独立运行一个步骤

`neptrain md structures.xyz --project project.yaml --route heating --maturity long_stable`
沿用该路线的温度、步数、模板和执行目标。路线唯一时可省略 `--route`。
`neptrain train train.xyz --project project.yaml` 沿用项目训练配置。
两条命令都可用 `--target` 或显式科学参数覆盖本次运行。

### 训练

```bash
neptrain train train.xyz \
  --backend torchnep \
  --config nep.in \
  --device cuda \
  -o nep.txt
```

训练后立即通过 NEPAdapters 检查模型格式和 spin 能力。TorchNEP 的最佳模型统一发布
为 `nep.txt`。

### 批量 MD

```bash
neptrain md structures/ \
  --backend lammps \
  --model nep.txt \
  --temperature 300 500 700 \
  --pressure 0 \
  --steps 100000 \
  --max-concurrent 12 \
  -o trajectories.xyz
```

输入会按“结构 × 温度”展开成独立任务。使用 Slurm target 时，它们会成为一个带并发
上限的 job array，而不是在登录终端串行运行。

将 `--backend` 改为 `gpumd` 即可使用 GPUMD。无模板时 NepTrain 会生成
NVE/NVT/NPT 输入；`--seed` 控制初速度随机种子，`--pressure` 的 GPUMD 单位为
GPa。提供 `run.in` 模板时，只替换 `{{ model_file }}`、`{{ temperature }}`、
`{{ pressure }}`、`{{ steps }}`、`{{ seed }}` 等显式占位符；系综、固定值和多阶段
命令由模板决定，不再按参数位置覆盖。模板需显式设置 `time_step`，并使用
`dump_xyz {{ dump_interval }} {{ trajectory_file }} force` 将带原子力的轨迹写入
`dump.xyz`。若使用旧模板，请迁移 `dump_exyz` 命令，并将需要随任务变化的常量
改成占位符。参见 [GPUMD 模板说明](docs/source/command/workflow.md)。
GPUMD 和 LAMMPS 的轨迹都会生成同一格式的健康报告，失败任务可保留稳定段和炸前帧。
GPUMD 磁性采样使用 `--backend gpumd --spin --template run.in`，积分器由模板选择。
输入结构提供 `spin:R:3`，模板用 `dump_xyz` 输出 `spin`。参见 [TSPIN 示例](docs/source/command/manual.md)。

### 手动采样

```bash
neptrain select trajectories.xyz \
  --base train.xyz \
  --nep nep.txt \
  --descriptor-reduction elementwise_mean_std \
  --max-selected 64 \
  --min-novelty 0.01 \
  --out selected.xyz \
  --report selected.selection.json
```

手动命令和 workflow 共用按元素集合分组、按来源条件平衡的 FPS 策略。
`--base` 作为已有训练集 warm start；精确重复结构和描述符重复点不会为填满上限而
再次入选。`global_mean` 保留原来的全原子平均；推荐多元素体系使用
`elementwise_mean_std`，分别保留每种元素的描述符均值和标准差，避免不同元素在
结构平均时相互中和。提供 `--nep` 时使用 NEP 描述符，否则使用 SOAP。JSON 报告记录结构
身份版本、描述符来源、入选 ID、novelty 和各分组统计。


### 批量标注

```bash
neptrain label selected.xyz \
  --backend vasp \
  --input-file INCAR \
  --resources /shared/potpaw_PBE \
  --potcar-manifest vasp-resources.json \
  --structures-per-job 1 \
  --max-concurrent 20 \
  -o labeled.xyz
```

所有 shard 校验通过后，才按原输入顺序发布最终 `labeled.xyz`。新任务要替换已有输出时显式加
`--force`。新任务发布后，查询旧任务会保留新结果。当前归属任务的输出缺失时，可从已验证的 shard 重建。

VASP 必须同时提供 `--potcar-manifest`，其中逐元素固定相对 `POTCAR` 路径、
SHA256、精确 `TITEL`、势函数族和发行版本。ABACUS 使用
`--resource-manifest` 固定 UPF 和可选 orbital。NepTrain 在本地准备阶段校验
元素覆盖、文件身份和 hash；远端资源不上传，由 `doctor` 在目标机预检，worker
启动 DFT 前再次校验。资源不匹配时不会启动 VASP/ABACUS。
VASP manifest 的路径必须是 `Fe/POTCAR` 或 `Fe_pv/POTCAR` 这一层形式；
NepTrain 会把该路径反向写入 ASE `setups`，保证“校验的 POTCAR”就是实际拼接
进计算的 POTCAR。

预训练或微调后的等变模型使用 `model` Adapter。NepTrain 的内部
`model-worker mace` 适配器读取本地 MACE checkpoint，输出具有
energy、forces、virial 的 extxyz：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model mace-small.model \
  --model-name mace-mp-0-small \
  --runner 'neptrain model-worker mace' \
  --device cuda \
  --structures-per-job 64 \
  -o labeled.xyz
```

NepTrain 会记录 Teacher 模型 SHA256 和运行配置，并在发布前校验结构身份、顺序和
标签完整性。MACE runner 按 ASE 约定写入
`virial = -stress × volume`。它不生成 `mforce`，因此只接受普通非 spin
结构；任何 spin Teacher runner 都必须真实输出 `mforce`，NepTrain 不会自动补零。
可直接运行的模型下载和候选结构见
[`examples/distillation-mace`](examples/distillation-mace/README.md)。

DeepMD 使用一个统一 runner 覆盖 DPA-3、DPA-4 和其它 DeepMD 模型。多任务
DPA-3 模型可把 head 写在 runner 字符串中：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model DPA-3.2-5M.pt \
  --model-name dpa-3.2-5m-omol25 \
  --runner 'neptrain model-worker deepmd --head OMol25' \
  --device cuda \
  -o labeled.xyz
```

DPA-4 使用同一个适配器和本地 `.pt2` 文件，不增加 workflow backend。当前
DPA-4 需要支持相应模型格式的 DeePMD-kit 3.2 或更新版本；完整下载、标注、Student 冒烟训练和版本边界见
[`examples/distillation-deepmd`](examples/distillation-deepmd/README.md)。

TACE 复用官方 `tace-eval` 批量推理。它先写临时预测 extxyz，NepTrain 再把
`TACE_energy`、`TACE_forces` 和 stress/virial 字段校验并归一化后发布：

```bash
neptrain label candidates.xyz \
  --backend model \
  --model TACE-OAM-7M.pt \
  --model-name TACE-OAM-7M \
  --runner 'neptrain model-worker tace --fidelity-index 0' \
  --device cuda \
  -o labeled.xyz
```

只有真实输出非共线磁力的 TACE checkpoint 才能标注 spin 数据；NepTrain 会将
`noncollinear_magnetic_forces` 映射为 `mforce`，缺失时直接失败。固定模型下载、
独立标注和完整 workflow 见
[`examples/distillation-tace`](examples/distillation-tace/README.md)。

`model-worker` 是 workflow/手动 `label` 调用的内部协议，不作为第二套用户命令；
用户入口始终是 `neptrain label`。


### Slurm target

手动命令不要求项目文件；只有复用 Slurm 或远端环境时才需要 `--project` 和
`--target`：

```bash
neptrain label selected.xyz \
  --backend vasp \
  --project project.yaml \
  --target label \
  --structures-per-job 1 \
  --max-concurrent 20 \
  -o labeled.xyz
```

提供 `--project` 后，未在命令行覆盖的 backend、输入模板、温度、压强、步数和
运行参数会直接读取 schema-v8 项目；命令行只需要写本次确实要改的值。

本地 `process` target 前台执行。Slurm target 提交后立即返回：

```bash
neptrain task status runs/label-...
neptrain task logs runs/label-...
neptrain task wait runs/label-...
neptrain task retry runs/label-...
neptrain task cancel runs/label-...
```

加 `--wait` 可以在提交后等待并自动收集结果。
同一平台的共享文件系统会由最后完成的 array task 自动发布结果；跨平台 target
需要运行 `task status` 或 `task wait` 将远端结果同步回来。

这些命令的边界是：

- `status`：进行一次有超时的 scheduler/SSH 查询，并同步已经原子发布的结果；
  不持续等待。
- `wait`：重复执行 `status`，直到 `complete`、`failed`、`cancelled` 或
  `damaged`。
- `cancel`：请求取消当前 Slurm job；已校验完成的 shard 保留。
- `retry`：创建新 attempt，只提交失败、取消、缺失或损坏的 shard。
- `logs`：同步并列出 scheduler 日志，不改变科学结果。

普通进度和诊断只写 stderr。`--json` 的 stdout 只包含一个 JSON 对象；手动状态
协议为 `neptrain.manual-status.v1`，可稳定读取 `state`、`jobs`、`errors` 和
`next_action`。

## 自动 workflow

标注中断后用 `neptrain workflow restart workflow --from label --tasks failed --dry-run` 预览。
去掉 `--dry-run` 后复用输入匹配的成功分片，重跑其余分片。`--tasks all` 可重算整组。
Layout v5 将被回退的阶段、后续代和旧 ledger 存入 `.neptrain/history/restart-*/`。

创建一个严格的 schema-v8 项目：

```bash
neptrain workflow init \
  --profile slurm \
  --ensemble npt \
  --dft-backend vasp \
  --directory fe-project
cd fe-project
```

补齐必需的 `train.xyz`、`nep.in`、`structures/`、标注输入、资源清单和环境脚本，
然后检查：

```bash
neptrain doctor --project project.yaml
```

`training.test_path` 与 `evaluation.validation_path` 可省略、为空或不存在，不阻塞主流程。
新项目统一使用新版流程；未配置 `workflow.convergence` 时不自动判断精度收敛。生成的 YAML 末尾有带单位的配置示例。
`doctor` 会汇总必须修复的输入/环境问题和可选提示，修复后再准备。

先准备而不提交：

```bash
neptrain workflow run project.yaml --prepare-only
```

输出会列出首轮各 route 的 MD 轨迹数、温度、步数和执行 target，以及每代标注预算和收敛开关。确认后运行：

```bash
neptrain workflow run workflow
```

也可以跳过单独准备，直接执行
`neptrain workflow run project.yaml` 完成创建并启动。

输出目录默认使用 `workflow.id`，也可用 `--output` 覆盖。Controller 默认脱离终端，
不占计算节点，也不依赖 Slurm `afterok`。

状态为 `stalled` 时，先排查故障。编辑运行目录的 `project.yaml` 后，使用阶段重启预览核对配置、文件，以及保留、待收集和需重提的任务。默认选择最近已开始的代次，`--generation N` 可额外核对代数。集群无法确认旧作业退出时，`--force` 可放弃该 attempt；旧作业仍可能占用资源。详见[恢复指南](docs/source/command/workflow.md)。

日常控制：

```bash
neptrain workflow status workflow
neptrain workflow status workflow --jobs
neptrain workflow status workflow --jobs --json
neptrain workflow resume workflow
neptrain workflow restart workflow --from label --dry-run
neptrain workflow stop workflow
neptrain workflow extend workflow 15
```

加 `--jobs` 最多展示 12 条任务明细，大批任务优先展示失败和待收集项。用 `--jobs --json` 查看全部明细，用 `--json` 查看完整故障原因。
`extend workflow 15` 把采样总预算设为 15，并返回本次实际增量及同时接纳的配置变更。
批处理脚本可给 `run`、`resume` 或 `restart` 加 `--foreground` 等待控制器退出，也可用
`--poll-interval SECONDS` 指定本次轮询间隔（至少 0.2 秒）。

`stop` 默认同时停止 workflow Controller，并取消当前排队或运行的计算任务。取消记录
会写入 workflow 历史；以后恢复时会为该阶段创建新的可追踪 attempt。
如果只想暂时停止 Controller、保留当前任务继续计算：

```bash
neptrain workflow stop workflow --keep-jobs
```

要调整运行中 workflow 的 `workflow.convergence` 评估阈值，可在本代精度评估任务
创建前用 `stop --keep-jobs` 暂停 Controller，编辑运行目录的 `project.yaml`，
再用 `status` 预览、`resume` 接纳。当前 DFT 作业继续运行；旧精度记录保留，
新阈值只用于后续评估。放宽标准时旧的通过记录仍有效，不会重置温度递进或
连续达标计数；旧失败也不会被追溯改判。

独立手动任务使用 `neptrain task cancel` 明确取消。

`workflow run` 同时接受项目 YAML 和已准备的 workflow 目录。第一次启动
`--prepare-only` 的目录优先使用 `workflow run`；`workflow resume` 用于恢复
暂停、失败或中断过的流程。

飞书通知可在 `project.yaml` 中配置：

```yaml
notifications:
  feishu:
    webhook: https://open.feishu.cn/open-apis/bot/v2/hook/REPLACE
    secret: REPLACE
    timeout_seconds: 5
```

要在每代汇总卡片中附上本代 `05_evaluate/plots/evaluation-parity.png`，请在控制器账号的 `~/.config/neptrain/feishu.json` 中填写字符串字段 `app_id` 和 `app_secret`，目录权限设为 `700`，文件权限设为 `600`。通知模块仅在上传时读取凭据，Slurm 作业环境不会继承文件中的密钥。使用已启用机器人能力并获授权限 `im:resource` 的飞书自建应用上传图片，卡片仍发往现有群机器人 webhook。仅配置 webhook、当代没有图或上传失败时，发送文字摘要。

`neptrain doctor --project project.yaml --check-notifications` 会真实发送测试消息。正式通知覆盖成功启动和恢复、
主动暂停或停止、阶段重算、每代进度、故障和最终完成；正常恢复不会显示为停滞。
卡片标题区分常规进度、部分结果、失败和最终完成。正文突出新标签的训练前误差或待处理事项，底部保留工作目录和上海时间。持续查询故障在五分钟后提醒一次，恢复后再通知一次。
待发送消息落盘并在后台有限重试，通知失败不影响计算与收敛。`workflow status` 显示待发送、
重试中、历史投递失败及最近成功时间；中途启用通知不会重发所有历史代。
详见[通知说明](docs/source/command/workflow.md)。

## schema v8

自动采样只有 `sampling.routes` 一个权威位置。每条 route 显式绑定结构、MD
模板和温度路径。默认压强、递进策略、轨迹帧策略和 FPS 上限无需重复填写：

```yaml
schema_version: 8

training:
  backend: torchnep
  initial_path: ./train.xyz
  config_path: ./nep.in
  device: cuda

md:
  backend: lammps
  inference_backend: auto
  spin: false

sampling:
  routes:
    - id: default
      structures: [./structures]
      template_path: ./lammps.in
      conditions:
        temperature_path: [300, 500, 700]

labeling:
  backend: vasp
  input_path: ./INCAR
  resource_path: /shared/potpaw_PBE
  potcar_manifest_path: ./vasp-resources.json
  kpoint_mode: auto

evaluation:
  validation_path: ./validation.xyz
  inference_backend: auto
  max_rmse:
    energy_rmse: 0.05
    force_rmse: 0.20

workflow:
  id: fe-workflow
  max_model_generations: 12
  seed: 20260721

execution:
  stage_targets:
    training: v100
    sampling: cpu
    labeling: label
    analysis: cpu
  targets:
    v100:
      executor: slurm
      partition: 16V100
      qos: flood-1o2gpu
      time: 24:00:00
      gpus_per_node: 1
      setup_script: ./env-training.sh
    cpu:
      executor: slurm
      partition: DSPRHBM
      qos: rush-cpu
      time: 04:00:00
      cpus_per_task: 4
      setup_script: ./env-cpu.sh
    label:
      executor: slurm
      partition: compute
      time: 24:00:00
      cpus_per_task: 32
      setup_script: ./env-label.sh
      environment:
        NEPTRAIN_VASP_COMMAND: srun vasp_std
```

`md` 只选择 MD Adapter 和推理后端。结构、MD 模板、温度、压强和递进步数
都由 `sampling.routes` 管理。
轨迹健康检查和 FPS 批量上限统一放在 `sampling`。`timestep`、`tdamp`、`pdamp`、
`spin_alpha` 和 dump 频率直接写在用户的 MD 模板中。

`labeling.kpoint_mode: auto` 优先保留 INCAR 中的 `KSPACING`/`KGAMMA`
或 ABACUS INPUT 中的 `kspacing`；生成的默认输入已给出可直接修改的
`0.2`。只有显式选择 `kspacing` 或 `kpoints` 模式时，NepTrain 才接管
k 点设置。

远程 SSH labeling target 必须设置该目标机自己的绝对
`labeling_resource_path`；本地 `labeling.resource_path` 不会被假定为远端同一路径。
大型资源库不进入 task archive，只有小型内容寻址 manifest 会进入任务身份。

`temperature_path` 是严格有序的温度探路路径，只有前一个温度通过才解锁下一个。
默认全部温度都会继续跑 short、long 和 production。显式设置
`production_temperatures` 后，其余温度只做便宜的 smoke 探路。某温度完成配置的
production 时长和独立轨迹数后退出后续迭代；失败温度在下一代先重做 smoke，
不会让已完成的低温回退。轨迹健康且该温度没有剩余新颖样本时，即使没有新增标注也可递进。
所有通过健康检查
的 dump 帧都会参与全局 FPS；系统只会去除
训练集已有结构和完全重复结构，不会在描述符计算前按 stride 或数量上限抽帧。
`max_selected` 是一个采样轮最多送去 Label Adapter 的结构数，不要求每轮填满。
每个仍有新颖结构的温压条件先保留一个锚点，剩余名额按全局 novelty 分配，因此
已经学好的低温不会与新解锁的高温继续等额占用 DFT。

多元素体系可在 workflow 中启用按元素规约的结构描述符：

```yaml
sampling:
  selection:
    descriptor_reduction: elementwise_mean_std
    max_selected: 100
    novelty: auto
```

默认值 `global_mean` 保留旧行为。`elementwise_mean_std` 会在统一元素顺序下拼接
各元素的描述符均值和标准差；候选结构、完整 `train.xyz`、自动 novelty 阈值和 FPS
始终使用同一规约。

模型版本之间是硬边界：每轮候选只允许来自该轮激活模型，候选文件和 manifest
都会记录模型哈希。每个采样代先在进入该代的训练集上训练并启用模型，再运行 MD；
`evaluate` 用这个采样模型预测本轮新标签，`update` 随后合并数据供下一代训练。
即使本轮没有新增标签，进入下一采样代时仍会执行训练。模型更新不会清零已经完成的
smoke、short 或 long 采样证据；只有最终 production 认证重新绑定当前模型。
因此既不会把旧模型轨迹混入新候选池，也不会让每一代无意义地退回 smoke。

每个 replica 都会得到 NepTrain 派生的确定性 `{{ seed }}`；用户模板可把它同时
用于 `velocity create` 和 DynSpin thermostat，保证重复运行可复现但 replica
彼此独立。`novelty: auto` 会以当前完整 `train.xyz` 为参考，只用同元素训练结构
拟合描述符中心和尺度，再从留一最近邻距离估计保守覆盖阈值。候选结构只使用该尺度
变换，不参与阈值坐标系的拟合。一个温压条件在本档 MD 正常完成并通过健康与诊断
检查后晋级；剩余 novelty 是否落入阈值决定结构选择和 DFT 标注，不再阻止
健康轨迹进入下一档时长。若本轮没有结构超过阈值，workflow 会跳过空的 DFT
任务和新标签误差计算，记录覆盖证据；零标签本身不补充新的精度达标证据。
如果上一代确实通过了配置的精度检查，本代轨迹全部稳定完成、没有待标注帧、
新颖性耗尽且生产覆盖达标，就直接进入最终训练，不再为凑齐连续达标代数重复采样。
需要固定策略时，可同时配置
`selection_threshold` 和 `completion_threshold`。
采样覆盖完成后，通常还需要新增标注结构的训练前预测误差满足
`workflow.convergence`，有效标签数和连续达标代数达到要求，再完成最终训练，
才会报告 `complete`。上述零标签收尾会明确记录上一代精度证据和本代没有精度测量；
没有配置收敛条件或从未取得精度通过证据时，不能仅凭覆盖完成宣称精度收敛。
可选测试集只提供辅助误差，不参与上述判定。

`workflow.max_model_generations` 是采样代数预算，最终训练另行预留。生产温度、最长时长、replica、轨迹诊断和
新增结构精度满足要求后会进入最终训练；预算耗尽或连续无进展会分别报告
`budget_exhausted` 或 `stalled`，不会误报为 `complete`。

LAMMPS plugin 由 `execution.targets.*.setup_script` 加载，例如在
`env-cpu.sh` 中执行 `module load lammps/nep-release` 或设置
`LAMMPS_PLUGIN_PATH`；NepTrain 不接受 `plugin_path`，也不会重复执行
`plugin load`。

未知字段、拼写错误和旧字段会直接失败。CLI 覆盖值、输入快照、target、作业号和最终
生效配置都会进入运行记录。

外部程序默认从 `PATH` 查找：`nep`、`gpumd`、`lmp`、`vasp_std` 和 `abacus`。
平台命令不同时，在 target 的 `environment` 中设置
`NEPTRAIN_NEP_COMMAND`、`NEPTRAIN_GPUMD_COMMAND`、
`NEPTRAIN_LMP_COMMAND`、`NEPTRAIN_MPIEXEC`、`NEPTRAIN_VASP_COMMAND` 或
`NEPTRAIN_ABACUS_COMMAND`，不再读取用户目录下的隐式配置。自动 MD 的 MPI
rank 数和 VASP/ABACUS 的 CPU 数取当前任务的 `SLURM_CPUS_PER_TASK`；手动命令仍可用
`--mpi-ranks` 或 `--cpus` 显式指定。

如果第一性原理标注位于另一台 Slurm 超算：

```yaml
    remote-label:
      executor: slurm
      host: other-cluster
      work_root: ~/neptrain-runs
      command: /path/to/python -m NepTrain.cli.cli
      partition: compute
      cpus_per_task: 32
      labeling_resource_path: /shared/pseudopotentials/PBE
```

大型赝势库不会跨平台复制；远端路径必须通过 target 的
`labeling_resource_path` 明确给出。target 不能覆盖温度、DFT 精度或 validation 等
科学配置。

## Spin 数据契约

Spin 和磁力直接使用 extxyz：

```text
Properties=species:S:1:pos:R:3:spin:R:3:mforce:R:3
```

- `spin` 是完整磁矩向量，方向和模长都可演化。
- `mforce` 是参考磁力 `-dE/dspin`。
- Spin 结构必须得到 `mforce`，否则标注失败。
- VASP 允许 `ISPIN=1` 或共线 `ISPIN=2`，但两者都只发布普通
  energy/force/virial 标签；不会把共线磁计算伪装成 `spin/mforce` 数据。
- VASP 6 DeltaSpin 与 ABACUS DeltaSpin 支持全矢量约束并读取最终磁矩和 mforce。
  VASP 的初始化命令、INCAR 和输出要求见 [VASP DeltaSpin](docs/source/command/vasp-deltaspin.md)。

自旋 DFT 标注可在项目中设置 `labeling.constrained_elements: [Fe]`；逐原子 `spin_active` 掩码优先。详见[约束规则](docs/source/command/workflow.md)。
- LAMMPS DynSpin dump 根据 `compute property/atom` 定义解析，不写死
  `c_spin[n]` 的意义。

Spin MD 示例：

```bash
neptrain md spin.xyz \
  --backend lammps \
  --model nep.txt \
  --spin \
  --temperature 300 \
  --spin-temperature 500 \
  --steps 100000 \
  -o spin-trajectory.xyz
```

旧数据若使用 `spins`/`mforces` 等别名，不会在正常训练或合并时静默猜测。
显式迁移并保留原文件：

```bash
neptrain data migrate-spin legacy.xyz canonical.xyz --json
```

## Workflow 产物

```text
workflow/
├── project.yaml
├── inputs/
├── results/
├── generations/
├── logs/
└── .neptrain/
```

`results/` 只发布最新通过验收的 `nep.txt`、`train.xyz` 和指标。
`generations/` 保存每代科学证据，内部任务、锁、manifest 和 ledger 放在
`.neptrain/`。

状态权威只有一条链：

- `.neptrain/manifest.json`：prepare 时固定的 workflow 实例、输入和计划身份，
  不记录运行态。
- `.neptrain/ledger.json`：已提交科学阶段和代的唯一权威；写入它才算 commit。
- `.neptrain/controller.json`：当前执行 intent、job handle、attempt 和取消历史，
  不能覆盖 ledger 的科学事实。
- 每个 job 的 `task.json` 是不可变输入契约，`execution.json` 是运行观察，
  `result.json` 是待校验结果；只有通过内容、身份和 artifact 校验后才进入 ledger。
- `results/accepted/` 是不可变发布，`results/current` 和根部链接只是可重建投影。

删除可见结果链接后，`workflow resume` 可从 hash 一致的已提交副本修复；删除或
篡改 ledger、唯一的已提交 artifact 或不可变 publication 会得到 `damaged`，
且 resume 在启动任何新任务前 fail closed。不要把删除 `.neptrain` 当作“重置”；
需要重新开始时创建新的 workflow 目录，它会得到新的随机 instance id，不会复用
旧 task/result。

当前工作流把生成的图归档到对应阶段的 `plots/`。训练曲线横轴覆盖 `loss.out` 实际记录的步数或 epoch 范围。某个指标缺失时，其余有效指标仍使用这一行。

- `01_train/plots/`：`training-convergence.png` 和 `training-parity-train.png`；训练器提供 test 输出时另有 `training-parity-test.png`。TorchNEP 原生 parity 对应最后一个 epoch，图中明确标注，可能与流程启用的 best 模型不同。
- `05_evaluate/plots/`：`evaluation-parity.png`，对比采样模型预测与本轮新标签，包含对角线、RMSE 和误差分布。
- `03_select/plots/`：`selection-pca.png`，蓝色候选、橙色选中结构，共用 PC1/PC2 坐标。超过 20,000 个候选时抽样拟合和显示背景，仍展示全部选中结构。只用于显示，不改变筛选或收敛。

配置辅助验证集并得到预测时，`01_train/plots/evaluation-parity.png` 展示该验证集的对角线图。无有效绘图数据时只生成说明原因的 JSON 报告，不要求 test 必须存在。

开发阶段的确定性工作流 smoke：

```bash
neptrain smoke --profile ordinary --workflow
neptrain smoke --profile spin --workflow --force
neptrain smoke --profile recovery --workflow --force
```
