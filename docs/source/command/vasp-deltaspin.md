# VASP DeltaSpin

使用带 DeltaSpin 扩展的 VASP 6 `vasp_ncl`，将每个输入结构的 `spin:R:3` 作为目标磁矩，输出 energy、forces、virial、实际收敛磁矩 `spin` 和磁性力 `mforce`。普通 VASP 的 `ISPIN=2` 仍只产生普通能量/力标签。

## 创建流程

```bash
neptrain workflow init --profile slurm --spin --dft-backend vasp --directory fe-spin
cd fe-spin
```

命令生成自旋 LAMMPS 模板、DeltaSpin INCAR 和 POTCAR manifest 模板。准备带 `spin/mforce` 的训练集、NEP 训练输入和带 `spin` 的采样初态，再填写资源路径与 Slurm 分区。每个原子都需要三分量 `spin`，非磁性原子的零目标也要显式写出。

VASP 的默认程序由 INCAR 决定：`LDELTASPIN`、`LNONCOLLINEAR` 或 `LSORBIT` 任一为真时使用 `mpirun -n N vasp_ncl`，其余情况（包括共线 `ISPIN=2`）使用 `vasp_std`。`doctor` 与实际执行共用此规则，不根据 `md.spin` 推断。若集群使用其它启动方式，在 labeling target 的 `environment` 或 setup script 设置 `NEPTRAIN_VASP_COMMAND`，例如 `srun vasp_ncl`。DeltaSpin 计算需要支持 `LDELTASPIN` 的构建。

普通非共线或 SOC 自洽可以生成能量、原子力和 virial 标签，但不会生成 `spin/mforce`。其 `MAGMOM` 从 INCAR 的 3N 个数或结构的三分量初始磁矩读取；DeltaSpin 则统一用每帧 `spin` 作为初始猜测和约束目标。

```yaml
md:
  backend: lammps
  spin: true
labeling:
  backend: vasp
  input_path: ./INCAR
  resource_path: /path/to/potpaw_PBE
  potcar_manifest_path: ./vasp-resources.json
  kpoint_mode: auto
```

这是生成项目中的相关配置片段。POTCAR 的路径、TITEL、SHA256 和 family 仍按普通 VASP 流程校验。训练、MD 和标注节点需要使用包含本功能的同一版本 NepTrain。

## INCAR 怎么写

以下是内置完整模板。数值设置参考 Fe2 示例；混合参数、ENCUT、展宽和 k 点密度需要针对材料验证。模板默认保留 SOC，可按物理问题将 `LSORBIT` 改为 `.FALSE.`。

```{literalinclude} ../../../src/NepTrain/backends/labeling/vasp/INCAR.deltaspin
:language: text
```

`LDELTASPIN=.TRUE.` 开启约束，`LNONCOLLINEAR=.TRUE.` 开启三分量磁矩。标注保持固定结构，要求 `IBRION=-1`、`NSW=0`；当前接口使用 `SAXIS=0 0 1`，输入和输出的自旋坐标因此与结构笛卡尔坐标一致。

`M_DELTASPIN` 由每帧的 `spin` 自动生成；模板中已有的值也会被替换。约束位点可以用项目的 `labeling.constrained_elements` 或逐原子掩码指定。`DELTASPIN_COMPONENTS` 为 `1 1 1`；部分分量约束和非零 `DELTASPIN_CONSTRAINT_MODE` 会被拒绝。

推荐在项目中设置 `labeling.constrained_elements: [Fe]`，让任意原子数、任意排序的结构都只约束 Fe；Fe 的零目标也受约束，其他元素的非零感应磁矩可以自由自洽。逐原子数组 `spin_active:I:1` 的优先级更高：1 表示施加磁矩约束，0 表示不约束；它可以区分同种元素中的不同位点。两种设置都会覆盖 INCAR 的 `DELTASPIN_ATOMS`，并随 POSCAR 元素排序一起重排。两者都未设置时，保留 INCAR 中与该帧原子数匹配的二进制掩码；INCAR 也未提供时，严格非零的输入磁矩受约束，严格零磁矩不受约束。

例如 Bi₂Fe₂O₆ 中只约束 Fe、让 O/Bi 自洽响应：

```python
atoms.set_array("spin_active", np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0]))
```

实际写出的 `DELTASPIN_ATOMS` 为 `0 0 1 1 0 0 0 0 0 0`。DFT 输出保留实际使用的 `spin_active`，LAMMPS 轨迹也按原子 ID 继承输入掩码，因此再次标注时不会把感应磁矩误当成约束目标。已有逐原子掩码会覆盖项目默认值；若要改变旧结构的约束策略，需要相应修改或删除其 `spin_active`。

训练 XYZ 保留 `species、pos、spin、spin_active、mforce、forces`，不导出 `initial_magmoms、spin_projected`。`spin_active` 是约束元数据，不定义模型的自旋自由度。新版 c516 的 `spin` 统一取自最终 DeltaSpin 磁矩表，保留未约束 Bi/O 的感应磁矩。磁矩表的打印分辨率从 OUTCAR 实际字段读取（例如 10⁻¹⁰ 或 10⁻¹⁵ μB）。部分原子约束也可使用磁矩定义 0、1 或 2，且可设 `LORBIT=0`。旧版 OUTCAR 只列受约束原子时，定义 0 仍可使用 `LORBIT=11` 的 `magnetization (x/y/z)` 补齐，打印分辨率为 0.001 μB。实际分辨率记录在 `vasp-result.json`。

`mforce` 保留 VASP 最终约束乘子；未约束原子为程序输出的零乘子。标注 XYZ 以足够的有效位数写出 `spin` 和 `mforce`，重新读入时保留这两个字段的双精度数值。保存全原子磁矩不意味着独立 O 自旋扰动或其磁能曲率已得到验证。

`MAGMOM` 是初始猜测，流程统一将其设为每帧输入 `spin`，与 `M_DELTASPIN` 使用相同的目标磁矩；模板中已有的 `MAGMOM` 也会被覆盖。NepTrain 会随 POSCAR 一起重排这两个字段，输出再还原原子顺序。非共线计算写入 `ISPIN=1`，避免 ASE 自动生成共线设置。

`DELTASPIN_MOMENT_DEF` 支持 0（PROCAR 投影磁矩）、1（PAW-POU）、2（PAW onsite all-l）；输入自旋与训练数据必须采用同一磁矩定义，不应仅因字段形状相同就混合。模板使用 0，并设置 `LORBIT=11`。

`DELTASPIN_TOL=1E-6` 是磁矩分量误差容限，单位 μB；`EDIFF=1E-7` 是电子能量收敛阈值，单位 eV。`EDIFF_RHO=0` 关闭这个扩展的额外密度残差门槛。`DELTASPIN_ACTIVATION_RATIO=10` 保留参考示例设置；这些数值不是对所有材料的收敛保证。

## 先标注一个结构

从已有 POSCAR 构造 Fe2 的自旋输入，两个目标分别为 `(0.35, 0, 2.677)` 和 `(-0.35, 0, 2.677)` μB：

```python
import numpy as np
from ase.io import read, write
atoms = read("POSCAR")
assert atoms.get_chemical_symbols() == ["Fe", "Fe"]
atoms.set_array("spin", np.array([[0.35, 0, 2.677], [-0.35, 0, 2.677]]))
write("selected-spin.xyz", atoms, format="extxyz")
```

```bash
neptrain label selected-spin.xyz --backend vasp --project project.yaml --wait --output labeled-spin.xyz
```

运行前完成项目的资源和执行 target 配置。`label` 与 workflow 使用同一标注接口；单结构通过后再启动迭代。仅有普通 POSCAR 或 `MAGMOM` 不足以定义流程中的目标，必须提供规范的 `spin:R:3` 输入。

## 检查结果

OUTCAR 必须包含一次 `DeltaSpin final status`，其中 `SCF convergence` 和 `Moment constraint` 都为 `reached`，并满足报告的误差容限。新版磁矩表与磁力表都须覆盖所有原子，约束标记须与实际写出的 `DELTASPIN_ATOMS` 一致。缺失、非有限、分量约束不匹配或原子顺序错误均拒收，输入中残留的旧 `mforce` 不能代替新结果。

训练标签 `energy` 优先取 OUTCAR 最终能量汇总（`FREE ENERGIE OF THE ION-ELECTRON SYSTEM`）中的 `free  energy   TOTEN`，缺失或无有效数值时取 ASE 的 `free_energy`。ASE 的 σ→0 外推能量保存在每帧的 `info["energy_sigma0"]`。两项单位均为 eV/晶胞。

输出 `spin` 来自实际收敛磁矩表，单位 μB；`mforce` 来自 `Magnetic force (eV/uB)` 表，按 `spin_lambda` 原符号保存，对应 `L=E+lambda.(M-M_target)`。原子力由 ASE 读取。`vasp-result.json` 保存输入/输出哈希、磁矩定义、误差和单位。

DeltaSpin 优先从 OUTCAR 的 `Virial tensor (eV/cell)` 表读取并转置为位置方向在前的 virial，保留九个分量及原符号。标注文件按 GPUMD 行序 `xx xy xz yx yy yz zx zy zz` 写出。旧版 OUTCAR 缺少完整表时，沿用 ASE 应力换算。六分量应力只能还原对称张量。若完整表存在但数据有误，该结构标注失败。

```python
from NepTrain.core.xyz import read_atoms
frame = read_atoms("labeled-spin.xyz")
print(frame.arrays["spin"])
print(frame.arrays["mforce"])
print(frame.info["deltaspin_max_error"], frame.info["deltaspin_tolerance"])
```

接口面向输出 `ion elem cx cy cz Mx My Mz |M|` 和 `MFx MFy MFz` 表的 VASP 6 DeltaSpin；不读取旧 VASP65 的磁性力格式。不同版本或磁矩定义的数据混用前，需要独立核对符号、单位和导数一致性。

## 按元素配置 Hubbard U

VASP 批量标注建议在 project.yaml 中使用元素映射：

```yaml
labeling:
  backend: vasp
  constrained_elements: [Fe]
  hubbard:
    Fe: {L: 2, U: 4.0, J: 0.0}
    Bi: {L: -1, U: 0.0, J: 0.0}
    O:  {L: -1, U: 0.0, J: 0.0}
```

INCAR 保留 `LDAU=.TRUE.`、`LDAUTYPE=2`，删除 `LDAUL/LDAUU/LDAUJ`。
这里 U、J 的单位是 eV；目前支持 VASP Dudarev 形式（Ueff=U−J）。
每种实际出现的元素都必须显式列出；`L=-1,U=J=0` 表示不加 U。
参数绑定元素，不依赖原子数量、输入原子排序或元素块顺序。ASE 用实际
`symbol_count` 生成三个列表。ASE 当前仅输出三位小数；不满足该精度的
U/J 数值会被拒绝，避免静默舍入。

映射与 INCAR 数值列表同时存在会报错。缺失元素、错误元素名、非有限参数、
重复 INCAR 关键词及错误的输出输入对应关系会在 VASP 执行前拒绝。
手动 `neptrain label --project ...` 与 workflow 共用此路径；未配置映射的
旧输入继续保持原有列表语义，不能假定它已具备元素顺序保护。

每个 case 的 `vasp-result.json` 中，`input_binding` 记录元素顺序、计数、U 参数、
两个方向的原子排列和实际输入哈希。`vasp_to_original[i]` 是第 i 个 VASP 原子在
原输入中的下标；`original_to_vasp` 是其逆排列。两个下标均从 0 开始。
显式 `spin_active` 的优先级保持不变；不将任何材料的 Fe-only 假设写死到后端。

### 已有工作流迁移

先 `neptrain workflow stop RUN --keep-jobs`。只有尚未准备任何标注任务、
也没有标注阶段记录时，才允许添加或修改 `labeling.hubbard` 并指定新的
`labeling.input_path`。使用新的 INCAR 文件，保留旧文件及其哈希；不要原地
改写已经归档的输入。`workflow resume RUN` 会校验新配置并记录迁移，保留
原训练任务和产物。已有或已准备的标注任务会封闭该入口，此时需要新工作流。
