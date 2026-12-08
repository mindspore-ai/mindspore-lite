# FusedL2NormScale

## 1 功能说明

`FusedL2NormScale` 是逐行 L2 归一化 + 输出缩放的纯 Vector（AICore）融合算子，面向昇腾 Atlas 300I Duo（dav_m200）上大模型线性注意力中 q/k 的逐头归一化场景。图中该语义通常由 `Square -> ReduceSum -> Rsqrt -> Mul -> Mul`（外加 eps 的 `Add`）五到六个 kernel 表达，对输入输出做多遍 GM 往返；本算子将其折叠为单个 kernel：对 `x` 只读一遍、对 `y` 只写一遍，归约与归一化全程在 fp32 域完成，fp16 输入在核内精确提升。

### 1.1 算子语义

设输入 `x` 的最后一维为归约维 `D`，其前所有维展平为 `M` 行（`M = ∏ 前导维`），对第 `m` 行：

```text
s[m]   = sum_{d=0}^{D-1} x[m,d]^2
inv[m] = scale / sqrt(s[m] + eps)
y[m,d] = fp16( fp32(x[m,d]) * inv[m] )
```

- `eps`：float 属性，默认 `1e-6`，加在行平方和上再开方，避免全零行除零。
- `scale`：float 属性，默认 `1.0`，对整行归一化结果统一缩放；`scale = 1` 时输出即单位 L2 向量，典型线性注意力部署位点取 `scale = 1/sqrt(head_dim)`（`head_dim = 128`）。
- `y` 与 `x` 同形、逐元素一一对应；归约只沿最后一维进行，行与行之间互不影响。

### 1.2 实现要点

- **单 kernel、单遍读写**：把 `Square -> ReduceSum -> Rsqrt -> Mul -> Mul` 分解链折叠进一个 kernel，`x` 只读一遍、`y` 只写一遍，省去 4~5 次中间张量往返与 kernel 派发。
- **ND-only 注册**：归约轴取存储连续的最后一维；NZ 会把每一行打散到 16 行分形中、按行归约需要额外 gather，故全端口按 ND 注册，`x`/`y` 声明 `AutoContiguous`，非连续视图由框架物化后进入 kernel。
- **行分块 + 条带分核**：`M` 行按 `rowBlock` 行一块切分，连续块号区间按 `blockIdx * totalBlocks / coreNum` 整数划分给各核，行不相交，无跨核同步、无 atomics；各核负责的尾块按实际行数（`RowsOf`）处理。
- **整块连续搬运**：每块是扁平 `[rows, D]` 的连续切片，拷入与拷出各一条 `DataCopy`；`D % 64 == 0` 使每行基址为 128B 的整数倍，向量操作数偏移也满足 32B 对齐（dav_m200 无 `DataCopyPad`）。
- **双缓冲 + 四事件通道流水**：`x`/`y` 各两套 UB tile（ping-pong），MTE2 预取下一块、V 归一化当前块、MTE3 排空上一块三者重叠；`MTE2_V / V_MTE2 / V_MTE3 / MTE3_V` 四条事件通道按 1:1 配对、FIFO 消费。`y` tile 必须与 `x` tile 分离：下一块的 MTE2 拷入不受 V 侧 wait 约束，共用 tile 会在飞行中被覆盖。
- **批量 fp32 归约**：整块 `Cast`（`CAST_NONE`）到 fp32 后原位平方；`WholeReduceSum(mask=64, repeatTimes=rows, dstRepStride=1)` 一次调用即产出连续 `[rows]` 个“每行 64 列”的部分和，`D/64` 个列组再用普通 `Add` 累加（`D = 128` 时整块只需 2 条 reduce + 1 条 `Add`）。
- **批量归一化常数链 + 单次回读**：`Adds(eps) -> Sqrt -> Reciprocal -> Muls(scale)` 在整块 `[rows]` fp32 向量上批量完成（每块 4 条小指令），随后一次 `V_S` 事件把 `rows` 个标量回读到标量寄存器，全程没有逐行 barrier。
- **第二遍逐行 fp32 相乘 + 单次 fp16 落盘**：`x` 的 fp16 tile 保持完好，重新提升到 fp32 后按行与该行常数做 `Muls`，最后一次 `Cast` 写入独立的 `y` tile；整个算子只有输出这一次 fp16 舍入。
- **UB 预算**：每元素 12B（2×`x` fp16 + 2×`y` fp16 + 1×fp32 平方/归约 scratch），另有每块 2×64 个 fp32 的行常数 scratch；`rowBlock` 上限 64，`D = 128` 时单块约 96KB。
- **host tiling**：按平台上报的 UB 求最大 `rowBlock`（上限 64），`blockDim = min(ceil(M/rowBlock), aivNum)` 且至少为 1，`tilingKey = 0`，workspace = 0；kernel 以 `KERNEL_TYPE_AICORE` 统一 AICore 任务派发。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 | `[T, H, D]`（任意 rank ≥ 2 的 `[..., D]`） | `[token, head, head_dim]` | 最后一维为归约维。前导维由 tiling 展平为 `M` 行，`[T, H, D]` 与 `[T*H, D]` 等价。声明 `AutoContiguous`。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | `[T, H, D]`（与 x 同形） | `[token, head, head_dim]` | infershape 逐维镜像 `x`，kernel 不做任何 shape 改写；声明 `AutoContiguous`。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| eps | 可选 | float | 1e-6 | 加到行平方和后开方；缺省时 tiling 回退到该默认值。 |
| scale | 可选 | float | 1.0 | 归一化结果的统一缩放；缺省时回退到 1.0。 |

### 2.4 Tiling 数据结构

host 侧 `FusedL2NormScaleTilingData`（`op_host/fused_l2_norm_scale_tiling.h`）与 device 侧镜像结构体（`op_kernel/fused_l2_norm_scale_tiling_data.h`）必须**字节一致**：`#pragma pack(8)` + `alignas(8)`，共 32 字节；两侧均对结构体大小、对齐以及 `m`/`d`/`rowBlock`/`eps`/`scale` 的字段偏移做 `static_assert`，布局不可漂移。

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际启动的 block dim（AICore/AIV 核数，`min(ceil(M/rowBlock), aivNum)`） |
| m | uint32_t | 行数 = 除最后一维外所有维的乘积 |
| d | uint32_t | 归约维 `D`（64 的倍数） |
| rowBlock | uint32_t | 每个 UB 块的行数（1..64） |
| eps | float | 属性 eps 透传，加在行平方和上 |
| scale | float | 属性 scale 透传，乘在归一化结果上 |
| reserved0 | uint32_t | 保留字段，置 0（结构体 32B 布局占位） |
| reserved1 | uint32_t | 保留字段，置 0（结构体 32B 布局占位） |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | def 仅注册该 SoC 的 AICore 配置；纯 Vector 内核以统一 AICore 任务派发，不使用 Cube。 |
| 输入/输出数据类型 | `x`、`y` 均为 float16 | FP16-only 端口；平方、求和与归一化在核内提升到 fp32。 |
| 格式 | ND（全端口） | def 声明 `FORMAT_ND` 并打开 `DynamicFormatFlag`；`DynamicRankSupportFlag` 关闭，要求 rank 在编译期已知。 |
| 归约维 `D` | `D ≥ 64` 且 `D % 64 == 0` | 归约按 64 个 fp32 lane 一个 repeat 展开；同时保证行基址 128B 对齐（dav_m200 无 `DataCopyPad`）。典型部署位点 `D = 128`，`H ∈ {8, 16}`。 |
| 前导维 | 任意个，每个前导维 > 0；`M = ∏ 前导维` 不超过 `uint32_t` | 只要求 rank ≥ 2；`[T, H, D]` 与摊平的 `[T*H, D]` 等价。 |
| 形状 | 具体 shape（无未定维） | tiling 需要具体的行数与 `D`；静态 shape 直接可用。 |
| workspace | 0 | 中间量全部驻留 UB，`x` 直读、`y` 直写。 |

### 3.2 不支持的场景

- 非 float16 的输入/输出（bfloat16、float32、int8 等）。
- 非 ND 格式（FRACTAL_NZ 等分形格式）。
- rank = 0 或 1：没有“行”结构，infershape 与 tiling 均返回 `GRAPH_FAILED`。
- `D < 64` 或 `D % 64 != 0`：tiling 显式拒绝。
- 单个 UB tile 放不下：`rowBlock` 解算为 0 时 tiling 返回 `GRAPH_FAILED`。按 12B/元素的 UB 足迹，需满足 `12·D ≤ UB − 4608`（4096B 预留 + 512B 行常数 scratch）。
- 任一维 ≤ 0：空张量或含未定维（-1）的图档，tiling 要求各维为正。
- 前导维乘积或 `D` 超出 `uint32_t` 表示范围：tiling 字段为 uint32，溢出即拒绝。
- 训练/反向：仅推理前向。
- 依赖 device workspace 的形态：本算子 workspace 恒为 0。

### 3.3 数值约束与精度说明

- **fp32 域归约**：fp16 输入提升到 fp32 是精确的；平方、累加、eps 加法、开方、倒数与 `scale` 乘法全部在 fp32 完成。单元素 `|x|` 最大 65504 时平方为 `4.29e9`，`D = 128` 的行平方和不超过 `5.5e11`，远低于 fp32 上限 `3.4e38`，不会上溢。
- **归约顺序确定**：行内先由 `WholeReduceSum` 按 64 lane 做片内树形归约，再按列组 `0 .. D/64-1` 顺序 `Add`；顺序只由 `D` 决定，同一 shape 的结果逐位可复现。
- **归一化常数保持 fp32 的必要性**：若把 `inv` 降到 fp16 再做标量乘，`|x| ~ 1e4` 时 `inv ~ 1e-6` 落入 fp16 次正规数区间（最小正规数 `6.1e-5`，仅约 4 位有效尾数），相对误差可达百分之几；本算子常数全程 fp32，误差收敛到输出自身的 1 ULP。
- **输出只有一次舍入**：`y = fp16(fp32(x) · inv)`，`x` 的 fp16 值在 fp32 中精确表示，因此误差仅来自输出这一次 fp16 就近舍入；极小的结果向下溢出为 0 属正常舍入行为。
- **零行与 eps**：全零行 `s = 0`，`inv = scale / sqrt(eps)`；默认 `eps = 1e-6` 时为有限值，不产生除零。tiling 不校验 `eps` 的符号，负的 `eps` 且 `|eps| > s` 会让 `sqrt` 输入为负、输出 NaN，调用方需传非负 `eps`。
- **输出幅度上界**：对有限的 fp16 输入，行内元素满足 `|x[m,d]| / sqrt(s[m] + eps) ≤ 1`，故 `|y[m,d]| ≤ |scale|`，归一化本身不会产生 inf；仅当 `scale` 极大时输出才可能超出 fp16 表示范围。
- **与分解链的差异**：分解链在 fp16 域平方，单元素 `|x| > 256` 即上溢，行 RMS 较大时中间和也会上溢；本算子把这些量全部留在 fp32，输出仍只舍入一次。

## 4 参考资源

- **本仓库同族算子**：`fused_add_rms_norm_smooth_quant`（批量行归约 + 一次 `V_S` 回读 + 零块内 V barrier 的纪律）、`fused_gelu_tanh_nz`（`x`/`y` 双缓冲与四条事件通道的流水写法）。
- **CANN 算子开发**：Ascend C 算子开发指南（`DataCopy`、`Cast`、`WholeReduceSum`、`Adds`/`Muls`/`Sqrt`/`Reciprocal`、事件与 barrier 模型），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **CANN 内置算子语义**：逐行 L2 归一化在图中通常由 `Square`/`ReduceSum`/`Rsqrt`/`Muls` 组合表达；本算子在等价语义上融合输出 `scale` 与 `eps`，并把归约与归一化留在 fp32。
