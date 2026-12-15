# FusedSwiGlu

## 1 功能说明

`FusedSwiGlu` 是 FFN 末端的 SwiGLU 激活融合算子，面向昇腾 Atlas 300I Duo（dav_m200）上的 fp16 推理场景。算子把部署图中的 `Cast(gate fp16→fp32) + silu(fp32) + Cast(fp32→fp16) + Mul(up)` 四算子链融合为单个 kernel：gate/up 各读一次、y 写一次，GM 流量由链式的 26 B/元素降为 6 B/元素，且整条算术链只保留一次 fp16 输出舍入。

端口按 ND 单格式注册：`silu(gate) * up` 是纯逐元素映射，gate/up/y 在 ND 存储下都是稠密扁平缓冲，kernel 不需要行寻址；部署位点（ND 的 GEMM 输出 → 激活 → ND 的 GEMM 输入）之间不插入 TransData。

### 1.1 算子语义

给定 gate、up 两个 fp16 张量，前导维展平后记行数 `m`（前导维乘积）、尾维记 `n`（inter 维），算子逐元素输出 y：

```text
g[m,j]   = fp32(gate[m,j])            # fp16 → fp32，精确
e[m,j]   = exp(-g[m,j])               # fp32 Exp
d[m,j]   = 1 + e[m,j]                 # fp32
sig[m,j] = g[m,j] / d[m,j]            # fp32 Div；silu(g) = g · sigmoid(g) = g / (1 + exp(-g))
u[m,j]   = fp32(up[m,j])              # fp16 → fp32，精确
y[m,j]   = fp16(sig[m,j] * u[m,j])    # 唯一一次 fp16 舍入
```

等价写法：

```text
y = up * silu(gate) = up * (gate / (1 + exp(-gate)))
```

- `silu` 作用于 **gate 分支**，`up` 是另一乘数分支，与 CANN 内置 `SwiGlu` 的分支约定一致。
- gate、up 是两个独立输入端口，各自覆盖完整的 `[M..., N]`，算子内部不做张量内切分；若上游产出 `[M..., 2N]` 的拼接张量，需在图中先 `Split` 成两个分支再送入本算子。
- 输出 y 与 gate/up 同形，逐元素一一对应；gate/up/y 的扁平位置在 ND 存储下完全对齐（第 k 个元素与第 k 个元素相乘），不存在行/列重排。

### 1.2 实现要点

- **全 fp32 算术链 + 单次 fp16 舍入**：每个 chunk 依次发射 8 条 Vector 指令：`Cast(g32)` → `Muls(-1)` → `Exp(e32)` → `Adds(1)` → `Div(sig32)` → `Cast(u32)` → `Mul(act32)` → `Cast(y)`。除法走 fp32 `Div`，不使用快速倒数近似；中间量全部为 fp32，输出 Cast 是链上唯一的 fp16 舍入。
- **两块 fp32 scratch 复用**：A 承载 `g32 → sig32 → act32`（最终被输出 Cast 消费），B 承载 `-g32 → e32 → d32 → u32`（除法执行完 `d32` 即失效，B 直接复用为 `u32`），因此 fp32 scratch 只需 2 个缓冲。
- **扁平分块 + 静态分核**：tiling 把 storage 维乘积记为 `totalElems`，按 `chunkElems = min(totalElems, 8192)` 切成 `totalChunks = ceil(totalElems / chunkElems)` 个 chunk；kernel 按 `[blockIdx · totalChunks / coreNum, (blockIdx+1) · totalChunks / coreNum)` 静态切分 chunk 区间，区间互不相交、无需跨核同步；`blockDim = min(totalChunks, AIV 核数)`，保证每核至少 1 个 chunk；尾 chunk 按剩余元素数裁剪。
- **三路 ping-pong + 四事件通道**：gate、up、y 各两片 UB 缓冲，MTE2 预取 chunk i+1（两个分支）、V 计算 chunk i、MTE3 排空 chunk i 的 y 三线重叠；`MTE2_V / V_MTE3 / MTE3_V / V_MTE2` 四条事件通道各按 1:1 set/wait、跨轮 FIFO，收尾对最后两个 chunk 的未配对事件各补一次 wait，保持通道平衡。
- **零 V 内 barrier**：链上所有依赖都是同一 V pipe 的 RAW，dav_m200 的 V 流水线按发射序执行，因此不需要 `PipeBarrier<PIPE_V>`；同步全部经 MTE 事件通道完成。
- **输出使用独立缓冲**：输出不原地写回 gate/up 的 tile —— `WaitFlag<MTE3_V>` 只能序住 V pipe，下一轮 MTE2 拷入属于 MTE2 队列，V 侧任何 wait 都约束不到它；因此 y 有独立的 ping-pong 缓冲。
- **32 B 对齐纪律**：dav_m200 没有 `DataCopyPad`，chunk 长度与 GM 基址必须保持 32 B 对齐，即 16 个 fp16 元素；tiling 要求尾维 `N % 16 == 0`，由此 `totalElems % 16 == 0`，尾 chunk 与全部 `DataCopy` 长度、偏移均落在 32 B 粒度上。
- **片上预算**：UB 占用 20 B/元素（gate/up/y 三路双缓冲共 `3 × 2 × 2 B` 加 fp32 scratch `2 × 4 B`）；`chunkElems ≤ 8192` 对应 160 KB，低于该 SoC 的 192 KB UB 预算，tiling 还会按运行时平台上报的 UB 复核。
- **tiling 字段防御**：kernel 侧对非法 tiling 做钳制（`coreNum == 0` 取 1，`chunkElems` 为 0 或超上限时按 `min(totalElems, 8192)` 重算），`totalElems == 0` 直接返回，避免除零与块循环不推进。
- **任务形态**：纯 Vector kernel，以统一 AICore 任务下发（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE)`），无 Cube、无 device workspace、`tilingKey` 固定为 0（无多模板分支）。

## 2 参数说明

> “真实维度”为张量在 GM 中的实际存储形状；“逻辑维度”为算子语义上的轴含义。`M...` 为任意前导维（乘积记为 `m`），`N` 为尾维（inter 维）；`totalElems` 为 storage 维乘积。gate/up/y 全部为 `FORMAT_ND`，并声明 `AutoContiguous`。

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| gate | 必选 | float16 | `[M..., N]`，ND，`totalElems % 16 == 0` | `[token..., inter]` | silu 作用的门控分支。前导维任意（rank 1–8），tiling 只按 storage 展平元素数处理；`N ≥ 16` 且 `N % 16 == 0`。 |
| up | 必选 | float16 | 同 gate | `[token..., inter]` | 乘数分支，与 gate 同形。图契约要求两路 storage 元素数相同，由 tiling 校验；kernel 不做逐元素 shape 校验。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | 同 gate，ND | `[token..., inter]` | `up * silu(gate)`。infershape 逐维镜像 gate 的维度，`AutoContiguous`。 |

### 2.3 属性

本算子无属性：def 只注册 gate、up 两个必选输入与 y 一个必选输出，没有属性表项，也没有可选输入。

### 2.4 Tiling 数据结构

host 侧结构体 `FusedSwiGluTilingData` 定义在 [op_host/fused_swi_glu_tiling.h](op_host/fused_swi_glu_tiling.h)，device 侧镜像定义在 [op_kernel/fused_swi_glu_tiling_data.h](op_kernel/fused_swi_glu_tiling_data.h)，二者必须**字节一致**（两侧 `static_assert(sizeof == 32)` 锁定）。结构体位于命名空间 `fused_swi_glu_tiling`，`#pragma pack(push, 8)` + `alignas(8)`，共 32 B；注册点使用完全限定名，host 写入的字节流由 kernel 经 `GET_TILING_DATA` 原样读取，布局不可漂移。kernel 只消费 `totalElems`、`coreNum`、`chunkElems` 三个字段，`m`/`n` 仅用于契约与诊断。

| 字段 | 类型 | 含义 |
|------|------|------|
| totalElems | uint64_t | storage 维乘积（展平元素数）；64 位，逐维累乘时检查溢出。 |
| coreNum | uint32_t | 实际启动的 blockDim = `min(totalChunks, AIV 核数)`。 |
| chunkElems | uint32_t | 每个 UB chunk 的元素数 = `min(totalElems, 8192)`，16 的倍数。 |
| m | uint32_t | 逻辑行数 = `totalElems / n`（前导维乘积）。 |
| n | uint32_t | 逻辑尾维（inter 维），16 的倍数。 |
| reserved0 | uint32_t | 保留字段，恒为 0。 |
| reserved1 | uint32_t | 保留字段，恒为 0。 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | def 以该 SoC 的 CANN 平台名注册单一 AICore 配置；其它 SoC 未适配。 |
| 输入数据类型 | gate/up = float16 | def 以单值 `DT_FLOAT16` 声明。 |
| 输出数据类型 | y = float16 | infershape 固定 `DT_FLOAT16`，无其它输出类型分支。 |
| 输入/输出格式 | 全端口 `FORMAT_ND`（单格式注册） | CANN 8.5.0 的 opbuild 每个端口只接受单一格式（Format 列表会同时打断 aclnn autogen 与 kernel opbuild）；部署位点本为 ND，链路零 TransData。 |
| 尾维 N | `N ≥ 16` 且 `N % 16 == 0`，`N ≤ UINT32_MAX` | 16 个 fp16 = 32 B，保证任意前导维布局下整行扁平偏移 32 B 对齐；tiling 显式拒绝非法 N。 |
| storage 元素数 | `totalElems % 16 == 0`，乘积不溢出 uint64 | gate/up 的 storage 元素数必须相等；对齐由 `N % 16 == 0` 自动满足。 |
| 前导维 | rank 1–8，各维取值任意（乘积记为 m） | infershape 拒绝 rank 0 与 rank > 8；tiling 只看展平元素数，`DynamicRankSupportFlag(true)`。 |
| 逻辑行列 | `m = totalElems / N ≤ UINT32_MAX` | tiling 反解 m/n 并写入 tiling data；kernel 不读取 m/n。 |
| 动态 shape | 支持 | `DynamicCompileStaticFlag(true)`、`DynamicShapeSupportFlag(true)`、`DynamicFormatFlag(true)`、`DynamicRankSupportFlag(true)`、`NeedCheckSupportFlag(false)`、`softsync.flag = true`。 |
| 分核 | `blockDim = min(totalChunks, AIV 核数)`，且 ≥ 1 | 每核按 `blockIdx` 静态切分 chunk 区间，核间无同步、无原子操作。 |
| UB 预算 | `chunkElems × 20 B ≤ 平台 UB` | 上限 `8192 × 20 B = 160 KB`，低于该 SoC 的 192 KB UB；tiling 按运行时上报的 UB 复核，超预算即拒绝。 |
| workspace | 0 | 无 device workspace；gate/up 直接流式读入，y 直接写出。 |

### 3.2 不支持的场景

- **`N < 16` 或 `N % 16 != 0`**：tiling 显式拒绝（返回 `GRAPH_FAILED` 并输出错误日志）；dav_m200 无 `DataCopyPad`，32 B 对齐不可满足。
- **gate/up storage 元素数不同**：tiling 拒绝；本算子不做广播，也不做逐元素补齐。
- **`totalElems % 16 != 0`**：tiling 拒绝（chunk 长度与 GM 偏移无法保持 32 B 对齐）；`N % 16 == 0` 时该条件自动满足。
- **非法 storage 形状**：任一 storage 维 ≤ 0、rank 为 0、元素数乘积溢出 uint64，或反解出的 `m`/`n` 超过 uint32，均被 tiling 拒绝，不做截断。
- **rank 0 或 rank > 8**：infershape 拒绝（`gert::Shape` 为固定容量，动态 rank 也必须在 1–8 内）。
- **其它数据类型**：bfloat16、float32、int8 等端口类型不在支持范围；没有混合精度或类型提升路径。
- **非 ND 存储或非连续布局**：端口固定 `FORMAT_ND` 并声明 `AutoContiguous`；绕过该声明提供非连续张量（如带 stride 的视图）不被支持。
- **拼接的 gate/up 输入**：两路必须分别是完整分支张量；`[M..., 2N]` 拼接张量需在图中先 `Split`。
- **UB 不足的平台**：当 `min(totalElems, 8192) × 20 B` 超过平台 UB 时 tiling 拒绝；该 SoC 的 192 KB UB 满足 8192 元素上限。
- **训练/反向**：仅推理前向，不含梯度。

### 3.3 数值约束与精度说明

- **舍入顺序固定**：`g32`（fp16→fp32，精确无舍入）→ `-g32`（取负精确）→ `e32 = exp(-g32)`（fp32）→ `d32 = 1 + e32`（fp32）→ `sig32 = g32 / d32`（fp32 除法）→ `u32`（fp16→fp32，精确无舍入）→ `act32 = sig32 · u32`（fp32 乘）→ `y`（fp32→fp16，RN，唯一一次 fp16 舍入，≤ 0.5 ULP）。中间量全程 fp32，不存在 fp16 中间舍入。
- **与 fp32 参考同构**：上述链与 `g / (1 + exp(-g)) · u` 的实数语义一致；`Div` 使用 fp32 除法指令而非快速倒数近似，`Exp` 使用 fp32 指数，二者的 fp32 舍入（约 2⁻²⁴ 相对量级）远小于输出侧 fp16 量化，因此相对外层 fp32 SiLU 的实现不引入可观测的额外误差。
- **误差量级**：对可被 fp16 表示的输出，误差由一次输出侧 RN 舍入主导，相对误差 ≤ 2⁻¹¹（约 4.9e-4），绝对误差 ≤ 0.5 ULP（例如 `|y| ∈ [2,4)` 时约 9.8e-4，`|y| ∈ [0.5,1)` 时约 2.4e-4）。更大的 `|y|` 对应更大的绝对量化步长，相对误差量级不变。
- **fp16 表示范围**：输出以 fp16 表示，`|y| ≤ 65504`；更大的输出超出 fp16 可表示范围（溢出为 `±inf`），不在精度契约内。`|y| < 2⁻¹⁴` 的输出进入 fp16 次正规区（精度随幅度下降），`|y| < 2⁻²⁴` 舍入为 0。
- **exp 的极值行为**：gate 为足够大的正值（如接近 fp16 上限）时 `exp(-gate)` 在 fp32 下溢为 0，`sig32 = gate`，输出为 `fp16(gate · up)`；gate 为有限大负值时 `exp(-gate)` 上溢为 `+inf`，`sig32 = gate / inf = -0`，输出为 `±0`。这两段遵循 IEEE fp32 语义，输出侧不引入额外下限。
- **inf / NaN**：`gate = +inf` 时链上得到 `inf · up`（`up = 0` 时为 NaN）；`gate = -inf` 时 `-inf / inf` 得 NaN；NaN 输入按 fp32 规则传播为 NaN。`inf`/`NaN` 输入不提供数值契约。
- **可复现性**：逐元素映射、无规约、无原子操作，每个输出元素只由一个核写一次；同一输入与同一 tiling（由 shape 与平台资源唯一确定）下结果逐位一致。分块与分核只决定元素由哪个核、哪个 chunk 处理，不改变单个元素内部的 fp32 运算顺序。

## 4 参考资源

- **CANN 算子开发**：Ascend C 算子开发指南（Vector 原语、`Cast`/`Exp`/`Div`/`Muls`/`Adds`、`DataCopy` 对齐约束、`TPipe` 缓冲与事件模型），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **CANN 内置算子语义**：`SwiGlu`（`silu` 作用于 gate 分支、`up` 为另一乘数分支的约定）。
- **仓库内相关算子**：[`FusedSwiGLUActQuantNZ`](../fused_swiglu_act_quant_nz/README.md)（同为 gate/up 双分支的 SwiGLU 语义，带量化输出）、[`FusedGeluTanhNZ`](../fused_gelu_tanh_nz/README.md)（同款扁平流式 ping-pong 与 MTE 事件纪律）。
