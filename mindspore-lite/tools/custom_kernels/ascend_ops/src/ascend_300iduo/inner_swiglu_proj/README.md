# InnerSwiGLUProj

## 1 功能说明

`InnerSwiGLUProj` 是 FFN 的 gate/up 投影与 SwiGLU 激活融合算子，面向昇腾 Atlas 300I Duo（dav_m200）上的 fp16 推理场景。算子以一次批量矩阵乘同时产出 gate 与 up 两个分支，随后在 UB 内完成 `silu(gate) * up`，结果以 FRACTAL_NZ 直接写回，供下游 down 投影的 `InnerBatchMatMul` 原样消费，链路中不插入 TransData。

被替换的站点（每层 FFN）：

- gate 投影 `BatchMatMul` 与 `Sigmoid`；
- silu 的独立 `Mul`（`sigmoid(gate) * gate`）；
- up 投影 `BatchMatMul` 与末端 `Mul`（`up * silu(gate)`）。

融合后 gate/up 权重以拼接张量一次读入，两个投影的中间结果不再写回 GM；down 投影、MLP 输入 norm 与残差不在本算子范围内。

### 1.1 算子语义

给定激活 `x1 [M, K]` 与 gate|up 拼接权重 `x2 [K, 2N]`（前 `N` 列为 gate 权重，后 `N` 列为 up 权重），算子按一次 GEMM 加逐元素 SwiGLU 输出 `y [M, N]`：

```text
z[m, c]    = sum_k x1[m, k] * x2[k, c]                 c ∈ [0, 2N)，一次 GEMM，N_eff = 2N
gate[m, j] = fp16(z[m, j])                             j ∈ [0, N)
up[m, j]   = fp16(z[m, N + j])
sig[m, j]  = 1 / (1 + exp(-gate[m, j]))                fp32 计算
y[m, j]    = fp16(gate[m, j] * sig[m, j] * up[m, j])   silu(gate) * up，末端一次 fp16 舍入
```

- `silu` 作用于 gate 分支，与 `FusedSwiGlu` 等 SwiGLU 激活算子的分支约定一致；
- gate/up 各自先舍入到 fp16 再参与激活计算，与被替换链中两个 matmul 的 fp16 输出口径一致；
- 输出 `y` 的逻辑形状为 `[M, N]`，NZ 存储，列序与 gate 分支一一对应。

### 1.2 实现要点

- **单 Mmad 覆盖 gate|up**：每个 K chunk 一次 `Mmad(m = baseM, n = 2*baseN, k = kL1)`。gate 的 `nl1 = baseN/16` 个 n-fractal 与 up 的 `nl1` 个 n-fractal 在 L1 中按 gate 在前连续排布（合计 `nf = 2*baseN/16`），一个 L0B 槽即 `kL1 × 2*baseN` fp16，因此 gate/up 共享同一次 L0A 装入与同一次 Mmad，不存在两个独立的 `n = baseN` 矩阵乘。
- **L0C 乒乓**：两个 `baseM × 2*baseN` fp32 累加区（默认 2 × 128 KB）。tile t 写半区 `t & 1`，tile t-1 的 epilogue 读另一半，Cube 与 Vector 互不空等。
- **延迟 epilogue**：在当前 tile 的第 2 个 K chunk 处（`nChunk > 2` 时，否则第 0 个）发出上一 tile 的 L0C→UB 两笔矩阵块拷出与整条向量链，scalar 继续发射本 tile 的 Mmad；本 tile 的 K 循环结束后才等 `V_MTE3` 并写回 GM，把上一 tile 的向量工作压在本 tile 的 cube 之下。
- **A 多级预取**：A 以 `aSlots`（1/2/4，取 2 的幂）级 L1 乒乓，每槽 `kL1 × baseM` fp16；prologue 一次拷入前 `aSlots` 个 chunk，之后每完成一个 chunk 就补充下一个，每槽一个 `MTE2→MTE1` token。
- **B 常驻 L1**：一个 gate|up 列对的整 K B 被切成 `nChunk = K / kL1` 个 chunk box（默认 32 KB/box）常驻 L1，在该列对的第一个 M tile 内随 A 逐 chunk 填充，与该 tile 的 cube 重叠；列内后续 tile 不再重读 B。
- **可选双 B 区**：`dbl_b != 0` 时把常驻 B 拆成 `bResChunks` 个常驻箱加 `bTailChunks` 个每 tile 重载的尾箱，释放的 L1 用于第二个 B 区；下一列对的常驻 B 在当前列的 tile 内预取，列切换时只翻转区号。若无法在一列内完成预取，tiling 自动回退单区。
- **B-stationary 调度**：每核按 `col = blockIdx` 起、`col += coreNum` 步进持有若干列对并扫全部 M tile；单区路径下 B 的每个 chunk box 从 GM 只读一次，A 在每个列对上重读一遍，但各核按相同的 M 顺序推进，重读落在 L2 上。
- **epilogue 分两遍与 NZ 直出**：`baseN` 列 gate 与 `baseN` 列 up 按 `baseN/2` 对半分两遍执行，每遍覆盖 `baseN/2` 列 gate 加 `baseN/2` 列 up 并各写自己的 `yh` 缓冲；两遍的 NZ 二维拷贝在同一 `V_MTE3` 等待后一起发出，`y` 保持 NZ 布局直连下游。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | float16 | `[M, K]` | `[token, hidden_in]` | gate/up 共享的激活，FRACTAL_NZ 存储（分形序列 `[K/16][M/16][16×16]`）。`M`、`K` 均为 16 的倍数，且满足 `M % baseM == 0`、`K % kL1 == 0`。 |
| x2 | 必选 | float16 | `[K, 2N]` | `[hidden_in, 2 * gate_width]` | gate/up 拼接权重，FRACTAL_NZ 存储（分形序列 `[2N/16][K/16][16×16]`）。沿 n-fractal 方向前 `N/16` 个分形为 gate 列、后 `N/16` 个分形为 up 列。`K` 与 x1 一致，`N` 为 16 的倍数且 `N % baseN == 0`。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | `[M, N]` | `[token, gate_width]` | `up * silu(gate)`，FRACTAL_NZ 存储（分形序列 `[N/16][M/16][16×16]`），`AutoContiguous`。由 infershape 推导为 `[x1.dim0, x2.dim1 / 2]`，直连下游 down 投影的 `InnerBatchMatMul` 的 NZ 输入。 |

### 2.3 属性

三个属性均为 OPTIONAL INT；缺省与非正值一律按自动值（`base_m`/`base_n` 取 128、`dbl_b` 取 0）处理，不报错。属性按 `base_m`、`base_n`、`dbl_b` 顺序注册，aclnn 接口在张量入参之后按同一顺序接收这三个整数参数。

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| base_m | 可选 | int | 0（自动） | cube tile 的 M 行数。运行时向下取整到 16 的倍数；取整后小于 16，或 `M % base_m != 0` 时 tiling 失败。 |
| base_n | 可选 | int | 0（自动） | 单个 gate 半区的 cube tile 列数，一次 Mmad 覆盖 `2 * base_n` 列。运行时向下取整到 16 的倍数；取整后须满足 `base_n >= 32`、`base_n % 32 == 0`、`base_n <= 256` 且 `N % base_n == 0`，否则 tiling 失败。 |
| dbl_b | 可选 | int | 0 | 0 表示单 B 区；非 0 表示双 B 区预取，仅在 tiling 能为尾箱腾出预取窗口时生效，否则自动回退单区。 |

### 2.4 Tiling 数据结构

host tiling 与 device kernel 共用 `op_kernel/inner_swi_glu_proj_tiling_data.h` 中的同一份结构体定义（host 侧直接 include 该头文件，无第二份镜像需要同步）。结构体位于命名空间 `inner_swiglu_proj_tiling`，`alignas(8)`，由 16 个 `uint32_t` 组成、共 64 字节，文件内以 `static_assert` 固定尺寸，布局不可漂移。

| 字段 | 类型 | 含义 |
|------|------|------|
| m | uint32_t | x1 / y 的行数 M。 |
| k | uint32_t | 归约维 K。 |
| n | uint32_t | gate 宽度 N（= x2 末维 / 2）。 |
| baseM | uint32_t | cube tile 行数，同时是 L0C 累加区的行数。 |
| baseN | uint32_t | 单个 gate 半区的 cube tile 列数；一次 Mmad 覆盖 `2 * baseN` 列。 |
| kL1 | uint32_t | 每个 L0 填充与每次 Mmad 的 K 段长度，取 64/32/16 中能整除 K 的最大者。 |
| mTiles | uint32_t | M 方向 tile 数 = `m / baseM`。 |
| nTiles | uint32_t | N 方向 tile 数 = `n / baseN`，一个 tile 即一个 gate/up 列对。 |
| coreNum | uint32_t | 实际启动的 block dim。 |
| nf | uint32_t | 一次 Mmad 覆盖的 n-fractal 数 = `2 * baseN / 16`（gate 占 `0..nf/2-1`，up 占 `nf/2..nf-1`）。 |
| bResChunks | uint32_t | 单个 L1 B 区内常驻的 chunk box 数，取 `nChunk` 或 `nChunk - bTailChunks`。 |
| bTailChunks | uint32_t | 每个 tile 从 GM 重载的尾箱数；0 表示整列的 B chunk 全部常驻。 |
| dblB | uint32_t | 1 表示两个 B 区按列乒乓，0 表示单区。 |
| aSlots | uint32_t | A 的 L1 乒乓深度（1/2/4），即同时预取在途的 A chunk 数。 |
| reserved0 | uint32_t | 保留字段，恒为 0。 |
| reserved1 | uint32_t | 保留字段，恒为 0。 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | def 以该 SoC 注册 AICore 配置；其它 SoC 未适配。 |
| 输入数据类型 | x1/x2 = float16 | def 中按单值声明，与数值路径的舍入口径一致。 |
| 输出数据类型 | y = float16 | infershape 固定输出 `DT_FLOAT16`。 |
| 输入/输出格式 | 全端口 FORMAT_FRACTAL_NZ | def 对三个端口声明 FRACTAL_NZ（含 `UnknownShapeFormat`）；kernel 全程按 NZ 分形布局读写，不插入 TransData，`y` 带 `AutoContiguous`。 |
| 维度与 batch | 2-D、batch = 1 | infershape 拒绝 rank 不等于 2 的输入；tiling 只读取 2 维 origin shape。 |
| 形状对齐 | `M % 16 == 0`、`K % 16 == 0`、`N % 16 == 0` | tiling 与 kernel 侧双重校验（`ContractValid`），不满足即失败。 |
| 切分整除 | `M % baseM == 0`、`N % baseN == 0`、`baseN % 32 == 0`、`K % kL1 == 0` | 无 tail 分支，只接受精确切分。 |
| kL1 | 取 64、32、16 中能整除 K 的最大者 | K 不能被 16 整除时没有可用 kL1，tiling 失败。 |
| baseM / baseN | baseM ≥ 16；32 ≤ baseN ≤ 256 | 属性值先向下取整到 16 的倍数再校验；baseN 上限来自单次 Mmad 的 `n = 2 * baseN <= 512`（L0C 与 n 寄存器限制）。 |
| 分核 | `coreNum = min(AIC 核数, nTiles)`，`nTiles = N / baseN` | 列对按 `col += coreNum` 轮转分配，每核至少分到 1 个列对。 |
| 片上预算 | L1 992 KB（1 MB 减 32 KB 对齐余量）、L0A 64 KB、L0B 64 KB、L0C 256 KB、UB 256 KB | tiling 按 A 槽、B 常驻箱与尾箱、L0A/L0B 双缓冲、L0C 双半区、epilogue UB 逐项核算。默认 baseM = baseN = 128、kL1 = 64 时 L1 占 A 4 × 16 KB 加 B 16 × 32 KB 共 576 KB，UB 占 224 KB；L0B 的 2 × 32 KB 与 L0C 的 2 × 128 KB 在默认档已贴顶。 |
| 同步配置 | `softsync.flag = true`，关闭算子支持度预检（`NeedCheckSupportFlag(false)`） | 形状合法性完全由 infershape 与 tiling 保证。 |
| workspace | 0 | 无 device workspace；x1/x2 流式读入，y 直接写出。 |
| 动态 shape | 不支持 | def 关闭动态 shape/rank/format 声明，以静态编译模式（`DynamicCompileStaticFlag(true)`）下发，仅静态 shape 图可用。 |

### 3.2 不支持的场景

- **非 2-D 或 batch 大于 1**：infershape 拒绝 rank 不等于 2 的 x1/x2；本算子没有 batch 维折叠逻辑。
- **非 16 对齐或不能精确切分的形状**：`M`/`K`/`N` 不是 16 的倍数，或 `M % baseM != 0`、`N % baseN != 0`、`K % kL1 != 0` 时 tiling 直接失败，不做 tail 处理、不静默降级。
- **K 无法被 64/32/16 整除**：没有可用 kL1，tiling 失败。
- **越界的块尺寸**：`base_m` 取整后小于 16，或 `base_n` 取整后小于 32、不是 32 的倍数、超过 256，均被 tiling 拒绝；属性本身为非正值时按自动值处理，不视为越界。
- **资源超预算或参数窄化越界**：L1、L0A、L0B、L0C、UB 任一超预算，或 DataCopy/Mmad 的 block 数、block 长度、32B 单位 stride 超过 uint16 上限时，tiling 拒绝该形状。
- **其它 dtype 与存储格式**：bfloat16、float32、int8 端口，以及 ND 存储的输入输出均不在支持范围；端口固定为 fp16 加 FRACTAL_NZ，没有 TransData 分支。
- **带 bias 的 FFN**：本算子没有 bias 端口；需要 bias 的场景使用 `InnerBatchMatMul` 加独立激活算子组合。
- **动态 shape、动态 rank、动态 format**：def 未声明相应能力，静态 shape 专用。
- **训练与反向**：仅推理前向。

### 3.3 数值约束与精度说明

- **fp32 累加域**：Cube 在 L0C 中以 fp32 累加整 K，每个 K chunk 一次 `Mmad(k = kL1)`，仅 chunk 0 置 `cmatrixInitVal`；kL1 分段只改变浮点加法的结合顺序，不改变累加精度域。
- **gate/up 各一次 fp16 舍入**：L0C 的 fp32 结果先以 `CAST_NONE` 落 fp16（`gh`/`uh`），随即再 `CAST_NONE` 回 fp32 参与 silu。这两次往返是数值契约的一部分：参考实现先对 gate/up 做 fp16 舍入再计算激活，去掉往返会改变与参考的距离。
- **silu 计算路径**：`sigmoid = 1 / (1 + exp(-g))` 在 fp32 上由 `Muls(-1) → Exp → Adds(1) → Reciprocal` 组合实现，再 `silu = sigmoid * g`（fp32）；不使用 fp16 域的 Silu 原语，也不使用 `Div` 的 count 模式。
- **末端单次舍入**：`y = CAST_NONE(fp32(silu) * fp32(up))`，只在写回时做一次 fp16 舍入。
- **误差量级**：相对 fp32 参考的偏差由 gate/up 的两次 fp16 舍入主导，nrmse 在 1e-3 量级、余弦相似度在 0.999999 量级；绝对误差随 gate/up 幅度线性增长，接近 fp16 上限时显著。
- **可复现性**：同一形状、同一 kL1、同一分块下结果逐位可复现；改变 kL1（64、32、16 之间）会改变 fp32 累加顺序，差异在 fp32 舍入量级，不作为 bit-exact 承诺。
- **饱和边界**：gate 为正且很大时 `exp(-g)` 下溢为 0、sigmoid 趋近 1；gate 为负且绝对值超过约 88 时 `exp(-g)` 上溢为 `inf`、`Reciprocal` 给出 0，两种情形都与 fp32 定义一致，不产生 NaN。

## 4 参考资源

- **CANN 算子开发**：Ascend C 算子开发指南（Cube/Vector 原语、`Mmad`/`LoadData`/`DataCopy`/`DataCopyEnhancedParams`/`SetFlag`、`TPipe` 缓冲与事件模型），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **CANN 内置算子语义**：`SwiGlu`（`silu` 作用于 gate 分支、`up` 为另一分支的约定）与 fp16 NZ 批量矩阵乘的输出分形布局约定。
- **仓库内相关算子**：[`InnerBatchMatMul`](../inner_batch_matmul/README.md)（下游 down 投影的 NZ 批量矩阵乘，直接消费本算子输出）、`FusedSwiGlu`（ND 端口上的独立 SwiGLU 激活，激活语义对照）。
- **分形布局约定**：同目录各 NZ 算子的 README 中给出的 NZ 分形序列（`[N/16][K/16][16×16]` 等）与 GE 侧推导一致，本算子沿用同一约定。
