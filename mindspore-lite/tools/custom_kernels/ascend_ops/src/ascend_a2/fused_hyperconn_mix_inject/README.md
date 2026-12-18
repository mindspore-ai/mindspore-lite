# FusedHyperconnMixInject

## 1 功能说明

`FusedHyperconnMixInject` 是 `lite_boost` 中 hyper-connection 残差通路（`model.py::_gated_residual_forward` 的元素级段）与 decoder 层回注（re-injection）的融合前向算子，面向昇腾 Atlas 800I A2 推理场景：一次 AIV kernel 完成 **跨流 sigmoid 加权求均值（mix）+ 逐流标量 sigmoid 回注相加（inject）**，替代原先串联的约 8 个小算子（sigmoid、逐元素乘、跨流求均值、广播乘、加等），消除单次 prefill 约 0.8–1.0 GB 的中间张量。

### 1.1 算子语义

输入按 stream 方向在最后一维连续排布：记 `cols = S * hs`，其中 `S = numStreams` 为流数、`hs = hiddenSize` 为单流隐藏宽度，第 `s` 个 stream 占据最后一维的 `[s*hs, (s+1)*hs)` 区间。`rows` 为 `normed` 所有前导维的乘积（如 `B*T`），计算时所有前导维展平为行。记 `r` 为行下标、`d ∈ [0, hs)` 为流内下标。

**mix 阶段**（`with_mix=true`）：逐流对 `normed` 施加 `sigmoid(mix_gate)` 加权后跨流求和，在 FP32 中累加并按 `1/S` 求均值，最后舍入回 BF16：

```text
mixed[r, d] = bf16( (1/S) * Σ_{s=0}^{S-1} bf16( bf16(sigmoid(mix_gate[r, s*hs + d]))
                                               * normed[r, s*hs + d] ) )
```

其中 sigmoid 输出与逐流乘积各做一次 BF16 舍入（对应框架链路中物化为 BF16 张量的中间点），跨流求和按 `s = 0..S-1` 升序在 FP32 中累加，`1/S` 在 FP32 中相乘，最终结果舍入为 BF16。sigmoid 按 `1/(1+Exp(-x))` 求值，倒数用逐 lane `Div`（广播全 1 向量）实现。

**inject 阶段**（`with_inject=true`）：对每个流 `s` 由 `inject_logits` 计算标量门控，再广播乘到 `block_out` 并加回 `hyper_input`：

```text
y[r, s]             = bf16( inject_logits[r, s] / 4 )          # /4 即模型的 /hc_count
inj[r, s]           = bf16( 2 * sigmoid(y[r, s]) )
new_hidden[r, s*hs+d] = bf16( hyper_input[r, s*hs+d]
                              + bf16( inj[r, s] * block_out[r, d] ) )
```

其中 `2 * sigmoid(y) = 2 / (1 + Exp(-y))`；由于 `×2` 在二进制浮点中只是指数移位，`bf16(2*sigmoid(y)) = 2*bf16(sigmoid(y))`，kernel 在 FP32 中求出 sigmoid 后乘 2 再做一次 BF16 舍入。`/4` 对应模型的 `/hc_count`，直接固化在 kernel 内（适配四 stream 模型）。`inj` 标量先舍入为 BF16，再以精确升精度值参与逐流乘积；乘积舍入 BF16 后与精确升精度（FP32 加）的 `hyper_input` 相加，最终输出舍入 BF16。

两个布尔属性控制输出阶段，共享同一 kernel 与同一套行并行数据流：

- `with_inject=false`（模型级 mixer 调用）：只执行 mix 阶段，写出 `mixed`；`inject_logits`、`block_out`、`hyper_input` 的内容均不被读取，`new_hidden` 输出形状退化为 `[..., 1]` 的占位张量，内容未定义、调用方必须忽略。
- `with_mix=false`（decoder 的 inject-only 调用，`with_inject=true, with_mix=false`）：只执行 inject 阶段，写出 `new_hidden`；mix 阶段整体跳过，不读 `normed`/`mix_gate`、不做 sigmoid 加权均值、不写 `mixed` 存储。`mixed` 仍按正常 `[..., cols/S]` 形状分配但保持未写，内容未定义、调用方必须忽略。`new_hidden` 走完全相同的代码分支，其算术（因而 logits）与 `with_mix=true` 的完整调用逐位一致。
- 两个属性至少有一个为 `true`，否则 tiling 直接失败。

接口为 `aclnnFusedHyperconnMixInject(normed, mix_gate, inject_logits, block_out, hyper_input, with_inject, with_mix) -> (mixed, new_hidden)`；所有输入输出均为 BF16、`FORMAT_ND`，`hs` 必须为 64 的整数倍。

### 1.2 实现要点

- **单 AIV kernel 替代多算子串联**：框架侧由 `sigmoid`、逐元素乘、跨流 reduce-mean、标量广播乘、逐元素加等约 8 个小算子串成，每层产生大量中间张量（单次 prefill 约 0.8–1.0 GB）。本算子将 mix 与 inject 两个阶段合并到一次行遍历中，每个输入张量每行只从 DRAM 读一次、每个输出张量只写一次。kernel 声明 `KERNEL_TYPE_AIV_ONLY`，无 Cube、无 workspace（tiling 将 workspace 置 0），`tilingKey` 恒为 0。
- **按行块并行**：所有前导维展平为 `rows` 行。行按连续块切分，每块 `rowsPerCore` 行，块号 `blk` 以 `blk = bid; blk < nBlocks; blk += usedCoreNum` 轮询分给所有 AIV 核；`nBlocks = ceil(rows / rowsPerCore)`，`usedCoreNum = min(GetCoreNumAiv(), nBlocks)`。每个块内逐行处理，行内按 stream 顺序循环。
- **单 UB 缓冲区与手工偏移**：`InitScratch` 在同一个 `TBuf<VECCALC>` 中按 32 字节对齐排布全部缓冲：固定区的 `onesV`（64 lane FP32，用于 sigmoid 倒数广播）、`injBpad`（`rowsPerCore*S + 64` 个 BF16，存每行 logits）、`injF`/`injPackedBf`（`S + 8`）、`injFillF`（`S*64` 个 FP32，逐流广播窗口）；以及逐行共享区 `normedB`/`mixB`（各 `cols` 个 BF16）、`mixF`（`cols` 个 FP32）、`sigF`/`sigB`/`prodBf`/`accF`/`mixOutB`/`blockF`（各 `hs`）。缓冲按存活区间复用：`mixB` 复用为 `hyperB` 暂存，`mixOutB` 复用为 `blockB` 暂存，`normedB` 复用为 `new_hidden` 输出暂存，`accF` 复用为乘积回读，`mixF` 的第 `s` 段复用为逐流 `normedF`/`prodF`/`hyperF`。
- **host/device 共享 UB 预算**：`fused_hyperconn_mix_inject_tiling_data.h` 中的常量和 `FusedHyperconnMixInjectTilingData` 同时被 host tiling 与 device kernel 引用。host 侧按 `InitScratch` 的同一布局计算固定开销与单行开销：`fixedUb = 64*4 + (8*S + 64)*2 + (S + 8)*4 + (S + 8)*2 + S*64*4 + 1024`（其中 `injBpad` 按 `HMI_MAX_ROWS_PER_CORE=8` 行的最大暂存估算，末尾为 1024 字节 slack），`perRowUb = cols*(2+2+4) + hs*(4+2+2+4+2+4) = 8*cols + 18*hs` 字节；要求 `fixedUb + perRowUb <= ubSize`，否则 `GRAPH_FAILED`。`rowsPerCore = min((ubSize - fixedUb) / perRowUb, 8)`，上限 8 行/核由 `HMI_MAX_ROWS_PER_CORE` 约束。
- **FP32 向量通路 + 显式 BF16 物化点**：Atlas 800I A2（dav_c220）向量单元没有 BF16 算术，只在 half/float/int16/int32 上计算。因此所有逐元素运算均在 FP32 上对输入 BF16 的精确升精度值进行，并严格在框架链路物化 BF16 张量的位置用 `CAST_RINT`（RNE）舍入回 BF16 再升精度继续：mix 的 sigmoid 输出与逐流乘积、inject 的 `y = logits/4`、`inj` 标量、逐流乘积项以及两个输出。kernel 内注明 fp32→bf16 的 `CAST_NONE` 在 dav_c220 上是空操作，必须显式使用 `CAST_RINT`。
- **sigmoid 逐操作对齐**：两条链路均按 `bf16(-x) → Exp → +1 → ones/denom (Div) → ×2` 顺序实现，`Exp` 输入在 inject 侧是取负并 BF16 舍入后的 `-y`（BF16 RNE 符号对称，直接对 `-0.25*logits` 舍入等价于对 `logits/4` 舍入再取负）。mix 侧 `mix_gate` 本身已是 BF16 张量，升精度后直接做 `Exp(-gate)`，不额外插入 BF16 舍入；`inject_logits/4` 在框架侧会生成新的 BF16 张量，因此在指数运算前额外做一次 BF16 舍入。
- **64 lane 广播窗口**：逐流向量窗口统一为 64 lane（`HMI_VEC_LANES = 64`），配合 `BinaryRepeatParams` 的 `srcRepStride = 0` 实现“第二个操作数为标量广播”的整行 `Div`/`Mul`。`onesV` 一次 `Duplicate(1.0f)` 后常驻，供所有 sigmoid 倒数使用；inject 的逐流 BF16 标量先精确升精度为 FP32，通过 `V→S` 同步 + `GetValue` 读到标量数组（后端不支持标量 BF16 处理），再用 `S→V` 同步与 `Duplicate` 填充各自的 64 lane 窗口，每行一次 V↔S 往返（两组事件同步）。
- **逐行搬运与精确对齐**：每行一次 MTE2 装载 `normed + mix_gate`（inject 阶段再装 `block_out + hyper_input`），一次向量计算，一或两次 MTE3 写回。每行 `inject_logits`（`S` 个 BF16，共 `2*S` 字节）用 `DataCopyPad` 单独拷到 `injBpad` 的 32 字节对齐头部，避免按整块 `[nR, S]` 装载后当 `S` 不是 16 的倍数时逐行地址不对齐导致 `Cast` 失败。
- **流水同步覆盖复用冲突**：除常规 `MTE2→V`、`V→MTE3`、`MTE3→V` 外，还在 inject 装载前插入 `V→MTE2` 与 `MTE3→MTE2`、在下一行装载前插入同样的 `V→MTE2` 与 `MTE3→MTE2`，保证复用的暂存缓冲（如 `mixOutB` 与 `blockB`、`normedB` 与 `new_hidden` 输出暂存）不会被提前发射的装载覆盖或读到旧值。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| normed | 必选 | bfloat16 | `[..., cols]`（如 `[B, T, cols]`） | `[batch, seq, num_streams * hidden_size]` | 已完成归一化的 hyper-connection 流张量，按流在最后一维连续排布。`cols = numStreams * hiddenSize`，前导维展平为 `rows`。`with_mix=false` 时内容不被读取，但 rank 与最后一维仍参与 tiling 校验（并决定 `rows`/`cols`/`hiddenSize`）。 |
| mix_gate | 必选 | bfloat16 | `[..., cols]` | `[batch, seq, num_streams * hidden_size]` | mix 阶段的 sigmoid 门控（pre-sigmoid）。`with_mix=true` 时须与 `normed` 同 rank、前导维完全一致、最后一维等于 `cols`；`with_mix=false` 时内容不被读取，但 rank 必须等于 `normed` 的 rank、最后一维必须等于 `cols`（前导维不再校验）。 |
| inject_logits | 必选 | bfloat16 | `[..., numStreams]`（如 `[B, T, S]`） | `[batch, seq, num_streams]` | inject 阶段的逐流 logits（pre-scaling），kernel 取最后一维作为流数 `S`。`with_inject=true` 时须与 `normed` 同 rank 且前导维完全一致；`with_inject=false` 时内容不被读取、前导维不校验，但仍需提供 rank ≥ 1 且最后一维等于 `S` 的小张量（如 `[1, S]` 占位）。 |
| block_out | 必选 | bfloat16 | `[..., hiddenSize]` | `[batch, seq, hidden_size]` | 注意力/MLP block 的输出，按流广播回注。`with_inject=true` 时须与 `normed` 同 rank、前导维一致、最后一维等于 `hs = cols / S`；`with_inject=false` 时完全忽略（不读取、不校验形状）。 |
| hyper_input | 必选 | bfloat16 | `[..., cols]` | `[batch, seq, num_streams * hidden_size]` | 残差输入（`_gated_residual_forward` 的输入）。`with_inject=true` 时须与 `normed` 同 rank、前导维一致、最后一维等于 `cols`；`with_inject=false` 时完全忽略（不读取、不校验形状）。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| mixed | 必选 | bfloat16 | `[..., hiddenSize]` | `[batch, seq, hidden_size]` | mix 阶段输出：`normed` 经逐流 sigmoid 门控加权后的流均值。`with_mix=true` 时写出；`with_mix=false` 时仍按该形状分配但保持未写，内容未定义，调用方必须忽略。 |
| new_hidden | 必选 | bfloat16 | `with_inject=true` 时为 `[..., cols]`；`false` 时为 `[..., 1]` | `with_inject=true` 为 `[batch, seq, num_streams * hidden_size]`；`false` 为占位 `[batch, seq, 1]` | inject 阶段输出：`hyper_input + inj_s * block_out_s`。`with_inject=false`（mixer 模式）时为 `[..., 1]` 占位张量，kernel 不写，内容未定义，调用方必须忽略。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| with_inject | 可选 | bool | true | 是否执行 inject 阶段并写出 `new_hidden`。为 `false` 时不读取 `inject_logits`/`block_out`/`hyper_input`，`new_hidden` 退化为 `[..., 1]` 占位输出，仅写出 `mixed`（模型级 mixer 调用）。 |
| with_mix | 可选 | bool | true | 是否执行 mix 阶段并写出 `mixed`。为 `false` 时跳过 mix 阶段：不读 `normed`/`mix_gate`、不做加权均值、不写 `mixed`，仅写出 `new_hidden`（decoder 的 inject-only 调用）。`with_inject` 与 `with_mix` 不能同时为 `false`。 |

### 2.4 Tiling 数据结构

host 侧 `fused_hyperconn_mix_inject_tiling_detail::FusedHyperconnMixInjectTilingData`（定义于 `op_host/fused_hyperconn_mix_inject_tiling.h` 引用的公共头 `op_kernel/fused_hyperconn_mix_inject_tiling_data.h`）为 host/device 共享镜像结构体，`#pragma pack(push, 8)` + `alignas(8)`，`static_assert` 固定大小为 72 字节。

| 字段 | 类型 | 含义 |
|------|------|------|
| rows | int64_t | 展平后的总行数（`normed` 所有前导维乘积，如 `B*T`） |
| cols | int64_t | 最后一维宽度（`numStreams * hiddenSize`，模型中为 8192） |
| hiddenSize | int64_t | 单流 / `mixed` / `block_out` 宽度（`cols / numStreams`，模型中为 2048） |
| numStreams | int64_t | 流数 `S`（来自 `inject_logits` 最后一维，模型中为 4） |
| rowsPerCore | int64_t | 每核处理的行数上限（由 UB 预算推导并受 `HMI_MAX_ROWS_PER_CORE=8` 限制） |
| usedCoreNum | int64_t | 实际使用的 AIV 核数（`min(GetCoreNumAiv(), nBlocks)`，同时作为 `blockDim`） |
| withInject | int64_t | 是否启用 inject 阶段（1/0，缺省 1） |
| withMix | int64_t | 是否启用 mix 阶段（1/0，缺省 1） |
| avgFactor | float | 流均值系数 `1.0f / numStreams` |

公共头 `fused_hyperconn_mix_inject_tiling_data.h` 的命名空间 `fused_hyperconn_mix_inject_tiling_detail` 内还定义 host tiling 与 device kernel 共用的常量：

| 常量 | 值 | 含义 |
|------|----|------|
| HMI_ALIGN_LANES | 64 | 逐流向量窗口的 lane 对齐宽度（`hs % 64 == 0`） |
| HMI_MAX_ROWS_PER_CORE | 8 | 单核行块上限（UB 约束） |
| HMI_MAX_STREAMS | 16 | `inject_logits` 最后一维（流数）上限 |
| HMI_VEC_LANES | 64 | 向量 repeat 窗口 lane 数（`Duplicate` 广播扇出） |
| HMI_ONES_LANES | 64 | FP32 全 1 缓冲长度（sigmoid 倒数 `Div` 广播） |
| HMI_INJ_PAD | 8 | inject 小缓冲的 scratch 填充元素数 |
| HMI_UB_SLACK | 1024 | host UB 预算中的余量（字节） |
| HMI_BYTES_F32 / HMI_BYTES_BF16 | 4 / 2 | FP32 / BF16 单元素字节数 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22） | def 只注册 Atlas 800I A2 的 AICoreConfig；其他平台无对应编译产物。 |
| 输入数据类型 | 5 个输入全部为 bfloat16 | def 固定声明 `DT_BF16`；tiling 逐一检查 5 个输入的 `GetDataType()`，任一非 BF16 返回 `GRAPH_FAILED`。 |
| 输出数据类型 | 2 个输出全部为 bfloat16 | def 固定声明 `DT_BF16`；`InferDataType` 固定设置 `mixed`/`new_hidden` 为 `DT_BF16`；tiling 同时检查两个输出描述符 dtype。 |
| 输入/输出格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)`，各张量 `AutoContiguous()` 保证连续存储；kernel 按连续行线性寻址。 |
| shape / rank | 编译期固定 shape 与 rank；前导维必须为具体值 | `DynamicCompileStaticFlag(true)`，但 `DynamicRankSupportFlag(false)`、`DynamicShapeSupportFlag(false)`；`normed`/`mix_gate` 前导维不得为负，必须已知。 |
| 维度关系 | `cols = S * hs`，`S ∈ [1, 16]`，`cols % S == 0`，`hs % 64 == 0` | `S` 取自 `inject_logits` 最后一维；`hs = cols / S` 必须为 64 的整数倍。 |
| 行数 | `rows >= 1` | `rows` 为 `normed` 所有前导维乘积；`dimNum >= 1`；任一前导维为 0 使 `rows = 0`，被拒绝。 |
| 属性组合 | `with_inject` 与 `with_mix` 至少一个为 `true` | 两者默认均为 `true`；同时为 `false` 返回 `GRAPH_FAILED`。 |
| `with_mix=true` 的 mix_gate | 与 `normed` 同 rank、前导维一致、最后一维 `cols` | `mix_gate` 按行与 `normed` 配对读取。 |
| `with_inject=true` 的 inject 输入 | `inject_logits`: 同 rank、前导维一致、最后一维 `S`；`block_out`: 同 rank、前导维一致、最后一维 `hs`；`hyper_input`: 同 rank、前导维一致、最后一维 `cols` | 三者的前导维都按 `normed` 展平行逐行读取。 |
| `with_mix=false` 时的 mix_gate | rank 等于 `normed`、最后一维等于 `cols` | 前导维不校验、内容不读取；若只提供占位张量，需保证 rank 与最后一维合法。 |
| `with_inject=false` 时的 inject 输入 | `inject_logits` 需 rank ≥ 1 且最后一维为 `S`；`block_out`/`hyper_input` 不校验 | `inject_logits` 前导维不校验、内容不读取（例如传 `[1, S]` 占位）。 |
| UB 预算 | `fixedUb + perRowUb <= ubSize` | `ubSize` 来自平台接口 `GetCoreMemSize(UB)`（Atlas 800I A2 为 192 KiB）；不满足即 `GRAPH_FAILED`。`rowsPerCore = min((ubSize - fixedUb) / perRowUb, 8)`。 |
| 动态 shape | 不支持运行时动态 shape | `DynamicShapeSupportFlag(false)`；不同 shape 需按固定 shape 分别编译/加载。tiling 仍按当前图的 `OriginShape` 运行时计算 `rows`/`rowsPerCore`/`usedCoreNum`。 |
| workspace | 0 | 纯 AIV 向量算子，`workspaces[0] = 0`。 |
| 任务类型 | `KERNEL_TYPE_AIV_ONLY` | 不使用 Cube/AIC。 |
| tilingKey | 固定 0 | 所有模式与 shape 共用同一 kernel 二进制，通过 tiling 数据中的 `withInject`/`withMix` 分流。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

以下条件由 `op_host/fused_hyperconn_mix_inject_tiling.cpp` 的 `TilingFunc` 校验并直接返回 `GRAPH_FAILED`（部分在 `infershape` 阶段已提前拒绝）：

- **两个阶段同时关闭**：`with_inject=false && with_mix=false`。
- **上下文或平台信息缺失**：`context`、`normed`/`mix_gate`/`inject_logits` 形状、属性、平台信息、输入/输出描述符、tiling 数据或 workspace 指针为空；`GetCoreNumAiv() == 0` 或 `GetCoreMemSize(UB) == 0`。
- **rank 非法**：`normed` 维度数 `< 1`；`mix_gate` 维度数不等于 `normed` 维度数；`inject_logits` 维度数 `< 1`；`with_inject=true` 时 `inject_logits`、`block_out` 或 `hyper_input` 维度数不等于 `normed` 维度数。
- **前导维未知或行数为 0**：`normed` 或 `mix_gate` 任一前导维 `< 0`（具体 shape kernel 要求前导维已知）；展平后 `rows < 1`（含任一前导维为 0）。
- **最后一维关系非法**：`cols < 1`、`S < 1`、`S > 16`（`HMI_MAX_STREAMS`）；`cols % S != 0`；`mix_gate` 最后一维不等于 `cols`（即使 `with_mix=false` 也校验）；`hs = cols / S` 不是 64 的整数倍（`HMI_ALIGN_LANES`）。
- **`with_mix=true` 时前导维不匹配**：`mix_gate` 任一前导维不等于 `normed` 对应维。
- **`with_inject=true` 时形状不匹配**：`inject_logits` 任一前导维不等于 `normed`；`block_out` 最后一维不等于 `hs` 或前导维不等于 `normed`；`hyper_input` 最后一维不等于 `cols` 或前导维不等于 `normed`。
- **dtype 非 BF16**：5 个输入中任一输入描述符 dtype 不是 `DT_BF16`，或 2 个输出中任一输出描述符 dtype 不是 `DT_BF16`（例如 `normed` 传 FP16 直接失败）。
- **UB 溢出**：`fixedUb + perRowUb > ubSize`。例如 `cols = 16384`（`hs = 4096, S = 4`）时单行开销已超过 192 KiB UB 预算，tiling 拒绝。
- **infershape 预检失败**：`cols` 与 `S` 为具体正数时 `cols % S != 0` 或 `S > 16`；`with_inject=true` 时 `block_out`/`hyper_input` rank 与 `normed` 不一致、`hyper_input` 最后一维不等于 `cols`、`block_out` 最后一维不等于 `cols / S` 或首维不一致，均在 shape 推导阶段返回 `GRAPH_FAILED`。
- **非 BF16 / 非 ND 数据**：def 只声明 BF16 + ND；FP16/FP32 或分形布局不在支持范围。
- **训练 / 反向**：仅前向，无梯度。

### 3.3 数值与精度说明

- **FP32 运算 + BF16 物化点对齐**：Atlas 800I A2 向量单元无 BF16 算术能力，kernel 将所有输入精确升精度到 FP32 后计算，并在框架链路会物化为 BF16 张量的每个位置做 `CAST_RINT`（RNE）舍入再升精度：mix 侧的 sigmoid 输出与逐流乘积、inject 侧的 `y = logits/4`、逐流标量 `inj`、乘积项 `inj * block_out`，以及 `mixed`/`new_hidden` 两个输出。这复刻了 PyTorch 以 BF16 张量逐算子执行的数值顺序，而不是把整条链路留在 FP32。
- **`CAST_RINT` 而非 `CAST_NONE`**：dav_c220 上 FP32→BF16 的 `CAST_NONE` 是空操作，所有 FP32→BF16 舍入都显式使用 `CAST_RINT`（RNE），与 PyTorch BF16 舍入语义一致；BF16→FP32 的 `CAST_NONE` 为精确升精度。
- **sigmoid 求值顺序**：mix 与 inject 均按 `1/(1+Exp(-x))` 计算，倒数用 `onesV / denom` 的逐 lane `Div` 实现，`Exp` 输入在 inject 侧先取负并做 BF16 舍入：由于 BF16 RNE 符号对称，`bf16(-0.25*logits)` 与 `-bf16(logits/4)` 逐位相同。mix 侧 `mix_gate` 已是 BF16 输入张量，升精度后直接取负做 `Exp`，不额外插入一次 BF16 舍入（框架在此处没有新的 BF16 张量物化点）。
- **`×2` 不引入额外舍入**：`2 * sigmoid` 在浮点中只改变指数、不改变尾数，kernel 在 FP32 中算出 sigmoid 后直接乘 2 再 `CAST_RINT` 到 BF16，等价于先舍入 sigmoid 再乘 2。
- **均值累加顺序与系数**：mix 阶段按 `s = 0 → S-1` 顺序在 FP32 中累加逐流乘积（每个乘积已舍入 BF16），累加完成后乘 FP32 系数 `avgFactor = 1.0f / S`，最后一次 `CAST_RINT` 写回 BF16；顺序固定，结果可复现。
- **未写输出的语义**：`with_inject=false` 时的 `new_hidden`（`[..., 1]` 占位）与 `with_mix=false` 时的 `mixed`（正常形状）都保证“kernel 不写”，但不保证读出来为 0——分配器可能复用旧内存，调用方必须忽略其内容。
- **单算子测试口径**：ST 用例以 FP32 逐舍入点参考实现为金标准，对约定写出的输出要求 `nrmse <= 1e-2`，参考 RMS 不低于 `1e-6` 时额外要求 `cosine >= 0.999`（低能量用例仅以 nrmse 判定）；未写输出不做数值断言（只记录最大幅值供观察）。含 `inf`/`nan` 的异常数据用例（ABNORMAL）只校验 kernel 正常完成，不校验数值。与 PyTorch 端的逐位对齐由 `lite_boost` 端到端验证覆盖，不在本单算子 ST 内断言。
- **无特殊饱和/截断**：算子不做数值饱和或截断，`inf`/`nan` 按 IEEE/Exp 语义传播；`CAST_RINT` 的舍入模式与 PyTorch 一致。

## 4 参考资源

- **框架参考**：`lite_boost` `model.py::_gated_residual_forward` 的 hyper-connection 流加权均值段与 decoder 层 re-injection（sigmoid + 逐元素乘 + 跨流均值 + 标量广播乘 + 加）链路；本算子在同一 kernel 内做等价融合。
- **验证用例**：[test_fused_hyperconn_mix_inject.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_fused_hyperconn_mix_inject.py)，覆盖部署形状（prefill/decode/展平 batch 与两种精简模式）、边界形状（`hidden` 64–7424、`ns` 1–16、`rows` 1/9/17、rank-3/rank-4、UB 预算上限）、零/常量/零行/极小/极大/混合幅值/脉冲/denormal/交替/inf/nan 数据模式，以及全部 tiling 拒绝契约。
- **接口与注册**：`aclnnFusedHyperconnMixInject(normed, mix_gate, inject_logits, block_out, hyper_input, with_inject, with_mix) -> (mixed, new_hidden)`；算子原型见 `op_host/fused_hyperconn_mix_inject_def.cpp`，形状/类型推导见 `op_host/fused_hyperconn_mix_inject_infershape.cpp`，tiling 见 `op_host/fused_hyperconn_mix_inject_tiling.cpp`，kernel 见 `op_kernel/fused_hyperconn_mix_inject.cpp`。
- **CANN 算子开发**：Ascend C 算子开发指南（AIV 向量流水、`DataCopy`/`DataCopyPad`/`Cast`/`Mul`/`Muls`/`Add`/`Adds`/`Exp`/`Div`/`Duplicate`/`DataCopyExtParams`、`SetFlag`/`WaitFlag`/`PipeBarrier` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
