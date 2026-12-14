# FusedCausalConvUpdate

## 1 功能说明

`FusedCausalConvUpdate` 是 Gated DeltaNet（GDN，混合线性注意力层）short-conv 在 decode 阶段的融合状态更新算子，面向昇腾 Atlas 800I A2（arch22）推理场景：一次 AIV 向量 kernel 完成 **读取运行中的 `[B, C, K]` 卷积状态 → 与当前 `T` 个 token 拼成因果窗口 → depthwise 卷积（K=4）+ bias + SiLU → 写出 `y` 与新的 `state_out`**。算子支持单 token（`T=1`）以及短块（`T ≤ 8`）decode，`state` 为只读输入，更新后的环形缓冲内容通过独立的 `state_out` 返回。

### 1.1 算子语义

算子接口参数顺序为：输入 `(x, weight, bias, state)`，输出 `(y, state_out)`，无属性参数。输入输出全部为 `bfloat16`、`FORMAT_ND` 连续布局：

- `x`：`[B, C, T]`，按 **batch → channel → token** 排列（注意与 prefill 算子的 `[B, T, C]` 不同，token 维在最后）；
- `weight`：`[C, K]`，逐通道的 `K` 个 tap 权重（tap 维连续）；
- `bias`：`[C]`；
- `state`：`[B, C, K]`，沿最后一维按 **最旧 → 最新** 保存 `K=4` 个卷积输入 tap（tap 维连续）；
- `y`：`[B, C, T]`，形状与 `x` 完全一致；
- `state_out`：`[B, C, K]`，形状与 `state` 完全一致。

对每个 batch `b`、通道 `c` 独立计算。把旧状态中除最旧 tap 外的 `K-1` 项与当前 `x` 拼接成长度 `L = (K - 1) + T` 的窗口，窗口逐项做 4-tap 因果卷积并取最后 `K` 项作为新状态：

```text
# 常量：K = 4（固定）
# 窗口：window 长度 L = (K - 1) + T = T + 3
window[s]         = state[b, c, s + 1],          s = 0 .. K-2      # 丢弃最旧 tap，保留 state[..., 1:3]
window[K - 1 + t] = x[b, c, t],                  t = 0 .. T-1      # 新 token 追加在窗口末尾

# 每个输出 token t = 0 .. T-1：window[t : t+K] 即 t 时刻的 4 个因果输入
acc = 0 (fp32)
for k in 0 .. K-1:
    prod_k = bf16( window[t + k] * weight[c, k] )    # 逐 tap 乘，结果舍入到 bf16
    acc    = acc + fp32(prod_k)                      # fp32 累加
sum_bf16 = bf16(acc)                                 # 4 项和舍入到 bf16
conv     = bf16( fp32(sum_bf16) + fp32(bias[c]) )    # 加 bias 后再舍入到 bf16
y[b, c, t] = bf16( conv * (1 / (1 + exp(-conv))) )   # fp32 计算 SiLU，输出舍入到 bf16

# 新状态：窗口最后 K 项（纯 bf16 拷贝，不做任何算术）
state_out[b, c, j] = window[T - 1 + j],          j = 0 .. K-1
```

语义要点：

- **`T = 1`（常规 decode）**：`window = [state[1], state[2], state[3], x[0]]`，`y` 由这 4 个 tap 卷积得到，`state_out = [state[1], state[2], state[3], x[0]]`，相当于旧状态左移一格并压入新 token。
- **`T = 4`**：`window` 长 7，`state_out = [x[0], x[1], x[2], x[3]]`，旧状态内容被当前块完全替换。
- **`1 < T < 4` / `4 < T ≤ 8`**：`state_out` 依次由旧状态尾部与 `x` 的前若干 token 构成（即 `window[T-1 : T-1+K]`）。
- `state` 与 `state_out` 可以是不同张量；算子不原地修改 `state`，调用方用 `state_out` 替换 `state` 即可完成环形缓冲推进。
- 算子没有 `seq_len`、mask 等可变长度输入：`x` 的全部 `B × C × T` 个元素都参与计算，没有 padding 语义。

### 1.2 实现要点

- **单算子融合 decode 链路**：框架侧 decode 需要“拼窗口 → 逐 tap 乘 → 求和 → 加 bias → SiLU → 切出新状态”多个小算子，每次 decode 都产生多次 kernel launch 与 GM 往返。本算子把窗口重建、卷积、bias、SiLU 和状态推进合并进一个 AIV kernel。
- **AIV-only 向量实现，无 Cube、无 workspace**：depthwise 卷积是逐通道向量运算，不涉及矩阵乘；kernel 声明 `KERNEL_TYPE_AIV_ONLY`，tiling 中 `workspaces[0] = 0`，`tilingKey` 固定为 0。该算子在 Atlas 800I A2 上注册。
- **通道 tile 并行（128 通道/tile）**：通道方向固定按 `TILE_C = 128` 切 tile，每个 work item 负责一个 `(batch, channel tile)`，一次处理该 tile 下全部 `T` 个 token。总 work item 数 `units = B × (C / 128)`，`usedCoreNum = min(units, GetCoreNumAiv())` 同时作为 `blockDim`；核内按 `u = bid; u < units; u += cores` 轮询认领，因此 `B × C/128` 超过 AIV 核数时会串行多轮（例如 `B=64, C=128` 共 64 个 unit）。
- **`[B, C, T]` 行主序 + 列式暂存**：`x`/`y` 的每个通道行内有 `T` 个连续 token，`weight`/`state` 的每个通道行内有 `K` 个连续 tap。核内先把 tile 的整块数据 `DataCopy` 进 UB，再转 FP32，然后用 **`Gather` + 字节偏移索引表**把按通道打包的行拆成逐 tap（权重、旧状态）与逐 token（x）的列向量；输出时再用第二次 `Gather` 把列向量的结果按 `[C, K]` / `[C, T]` 行主序重新交织回打包布局。代码注释说明 `dav_c220` 上 `Scatter` 未实现，因此交织统一用 `Gather` 完成。
- **索引表尽量向量生成**：`ramp` 用一次 `CreateVecIndex` 生成 `0 .. 127` 并按 128 偏移做 3 次 `Adds` 拼成 `0 .. 511`，再用 `Muls`/`Adds`/`ShiftRight` 向量构造权重列索引 `idxW`、状态交织索引 `idxIK`、x 列索引 `idxX`；只有 `T > 1` 时的 y 交织索引 `idxIY` 用标量循环预先写入（`idxIY[i*T + t] = (t*TILE_C + i) * 4` 字节）。标量表写在任何向量访问同一 `TBuf` 之前，并显式插入 `S_V` 事件同步——代码注释记录：若把运行期绑定的 `SetValue` 循环夹在向量写之间，A2 工具链会生成 `V→S/S→V` 同步对导致核死锁。
- **`T == 1` 快路径**：`T = 1` 时 `x` 的 `[C, 1]` 列本身连续，无需 `Gather`，直接 `Muls(..., 1.0)` 复制成 `xcolF[0]`；`y` 也直接 `Cast` 到 `yB` 后写出，跳过 y 的交织 `Gather`。`state_out` 无论 `T` 取何值都走交织路径（`[C, K]` 行主序）。
- **4 tap 展开为逐 tap Mul + 舍入 + 累加**：`ConvSiluColumn` 把 4 个 tap 硬编码展开为 4 次 `Mul` → `CAST_RINT` 到 bf16 → 转回 FP32 → `Add`，随后对累加和再做一次 bf16 舍入、在 FP32 中加 bias 后再舍入；SiLU 在 FP32 中按 `exp(-x) → 1 + exp → 1 / (1 + exp) → x * sigmoid` 计算（倒数用预置的全 1 向量 `onesF` 做 `Div`），最后输出时 `CAST_RINT` 到 bf16。这与 `weight` 的固定 `K = 4` 一致，`WinAt` 也按 4 tap 索引 `window`。
- **单 UB 缓冲、手工偏移**：所有 bf16/fp32 中间量（状态/权重/偏置/x 的 bf16 与 fp32 副本、逐 tap/逐 token 列缓冲、累加与 SiLU 中间量、交织暂存、索引表等）共用同一个 `TBuf<TPosition::VECCALC>`，在 `InitScratch` 里按 `ALIGN = 32` 字节对齐依次 `Take` 出偏移，容量按 `TILE_C = 128` 与 `MAX_T = 8` 静态上界分配。缓冲区在 work item 循环间复用，靠 `MTE2_V`、`V_MTE3`、`MTE3_V`、`MTE3_MTE2` 事件在一个 item 的读-算-写之后串行化下一轮加载。
- **`state_out` 零算术拷贝**：新状态不经过卷积累加，而是用 `Muls(..., 1.0)` 从对应窗口列复制到 FP32 暂存（保持包括有符号零在内的精确位模式），交织后 `CAST_RINT` 回 bf16 写出，因此 `state_out` 与 `x`/`state`/`window` 的对应 bf16 元素逐比特一致。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | bfloat16 | `[B, C, T]` | `[batch, channel, token]` | 当前 decode 步的新 token 输入。`B ≥ 1`；`C > 0` 且为 128 的整数倍；`T ∈ [1, 8]`。按 batch → channel → token 行主序连续存储，最后一维 `T` 为 token 数。 |
| weight | 必选 | bfloat16 | `[C, K]` | `[channel, tap]` | depthwise 卷积权重，`K` 固定为 4；第 0 维必须等于 `C`，第 1 维必须等于 4。每个通道的 4 个 tap 权重连续存放。 |
| bias | 必选 | bfloat16 | `[C]` | `[channel]` | 逐通道偏置，一维长度必须等于 `C`。 |
| state | 必选 | bfloat16 | `[B, C, K]` | `[batch, channel, tap]` | 运行中的卷积状态（环形缓冲），最后一维按 **最旧 → 最新** 保存 `K=4` 个输入 tap。第 0/1/2 维必须分别等于 `B`、`C`、`K`。只读，不会被原地修改。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | bfloat16 | `[B, C, T]` | `[batch, channel, token]` | 每个 token、每个通道的 `silu(conv(window) + bias)`，按 1.1 中逐 tap bf16 舍入链计算。形状必须与 `x` 完全一致（`InferShape` 与 tiling 均校验）。`AutoContiguous` 保证输出连续。 |
| state_out | 必选 | bfloat16 | `[B, C, K]` | `[batch, channel, tap]` | 推进后的新卷积状态，等于窗口最后 4 项 `window[T-1 : T-1+K]`，为对应 bf16 元素的逐比特拷贝。形状必须与 `state` 完全一致（`InferShape` 与 tiling 均校验）。`AutoContiguous` 保证输出连续。 |

### 2.3 属性

无。算子没有属性参数，`tilingKey` 恒为 0。

### 2.4 Tiling 数据结构

host 侧从 `op_host/fused_causal_conv_update_tiling.cpp` 取用 `fused_causal_conv_update_tiling_detail::FusedCausalConvUpdateTilingData`，结构定义位于 `op_kernel/fused_causal_conv_update_tiling_data.h`（host/device 共用同一头文件，`#pragma pack(push, 8)` + `alignas(8)`）。

| 字段 | 类型 | 含义 |
|------|------|------|
| B | int64_t | batch 数（`x` 第 0 维） |
| C | int64_t | 通道数（`x` 第 1 维，`weight` 第 0 维） |
| T | int64_t | 当前处理的 token 数（`x` 第 2 维），范围 `[1, 8]` |
| K | int64_t | 卷积 tap 数（`weight` 第 1 维 / `state` 第 2 维），固定 4 |
| usedCoreNum | int64_t | 参与计算的 AIV 核数 = `min(B × C/128, GetCoreNumAiv())`，同时作为 `blockDim` |

编译期常量在同一头文件的 `fused_causal_conv_update_tiling_detail` 命名空间：`FUSED_CAUSAL_CONV_UPDATE_TILE_C = 128`（通道 tile 宽）、`FUSED_CAUSAL_CONV_UPDATE_NUM_TAPS = 4`（tap 数）、`FUSED_CAUSAL_CONV_UPDATE_MAX_T = 8`（支持的最大 `T`）。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22） | `op_host/fused_causal_conv_update_def.cpp` 仅对 Atlas 800I A2 注册 AICoreConfig。 |
| 输入数据类型 | x / weight / bias / state = bfloat16 | tiling 的 `AllBf16` 逐描述符检查 4 个输入，任何不匹配返回 `GRAPH_FAILED`。 |
| 输出数据类型 | y / state_out = bfloat16 | `InferDataType` 中 `y` 沿用 `x` 的 dtype、`state_out` 沿用 `state` 的 dtype；tiling 同样检查两个输出为 BF16。 |
| 输入格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)`；输出 `AutoContiguous`。kernel 按连续布局线性寻址。 |
| 输入秩 | x=3 维、weight=2 维、bias=1 维、state=3 维 | `GetShapes` 校验 origin shape 秩；`InferShape` 也要求 x 与 state 为 3 维，否则 `GRAPH_FAILED`。 |
| batch B | `B ≥ 1` | 支持多 batch（ST 用例覆盖 `B=1/2/4/64`）；`B < 1` 在 tiling 拒绝。 |
| 通道 C | `C > 0` 且 `C % 128 == 0` | 通道 tile 固定 128；tiling 中 `channels > 0 && channels % TILE_C == 0`，否则 `GRAPH_FAILED`。 |
| token T | `1 ≤ T ≤ 8` | `T < 1` 或 `T > MAX_T(=8)` 在 `CheckDims` 中拒绝。 |
| tap K | 固定 4 | weight 第 1 维与 state 第 2 维都必须为 4，否则 `GRAPH_FAILED`。 |
| 形状一致性 | weight 行数 = C，bias 长度 = C；state = `[B, C, K]`；y 与 x 同形、state_out 与 state 同形 | tiling 逐项校验；`y`/`state_out` 不镜像输入时拒绝，避免越界写。 |
| 动态 shape | 支持 | def 启用 `DynamicCompileStaticFlag`、`DynamicFormatFlag`、`DynamicRankSupportFlag`、`DynamicShapeSupportFlag`，`NeedCheckSupportFlag(false)`；tiling 运行时按实际 `B/C/T/K` 计算 `units` 与 `usedCoreNum`。 |
| workspace | 0 | 纯 AIV 向量算子，`workspaces[0] = 0`。 |
| 任务类型 | `KERNEL_TYPE_AIV_ONLY` | 不使用 Cube/AIC。 |
| AIV 核数 | `GetCoreNumAiv() > 0` | 平台返回 0 核时 tiling 返回 `GRAPH_FAILED`。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

以下场景在 tiling（或前面的 `InferShape`）阶段直接返回 `GRAPH_FAILED`，不会进入 kernel：

- **非 Atlas 800I A2（非 Atlas 800I A2）硬件**：def 没有注册对应平台的 AICoreConfig，找不到编译产物。
- **非 bfloat16 输入输出**：4 个输入或 2 个输出任一 dtype 不是 `DT_BF16`（包括测试中的 fp16 `x`、混合 bf16/fp16、fp32 等）都会被拒绝；op def 本身也只声明了 bf16，`InferShape` 沿用输入 dtype。
- **`T > 8`**：超过短块上限 `MAX_T = 8`（如 `T=9`）直接拒绝。
- **`T < 1`**：`T=0` 等空 token 维拒绝。
- **`K != 4`**：`K=3`、`K=5` 等任意非 4 的 tap 数拒绝（kernel 按 4 tap 展开）。
- **`C` 不是 128 的正整数倍**：`C=192`（虽是 16 的倍数但不是 128 的整数倍）、`C=0` 或非 128 倍数的任意宽度均拒绝。
- **`weight` 行数不等于 `C`**：weight 第 0 维与 `x` 第 1 维不一致时拒绝。
- **`bias` 长度不等于 `C`**：偏置向量长度必须与通道数一致。
- **`state` 形状与 `[B, C, K]` 不一致**：例如 `state` 的 batch 与 `x` 不同、channel 不同或 tap 维不是 `K` 都拒绝。
- **输入/输出秩或秩不匹配**：x/state 不是 3 维、weight 不是 2 维、bias 不是 1 维；或 `y` 与 `x`、`state_out` 与 `state` 形状不完全相同（`InferShape` 与 tiling 的 `SameShape` 均检查）。
- **`B < 1`**：batch 必须至少为 1。
- **空指针/平台信息缺失**：`TilingContext`、tiling data、`PlatformInfo`、任一 shape 描述符或 workspace 获取失败时返回 `GRAPH_FAILED`。
- **非 ND 分形布局**：算子按连续的行主序 `[B, C, T]` / `[B, C, K]` 寻址，不处理 `FRACTAL_NZ` 等分形格式。
- **变长 / padding / mask**：没有 `seq_len` 之类接口，无法跳过 padding token；需要裁剪序列时由调用方自行切片后传入。
- **训练 / 反向**：仅前向推理，无梯度计算。

### 3.3 数值与精度说明

- **逐点复刻 eager bf16 计算链**：kernel 刻意在每一步引入 bf16 舍入点，而不是把整段链路留在 FP32（见 `ConvSiluColumn`）：

  1. 每个 tap 乘积 `window[t+k] * weight[c,k]` 在 FP32 中计算后 `CAST_RINT` 到 bf16 再转回 FP32（对应 eager 路径的 bf16 `Mul`）；
  2. 4 个乘积用 FP32 累加，累加和 `CAST_RINT` 到 bf16（对应 PyTorch 低精度 `sum` 以 FP32 累加、输出 bf16）；
  3. 累加和与 bias 在 FP32 中相加，再 `CAST_RINT` 到 bf16 得到卷积结果（对应两个 bf16 值相加后输出 bf16）；
  4. SiLU 在该 bf16 卷积值上以 FP32 计算 `x * (1 / (1 + exp(-x)))`，输出时 `CAST_RINT` 到 bf16（对应 `F.silu` 在 bf16 张量上计算）。
- **`state_out` 逐比特精确**：`state_out` 只从窗口做 bf16 复制（FP32 暂存后 `CAST_RINT` 回 bf16，`Muls(1.0)` 保留有符号零），没有任何算术运算，ST 用例用原始 16 位位模式比较要求 100% 逐位一致；即使 `x`/`weight`/`bias` 含 inf/nan，`state_out` 的拷贝语义也不受卷积路径影响。
- **`y` 的误差界与 ST 门限**：ST 用例对 `y` 与 `state_out` 均要求 NRMSE ≤ `2e-2`，当参考能量不低于 `1e-6` RMS 时还要求余弦相似度 ≥ `0.999`；`state_out` 另加逐比特一致门限。测试覆盖零输入、极小值、大值、极大值（`huge` × `large` 权重）、尖峰、常量、正负交替、负值、整行零以及 inf/nan（ABNORMAL 仅检查完成不崩溃）等数据模式。
- **SiLU 溢出边界**：当卷积结果非常负时 `exp(-x)` 可能上溢为 inf，此时 `1 / (1 + inf) = 0`，`y` 为 0（或 bf16 有符号零），与 FP32 语义一致；kernel 使用逐元素 `Exp` + `Adds(1.0)` + `Div` 计算 sigmoid，与测试 golden 的 `1 / (1 + exp(-conv))` 一致。
- **窗口边界无越界**：`WinAt` 在窗口索引 `s < K-1` 时取旧状态列 `scolF[s+1]`（即 `state[..., 1..3]`），`s ≥ K-1` 时取新 token 列 `xcolF[s-(K-1)]`；`T ∈ [1, 8]` 时 `t+k` 最大为 `T-1+3 ≤ 10`，对应最大窗口长度 11，与 `MAX_T = 8` 的静态上界匹配。`T = 1` 时 `state[..., 0]` 被丢弃且不参与读取（`scolF` 只在 `k ≥ 1` 时 Gather）。

## 4 参考资源

- **相关算子**：[`FusedCausalConvSilu`](../fused_causal_conv_silu/README.md)（prefill 侧 causal conv + bias + SiLU + `conv_state` 提取；本算子为 decode 侧的短块状态更新版本，布局与状态语义不同）。
- **验证用例**：[test_fused_causal_conv_update.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_fused_causal_conv_update.py)，覆盖部署形状（`C=2048/4096`, `T=1/4/8`、多 batch）、边界（`C=128/384/8192`、`T` 全程扫描、`B=64` 多核轮询）、状态内容（全零/非规格化/负零/尖峰/常量/大值）、数据模式（零/极小/大/极大/尖峰/交替/负值/整行零/inf/nan）以及 `T` 越界、`T=0`、`K=3/5`、`C=192`、weight 行数不匹配、state batch 不匹配、fp16 输入等拒绝用例。
- **CANN 算子开发**：Ascend C 算子开发指南（AIV 向量流水、`DataCopy`/`Cast`/`Gather`/`Mul`/`Add`/`Exp`/`Div`/`Muls`/`Adds`/`CreateVecIndex` 等原语与硬事件同步），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
