# FusedQKNormRopeInterleaved

## 1 功能说明

`FusedQKNormRopeInterleaved` 是逐头 RMSNorm（qk_norm）+ GPT-J 交织（interleaved）RoPE + BSH→BNSD 转置的融合算子，面向昇腾 Atlas 300I Duo（dav_m200）的 DiT 推理场景，纯 Vector 内核（AICore 任务）。它把每层 q、k 各自的分解链（每层 q、k 各调用一次）：

```text
q = rms_norm(x, gamma_q, eps)       # 沿最后一维 head_dim=128 归一，gamma 长 128、跨头广播
q = rope_interleaved(q)             # 相邻维 (2i, 2i+1) 配对旋转
q = q.transpose(1, 2).to(fp16)      # [B,S,Nh,D] -> [B,Nh,S,D]
```

压缩为单 kernel：输入 `[B, S, H]` 的 Q 或 K，输出直接写 `[B, Nh, S, D]` fp16，转置融合进写出，不产生中间 BSH 张量。

### 1.1 算子语义

给定 `x [B, S, H]`、`gamma [D]`、`cos/sin [S, A]`（`H = Nh·D`，`A = D/2 = 64`），对每个 batch、序列位置与头：

```text
for b in [0, B), s in [0, S), h in [0, Nh):
    x_h[d] = x[b, s, h*D + d],  d in [0, D)
    rms    = rsqrt( mean_{d}(x_h[d]^2) + eps )
    u[d]   = x_h[d] * rms * gamma[d]
    y[b, h, s, 2*i]   = u[2*i]   * cos[s, i] - u[2*i+1] * sin[s, i]
    y[b, h, s, 2*i+1] = u[2*i]   * sin[s, i] + u[2*i+1] * cos[s, i]
```

其中 `i ∈ [0, A)`，`gamma` 逐道、跨头广播；cos/sin 是完整的 `[S, A]` 表，同一 `(cos[s,i], sin[s,i])` 同时作用于 `(2i, 2i+1)` 两个输出道。配对方式为 GPT-J 的**相邻偶奇维配对**，与 rotate-half（NeoX，把 D 的前后两半配对）不是同一语义。输出为 BNSD 行主序 `[B, Nh, S, D]` fp16。

### 1.2 实现要点

- **分核与分块**：tile = `(b, s0)`，即一个 batch 的连续 16 行；tile 数 = `B·ceil(S/16)`，`blockDim = min(tile 数, AIV 核数)`（下限 1），核间按 `tid = blockIdx; tid += coreNum` 取 tile。每个 tile 内遍历该 16 行的全部 `Nh` 个头，cos/sin 每 tile 只载入、转 fp32、折表一次，跨头复用。尾 tile 的有效行数为 `rows = S − s0 ∈ [1, 16]`，只载入/写出有效行。
- **搬入口径**：每个头一次 strided GM→UB `DataCopy`，`blockLen = D`、行间 `srcGap = H − D`（均以 32B 块计），rows 行在 UB 内连续；各头的源区间拼起来正好覆盖 tile 的 16 行 × H 连续段。每个头一次 `rows·D` 个 fp16 的连续 UB→GM 写出，目标偏移 `((b·Nh + h)·S + s0)·D`，即 BNSD 布局。
- **行归约（沿 D=128）**：先在 fp32 算逐元素平方，再用整 tile `BlockReduceSum`（counter mask）把每个 32B 块坍缩成一个 lane，128→16→2 个部分和/行，最后用 `PairReduceSum` 把相邻两 lane 合成 1 个/行，逐行平方和连续落在 UB 行缓冲。归约全程以 32B 对齐基址访问，不做非对齐的子块折叠。
- **invRms 链**：host 侧预算 `invD = 1/D`；先 `Muls` 得逐行均值，再 `Adds` 加 epsilon，然后原生 `Rsqrt` + 1 次 Newton 迭代（`y·(1.5 − 0.5·x·y²)`），把逐行反均方根误差收敛到约 1e-5 量级。逐行缩放采用一次 `V_S` 回读 + 每行 `Muls(D)` 的广播方式，`rows` 行只回读一次标量。
- **gamma 折入旋转表**：每核启动时载入 `gamma [D]`（fp16 输入先转 fp32），并用 `GatherMask` 的偶数/奇数预设 pattern 拆成 `gammaE/gammaO` 两张 64 通道表；每个 tile 生成 `cE = gammaE·cos`、`sE = gammaE·sin`、`cO = gammaO·cos`、`sO = gammaO·sin` 四张 fp32 表，跨该 tile 的所有头复用。这样每头省去 2·D 次 gamma 乘法，且 gamma 与 cos/sin 的乘不会引入额外舍入。
- **交织配对（无逐元素置换）**：用 `GatherMask` 的偶数/奇数 pattern 把 `u` 按 `d` 的奇偶拆成 `xE/xO` 两个各 `A = 64` 值/行的紧凑缓冲，再用 6 条 fp32 plain 运算（4 次 `Mul` + 1 次 `Sub` + 1 次 `Add`）得到 `outE = u_even·cE − u_odd·sO`、`outO = u_even·sE + u_odd·cO`。
- **回交织与 BNSD 写出**：even/odd 结果在同一舍入点分两条 `Cast` 落 fp16，打包进一个 `[rows, 2A]` 缓冲（每行前 64 列 even、后 64 列 odd）；一次 `TransDataTo5HD`（8 个 16×16 分组）沿 16 lane 把 `[16, D]` 转成 `[D, 16]`（尾 tile 的填充 lane 不写回），再用 block 粒度、`dstRepStride = 2` 的 `Muls` 把 pair 块按 `(2i, 2i+1)` 摆回自然序，第二次 `TransDataTo5HD` 转回 `[16, D]` 写入输出缓冲。BSH→BNSD 的转置完全融合在写出路径，不产生独立 Transpose 或 workspace。
- **流水与同步**：xIn 与输出缓冲各双缓冲；每个头单元为“strided 载入 → fp32 计算 → 连续写出”，head h 计算完立即预取 h+2，使载入、计算、写出重叠。跨 pipe 仅 MTE2→V、V→MTE2、V→MTE3、MTE3→V 四个方向，每个方向按缓冲各配 2 个 event 通道，全程严格 1:1 set/wait，tile 末尾按已 arm 的通道 drain。V 区内指令按发射序执行，只在归约链、`GatherMask` 拆分与 `V_S` 标量回读前后设 barrier/事件。
- **数值路径与 UB 预算**：tiling 的 `dtypeFlag` 选择 kernel 的 `TIn = float / half` 单一模板实例；fp16 输入在载入后一次 `Cast` 到 fp32，fp32 输入原地计算。平方、均值、rsqrt、归一化、RoPE 全部在 fp32 完成，输出只做一次 fp16 舍入。全部暂存驻留 UB（fp16 输入路径约 85 KB，fp32 输入路径约 81 KB），不申请 device workspace。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 / float32 | `[B, S, H]` | `[batch, seq, heads·head_dim]` | Q 或 K 的 BSH 行主序张量；同一 token 的 `Nh` 个头依次排列，头内 `D=128` 维独立归一。`H = Nh·D`。 |
| gamma | 必选 | float16 / float32 | `[D]` | `[head_dim]` | qk_norm 逐通道仿射权重，跨头广播；一维、长度等于 `D = 128`，同时作为 `D` 的派生来源。 |
| cos | 必选 | float16 / float32 | `[S, A]` | `[seq, head_dim/2]` | GPT-J 交织旋转余弦表，`A = D/2 = 64`；numel 必须等于 `S·A`，kernel 按线性偏移取行。 |
| sin | 必选 | float16 / float32 | `[S, A]` | `[seq, head_dim/2]` | GPT-J 交织旋转正弦表，与 cos 同形同 dtype。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | `[B, Nh, S, D]` | `[batch, heads, seq, head_dim]` | BNSD 行主序，`AutoContiguous`；每个头一段连续 `S·D` 数据，可直接作为 Attention 的 BNSD 输入，无需额外 TransData。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| num_heads | 可选 | int64 | 0 | 头数 `Nh`。0 表示由 `H/D` 派生；正数与形状推导结果交叉校验，不一致或为负则 tiling 拒绝。 |
| head_dim | 可选 | int64 | 0 | 头维 `D`。0 表示由 gamma 长度派生；正数必须等于 gamma 长度且为 128，为负则 tiling 拒绝。 |
| epsilon | 可选 | float | 1e-6 | RMSNorm epsilon，加在逐行均方后、`Rsqrt` 前。 |
| interleaved | 可选 | int64 | 1 | 只接受 1（GPT-J 相邻配对）；其它值 tiling 拒绝，保留为后续 RoPE 形态的占位。 |

### 2.4 Tiling 数据结构

host 侧 `tiling_detail::FusedQKNormRopeInterleavedTilingData`（`op_host/fused_qk_norm_rope_interleaved_tiling.h`）与 device 侧同名镜像结构（`op_kernel/fused_qk_norm_rope_interleaved_tiling_data.h`）必须**字节一致**：两侧均 `#pragma pack(8)`、device 侧额外 `alignas(8)`，两侧均 `static_assert(sizeof(...) == 40)`；结构体位于 `tiling_detail` 命名空间，kernel 侧由 `REGISTER_TILING_DEFAULT` 以限定名注册，布局不可漂移。

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际启动的 block dim，= min(`ceil(S/16)·B`, AIV 核数)，下限 1。 |
| b | uint32_t | batch 数 `B`（x 的前导维）。 |
| s | uint32_t | 序列长度 `S`（cos/sin 的行数）。 |
| h | uint32_t | x 的行宽 `H = Nh·D`。 |
| nh | uint32_t | 头数 `Nh`。 |
| d | uint32_t | 头维 `D`，本版本固定 128。 |
| epsilon | float | RMSNorm epsilon。 |
| invD | float | `1/D`，host 侧预算，用于逐行均值。 |
| dtypeFlag | uint32_t | 输入精度标志：0 = float32，1 = float16；kernel 据此选择模板实例。 |
| rowBlock | uint32_t | 每 tile 行数 = 16（vnchwconv 的 lane 数）。 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | def 仅注册该 SoC 的 AICore 配置；kernel 以 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE)` 运行纯 Vector 任务。 |
| 输入数据类型 | x/gamma/cos/sin 同为 float16 或同为 float32 | tiling 校验四端口 dtype 一致；输入 dtype 决定 kernel 模板实例。 |
| 输出数据类型 | y 固定 float16 | infershape 固定输出 dtype，tiling 校验。 |
| 格式 | 全端口 `FORMAT_ND` | def 声明 ND、`DynamicFormatFlag(true)` 与 `softsync.flag=true`；输入按 row-major 连续偏移读取。 |
| x 形状 | `[B, S, H]`，秩 3 | infershape/tiling 校验秩；`B`、`S`、`H` 均为正整数且不超过 `UINT32_MAX`。 |
| head_dim | `D = 128`（`A = 64`） | 由 gamma 长度派生；kernel 的归约梯子与 16-lane 转置按该值手写。 |
| gamma | 秩 1，长度等于 `D` | infershape/tiling 校验；同时作为 `D` 的派生来源。 |
| cos/sin | numel = `S·A = S·64` | 契约形状 `[S, A]`；kernel 按线性偏移取行。 |
| 属性 | 四项均可缺省（`num_heads=0`、`head_dim=0`、`epsilon=1e-6`、`interleaved=1`） | 0 表示按形状派生，正数做交叉校验；GE 图节点可整组不携带属性。 |
| 动态 shape | def 打开 `DynamicCompileStaticFlag`、`DynamicShapeSupportFlag`、`DynamicRankSupportFlag`，关闭 `NeedCheckSupportFlag` | tiling 在运行期按具体输入形状推导；运行期 x 秩须为 3、各维须为正。 |
| 尾块 | `S % 16 != 0` | 尾 tile 只处理 `rows = S − s0` 个有效行（1..16），不读写填充行。 |
| workspace | 0 | 全部暂存驻留 UB，`GetWorkspaceSizes(1)[0] = 0`。 |

### 3.2 不支持的场景

- **`D != 128`**：kernel 的归约梯子、`GatherMask` 拆分与 16-lane 转置均按 `D=128`、`A=64` 编写，tiling 显式拒绝。
- **`x` 秩不为 3 或 `gamma` 秩不为 1**：infershape/tiling 均按 `[B, S, H]` 与 `[D]` 的契约校验，拒绝其它秩。
- **维度非法**：`B`、`S`、`H` 任一非正；`H % D != 0`（即 `H != Nh·D`）；维值超过 `UINT32_MAX`（tiling 拒绝而不截断）。
- **gamma 长度不等于 `D`，或 cos/sin 的 numel 不等于 `S·A`**：tiling 显式拒绝。
- **混合 dtype 或其它 dtype**：x/gamma/cos/sin 必须同为 float16 或同为 float32，y 必须为 float16；bfloat16、int8、float32 输出等组合不被接受。
- **非 ND 或非连续输入**：接口只注册 `FORMAT_ND`，kernel 按 row-major 线性偏移读取，不支持分形/非连续布局。
- **`interleaved != 1`**：只实现 GPT-J 相邻配对；属性为负或与形状矛盾的 `num_heads/head_dim` 同样被 tiling 拒绝。
- **其它 SoC**：AICore 配置只注册该 SoC，未适配其它平台。
- **rotate-half（NeoX）语义**：本算子固定相邻 `(2i, 2i+1)` 配对，不覆盖把 D 前后两半配对的 RoPE 形态。
- **训练/反向**：仅推理前向的纯 Vector 任务，不含梯度计算。

### 3.3 数值约束与精度说明

- **fp32 统计红线**：平方、逐行均值、rsqrt、归一化与 RoPE 全部在 fp32 完成，输出只在最末端做一次 fp16 舍入；被替换的分解链通常在 fp16 上做 `x·invRms` 中间乘，本算子少一次中间舍入。
- **invRms 误差**：`invD` 由 host 预算（避免逐行除法），`Rsqrt` 后再做 1 次 Newton 迭代，逐行反均方根的相对误差约 1e-5，远小于 fp16 输出的量化步长。
- **行平方和**：每行只在固定 `D=128` 个 fp32 值上归约，归约树结构固定，累加误差可忽略；不涉及跨核或跨 tile 的归约。
- **gamma 折表的等价性**：`y` 的计算等价于先做 `u = x·rms·gamma` 再做相邻配对旋转；kernel 把 gamma 折进 cos/sin 表，只改变 fp32 乘法的结合顺序，差异在 1 ulp fp32 量级，最终由 fp16 舍入主导。
- **输出舍入**：`Cast` 使用 `CAST_NONE`（round-to-nearest）转 fp16；超出 fp16 表示范围时按 IEEE 规则溢出为 ±inf，不做饱和钳制。
- **epsilon 与极端输入**：epsilon 需为正；kernel 不对 `mean + eps <= 0` 做保护，此类输入会使 `Rsqrt` 产生 inf/NaN，属于输入契约之外。
- **确定性**：归约树、tile 到核的分配与写出顺序均固定，无原子操作与跨核通信；同一输入重复执行结果逐位一致。

## 4 参考资源

- **Ascend C 算子开发指南**：Vector 原语（`Mul`/`Muls`/`Add`/`Sub`/`Rsqrt`/`Cast`/`GatherMask`/`BlockReduceSum`/`PairReduceSum`/`TransDataTo5HD`）与 event/barrier 模型，<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **CANN 内置算子语义**：`RmsNorm`（沿最后一维的 RMSNorm）与 RoPE 类算子（常见实现为 rotate-half，与本算子的 GPT-J 相邻配对语义不同）。
- **GPT-J 相邻配对 RoPE**：公开实现中的 `(2i, 2i+1)` 配对方式（与 rotate-half 的区别），<https://github.com/huggingface/transformers>
