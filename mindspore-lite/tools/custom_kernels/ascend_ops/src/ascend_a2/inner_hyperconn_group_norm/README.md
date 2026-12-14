# InnerHyperconnGroupNorm

## 1 功能说明

`InnerHyperconnGroupNorm` 是 hyper-connection 分组 RMS Norm 的前向算子，面向昇腾 Atlas 800I A2 推理场景。它将最后一维 `cols = numStreams * group_size` 切成 `numStreams` 段连续 stream，对每段 `group_size` 个 lane 独立做 RMS 归一化，并且每段使用 `gamma` 中对应的一段权重。原 eager 路径为 `[.., numStreams, group_size]` 视图上的 `numStreams` 次 `npu_rms_norm` 加一次 `torch.stack`，本算子用单个 AIV kernel 一次完成。

### 1.1 算子语义

输入 `hyper_input` 的逻辑形状为 `[..., cols]`（前导维全部展平为 `rows` 行，`rows = Π` 除最后一维外的所有维度，`cols` 为最后一维宽度），`gamma` 为 `[cols]`，二者均为 bf16。算子参数 `group_size` 满足 `cols = numStreams * group_size`。对每一行、每个 stream `s ∈ [0, numStreams)`（即最后一维的连续区间 `[s*group_size, (s+1)*group_size)`），记 `x_s = fp32(x[..., s*group_size : (s+1)*group_size])`、`gamma_s = fp32(gamma[s*group_size : (s+1)*group_size])`：

```text
sq_s   = x_s * x_s                                      # fp32 平方
sum_s  = tree_reduce(sq_s)                              # halving-interval Add 折到 64 lane + 一次 64-lane WholeReduceSum
rstd_s = 1 / sqrt(sum_s * (1 / group_size) + eps)       # Sqrt + Div（不是 Rsqrt）
out_s  = bf16( (x_s * rstd_s) * gamma_s )               # 全程 fp32，最后仅一次 bf16 舍入
```

输出 `normed` 与 `hyper_input` 形状、dtype 完全相同，每个元素只依赖其所在 stream 的 `group_size` 个输入及对应 `gamma` 片段，各 stream 之间互不影响。

**API 契约**：

- 输入顺序：`(hyper_input, gamma)`，均为必选输入；
- 输出顺序：`(normed)`，唯一必选输出；
- 属性：`group_size`（int64，默认 2048）、`eps`（float，默认 1e-6）；
- 所有张量均为 bf16、ND 连续布局（`AutoContiguous`）；`gamma` 必须为一维 `[cols]`。

### 1.2 实现要点

- **单算子替代多 kernel eager 链**：eager 路径按 stream 发起 `numStreams` 次 `npu_rms_norm`（并额外产生 `torch.stack` 与前导视图），每层前向需要多次 kernel launch 和中间结果的 DRAM 往返。本算子单次 launch 将所有 stream 的归一化合并：每行一次 MTE2 载入、一次向量计算段、一次 MTE3 写回，`gamma` 每核只载入并转 fp32 一次。
- **AIV-only 向量实现，无 Cube、无 workspace**：所有计算都是逐元素/规约向量运算，没有矩阵乘。kernel 以 `KERNEL_TYPE_AIV_ONLY` 编译，`workspaces[0] = 0`。
- **行分块并行**：所有前导维展平为 `rows`，按 `rowsPerCore` 切成连续 row block，block 以 `bid += usedCoreNum` 轮询分给各 AIV 核；`rowsPerCore = min((ubSize - fixedUb) / perRowUb, 8)`（`HGN_MAX_ROWS_PER_CORE = 8`），`usedCoreNum = min(GetCoreNumAiv(), ceil(rows / rowsPerCore))`。`rowsPerCore < 1` 或 UB 预算不足时 tiling 直接拒绝。
- **逐 stream 平方和规约复刻 CANN rms_norm 的 `ReduceSumHalfInterval` 顺序**：先对 `group_size` 做 fp32 `Mul` 得到 `sq`；当 `group_size > 64` 时，取不超过 `group_size` 的最大 2 的幂 `body`，若 `tail = group_size - body > 0` 则先把尾部 `sq[0:tail] += sq[body:body+tail]`（尾部折叠），随后 `body` 不断折半并做 `Add(sq[0:body], sq[0:body], sq[body:2*body])`，直到窗口缩到 64 lane，最后对 64 lane 调一次 `WholeReduceSum`。每个 stream 的标量结果写到 `rstdPacked[s]` 的连续元素位置，`numStreams` 个 stream 汇总在同一个 packed 向量上。
- **rstd 在 packed 向量上批量求值**：对 `rstdPacked` 的 `numStreams` 个元素依次做 `Muls(× 1/group_size)`、`Adds(+ eps)`、`Sqrt`、`Div(ones / sqrt)`（ones 为 64 lane fp32 常量 1.0）。这里刻意使用 `Sqrt` + `Div` 而不是 `Rsqrt`，以对齐 `npu_rms_norm` 的数值路径；`avgFactor = 1/group_size` 在 host tiling 中算好后随 tiling 传入，避免 kernel 内标量除法。
- **Brcb 广播 rstd**：`Brcb(rstdFill, rstdPacked, repeatTimes=numStreams, {1, 8})` 把 packed 结果按 8-lane fp32（32 B）块展开；`numStreams` 个 stream 的 rstd 分别位于第 `s` 个 8-lane 块。apply 阶段的 `Mul` 用 `BinaryRepeatParams` 设置 `src1BlkStride = 0`、`src1RepStride = 0`，让每个 stream 的 64-lane 窗口重复读取本 stream 的 8-lane rstd 块，不需要把 rstd 展开成 `[cols]`。热循环内无 V↔S 标量往返。
- **apply 顺序与舍入点**：先 `Mul(xF, xF, rstdBlock)`（fp32），再 `Mul(xF, xF, gammaF)`（fp32），即 `(x · rstd) · gamma`；bf16 输入用 `Cast(..., CAST_NONE)` 无损升到 fp32，整个链路只在最后 `Cast(..., CAST_RINT)` 做一次 round-to-nearest-even 的 fp32→bf16 下转。`CAST_NONE` 的 fp32→bf16 下转在 dav_c220 上不产生指令，必须用 `CAST_RINT`。
- **单缓冲 UB 与显式偏移布局**：所有缓冲区共享一个 `TBuf<TPosition::VECCALC>`，`InitScratch` 按 32 B 对齐（`UB_ALIGN_BYTES = 32`）依次排布：`gammaB[cols]` bf16、`gammaF[cols]` fp32、`onesV[64]` fp32、`rstdPacked[ns + 8]` fp32、`rstdFill[ns * 8 * 8]` fp32、`xB[cols]` bf16（行载入暂存，同时复用为输出暂存）、`xF[cols]` fp32、`sq[groupSize]` fp32。`rstdPacked` 预留 `ns + 8` 个元素、`rstdFill` 预留 `ns * 64` 个 fp32，对应 `Brcb` 的完整写入足迹（每个 repeat 写 8 个 32 B 块）。
- **host/device 共享 UB 布局常量**：`HGN_ALIGN_LANES`、`HGN_ONES_LANES`、`HGN_BRCB_BLK`、`HGN_BF16_BYTES`、`HGN_FP32_BYTES` 等全部定义在 host/device 共用的 `inner_hyperconn_group_norm_tiling_data.h` 中，tiling 的 UB 预算公式与 kernel 的 `InitScratch` 使用同一组常量，不会漂移。
- **跨队列同步**：除 MTE2→V、V→MTE3、MTE3→V 外，还在每行结束时显式做 `V_MTE2` 与 `MTE3_MTE2` 等待，保证下一行的 MTE2 载入不会在 V 读完暂存或本行 MTE3 写回完成前覆盖共享的 `xB` 缓冲区。当前为单缓冲，未做 ping-pong 双缓冲。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| hyper_input | 必选 | bfloat16 | 任意秩 ≥ 1，最后一维为 `cols`，如 `[cols]`、`[rows, cols]`、`[B, T, cols]`、`[B, T, D, cols]` | `[..., num_streams, group_size]` | 待归一化的输入。kernel 将所有前导维展平为 `rows = prod(shape[:-1])`，只按 `[rows, cols]` 线性寻址；最后一维按 `num_streams = cols / group_size` 切成等宽连续 stream。`rows ≥ 1`、`cols ≥ 1`，且所有前导维必须为具体值。 |
| gamma | 必选 | bfloat16 | `[cols]` | `[num_streams * group_size]` | 逐元素权重，`num_streams` 段 `group_size` 与 `hyper_input` 最后一维的 stream 一一对应（模型中为把 `1+w` 偏移合并后的逐 stream gamma）。必须为 1 维且长度等于 `cols`，tiling 会拒绝其它秩或长度。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| normed | 必选 | bfloat16 | 与 `hyper_input` 相同 | `[..., num_streams, group_size]` | 逐 stream RMS 归一化结果；`InferShape` 直接镜像输入形状，`InferDataType` 固定输出 BF16。`AutoContiguous` 保证连续存储。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| group_size | 可选 | int64 | 2048 | 每个 stream 的宽度。必须满足 `group_size ≥ 64`、`group_size % 64 == 0`、`cols % group_size == 0`；`InferShape` 阶段要求 `group_size ≥ 1` 且（已知 `cols` 时）`cols % group_size == 0`。 |
| eps | 可选 | float | 1e-6 | 加到均方上的微小常数：`rstd = 1 / sqrt(mean + eps)`。tiling 在属性指针为空时回退为 `1e-6F`，不做数值范围校验（ST 覆盖 `eps = 0.0` 与 `eps = 1e-2`）。 |

### 2.4 Tiling 数据结构

host 侧 `InnerHyperconnGroupNormTilingData` 与 device 侧镜像结构体共用 `op_kernel/inner_hyperconn_group_norm_tiling_data.h`，位于 `inner_hyperconn_group_norm_tiling_detail` 命名空间，`#pragma pack(8)` + `alignas(8)`，静态断言大小固定为 56 字节。

| 字段 | 类型 | 含义 |
|------|------|------|
| rows | int64_t | 展平后的总行数 `prod(shape[:-1])`（即 `B*T*...`） |
| cols | int64_t | 最后一维宽度 `= numStreams * groupSize` |
| groupSize | int64_t | 每个 stream 的宽度（属性 `group_size`） |
| numStreams | int64_t | stream 数量 `cols / groupSize`，取值 1..16 |
| rowsPerCore | int64_t | 每个 row block 的行数，`min((ubSize - fixedUb) / perRowUb, 8)` |
| usedCoreNum | int64_t | 实际参与计算的 AIV 核数 `min(aivNum, ceil(rows / rowsPerCore))`，同时作为 `blockDim` |
| eps | float | 归一化 epsilon |
| avgFactor | float | `1.0F / groupSize`，host 预计算的 fp32 常数 |

编译期常量（同头文件 `inner_hyperconn_group_norm_tiling_detail`）：`HGN_ALIGN_LANES = 64`（规约/向量窗口 lane 数）、`HGN_MAX_ROWS_PER_CORE = 8`（每核 row block 行数上限）、`HGN_MAX_STREAMS = 16`（stream 数上限）、`HGN_ONES_LANES = 64`（fp32 ones 缓冲区长度）、`HGN_BRCB_BLK = 8`（每个 32 B 块的 fp32 lane 数）、`HGN_BF16_BYTES = 2`、`HGN_FP32_BYTES = 4`。tiling.cpp 另有 `HGN_UB_SLACK = 1024`（对齐与 Level-0 API scratch 余量），kernel 侧有 `UB_ALIGN_BYTES = 32`。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2 | def 只在 Atlas 800I A2 上注册 AICoreConfig；无其它平台编译产物。 |
| 输入数据类型 | hyper_input / gamma = bfloat16 | tiling 对两个输入描述符逐一校验 `DT_BF16`，不匹配返回 `GRAPH_FAILED`。 |
| 输出数据类型 | normed = bfloat16 | tiling 校验输出描述符为 `DT_BF16`；`InferDataType` 固定写回 `DT_BF16`。 |
| 输入/输出格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)` + `AutoContiguous()`；tiling 未额外校验布局枚举。 |
| 输入形状 | 任意秩 ≥ 1，前导维均为具体值且乘积 `rows ≥ 1`，最后一维 `cols ≥ 1` | kernel 按 `[rows, cols]` 展平处理；任意前导维 < 0 或 `rows < 1` / `cols < 1` 在 tiling 拒绝。 |
| gamma 形状 | 1 维，长度为 `cols` | tiling 要求 `gamma` 的 `GetDimNum() == 1` 且 `GetDim(0) == cols`。 |
| group_size | ≥ 64 且为 64 的整数倍，且整除 `cols` | 规约在 64-lane fp32 窗口上运行；`group_size < 64`、`group_size % 64 != 0`、`cols % group_size != 0` 均在 tiling 拒绝。 |
| numStreams | 1..16 | `numStreams = cols / group_size`；大于 `HGN_MAX_STREAMS = 16` 拒绝（`Brcb` repeatTimes 为 uint8 且固定 UB 随 `numStreams` 增长）。 |
| UB 预算 | `fixedUb + perRowUb ≤ ubSize` | `fixedUb = cols*4 + cols*2 + (64 + ns + 8)*4 + ns*8*8*4 + 1024`，`perRowUb = cols*2 + cols*4 + groupSize*4`；Atlas 800I A2 上 `ubSize = 196608` B（192 KiB）。溢出或算得 `rowsPerCore < 1` 时拒绝。 |
| rowsPerCore | 1..8 | 先按 UB 计算，再截断到 `HGN_MAX_ROWS_PER_CORE = 8`。 |
| 动态 shape | def 声明动态编译/格式/秩/Shape 标志；但 tiling 只接受具体形状 | `DynamicCompileStaticFlag`、`DynamicFormatFlag`、`DynamicRankSupportFlag`、`DynamicShapeSupportFlag` 均置 true，`InferShape` 对动态 `-1` 维透传，但 tiling 明确拒绝前导维 `< 0` 以及 `cols < 1`，因此运行时需在 tiling 前解析出具体形状。 |
| 任务类型 / workspace | `KERNEL_TYPE_AIV_ONLY`，workspace = 0 | 纯 AIV 向量算子，`tilingKey` 恒为 0，`workspaces[0] = 0`。 |

### 3.2 不支持的场景（tiling 阶段 `GRAPH_FAILED`）

以下情形在 tiling 函数中显式返回 `ge::GRAPH_FAILED`：

- **秩为 0 或入参缺失**：`context` / `hyper_input` shape / `gamma` shape / 属性表 / 输入输出描述符 / 平台信息 / tiling data / workspace 指针为空，或 `dimNum < 1`。
- **前导维为动态或非法**：任一前导维 `< 0`（“concrete-shape kernel: leading dims must be known”）；或展平后 `rows < 1`；或 `cols < 1`（动态最后一维也会被此条件拒绝）。
- **group_size 非法**：`group_size < 64`（r01：32）、`group_size % 64 != 0`（r02：96）、`cols % group_size != 0`（r03：`cols=2048, group_size=192`）。注意 `InferShape` 阶段只校验 `group_size ≥ 1` 与 `cols % group_size == 0`，64 对齐/下限在 tiling 才检查。
- **numStreams 超过 16**：`cols / group_size > 16`，例如 `cols = 1088, group_size = 64` 得到 `ns = 17`（r04）。
- **dtype 非 BF16**：任一输入或输出不是 `DT_BF16`（r08：`hyper_input` 为 fp16）。
- **gamma 形状非法**：秩不为 1（r05：`[1, 2048]`）或长度不等于 `cols`（r06：`[2112]` 对 `cols = 2048`）。
- **UB 容量不足**：`fixedUb + perRowUb > ubSize`，或可用行数不足 1 行。例如 `cols = group_size = 32768`（r07）与 `cols = group_size = 13888`（r09）均溢出；在 `ubSize = 196608`、`ns = 1` 下，最大可接受 `cols = 12160`（`fixedUb = 74532`、`perRowUb = 121600`，合计 196132 B），下一个 64 对齐宽度 12192 合计 196644 B 被拒绝。
- **平台信息异常**：`platformInfo` 为空或 `GetCoreNumAiv() == 0`。
- **非 A2 硬件 / 非 ND 布局 / 训练反向**：算子只针对 Atlas 800I A2 前向；kernel 按连续 `[rows, cols]` 线性寻址，不处理分形布局；无反向梯度。

### 3.3 数值与精度说明

- **全程 fp32 计算、单次 bf16 舍入**：bf16 输入与 gamma 通过 `Cast(..., CAST_NONE)` 精确升到 fp32；平方、求和、均值、`Sqrt`、`Div`、两次乘法全部为 fp32；仅最终输出做一次 `CAST_RINT`（round-to-nearest-even）到 bf16，对应 `torch .to(bfloat16)` 的语义。中间不做任何额外的 bf16 重舍入。
- **rstd 计算路径**：`rstd = 1 / sqrt(sum * avgFactor + eps)`，采用 `Muls(avgFactor) → Adds(eps) → Sqrt → Div(ones, ...)`，不用 `Rsqrt`。实测原始硬件 `Rsqrt` 与参考路径差异极大（仅 81.7% 逐位一致），不能替换。
- **规约顺序**：平方和按 `ReduceSumHalfInterval` 风格先折叠非 2 的幂尾部，再逐级折半到 64 lane，最后做一次 64-lane `WholeReduceSum`；ST golden 用同样的尾部折叠 + 折半 + 64-lane 平衡树仿真该顺序，内部 64-lane 树的微小求和顺序差远小于 bf16 输出量化步长。
- **乘法律顺序**：apply 阶段固定为 `(x · rstd) · gamma`。在同设备对比中这是三种可选顺序里最接近参考链的：prefill 形状下 `(x·rstd)·gamma` 有 67 个 lane 翻转 1 ulp，`(x·gamma)·rstd` 为 205 个 lane，`x·(rstd·gamma)` 为 248 个 lane；fp64 oracle 判定该残差无系统偏差（37:30），属于参考 `npu_rms_norm` 内部 fp32 舍入路径带来的末位 ulp 噪声。
- **实测精度**（对照逐字复现上述顺序的 torch/fp32 参考链）：`[1, 4608, 8192] gs=2048` 最大绝对误差 1 个 bf16 ulp（1.56e-2），平均绝对误差 6.8e-9，37,748,736 个 lane 中 68 个差 1 ulp；`[1, 64, 8192]` 中 524,288 个 lane 仅 2 个差 1 ulp；小尺寸/奇数行 `[1, 37, 8192]` 与 `ns=8`（`gs=1024`）逐位一致。
- **ST 判定门槛**：精度用例以 `nrmse ≤ 1e-2` 为准；当参考输出 RMS ≥ `1e-6` 时同时要求 `cosine ≥ 0.999`（低于该能量地板时 subnormal 量级输出只以 nrmse 判定）。`inf`/`nan` 输入用例为 ABNORMAL，仅要求 kernel 正常完成。数据模式覆盖全零、常量、零行、tiny/small（eps 主导）、denormal、large/huge、spike、alternating、负 gamma、denormal gamma、`eps=0`、大 `eps` 等。
- **零行与 eps**：均值按 fp32 计算，`eps` 直接参与 `mean + eps`；tiling 不对 `eps` 做范围校验。当 `eps = 0` 且某 stream 全零时公式本身会出现 `1/sqrt(0)`，需要调用方按模型配置保证 eps 取值（ST 的 `eps=0` 用例输入为常规分布）。

## 4 参考资源

- **算子来源**：替换 Lite Boost 适配层 `model.py::_fused_grouped_rms_norm_forward`（`[.., numStreams, group_size]` 视图上的多次 `npu_rms_norm` + `torch.stack`），数值顺序对齐 CANN recipes `rms_norm` 系列。
- **算子实现**：
    - `op_host/inner_hyperconn_group_norm_def.cpp`：算子原型（输入/输出/属性登记、A2 AICoreConfig）；
    - `op_host/inner_hyperconn_group_norm_infershape.cpp`：`InferShape` / `InferDataType`；
    - `op_host/inner_hyperconn_group_norm_tiling.cpp` + `..._tiling.h`：tiling、UB 预算与拒绝条件；
    - `op_kernel/inner_hyperconn_group_norm.cpp` + `..._tiling_data.h`：AIV kernel 与 host/device 共享 tiling 结构、常量。
- **验证用例**：[test_inner_hyperconn_group_norm.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_inner_hyperconn_group_norm.py)，覆盖部署形状（prefill/decode/奇数行/ns=8）、边界（`group_size` 64/192/320/4096、`ns=1/16`、`rows=1/8/9`、最大 UB 边界 `cols=12160`、rank 1/4）、tiling 拒绝矩阵（9 个非法场景）以及数据模式/eps 扫描。
- **CANN 算子开发指南**：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>（Ascend C 向量 API：`Cast`/`Mul`/`Add`/`Muls`/`Adds`/`Sqrt`/`Div`/`WholeReduceSum`/`Brcb`/`DataCopy` 及 MTE/V 队列事件同步）
