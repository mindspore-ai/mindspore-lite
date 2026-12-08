# FusedModulatedResidualLayerNorm

## 1 功能说明

`FusedModulatedResidualLayerNorm` 是 DiT 子层尾部的纯 Vector（AICore）融合算子，面向昇腾 Atlas 300I Duo（dav_m200）。算子把「残差 + 门控调制 → LayerNorm → 调制缩放」整条访存受限链折叠为**一个 kernel、一次 2 读 + 2 写**（`x1, x2 → r, y`），并且**从不物化 `[M, N]` 的调制张量**：`gate`/`scale` 始终以 `[2, N]` 的形式驻留，每核只在 `Init` 阶段读一次。LayerNorm 不带 gamma/beta 仿射（等价 gamma=1、beta=0），统计量在内核内以 fp32 完成。

### 1.1 算子语义

给定残差 carry-in `x1`、子层输出 `x2`、按行选择的门控表 `gate` 与缩放表 `scale`，前导维展平为 `rows` 行、行长 `N`，逐行 `m`、逐通道 `j`：

```text
sel(m)   = 1 if m < split_row else 0                 # 行 1 = text，行 0 = image
r[m,j]   = fp16( x1[m,j] + x2_scale · tanh(gate[sel(m),j]) · x2[m,j] )
mean[m]  = (1/N) · Σ_j r[m,j]                        # fp32 累加
var[m]   = (1/N) · Σ_j (r[m,j] - mean[m])^2          # biased（除以 N）
rstd[m]  = 1 / sqrt(var[m] + epsilon)
y[m,j]   = fp16( fp16( (r[m,j] - mean[m]) · rstd[m] ) · fp16(1 + scale[sel(m),j]) )
```

其中：

- `r` 以 **fp16 舍入后的值**同时作为 `r` 输出与统计输入；`y` 的两次舍入（LayerNorm 结果先落 fp16，再与 `fp16(1+scale)` 做 fp16 乘法）是图契约的一部分，见 3.3。
- `x2` 仍携带上游 AllReduce 载荷的 1/16 预缩放，部署值 `x2_scale=16.0` 将其抵消；`gate` 输入**未做 tanh**、`scale` 输入**未做 1+**，两者均在内核内一次性建表。
- `gate` 的第二维就是行长 `N`：tiling 以它为准反解行数与存储布局，`x1`/`r`/`y` 的行长必须与之相同。
- 两输出与 `x1` 同形同 dtype（infershape 逐维镜像 `x1` 的形状，dtype 跟随 `x1`）；NZ 存储视图由端口格式交给 GE 推导。

### 1.2 实现要点

- **单遍访存 / 双输出**：每个字节只碰一次（读 `x1`/`x2`、写 `r`/`y`）。`r` 在残差算出后立即写出，其 MTE3 与统计、LayerNorm 重叠，`r` 不回读 GM。
- **行块条带分核 + 输入双缓冲**：`R` 行一块，`blocks = ceil(rows/R)` 按整数区间条带分核，核 `b` 处理 `[b·blocks/coreNum, (b+1)·blocks/coreNum)`；`kSets=2` 套输入 tile 使得第 `k` 块计算/存储期间预取第 `k+1` 块的 `x1`/`x2`，`MTE3→MTE2` 事件保证复用前排空。输入 tile 兼作 `r`（x2 tile）与 `y`（x1 tile）的 fp16 暂存，不额外分配输出 tile。
- **调制表每核一次**：`eg = tanh(gate[row]) · x2_scale` 常驻 fp32 表、`es = fp16(1 + scale[row])` 常驻 fp16 表，各 2 行，每核只从 GM 读 `4·N` 个 fp16 值。tanh 以 `(e^{2x}−1)/(e^{2x}+1)` 展开，输入先夹到 ±8.8，Exp 按 2048 lane 分块（该 SoC 的 Exp 在 16384 lane 会静默返回 0）。两行表各占独立 TBuf，行选择走运行时分支，不用元素偏移视图。
- **两遍法统计 + 硬件 8-lane 梯子**：pass1 求 `mean`，pass2 中心化后求平方和得 `var`；每级 `BlockReduceSum` 把 8 个 lane 折成 1（count-form、一条指令一级），剩余 `land` 段再用短 Add 链折叠。每块只有 2 次 V→标量回读（mean、rstd）。
- **rstd 数值路径**：`sum·(1/N) + epsilon → Sqrt → Reciprocal` 得到种子，再跑两轮 Newton 精炼；`R` 行的整条链在 `R·8` 个连续 slot lane 上一次算完（未被写入的 pad lane 停在 eps 不动点，链上有限且从不读取）。
- **NZ / ND 双存储路径**：NZ 存储下一行 = `N/16` 段 16 fp16（32B），段距 `m1t·512B`，行基址 `(p·n1·m1t + m/16)·256 + (m%16)·16`，每行一次 strided `DataCopyParams`（load：`blockCount=N/16, blockLen=1, srcStride=m1t·16−1, dstStride=0`，store 反向；`blockLen`/stride 的单位是 32B 块）；ND 走整块连续拷贝。同一个 kernel 实例按 `tiling->isNz` 运行时分派：tiling 从 Desc format 与 origin/storage shape 联合判定，aclnn 直调时可能只报告逻辑 `[M, N]` 存储形状，此时按 16 行分形向上取整得到 `rows`（仅支持二维形态，带前导 prefix 时拒绝）。
- **UB 预算与 R 选择**：footprint = `kSets·2·R·N` fp16（输入双缓冲）+ `2·R·N` fp32（work/scratch）+ `2·N` fp32（eg）+ `2·N` fp16（es）+ `3·[R,8]` fp32（slot）+ 512B 对齐余量，在候选 `R ∈ {8,7,6,5,4,3,2,1}` 中取满足 200KB−4KB 预算且 `R·N ≤ 16384` 的最大值；host tiling 与 kernel 的 `ClampRowBlock` 使用同一公式（tiling 值偏大时 kernel 只会下调 R）。N=4096 选 R=2，N=2048 选 R=5。
- **无 workspace / 纯 Vector**：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE)`，无 Cube、无 device workspace（`ws[0]=0`）；空核（`myRows_==0`）在 `Process()` 直接返回，`Init` 也在分配缓冲前返回。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | float16 | `[P..., M, N]`；NZ 存储为 `[P..., n1, m1t, 16, 16]` | `[prefix..., rows, hidden]` | 残差 carry-in。前导维在 tiling 中展平为 `rows`，行长 `N` 取 `gate` 第二维。 |
| x2 | 必选 | float16 | 与 `x1` 逐维相同的存储形状 | `[prefix..., rows, hidden]` | 子层输出，携带 1/16 预缩放；与 `x1` 使用同一套行寻址，tiling 校验两者存储形状一致。 |
| gate | 必选 | float16 | `[2, N]`（ND） | `[2, hidden]` | 门控表，行 0 = image、行 1 = text；**未做 tanh**。 |
| scale | 必选 | float16 | `[2, N]`（ND） | `[2, hidden]` | 缩放表，行选择同上；**未做 1+**。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| r | 必选 | float16 | 与 `x1` 同形同格式 | `[prefix..., rows, hidden]` | 残差和（下一次子层的 hidden），单次 fp16 舍入；`AutoContiguous`。 |
| y | 必选 | float16 | 与 `x1` 同形同格式 | `[prefix..., rows, hidden]` | 归一化 + 调制输出，双次 fp16 舍入；`AutoContiguous`。 |

两输出的 shape 由 `*_infershape.cpp` 逐维镜像 `x1` 的逻辑形状得到，dtype 跟随 `x1`；维度数为 0 的输入直接 `GRAPH_FAILED`。

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| epsilon | 可选 | float | 1e-5 | LayerNorm epsilon，加在 biased 方差上后再开方取倒数。 |
| split_row | 必选 | int | 无 | 行选择分界：`[0, split_row)` 取 `gate`/`scale` 行 1（text），其余取行 0（image）；tiling 将其钳到 `[0, rows]`。 |
| x2_scale | 可选 | float | 1.0 | 折入 `tanh(gate)` 的预缩放；部署值 16.0，用于抵消 AllReduce 载荷的 1/16 预缩放。 |

aclnn 接口由 opbuild 从 OpDef 生成，参数顺序为**全部输入 → 全部属性 → 全部输出**：

```text
aclnnFusedModulatedResidualLayerNormGetWorkspaceSize(
    x1, x2, gate, scale, epsilon, split_row, x2_scale, r, y, &workspaceSize, &executor)
```

### 2.4 Tiling 数据结构

host 侧 `FusedModulatedResidualLayerNormTilingData`（`op_host/fused_modulated_residual_layer_norm_tiling.h`）与 device 侧镜像结构体（`op_kernel/fused_modulated_residual_layer_norm_tiling_data.h`）必须**字节一致**，共 48B，且位于全局命名空间（CANN tiling 宏要求），两侧均带 `static_assert` 尺寸校验；采用 `#pragma pack(8)` + `alignas(8)`。内核经 `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 逐字读取该结构体，布局不可漂移。

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际启动的 block dim（min(行块数, AIV 核数)）。 |
| rows | uint32_t | 展平后的行数（NZ 下为 `prefix·m1t·16`，含 pad 行）。 |
| hidden | uint32_t | 行长 N（等于 `gate`/`scale` 第二维，16 的倍数）。 |
| rowBlock | uint32_t | 每个条带块的行数 R ∈ {1..8}。 |
| splitRow | uint32_t | 行选择分界，已钳到 `[0, rows]`。 |
| isNz | uint32_t | 1 = `x1`/`x2`/`r`/`y` 为 FRACTAL_NZ 存储，0 = ND。 |
| m1t | uint32_t | NZ 行分形数（存储维 d−3）；ND 为 0。 |
| reserved0 | uint32_t | 保留字段，保持结构体 48B 对齐。 |
| epsilon | float | LayerNorm epsilon。 |
| x2Scale | float | 折入 tanh 的预缩放。 |
| invHidden | float | `1.0f / N`，用于 mean/var 的除法。 |
| reserved1 | float | 保留字段，保持结构体 48B 对齐。 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | 纯 Vector AICore，无 Cube；AICore 配置只注册该 SoC，其它 SoC 未适配。 |
| 数据类型 | 六个数据端口全部 float16 | 统计、调制表与中间量在内核内为 fp32。 |
| 端口格式 | `x1`/`x2`/`r`/`y` 共用一个格式常量（ND 注册）；`gate`/`scale` 固定 ND | `DynamicFormatFlag(true)`：同一 kernel 在运行时同时支持 ND 与 FRACTAL_NZ 存储，NZ 由 tiling 按 Desc format 与 origin/storage shape 判定。 |
| 行长 N | `N % 16 == 0` 且 `16 ≤ N ≤ 7136` | 该 SoC 无 `DataCopyPad`，行基址与 NZ 段需 32B 对齐；上界由整行驻留的 UB 预算（R=1）决定。 |
| 行数 rows | 任意 32 位行数，且 `rows·N ≤ 0x7FFFFFFF` | ND 下 `rows` 为 `x1` 前导维乘积；NZ 下 `rows = prefix·m1t·16`，pad 行 garbage-in-garbage-out。 |
| 形状契约 | `gate`/`scale` 严格 `[2, N]`；`x2` 存储形状与 `x1` 逐维相同 | tiling 显式校验，不匹配直接失败。 |
| 拷贝参数上限 | `N/16 ≤ 65535` 且 `m1t·16−1 ≤ 65535` | `DataCopyParams` 的 `blockCount` 与 stride 是 uint16。 |
| 分核 | `blockDim = min(ceil(rows/R), AIV 核数)` | 行块按整数区间条带划分，尾块行数由 `RowsInBlock` 限制。 |
| workspace | 0 | 输入直接流式读入，无 device 中间缓冲。 |

### 3.2 不支持的场景

- **`N % 16 != 0`、`N < 16`、`N > 7136`**：tiling 直接 `GRAPH_FAILED`。32B 对齐不可满足（无 `DataCopyPad`），且整行无法驻留 UB。
- **`gate`/`scale` 不是 `[2, N]`**（rank 或维长不符）：tiling 拒绝。
- **`x2` 与 `x1` 存储形状不一致**：tiling 拒绝，两者必须共用同一套行寻址。
- **NZ format + 非二维逻辑存储形状**：Desc 声明 FRACTAL_NZ 但逻辑存储形状带前导 prefix 时拒绝，逐 prefix 的行 padding 未建模。
- **动态 shape（含 -1 维）**：tiling 需要 `gate` 第二维与 `x1` 前导维的具体数值，`-1` 档不会进入 tiling。
- **`rows·N > 0x7FFFFFFF`**：拒绝，避免 32 位行/列寻址回绕。
- **非 fp16 输入输出、带 gamma/beta 的 LayerNorm、训练/反向**：不在算子契约内（无 affine 输入端口，仅推理前向）。

### 3.3 数值约束与精度说明

- **fp16 双重舍入是契约**：`r` 由 fp32 中间量单次舍入落 fp16，统计与 LayerNorm 都读这个舍入后的值；`y` 先对 LayerNorm 结果做一次 fp16 舍入，再与 `fp16(1+scale)` 做 fp16 乘法并再次舍入。fp16×fp16 的乘积在 fp32 中精确，单次 RN 舍入与「fp32 乘 + Cast」等价，因而双舍入结果只依赖该硬件的 fp16 乘法舍入为 round-to-nearest-even。
- **统计口径**：均值与方差都在 fp32 中按两遍法计算（先 mean 再中心化平方和），归约顺序是 8-lane vcgadd 梯子 + 残余短 Add 链；与任何串行参考实现的差异仅为归约顺序引入的 fp32 舍入，量级在 fp32 epsilon 附近。
- **rstd 精度路径**：该 SoC 的 `Sqrt`/`Reciprocal` 精度约 2^-8.5，故 `1/sqrt(var+eps)` 先取种子再跑两轮 Newton 精炼（`err' ≈ 1.5·err²`），最终落到 fp32 舍入精度。
- **tanh 近似**：以 `(e^{2x}−1)/(e^{2x}+1)` 展开并先把输入夹到 ±8.8；`|gate| > 8.8` 时 `tanh` 已饱和到 ±1，截断误差在 fp16 输出上不可见。Exp 按 2048 lane 分块是平台约束（该 SoC 的 Exp 在 16384 lane 会静默返回 0），分块不改变逐元素结果。
- **零方差与 pad lane**：常量行的 `var = 0`，`var + epsilon = epsilon`，`rstd = 1/sqrt(epsilon)` 有限；批量 rstd 链中未被写入的 slot pad lane 停在 eps 不动点，链上全程有限且从不被读取。
- **调制表精度**：`eg` 为 fp32（tanh 与 `x2_scale` 都在 fp32 中完成），`es` 按图契约先算 `fp32(scale) + 1` 再落 fp16；两张表只在 `Init` 阶段构建一次，不随数据块变化。
- **与图链的舍入差异**：`r` 在 fp32 中一次算完再单次舍入，省去了图链在每个 op 边界的多次 fp16 舍入，差值在若干 fp16 ULP 量级；而 `y` 的舍入序列与图链一致，故下游看到的是同一条 LayerNorm + 调制语义。

## 4 参考资源

- **CANN 算子开发**：Ascend C 算子开发指南（`DataCopy`/`DataCopyParams`、count-form 向量指令、`BlockReduceSum`、事件与 barrier 模型），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **同仓库同类实现**：`src/ascend_300iduo/fused_add_rms_norm_smooth_quant/`（8-lane 梯子统计、in-place 两操作数向量写法的同款纪律）、`src/ascend_300iduo/fused_rms_norm_nz/`（NZ 行 gather/scatter、fp32 统计、Newton rsqrt 的同类写法）。
