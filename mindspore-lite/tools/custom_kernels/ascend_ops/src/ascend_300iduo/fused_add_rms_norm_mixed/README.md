# FusedAddRmsNormMixed

## 1 功能说明

`FusedAddRmsNormMixed` 是残差加 + RMSNorm 的混合精度融合算子，面向昇腾 Atlas 300I Duo（dav_m200）上的大模型推理 norm 站点，纯 Vector（AICore）实现：不含 Cube 计算，不需要 device workspace。

该站点原有的部署链是三个算子：

```text
Cast(x: fp16 -> fp32) -> InplaceAddRmsNorm(fp32) -> Cast(y: fp32 -> fp16)
```

这条链要求激活在图中以 fp32 张量 materialize，每个 norm 站点付出两次 Cast 与两轮 fp32 激活读写。本算子把三段折叠成一个 kernel：fp16 激活 `x` 直接读入（提升到 fp32 无损）、fp32 残差流保持 fp32 读写（多层残差累加不能被舍入）、归一化结果在出口只做一次 fp16 舍入。静态 GM 访存为 12 B/元素（读 `x` 2 B + 读 `residual` 4 B + 写 `y` 2 B + 写 `residual_out` 4 B），kernel 的 UB 缓冲预算为 24 B/元素（见 1.2）。

### 1.1 算子语义

设前导维展平为 `M` 行、归约维为 `D`，`gamma` 是长度 `D` 的 fp32 权重，`epsilon` 是属性。逐行按下式计算：

```text
r[m, j]            = residual[m, j] + fp32(x[m, j])            # fp32，x 精确提升
sumsq[m]           = sum_j r[m, j]^2                            # fp32 归约
inv[m]             = 1 / sqrt(sumsq[m] * (1/D) + epsilon)       # fp32，语义即 rsqrt
y[m, j]            = fp16( (r[m, j] * inv[m]) * gamma[j] )      # 出口唯一一次 fp16 舍入
residual_out[m, j] = r[m, j]                                    # fp32 残差，直写
```

- `1/D` 由 host tiling 预计算为 `invD` 下发，kernel 侧不重复求倒数；
- `epsilon` 加在均方（`sumsq / D`）之后、开方之前，属性缺省时取 `1e-6`；
- `inv` 的实现是 `Sqrt -> Reciprocal` 两条 fp32 指令（等价 rsqrt，非查表近似）；
- `y` 的归一化因子与 `gamma` 用两次独立 fp32 乘法完成（逐行 `Muls` 乘行标量、逐行 `Mul` 乘 `gamma` 行），最终只做一次 fp32 到 fp16 的舍入。

### 1.2 实现要点

- **行块执行模型**：一个 block 是 `rowBlock` 行 × `D` 的连续切片，`x` / `residual` / `y` 各一次 `DataCopy`；尾块按实际剩余行数拷贝，不引入 padding 行。
- **连续区间分核**：`totalBlocks = ceil(M / rowBlock)`，第 `k` 个核处理 `[k * totalBlocks / coreNum, (k + 1) * totalBlocks / coreNum)` 的连续 block 区间，区间为空则直接返回；行区间互不相交，无 atomics、无跨核同步。
- **双缓冲流水**：`x`、`residual` 在 MTE2 上 ping-pong，V 处理第 `b` 块时预取第 `b + 1` 块；`y` 在 MTE3 上 ping-pong；`residual_out` 在 pass 1 算出 `r` 后立即异步写出，用独立的 `MTE3 -> V` 事件令牌保证下一块覆盖 fp32 工作 tile 前该拷贝已排空（pass 2 使用独立的 fp32 tile，block 内不再写工作 tile）。
- **两遍结构**：pass 1 为 `Cast(fp16 -> fp32) -> Add(residual) -> 写出 residual_out -> 平方 -> 归约 -> 归一化因子`；pass 2 为 `Muls(inv) -> Mul(gamma) -> Cast(fp32 -> fp16) -> 写出 y`。
- **归约**：`WholeReduceSum` 以 64 个 fp32 lane 为一个 group（`dstRepStride = 1` 使每行 partial 在 dst 上连续），`D / 64` 个 group 用普通 `Add` 累加；随后 `Muls(invD) -> Adds(eps) -> Sqrt -> Reciprocal` 在整块的 `[rows]` fp32 向量上批量完成，一次 `V_S` 回读 `rows` 个标量，避免逐行的标量同步。
- **`gamma` 常驻**：`gamma` 在 Init 时一次拷入 UB（fp32，8 KB 暂存，可容纳 `D <= 2048`），分块循环中不再访存，pass 2 逐行 `Mul` 使用该常驻行向量。
- **UB 预算**：主 tile 24 B/元素（`x` 双缓冲 2 × 2 B + `residual` 双缓冲 2 × 4 B + `y` 双缓冲 2 × 2 B + fp32 工作 tile 4 B + fp32 pass-2 tile 4 B），另有 8 KB `gamma` 暂存与两路 8 元素 fp32 scratch；`rowBlock` 由 host 以 `(UB 总量 - 4 KB 预留 - 96 B scratch) / (24 B × D)` 折算并截断到 8。
- **纯 Vector AICore 任务**：kernel 以 `KERNEL_TYPE_AICORE` 统一任务类型下发，`GetBlockIdx()` 即核号，不需要 AIV-only 任务元数据。
- **混合精度红线**：`x` 的 fp16 到 fp32 走 `Cast(CAST_NONE)` 无损提升；加法、平方、求和、开方与倒数、`gamma` 乘全部在 fp32；内核中不存在 fp16 域的平方或加法，`y` 只在出口舍入一次。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 | `[M..., D]` | `[token..., hidden]` | fp16 激活。ND 注册 + `AutoContiguous`；前导维由 tiling 展平为 `M`，`D` 为存储连续的最后一维。 |
| residual | 必选 | float32 | `[M..., D]` | `[token..., hidden]` | fp32 残差流。必须与 `x` 逐维同形，infershape 与 tiling 双重校验。 |
| gamma | 必选 | float32 | `[D]` | `[hidden]` | RMSNorm 逐列权重，长度必须等于 `D`；Init 时一次拷入 UB 常驻。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | `[M..., D]` | `[token..., hidden]` | 归一化结果，形状镜像 `x`（infershape 推导）；全链唯一一次 fp16 舍入。 |
| residual_out | 必选 | float32 | `[M..., D]` | `[token..., hidden]` | `r = residual + fp32(x)`，形状镜像 `x`；fp32 直写，供下一层残差继续累加。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| epsilon | 可选 | float | 1e-6 | RMSNorm epsilon，加在均方（`sumsq / D`）之后、开方之前。tiling 读取属性值并随 tiling data 下发，缺省取 1e-6。 |

### 2.4 Tiling 数据结构

`tiling_detail::FusedAddRmsNormMixedTilingData` 唯一定义在 `op_kernel/fused_add_rms_norm_mixed_tiling_data.h`，host 侧 `op_host/fused_add_rms_norm_mixed_tiling.h` 直接 include 同一份定义，host tiling 与 kernel 均以限定名通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 引用，host/device 字节布局不会漂移。结构体 `#pragma pack(8)` + `alignas(8)`，头文件内以 `static_assert(sizeof(...) == 32)` 固定大小，含 6 个有效字段与 2 个保留字段。

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际启动的 block dim = min(ceil(M / rowBlock), 平台 AICore 数)，恒 ≥ 1，host 经 `SetBlockDim` 同步下发。 |
| m | uint32_t | 行数 M = 除最后一维外所有维的乘积；host 校验逐维 > 0 且乘积不溢出 uint32。 |
| d | uint32_t | 归一化维 D（64 的倍数，且 ≥ 64）。 |
| rowBlock | uint32_t | 每 block 行数（≥ 1，≤ 8），由 host 按 UB 预算算出；kernel 侧再次钳位到 [1, 8]。 |
| eps | float | 属性 `epsilon` 的落地值，缺省 1e-6。 |
| invD | float | host 预计算的 `1 / D`，kernel 侧不重复求倒数。 |
| reserved0 / reserved1 | uint32_t × 2 | 保留字段，恒为 0，用于保持结构体 32 B 对齐。 |

host tiling 另设 `SetTilingKey(0)`，workspace 长度固定为 0。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | def 只向该 SoC 注册 AICore 配置；纯 Vector 内核以 AICore 统一任务类型下发。 |
| 输入数据类型 | `x` = float16；`residual`、`gamma` = float32 | 固定混合精度组合，def 中单值声明，无其它 dtype 实例。 |
| 输出数据类型 | `y` = float16；`residual_out` = float32 | 与输入组合绑定，infershape 固定推导。 |
| 输入/输出格式 | 全端口 `FORMAT_ND`（含 unknown-shape 格式） | def 开启 `DynamicFormatFlag`；站点两侧生产者与消费者本身就是 ND，不依赖 TransData。 |
| 维度数 | rank ≥ 2，且 `residual` 与 `x` 同 rank | 需要一个行轴与一个归约轴。 |
| `D`（归约维） | `D >= 64` 且 `D % 64 == 0` | 归约以 64 个 fp32 lane 为一个 repeat；tiling 显式拒绝 `D < 64` 与非 64 倍数。 |
| `D` 上限 | `D <= 2048` | `gamma` 以 fp32 常驻 8 KB UB 暂存（8192 B / 4 B = 2048 元素）；更大 `D` 需扩大该缓冲后再支持。 |
| `M`（行数） | 任意正整数，含非整块尾块 | 尾块按实际剩余行拷贝；kernel 以 uint32 记行数，host 校验乘积不溢出。 |
| 形状契约 | `residual` 与 `x` 逐维相等；`gamma` 为 `[D]` 且长度等于 `D` | infershape 校验形状可推导（`gamma` 允许 `-1` 动态标记），tiling 再按具体长度校验。 |
| dynamic shape | 支持 | `DynamicCompileStaticFlag(true)` + `DynamicShapeSupportFlag(true)` + `DynamicFormatFlag(true)`；`DynamicRankSupportFlag` 关闭，要求维度数已知。 |
| 核间协作 | 连续行区间划分，无 atomics、无跨核同步 | 每个 block 只归属一个核；区间为空的核直接返回。 |
| workspace | 0 | 无 device workspace，数据流式经 UB 处理。 |

### 3.2 不支持的场景

- **非 Atlas 300I Duo**：def 未向其它 SoC 注册 AICore 配置，无可用编译产物。
- **bf16 / fp32 激活 / 整型 dtype**：kernel 只实例化 `x` fp16 + `residual`、`gamma` fp32 这一种组合。
- **`D < 64` 或 `D % 64 != 0`**：tiling 返回 `GRAPH_FAILED`，64 lane 归约分组与 UB 对齐均不成立。
- **`D > 2048`**：超出 `gamma` 常驻 UB 暂存上限，不支持。
- **UB 连一行都放不下**（`rowBlock` 折算为 0）：tiling 返回 `GRAPH_FAILED`。
- **rank < 2、`residual` 与 `x` 形状不一致、`gamma` 非 1-D 或长度不等于 `D`**：infershape 与 tiling 均返回 `GRAPH_FAILED`，不会静默降级。
- **前导维出现非正维（含 `-1` 动态占位）**：tiling 需要具体行数，行数计算直接拒绝。
- **NZ 或其它非 ND 格式端口**：def 只注册 ND；上游若产出 NZ，由 GE 插入 TransData。
- **训练 / 反向**：只有推理前向，不含梯度计算。

### 3.3 数值约束与精度说明

- **fp16 到 fp32 无损提升**：`x` 通过 `Cast(CAST_NONE)` 提升到 fp32，fp16 的全部有限值在 fp32 中精确可表示，该步不引入舍入。
- **加法一次 fp32 舍入**：`r = residual + fp32(x)` 是单条 fp32 加法，`residual_out` 就是该 fp32 值原样写出，因此残差流跨层累加不会累积 fp16 舍入误差。
- **归约误差**：`sumsq` 是 `D / 64` 个 group partial 的 fp32 顺序累加，相对误差上界约 `(D / 64) * 2^-24`（`D = 1024` 时约 1e-6 量级）；`Muls` / `Adds` / `Sqrt` / `Reciprocal` 均为 fp32 指令，未使用查表近似。
- **归一化与 `gamma` 分两次 fp32 乘法**：`y = fp16((r * inv) * gamma)`，两次 fp32 舍入与先合并系数再乘的实现在 fp32 内相差不超过 1 ulp（相对约 1e-7），远小于 fp16 输出的半个 ULP（相对约 4.9e-4），只在恰好落在舍入判决边界的元素上可能翻转 1 个 fp16 ULP。
- **出口唯一一次 fp16 舍入**：`y` 由 fp32 `Cast(CAST_NONE)` 到 fp16（round-to-nearest），单次舍入误差 ≤ 0.5 ulp(fp16)，相对误差量级 ≤ 2^-11 约 4.9e-4，与 fp32 算完再 Cast 的链同阶。
- **无 fp16 中间量**：平方、求和、归一化、`gamma` 乘都不经过 fp16，避免 `r` 幅度较小时 fp16 平方下溢到 0 的精度陷阱。
- **逐位可复现**：每行的归约只取决于 `D`（64 lane 分组）与该行数据，与行块划分、核数无关；核间无 atomics，同一输入的结果位模式可复现。
- **非法输入不静默降级**：dtype、形状、`D` 的合法性与 UB 预算全部在 infershape 与 tiling 阶段显式判失败。

## 4 参考资源

- **Ascend C 算子开发指南**：Vector 原语（`Cast` / `Add` / `Mul` / `Muls` / `Adds` / `Sqrt` / `Reciprocal` / `WholeReduceSum`）、`DataCopy`、`TPipe` 缓冲管理与 `SetFlag` / `WaitFlag` 事件模型，<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **语义参照**：CANN 内置 `InplaceAddRmsNorm`（fp32 残差加 + RMSNorm）；本算子与其 fp32 路径语义一致，仅把激活改为 fp16 直读、输出改为单次 fp16 舍入。
- **接入方式**：MindSpore Lite 昇腾自定义算子目录 `tools/custom_kernels/ascend_ops`（`build_all_ops.sh` 产出 `mslite_custom_ops`，推理与转换时该 vendor 需在 `ASCEND_CUSTOM_OPP_PATH` 中可见）。
