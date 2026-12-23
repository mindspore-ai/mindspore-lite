# InnerDynamicQuant

## 1 功能说明

`InnerDynamicQuant` 是面向昇腾 Atlas 300I Duo（dav_m200）推理场景的逐 token 对称动态量化算子，移植自 CANN 内置 `DynamicQuant` 的 300I Duo 实现并作为 MindSpore Lite 自定义算子使用。

### 1.1 算子语义

给定输入张量 `x`，算子沿最后一维计算逐行绝对值最大值，对每一行独立完成动态量化：

```text
row_max = max(abs(x), dim=-1)          # 每行一个最大值，fp32 归约
scale   = row_max / 127                # fp32，每行一个值（尾部补齐到 8 的倍数）
y       = round(x * 127 / row_max)     # int8，形状与 x 相同
```

其中 `row_max` 是每个 token（即每个逻辑行）在最后一维上的绝对最大值。内核在计算 `y` 期间会在 UB 的 scale 缓冲区中保留原始 `row_max`，在把 scale 写回 GM 之前再乘以 `1 / 127`，因此算子最终输出的 `scale` 张量为 `row_max / 127`。全零行的 `scale` 置为 `0`（由 `DYNAMIC_QUANT_EPSINON = 1e-12` 保护，避免除零）。

`smooth_scales` 与 `group_index` 在 Atlas 300I Duo 上为保留字段，内核不读取、不参与计算；接入侧如需平滑量化，应在调用本算子之前先对 `x` 应用平滑系数。

### 1.2 实现要点

- **多内核路径分派**：host 侧根据行切分方式、是否存在尾行以及整行是否放得下 UB 选择三个内核之一（align / unalign / large），通过 tilingKey（10100 / 11000 / 11001）在 kernel 入口完成分派。
- **UB 自适应切分**：每个核按 `numCopyRow`（8 的倍数）行作为一个 UB tile 处理，`numCopyRow` 由 UB 容量与 `H` 反推并做上限收敛；当 8 个整行不再能放入 UB 时进入 large 路径，按列分块处理（fp16 列块宽度上限 4096，fp32 为 2048，平台报告更小 UB 时按实际容量收缩）。
- **FP32 暂存 CAST 策略**：Atlas 300I Duo 上没有直接的 fp32 -> int8 向量 CAST，fp32 输入先以 `CAST_NONE` 转为 fp16 暂存，再以 `CAST_ROUND` 转为 int8；在 dav_m200 上 fp32 -> fp16 必须使用 `CAST_NONE` 或 `CAST_ODD`，其他舍入模式会触发断言并静默不写目标缓冲区。
- **UB 预算修正**：在保留上游 fp16 预算公式的基础上，按实际同时分配的输入双缓冲、int8 输出、scale 缓冲以及行临时缓冲重新核算 tile 行数，避免窄列宽区间（如 H 在 2944~3072 附近）对 UB 的超额占用。
- **按 dtype 组合特化二进制**：OpDef 声明 fp16、fp32 两组位置对齐的 dtype 组合并开启 `DynamicFormatFlag(true)`，opbuild 为每组组合生成独立内核二进制；运行时按节点 `x` 的 dtype 选择对应二进制，dtype 不进入 tilingKey。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 / float32 | `[..., H]`（秩 ≥ 2） | `[rows, H]` | 待量化输入，ND 格式；前导维展平为 `rows`，最后一维 `H` 为量化归约维，必须为 32 的倍数。 |
| smooth_scales | 可选 | float16 / float32 | `[H]` | `[H]` | 保留输入，Atlas 300I Duo 内核忽略；dtype 组合与 `x` 对应。 |
| group_index | 可选 | int32 | `[E]` | `[E]` | 保留输入，Atlas 300I Duo 内核忽略。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | int8 | 与 x 相同 | 与 x 相同 | 量化结果，ND 格式，形状镜像 `x`。 |
| scale | 必选 | float32 | `[RoundUp8(rows)]` | `[RoundUp8(rows)]` | 一维扁平张量，每行一个 scale；`rows` 为 `x` 前导维乘积，长度向上补齐到 8 的倍数，尾部补 0。 |

unalign / large 内核以 32 B（8 个 fp32）为一组拷出 scale，因此 `scale` 的声明长度需要覆盖补齐后的行数。当 `rows % 8 != 0` 时，末尾 `RoundUp8(rows) - rows` 个元素为 0 填充，消费方必须忽略。

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| dst_type | 可选 | int64 | 2（DT_INT8） | 输出 `y` 的数据类型；当前仅支持 `2`（DT_INT8），其他值在 infershape 与 tiling 阶段直接拒绝。 |

### 2.4 Tiling 数据结构

host 侧与 device 侧的 `DynamicQuantTilingData` 必须**字节一致**，二者均声明于 `idq_tiling_detail` 命名空间并以限定名引用，采用 `#pragma pack(8)` + `alignas(8)`，总大小为 240 字节（26 个 `uint32_t` + 17 个 `int64_t`）。

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 参与计算的核数（优先取 AIV 核数，取不到时回退到 AI Core 核数） |
| rowLen | uint32_t | 行宽，等于 `sizeH` |
| sizeH | uint32_t | 输入最后一维 `H` |
| sizeX | uint32_t | `H` 按输入元素对齐向上取整（fp16 按 16 元素、fp32 按 8 元素） |
| sizeZOut | uint32_t | `H` 按 int8 向量 32 B 对齐向上取整 |
| sizeCopyRow | uint32_t | `numCopyRow` 向上取整到 8 的倍数 |
| numCopyRow | uint32_t | 每个 UB tile 处理的行数（8 的倍数） |
| ubSize | uint32_t | 目标平台 UB 容量（字节） |
| innerLoopEle | uint32_t | large 路径的列分块宽度（非 large 路径为 0） |
| innerLoopTimes | uint32_t | `sizeH / innerLoopEle` |
| innerLoopTail | uint32_t | `sizeH % innerLoopEle` |
| numHeadCore | uint32_t | 处理额外一个完整 tile 的核数 |
| numTailCore | uint32_t | 处理常规数量 tile 的核数 |
| numHeadTimes | uint32_t | head 核上的完整 tile 数 |
| numTailTimes | uint32_t | tail 核上的完整 tile 数 |
| numLastTailRow | uint32_t | 所有完整 tile 处理后剩余的不完整尾行数 |
| alignType | uint32_t | 0 表示 align 路径，1 表示 unalign 路径 |

其余 `uint32_t` 字段（`headCoreNum`、`rowPerHeadCore`、`rowPerTailCore`、`multiRowNumHeadCore`、`multiRowNumTailCore`、`groupNum`、`alignGroupNum`、`hasSmooth`、`unused`）以及 17 个 `int64_t` 逐通道模板字段（`totalBatchLen`、`mLen`、`mBlockSize`、`mTailBlockSize`、`mBlockNum`、`nLen`、`nBlockSize`、`nTailBlockSize`、`nBlockNum`、`nBaseSize`、`nBaseLoopNum`、`blockPerHead`、`blockPerTail`、`totalBlockNum`、`batchBlockSize`、`batchTailBlockSize`、`batchBlockNum`）在 300I Duo 上未使用，仅为保持与上游结构体布局一致而保留。

kernel 分派使用的 tilingKey 如下：

| tilingKey | 内核路径 | 触发条件 |
|-----------|----------|----------|
| 10100 | align | 行数可被 `numCopyRow` 整除、无尾行、`H` 满足对齐且整行可放入 UB |
| 11000 | unalign | 存在不完整尾行或 `H` 不满足分组对齐，但整行仍可放入 UB |
| 11001 | large | 8 个整行无法放入 UB（256 KB UB 下 fp16 约 `H > 5470`、fp32 约 `H > 3200`），按列分块处理 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo（dav_m200） | 仅针对该平台实现与编译，不包含其他 SoC 配置。 |
| 输入数据类型 | x、smooth_scales 为 float16 / float32；group_index 为 int32 | 按 OpDef 中 fp16、fp32 两组位置对齐的 dtype 组合编译独立内核二进制。 |
| 输出数据类型 | y = int8；scale = float32 | `dst_type` 仅允许 2（DT_INT8）。 |
| 输入格式 | `FORMAT_ND` | 支持由前导维展平得到的任意行数（秩 ≥ 2），不改变 y 的形状。 |
| 输入秩 | ≥ 2 | 至少包含一个行维和一个量化归约维 `H`。 |
| 最后一维 H | `H > 0` 且 `H % 32 == 0` | `H` 不满足 32 对齐时 tiling 失败并返回 `GRAPH_FAILED`。 |
| 行数 rows | `rows` 为前导维乘积 | 行数在各核间按 `numCopyRow` tile 均匀切分，余数由 head 核多承担一个 tile。 |
| 形状 | 静态 shape | 当前 tiling 直接读取静态 shape 计算切分；存在未知维的动态 shape 会被拒绝。 |
| 大列宽 H | 自动进入 large 列分块路径 | 8 个整行放不下 UB 时自动切换，无需调用方额外配置。 |
| workspace | 0 字节 | host tiling 不申请设备 workspace。 |

### 3.2 不支持的场景

- **非 Atlas 300I Duo 硬件**：未添加其他平台的 `AICoreConfig`，部署到其他平台会找不到编译产物。
- **不支持的输入类型/格式**：`x` 非 float16 / float32（如 int8、bfloat16）、非 ND 格式（如 NZ）均会被拒绝。
- **秩小于 2**：一维及以下输入无法定义逐行归约方向，infershape 与 tiling 均返回失败。
- **`H` 非 32 的倍数或 `H <= 0`**：tiling 直接返回 `GRAPH_FAILED`。
- **`dst_type != 2`**：仅支持输出 int8，其他取值在 infershape 与 tiling 阶段拒绝。
- **动态 shape**：当前 tiling 依赖静态形状，含未知维的形状不支持。
- **`smooth_scales` / `group_index` 实际生效**：在 300I Duo 上仅做接口兼容与占位，内核不会执行平滑量化或分组量化；平滑缩放需在接入层预先处理。
- **非对齐 UB 列块**：若平台 UB 过小导致 large 路径推导出的列分块宽度不足 32 个元素，tiling 返回 `GRAPH_FAILED`。

### 3.3 float32 分发注意事项

OpDef 声明两组 dtype 组合（先 fp16、后 fp32）并开启 `DynamicFormatFlag(true)`，opbuild 会为每组组合生成独立内核二进制。GE 默认的 `force_fp16` dtype 选择优化会在存在 fp16 组合时把 float32 的 `x` 改写为 float16，导致节点静默走到 fp16 内核。若需要实际执行 fp32 内核，转换时应保持原始精度，例如使用 `precision_mode=enforce_origin`（或等价配置 `must_keep_origin_dtype`）。

### 3.4 数值约束与精度说明

- **归约与缩放链**：`row_max` 在 fp32 下完成归约；`scale = row_max * fp32(1/127)`，量化乘数为 `fp32(127) / row_max`。
- **全零行处理**：当 `row_max <= 1e-12` 时，`scale` 输出为 0，量化乘数取 0，`y` 为 0。
- **fp16 输入的乘法精度**：fp16 `x` 的量化乘法在 fp16 下进行；极小的非规格化行可能使乘数上溢为 inf，在该平台上 `CAST_ROUND` 会将正负 inf 饱和到 int8 边界，并将 `0 * inf` 产生的 NaN 转为 0。
- **fp32 输入的量化链**：fp32 `x` 的量化乘法在 fp32 下进行，随后经 fp16 暂存 CAST（`CAST_NONE`）与 int8 `CAST_ROUND` 输出。
- **scale 尾部填充**：`scale` 长度按 8 个元素对齐，尾部填充元素固定写 0，不参与上层计算。

## 4 接入说明

在 ONNX 图中可通过 Custom 节点接入本算子：

```python
g.op("Custom", x, type_s="InnerDynamicQuant",
     input_names_s=["x"], output_names_s=["y", "scale"],
     output_num_i=2, input_index_i=[0], dst_type_i=2, outputs=2)
```

其中 `scale` 缓冲长度需按 `RoundUp8(prod(x.shape[:-1]))` 分配，以覆盖 8 元素补齐后的行数。
