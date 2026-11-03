# InnerMatmulV3

## 1 功能说明

`InnerMatmulV3` 是 Cube-only 稠密矩阵乘算子，把 CANN 内置 `MatMulV3` 的算子语义搬进本仓的 `mslite_custom_ops` vendor 包，面向 MindSpore Lite 昇腾 Atlas 800I A2 云侧推理场景，用于 LLM 的 Linear 层（QKV 投影、O 投影、MLP 三个投影、lm_head 等）。

要搬它而不直接用内置 `MatMulV3` 的原因只有一个：CANN 为 `MatMulV3` 提供了预编译 kernel，但**没有注册图模式下的 InferShape / InferDataType**，转换器（`InferShapePass`）报缺少 `custom infer_datatype func`，于是该类型的节点根本走不到 kernel。作为自定义算子重新注册之后，同一套 Cube 引擎就能进图，算子契约与内置 `MatMulV3` 一致：`x2` 是转置位操作数（`transpose_x2=true`）。

### 1.1 算子语义

```text
out = x1 @ x2^T + bias

x1    [..., M, K]  ND             激活；前置维折叠为 M，按 F.linear 的 N 维输入规则处理
x2    [N, K]       ND 或分形 NZ    权重，即 nn.Linear.weight 的 [out, in] 布局
bias  [N]          ND，fp32        可选，走 Cube C2 Bias Table
y     [..., M, N]  ND             前置维沿用 x1，特征维换成 N
```

即与 `F.linear(x1, x2, bias)` 等价。**形状规则与 `F.linear` 一致**：`x1` 可带任意前置维（Decode 图给的是 `[B, S, H]`），前置维折叠成 `M = B*S`；`x2` 固定二维，因此 kernel 只需要 `m/n/k` 三个标量。`weight_nz=true` 时 `x2` 的逻辑形状与元素个数不变，只是字节顺序变为分形 NZ 排布（见 2.3）。

### 1.2 实现要点

数据流由 `MatmulImpl` 组织，与内置 `MatMulV3` 的下沉路径完全相同：

```text
x1:   GM --MTE2: ND->NZ--> L1 --MTE1--> L0A
x2:   GM --MTE2: ND->NZ--> L1 --MTE1--> L0B    （weight_nz=true 时改为按分形块直拷）
                                     --Mmad--> L0C(fp32) --FIX--> GM(y)
bias: GM --MTE2--> L1 --MTE1--> C2(Bias Table)
```

- **AIC-only，多核由 kernel 自己放置**：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)`，无 AIV 协同、无跨核同步。`MatmulImpl` 只知道「算一块 `singleCoreM × singleCoreN` 的 tile」，**不看 block index**；把它交给每个核同一组基地址，所有核都会算同一块。所以 tile 的 `(m, n)` 偏移由 kernel 用 `GetBlockIdx()` 自己推导（`op_kernel/inner_matmul_v3.cpp`）。
- **单轴切分**：一个一维 grid 才能让 block index 唯一确定 tile，因此 host 只切 `M`、`N` 中的一个，另一个保持全长。取较长的那条轴，并列时取 `N`（Decode 形状 `M == 1` 只能切 `N`）。切分按 `grid = clamp(ceil(extent / 16), 1, aicNum)`、`tile = ceil(extent / grid)`（NZ 权重再把 `tile` 向上取整到 16 的倍数）、`grid = ceil(extent / tile)` 计算，单 tile 不小于一个分形，不值得再细分。
- **末核余量代替均匀切分**：`blockDim` 是 `ceil(m/tile) * ceil(n/tile)`，恒为一维。最后一个核拿不满一个 `tile` 时取余数（`nBigCores` / `nSmallN` 两个字段记录「前多少个核拿满 tile、最后一个核拿多少」），例如 Decode 的 `N = 2048`、20 个 AIC、NZ 权重：`tile = 112`，`blockDim = 19`（18 × 112 + 1 × 32）。也试过把 128 个分形按 `q+1` / `q` 均分给全部 20 个 AIC（8 × 112 + 12 × 96，让每个核都开工），实测没有收益：最长 tile 仍是 7 个分形 = 112 列，makespan 不变，多出来的只有每核 tiling/搬运开销（同一份 bf16 Decode 图，msprof 50 次迭代中位数：`down_proj` 38.03 → 38.54 us、`o_proj` 15.17 → 15.68 us、整图 3585.9 → 3596.7 us/step），因此保留「单 tile + 末核余量」的切法。
- **tile 内部交给 `MatmulApiTiling`**：以 `SetOrgShape(m, n, k)` + `SetShape(singleM, singleN, k)` 问同一套 tiler 要这块 tile 的 `TCubeTiling`（base block、L1 深度、单核形状），与内置 kernel 拿到的完全同类。不用 `MultiCoreMatmulTiling` 的多核模式：它在自己的规则下切分，无法表达本算子的契约——想把它钉在一条轴上只有 `SetSingleShape`，而 `SetSingleShape` 是**替换**切分而不是**限制**切分；它自己挑出来的 `singleCoreN` 也不保证 16 对齐（实测 108 / 308 / 7597），NZ 权重无法在 tile 边界寻址；`SetAlignSplit(0,16,0)` 在任何调用顺序下都被忽略。它唯一还有价值的部分——tile 内部的 base block 与 L1 深度——`MatmulApiTiling` 同样能算。
- **`CheckCoreGrid` 是两层的接缝检查**：tiler 返回的 `singleCoreM/singleCoreN` 必须**等于**请求的 tile，`singleCoreK` 必须等于 `k`（kernel 在 API 内部流式跑完整个 K，若被切小就只会算出一半的 GEMM 而不报错），grid 必须一维且与 `usedCoreNum` 一致，`nBigCores * singleCoreN + (grid - nBigCores) * nSmallN` 必须正好覆盖 `N`，NZ 下 `singleCoreN` 与 `nSmallN` 都必须是 16 的倍数。任一不满足即 `GRAPH_FAILED`——宁可转换失败，也不产出一个算错 tile 的 kernel。
- **NZ 权重只改 B 的搬运**：`weight_nz=true` 时把 B 的 `MatmulType` 的 CubeFormat 换成 `NZ`，GM→L1 从 DMA 的 ND→NZ 转换变成一条分形块直拷；L0 填充与 Mmad 一行都不变。NZ 布局里一行 `N` 只占 `C0`（16 个 16bit 元素）而不是 `K` 个元素，所以第 `nOffset` 行在 GM 里的起点是 `nOffset * C0`（ND 路径则是 `nOffset * K`）；这也是 NZ 下 `singleCoreN` 必须是 16 的倍数的原因——tile 不能从分形中间开始。
- **bias 走 C2 Bias Table**：bias 保持 fp32 直送，与内置 `MatMulV3` 声明的类型组合一致，省掉图上的 cast kernel；是否传 bias 由 host 写入 tiling（`hasBias`），kernel 不靠 GM 指针判断——GE 可能给未连接的可选输入填一个非空占位地址。
- **dtype / format 列表必须等长**：`op_host/inner_matmul_v3.cpp` 里每个张量的 DataType / Format 列表都写两项，与支持的两个 dtype 组合**等长**——`ascendc_bin_param_build.py` 按位对齐各张量的列表，长度不一致会让 opbuild 产出**不含 dtype 的 ops-info**，随后构建失败（`DataTypeList can not be empty`）。看似重复的第二个 `ND` 不能删。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | bfloat16 或 float16 | `[..., M, K]` | `[batch, seq, in_features]` | 激活矩阵，ND 行主序；前置维折叠进 `M`（与 `F.linear` 对 N 维输入的处理一致）。 |
| x2 | 必选 | 与 x1 相同 | `[N, K]` | `[out_features, in_features]` | 权重矩阵，`nn.Linear.weight` 的 `[out, in]` 布局，kernel 内做 `x1 @ x2^T`。`weight_nz=true` 时字节顺序变为分形 NZ 排布，逻辑形状与字节数不变（见 2.3）。 |
| bias | 可选 | float32 | `[N]` | `[out_features]` | 加法偏置，走 Cube C2 Bias Table。不传表示无偏置；`bias.dim0` 必须等于 `x2.dim0`，否则 tiling `GRAPH_FAILED`。 |

> `bias` 为 fp32 是有意为之：Cube 的 bias 表本身就吃 fp32，内置 `MatMulV3` 也声明同一个组合（bias float 配 bf16/fp16 的 `x1`），把这一步固化成「bias 输入即 fp32」可以为图上省掉一个 cast kernel。导出侧把 `nn.Linear.bias` detach 后转 fp32 作为常量传入。

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | 与 x1 相同 | `[..., M, N]` | `[batch, seq, out_features]` | `infershape` 沿用 `x1` 的前置维、把特征维替换为 `N = x2.dim0`，dtype 跟随 `x1`；L0C 以 fp32 累加后由 fixpipe 一次性转换成 16bit。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| weight_nz | 可选 | bool | false | `x2` 的**字节顺序**是否为分形 NZ 排布。关闭时按 ND 行主序读；开启时仅改变 B 的 GM→L1 搬运方式，数学不变。 |

> `weight_nz=true` 时 `x2` 保持逻辑形状 `[N, K]` 与同样的字节数，只是字节顺序变成分形排布：`addr(n, k) = (k / 16) * (nStride * 16) + n * 16 + (k % 16)`，其中 `nStride = ROUND_UP(N, 16)`。即「K 分形在外、N 居中、分形内 16 个 K 值最内」——与内置 `MatMulV3` 的 `FRACTAL_NZ` 输入、以及 `Matmul` API 自己为 NZ 操作数算的地址一致（`CopyNZ2NZImpl`：`srcOffset = row * C0 + col * align16(orgN)`）。收益是省掉 GM→L1 的 ND→NZ 转换：GM 侧读的是连续分形块，而不是按行跨步的小块；L1 里的落地字节与 ND 路径完全相同，所以 L0/MMAD 侧无需区分。
>
> 约束：`N % 16 == 0 && K % 16 == 0`（分形没有残块），tiling 会校验。
>
> ONNX 侧要写成字符串属性 `weight_nz_s="true"`：MSLite 的 Custom parser 会把值为 `"true"/"false"` 的**字符串**属性转成 bool（`SetAttrString`），而写成 `weight_nz_i=1`（int）不会匹配 op def 的 `.Bool()` 声明——GE 会静默退回默认值 `false`，于是算子照 ND 读一份分形缓冲区，结果全错。现有 int8 路径的 `transpose_x2_s="true"` 就是同一套约定。

### 2.4 Tiling 数据结构

`InnerMatmulV3::InnerMatmulV3TilingData`（host 与 kernel 共享，`#pragma pack(8)` + `alignas(8)`，定义在 `op_kernel/inner_matmul_v3_tiling_data.h` 的 `namespace InnerMatmulV3` 中，共 248 字节，与 kernel json 的 `opParaSize` 一致），二者必须**字节一致**；kernel 的 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA`、host 的 `GetTilingData<...>` 与 `sizeof` 一律使用限定名，CANN autogen 按该名字生成 tiling 访问代码：

| 字段 | 类型 | 含义 |
|------|------|------|
| matmulTiling | TCubeTiling | `MatmulApiTiling` 产出的完整 tiling（base block、L1 深度、单核形状、`usedCoreNum`）。**必须排在最前**：API 直接把它当 `TCubeTiling` 读 |
| m | uint64_t | GEMM 的 M（`x1` 前置维折叠后的行数） |
| n | uint64_t | GEMM 的 N（`x2.dim0`，输出通道数） |
| k | uint64_t | GEMM 的 K（`x2.dim1`，输入通道数） |
| hasBias | uint32_t | 是否存在 bias 输入（由 host 依据 input 2 是否实例化决定） |
| nBigCores | uint32_t | N 轴上拿满 `singleCoreN` 的前若干个核 |
| nSmallN | uint32_t | 其余核每个拿的列数（末核余量，见 1.2） |
| weightNz | uint32_t | `x2` 是否为分形排布 |

> 注意：`hasBias` 必须由 host 决定，不能由 kernel 判断 GM 指针是否为空——GE 可能给未连接的可选输入填一个非空占位地址；启动核数走 `matmulTiling.usedCoreNum` + `context_->SetBlockDim()`。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2 | AIC Cube 路径，op def 只注册该硬件对应的 AICoreConfig。 |
| 输入 dtype | x1 / x2 = bfloat16 或 float16（两者相同）；bias = float32 | op def 声明两个组合：(bf16, bf16, f32, bf16) 与 (fp16, fp16, f32, fp16)。 |
| 输出 dtype | 与 x1 相同 | `InferDataType` 跟随输入 0。tiling 侧再校验一次。 |
| 输入格式 | `FORMAT_ND` | `x2` 走 NZ 时只是**字节顺序**是分形的（逻辑形状仍是 `[N, K]`），由 `weight_nz` 属性告诉 kernel。 |
| x1 维度 | ≥ 2 维，前置维可任意 | 前置维折叠成 `M`；任一前置维 ≤ 0 或未知时 tiling 失败。 |
| x2 维度 | 必须二维 | `F.linear` 本身也只接受二维权重。 |
| bias 维度 | `[N]`，与 `x2.dim0` 一致 | 不一致时 tiling `GRAPH_FAILED`。 |
| m / n / k | 均为正且 ≤ INT32_MAX | API 以 int32 传形状；超大维度会静默回绕成错误 stride，因此 tiling 直接拒绝。 |
| weight_nz 对齐 | `N % 16 == 0 && K % 16 == 0` | 不满足时 tiling `GRAPH_FAILED`。Qwen3-1.7B 的 2048/4096/12288/151936 都满足。 |
| 核数 | 1 ~ aicNum | 只切一条轴；单 tile 不小于 16 行/列，因此小形状可能用不满所有 AIC。 |
| 动态 shape | 支持 | `DynamicCompileStaticFlag` / `DynamicFormatFlag` / `DynamicRankSupportFlag` / `DynamicShapeSupportFlag` 均置位；但 tiling 在转换期就要拿到真实形状，未知维度会让 tiling 失败（与兄弟算子一致）。 |
| workspace | 16 MiB（仅系统 workspace） | 算子不使用 user workspace。 |
| 任务类型 | `KERNEL_TYPE_AIC_ONLY` | 仅 Cube，无 AIV 协同、无跨核同步。 |

### 3.2 不支持的场景

- **转置权重 `[K, N]`**：仅支持 `[N, K]`（`transpose_x2=true` 是固定的）。
- **高维权重**：`x2` 必须是二维；前置维折叠只作用于激活 `x1`。
- **二维核网格**：`M` 与 `N` 同时被切分不被支持（kernel 靠一维 block index 定位 tile）。
- **K 切分**：`singleCoreK` 必须等于 `k`。
- **fp32 dtype**：不支持。
- **int8 / int4 dtype**：W4A8 见 `quant_matmul_w4a8`。
- **用户指定分块**：切核策略与 tile 内部 tiling 都由 host 决定，没有对应属性。
- **非 Atlas 800I A2 硬件**：算子只在该硬件上注册。
- **训练 / 反向**：仅前向。

### 3.3 数值与精度说明

- **累加精度**：L0C 以 fp32 累加，最后由 fixpipe 一次性转换成 16bit 输出。因此与 `F.linear` 在 bf16/fp16 下的差异只来自累加顺序与 K 切片，而不是中间精度。
- **尾块处理**：最后一个核分到的余量（`m - mOffset` / `n - nOffset`）通过 `SetSingleShape` 传给 API，不额外补零，也不写越界的输出区域。
- **NZ 不改变数值**：ND 与 NZ 只差 B 的 GM→L1 搬运路径，L1 落地字节相同，实测两条路径误差**逐位相同**。
- **实测精度**：9 个 standalone 小图（bf16/fp16、有无 bias、ND/NZ、1 核到 8 核，对照 fp32 numpy 参考）全部在 **0.06 ~ 0.50 bf16 ULP** 以内（判据 2 ULP）。

## 4 参考资源

- **算子来源**：CANN 内置 `MatMulV3`（`npu_supported_ops.json` 中的 `MatMulV3`）的算子语义与 tiling 契约；CANN 9.1.1 未注册其图模式 InferShape / InferDataType，故以本仓 vendor 自定义算子形式重新注册。
- **CANN 高层 Matmul API**：Ascend C 算子开发指南（`MatmulImpl` / `TCubeTiling` / `MatmulApiTiling` / C2 Bias Table / fixpipe），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **NZ 寻址**：`impl/adv_api/detail/matmul/stage/copy_cube_in/copy_tile_to_cube/data_copy_wrapper_utils.h` 的 `CopyNZ2NZImpl`（`srcOffset = row * C0 + col * align16(orgN)`）。
