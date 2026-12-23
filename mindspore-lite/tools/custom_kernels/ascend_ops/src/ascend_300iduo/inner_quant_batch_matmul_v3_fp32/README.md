# InnerQuantBatchMatmulV3Fp32

## 1 功能说明

`InnerQuantBatchMatmulV3Fp32` 是 W8A8 量化批量矩阵乘（per-token 反量化 epilogue，fp32 输出）算子，面向昇腾 Atlas 300I Duo 上的 W8A8 推理场景。内核算术与 CANN 内置 300IDUO `QuantBatchMatmulV3` 的 per-token 路径一致（int32 L0C 累加 + fp32 epilogue，位等价由构造保证），host tiling 做两级修正：① k0 的 L1 预算按内核真实的四缓冲布局修正；② 对 `[1536, 12288, 4096]` 档加 shape-keyed swizzle 覆盖表（`Nz/2 -> Zn/4`）。实测 K=12288 档 1.10-1.11×，其余档中性。

### 1.1 算子语义

给定 int8 激活 `x1`、int8 权重 `x2`（NZ 存储、`transpose_x2=true`）、per-channel 反量化 `scale`、可选偏置 `bias`（int32）与必选 per-token 反量化 `pertoken_scale`，算子按下式输出 fp32 结果（`quant_dtype=0`）：

```text
acc[m,n]      = sum_k x1[m,k] * x2[n,k]            # L0C int32 累加，精确可结合
acc[m,n]     += bias[n]                            # 仅 offset 端口缺席时生效，int32 精确加
y[m,n]        = fp32(acc[m,n]) * scale[n] * pertoken_scale[m]
                                                   # 无 fp16 收敛步骤，直接写出 fp32
                                                   # 乘法次序固定：先 scale，后 pertoken
```

其中 `offset` 端口接受但不参与 per-token 计算；它在本路径在场时 `bias` 同步丢弃（与内置 per-token 语义一致）。公式与 aclnn `QuantMatmulWeightNz` 的 per-token 形态一致（有 `x1Scale` 时无 `x2Offset` 项）。

### 1.2 实现要点

- **独立目录与独立内核入口**：本算子独立于 `inner_quant_batch_matmul_v3` 目录实现，内核入口 `op_kernel/inner_quant_batch_matmul_v3_fp32.cpp` 固定 `OUT_TYPE=float`，不包含 fp16 epilogue 实例。构建脚本按 SoC 合并各算子目录的 `op_host/*` / `op_kernel/*`，因此本目录的 host/kernel 源文件名与头文件均带 `fp32` 标识，避免与 `inner_quant_batch_matmul_v3` 目录同名文件冲突；设备侧公共 util 直接复用相邻 `inner_quant_batch_matmul_v3/op_kernel/utils/`，不重复拷贝，仅把 fp32 专用的 `ub_to_gm` NZ 特化单独放在 `op_kernel/inner_quant_batch_matmul_v3_fp32_ub_to_gm.h`。
- **内核 vendor 复刻**：`op_kernel/inner_quant_batch_matmul_v3_fp32_pertoken_arch20.h` 是内置 300IDUO per-token arch20 内核类的逐字拷贝。分发体在 `op_kernel/inner_quant_batch_matmul_v3_fp32_dispatch.h` 中，按 tiling 字段运行时选择 6 个模板实例（swizzleDirect × withBias × biasDtype，与内置 INVOKE 宏相同）。位等价由构造保证——int32 累加精确可结合，k 重分段只重组精确整数加法。
- **一个 dtype 一个 def**：GE 的 dtype 选择不能靠组合顺序控制——converter 默认与 GE session 选项都处于强制 fp16 模式（`op_dtype_selection_strategy_force_fp16`），只要 def 里出现 fp16 组合，就会在 tiling 前把该节点所有端口改写成 fp16（fp16 前置/后置两种声明顺序行为相同），`quant_dtype=0` 随即被 tiling 交叉校验拒绝。因此本算子只声明 fp32 单一组合，y 固定 `ge::DT_FLOAT`，`quant_dtype` 必须为 0。图发射端按目标输出 dtype 选择 Custom 节点类型（`InnerQuantBatchMatmulV3Fp32`）。
- **fp32 输出路径**：直接从反量化工作区（`ub_c_fp32`，UB `UB_C_TEMP_OFFSET` 起 128KB）按 NZ 布局写回 GM，不做 fp32→fp16 收敛；`ub_to_gm` 的 NZ 形态有一份 4 字节特化（每 16 元素行 = 64B = 2 个 32B block，block 计数按元素位宽加倍）。
- **te 注册合同**：vendor 侧必须用 `REGISTER_TILING_DEFAULT(结构名)` + `GET_TILING_DATA`（te kernel-source 扫描路径），内置的 `GET_TILING_DATA_WITH_STRUCT` 只对内置 op_host 注册表生成；tiling 结构（`op_kernel/..._tiling_data.h`）与内置逐字段逐字节对齐（66B 填充到 72，pack8）。
- **tiling 一级修正（k0 的 L1 预算）**：内置 `k0Max = 131072/(m0+n0)` 把 a/b ping 当一个共享池；本算子改为 `131072/max(m0,n0)`，对应内核实际打开的 4 个独立 131072-int8 L1 缓冲（a-ping/a-pong/b-ping/b-pong）。
- **tiling 二级优化（shape-keyed swizzle 覆盖表）**：search 链后置覆盖表，仅 `[1536, 12288, 4096] -> Zn/4`（B-chunk 跨核 L2 共享），其余 shape 沿用搜索值；swizzle 是纯调度变化（工作项→核的指派序），不改任何数值路径。
- **tiling 扫描通道**：`IQBMM_FORCE_TILING=m0,n0,k0[,swD,swC]` 环境变量可强制指定 tiling，优先级最高（调试/扫描用，免重建逐点扫）。
- **infershape origin-only**：输出 `y` 的 origin 为 `[batch.., M, N]`，NZ 存储布局由 def 的 `FRACTAL_NZ` 端口声明让 GE 推导（与 `rms_norm_nz` 同款做法）。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | int8 | `[.., M, K]` | `[batch, m, k]` | 激活（`transpose_x1=false`），FRACTAL_NZ 存储。 |
| x2 | 必选 | int8 | `[.., N, K]` | `[batch, n, k]` | W8 权重（`transpose_x2=true`），FRACTAL_NZ 存储。 |
| scale | 必选 | float32 | `[N]` | `[n]` | per-channel 权重反量化（x2Scale），ND。 |
| offset | 可选 | float32 | `[N]` | `[n]` | 接受但 per-token 路径忽略；**在场时 bias 同步丢弃**（内置语义镜像）。 |
| bias | 可选 | int32 | `[N]` 或 `[B, 1, N]` | `[n]` 或 `[batch, 1, n]` | L0C int32 域精确加。 |
| pertoken_scale | 必选 | float32 | `[M]` | `[m]` | per-row 激活反量化（x1Scale）；本算子必填（见 §3）。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float32 | `[.., M, N]` | `[batch, m, n]` | W8A8 输出，FRACTAL_NZ 存储，`AutoContiguous`；dtype 由 def 固定为 fp32。 |

### 2.3 属性

全部属性均为 INT 类型（INT 是本仓库 Custom 链路无损透传的已证类型）。

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| quant_dtype | 必选 | int32 | 无 | y 的位宽（取 `ge::DataType` 枚举值）：本算子必须为 0（`ge::DT_FLOAT`）。tiling 同时校验该值与 y 描述符的实际 dtype 一致。 |
| transpose_x1 | 可选 | int32 | 0 | 仅支持 0。 |
| transpose_x2 | 可选 | int32 | 0 | def 默认 0，但运行时仅接受 1（NZ per-token combo），tiling 显式校验；调用方须显式置 1。 |
| group_size | 可选 | int32 | 0 | 无 group 量化。 |

### 2.4 Tiling 数据结构

host 侧 `QuantMatmulPertokenTilingDataArch20`（`op_host/inner_quant_batch_matmul_v3_fp32_tiling.h`）与 device 侧镜像结构体（`op_kernel/inner_quant_batch_matmul_v3_fp32_tiling_data.h`）必须**字节一致**，且与 CANN 内置逐字段对齐（`biasDtype`/`outDtype` 为本仓库追加的 vendor 字段：`biasDtype` 由 tiling 字段运行时分发，`outDtype` 记录本算子固定的 fp32 输出位宽）；二者位于全局命名空间（CANN tiling 宏要求），采用 `#pragma pack(8)` + `alignas(8)`，共 `16 × uint32 + 2 × bool = 66` 字节（对齐到 72）。内核经 `GET_TILING_DATA` 逐字读取该结构体，布局不可漂移。

| 字段 | 类型 | 含义 |
|------|------|------|
| batchSize | uint32_t | batch 数（x1/x2 前导维折叠后）。 |
| m | uint32_t | token 总数 M（所有 batch 折叠）。 |
| k | uint32_t | K 维，int8 NZ 存储要求 32 的倍数。 |
| n | uint32_t | 输出列数 N（= scale 的 numel）。 |
| m0 | uint32_t | 基础块 M 尺寸。 |
| k0 | uint32_t | 基础块 K 尺寸（32 的倍数）。 |
| n0 | uint32_t | 基础块 N 尺寸。 |
| mLoop | uint32_t | M 方向基础块循环次数。 |
| kLoop | uint32_t | K 方向基础块循环次数。 |
| nLoop | uint32_t | N 方向基础块循环次数。 |
| coreLoop | uint32_t | 核间主循环次数（= batchSize × mLoop × nLoop）。 |
| blockDim | uint32_t | 使用核数（= min(coreLoop, coreNum)）。 |
| swizzleDirect | uint32_t | swizzle 方向（L2 局部性优化）。 |
| swizzleCount | uint32_t | swizzle 分组计数。 |
| biasDtype | uint32_t | bias 的 `ge::DataType` 编码（缺省 `DT_INT32`）。 |
| outDtype | uint32_t | y 的 `ge::DataType` 编码（`DT_FLOAT`）。 |
| withBias | bool | bias 端口是否生效（offset 缺席时为 true）。 |
| biasWithBatch | bool | bias 是否带 batch 维（`[B, 1, N]` 形态）。 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | 仅 Ascend300IDUO（300I Duo） | tiling 显式校验 `SocVersion`，其它 SoC 直接失败。 |
| 格式/精度组合 | x1/x2 = int8 FRACTAL_NZ；scale/pertoken_scale = float32 ND；y = float32 FRACTAL_NZ | 每个 def 中所有端口的 `DataType`/`Format` 列表**等长**（每个 def 每个端口均为单项）：`ascendc_bin_param_build.py` 按位置下标给每个端口取元组，任一端口列表短于组合数就会生成缺 dtype 的参数并使 aclnn 包装失败。只声明 fp32 一种 y 位宽是刻意的：converter 与 GE session 默认强制 fp16 的 dtype 选择会无视组合顺序把节点改写成 fp16，只要存在 fp16 组合，`quant_dtype=0` 就会被 tiling 交叉校验拒绝（见 §1.2）。运行期 tiling 交叉校验 `quant_dtype` 与 y 描述符 dtype。 |
| 形状 | 静态 shape；`k` 必须是 32 的倍数（int8 NZ 存储）；x1/x2 前导 batch 维一致（tiling 内折叠） | scale numel = n、pertoken_scale numel = m，tiling 显式校验。 |
| pertoken_scale | 必填 | per-token 变体专用；非 per-token 场景使用内置算子。 |

### 3.2 不支持的场景

- **`transpose_x1=1` / `transpose_x2=0`**：其它 combo 未 vendor，tiling 显式拒绝。
- **fp32 bias**：def 只声明 int32（W8A8 的 quant bias 本就是 int32）。
- **`withBias` 变体（offset 缺席 + bias 生效）**：内核/tiling/def 侧已就绪，但当前 ONNX Custom 发射路径不可达（中位 optional 端口的省略绑定在 converter 上不通过）；主口径 all6（offset 在场、bias 丢弃）已验证，若需该路径须在导出器侧定约。
- **非 per-token 场景**：请使用内置算子（本算子为 per-token 专用变体）。

### 3.3 数值约束与精度说明

- **位级可复现链**：int32 累加（精确）→ [+ int32 bias]（精确）→ fp32 RN → ×`scale[n]`（fp32 RN）→ ×`pertoken_scale[m]`（fp32 RN）→ 直接写出 fp32；与 numpy int32-exact 参考逐位一致（CANN 9.1.0），与内置同输入逐位一致。
- **k 重分段无精度影响**：只重组精确整数加法，不改变累加结果；swizzle 只改工作项到核的指派序，epilogue 数学链不动。
- **CANN 版本**：CANN 9.1.0（V100R001C11SPC001B243）完成设备侧 fp32 输出精度验证；CANN 8.5 仅作编译目标（设备路径不可用）。
- **非法输入**：numel 不匹配（scale ≠ n、pertoken_scale ≠ m）、非 32 倍数 k、非 NZ 组合均由 tiling 显式拒绝，不会静默降级。

## 4 参考资源

- **CANN 9.2 内置算子源**（内核来源）：`opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/quant_batch_matmul_v3/arch20/quant_batch_matmul_v3_pertoken_arch20.h`；tiling 链来源：`cann_ops/ops-nn/matmul/transpose_batch_mat_mul/op_host/op_tiling/pp_matmul_common_tiling.h`
- **CANN 算子开发**：Ascend C 算子开发指南（`Mmad`/`LoadData`/`DataCopy`/`SetFlag` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **aclnn 接口**：`aclnnQuantMatmulWeightNz` 文档
