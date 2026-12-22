# FusedModulatedResidualLayerNormNz

## 1 功能说明

`FusedModulatedResidualLayerNormNz` 是面向 MindSpore Lite 昇腾 Atlas 300I Duo 推理场景的融合算子，把门控调制残差与 LayerNorm 合并为一次计算，并把归一化调制后的输出直接写成 `FRACTAL_NZ` 排布，供下游 NZ 输入 GEMM（`InnerBatchMatMul` gate_up 以及内置 qkv `BatchMatMul`）零 TransData 直接消费。算子此前名为 `FusedModReslnNz`（更早名为 `OptFusedModReslnNz`），现已改为语义完整的 `FusedModulatedResidualLayerNormNz`（语义、属性与 tiling 不变）。

### 1.1 算子语义

输入 `x1`、`x2` 为 fp16 ND 张量 `[M, N]` 或 `[1, M, N]`，`gate`、`scale` 为 fp16 ND `[2, N]`，`split_row` 之前的行使用第 1 行调制参数，其余行使用第 0 行：

```text
r = x1 + x2_scale * tanh(gate_row) * x2
y = LayerNorm(r, epsilon) * (1 + scale_row)
```

- `r` 为残差相加结果（下一子层 hidden），保持 ND fp16 输出。
- `y` 为归一化并调制后的输出，逻辑形状与 `x1` 相同，物理存储为 `FRACTAL_NZ`。
- 与 `FusedModulatedResidualLayerNorm` 保持相同的 fp16 双舍入契约（tanh、LayerNorm 统计/归一化与调制在算子内部按既定精度链计算）。

### 1.2 实现要点

- 单算子同时输出 ND 残差 `r` 与 NZ 归一化结果 `y`，省去 ND→NZ 的 TransData 节点。
- 输入 `x1/x2/gate/scale` 与输出 `r` 为 ND，`y` 为 `FRACTAL_NZ`，OpDef 中 `y` 声明 `FORMAT_FRACTAL_NZ` 且 `AutoContiguous`。
- tiling 把 `x1` 的前导维展平为行数 `M`（要求 `M % 16 == 0`），隐藏维为 `N`（要求 `N % 16 == 0`、`N <= 4096`；`N > 256` 时要求 `N % 256 == 0`），按 UB 预算（255 KB 上限，按 `58*n + 2*16*chunkCols*2 + 512` 估算）校验并在 16 行分组粒度上分核，`split_row` 钳制到 `[0, rows]`（内部仍记录 text 分支行数）。
- kernel 支持 `n <= 256` 的单 chunk 路径与 `n > 256` 的 256 列分块路径；`y` 的 NZ 写回按 16×16 分形布局完成。
- 算子源码：def [op_host/fused_modulated_residual_layer_norm_nz.cpp](op_host/fused_modulated_residual_layer_norm_nz.cpp)、infershape [op_host/fused_modulated_residual_layer_norm_nz_infershape.cpp](op_host/fused_modulated_residual_layer_norm_nz_infershape.cpp)、tiling [op_host/fused_modulated_residual_layer_norm_nz_tiling.cpp](op_host/fused_modulated_residual_layer_norm_nz_tiling.cpp)、kernel [op_kernel/fused_modulated_residual_layer_norm_nz.cpp](op_kernel/fused_modulated_residual_layer_norm_nz.cpp)。

### 1.3 性能摘要

- 该算子用于替代“残差/调制 + LayerNorm 分解链 + ND→NZ TransData”组合，并在 `x2_scale` 非 1 时把上游预缩放折叠进 `tanh(gate_row) * x2`。
- 精度单测见 `test_fused_modulated_residual_layer_norm_nz.py`，共 68 个用例（59 个正向/pattern/stress + 9 个拒绝），覆盖残差/调制分支、patterns、split_row、x2_scale、eps、前导维批量与拒绝场景、stress 确定性；`y` 输出按 NZ 解码后逐输出校验 `r`/`y`。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | float16 | ND `[M, N]` 或 `[1, M, N]`（rank ≥ 2） | `[..., M, N]` | 残差输入；`M % 16 == 0`。 |
| x2 | 必选 | float16 | ND，与 x1 同形 | `[..., M, N]` | 子层输出（AllReduce payload）；存储形状必须与 x1 逐维一致。 |
| gate | 必选 | float16 | ND `[2, N]` | `[2, N]` | 第 0 行/第 1 行调制参数；算子内部做 `tanh`（输入未 tanh）。 |
| scale | 必选 | float16 | ND `[2, N]` | `[2, N]` | 第 0 行/第 1 行调制参数；算子内部做 `1 + scale`（输入未加一）。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| r | 必选 | float16 | ND，与 x1 同形 | `[..., M, N]` | 残差和输出（下一子层 hidden）。 |
| y | 必选 | float16 | FRACTAL_NZ，逻辑 `[M, N]` | `[..., M, N]` | 归一化 + 调制输出，NZ 排布供下游 NZ GEMM 直接消费。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| epsilon | 可选 | float | 1e-5 | LayerNorm epsilon，加在偏置方差上。 |
| split_row | 必选 | int | 无 | `[0, split_row)` 行使用 gate/scale 第 1 行，其余行使用第 0 行；tiling 会钳制到 `[0, M]`。 |
| x2_scale | 可选 | float | 1.0 | 折叠到 `tanh(gate)` 的预缩放系数（如 AllReduce 的 `1/16`）。 |

### 2.4 Tiling 数据结构

host 侧 `FusedModulatedResidualLayerNormNzTilingData`（[op_host/fused_modulated_residual_layer_norm_nz_tiling.h](op_host/fused_modulated_residual_layer_norm_nz_tiling.h)，与 [op_kernel/fused_modulated_residual_layer_norm_nz_tiling_data.h](op_kernel/fused_modulated_residual_layer_norm_nz_tiling_data.h) 字节镜像，`#pragma pack(8)`，48 字节）：

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际 LaunchBlockDim（按 16 行分形组分核） |
| rows | uint32_t | 展平行数 M（16 的倍数） |
| hidden | uint32_t | 隐藏维 N（16 的倍数，≤ 4096） |
| splitRow | uint32_t | 使用第 1 行调制参数的行数前缀 |
| m1 | uint32_t | `rows / 16`（y 的 NZ 行分形数） |
| n1 | uint32_t | `hidden / 16`（y 的 NZ 列分形数） |
| reserved0 / reserved1 | uint32_t | 保留 |
| epsilon | float | LayerNorm epsilon |
| x2Scale | float | x2 预缩放系数 |
| invHidden | float | `1.0f / hidden` |
| reserved2 | float | 保留 |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo | OpDef 仅注册 Atlas 300I Duo 对应 SoC 的 AICore 配置。 |
| 数据类型 | 输入/输出均为 float16 | 图契约。 |
| x1/x2 | rank ≥ 2，二者存储形状逐维一致 | tiling 校验；前导维展平为 M。 |
| M | `M % 16 == 0`，`M <= 0x7FFFFFFF`，`M/16 <= 65535` | 16 行分形组与 DataCopy 参数上限。 |
| N | `16 <= N <= 4096`，`N % 16 == 0`；`N > 256` 时 `N % 256 == 0` | 分块 256 列与批处理 RowSum 约束。 |
| gate/scale | `[2, N]` float16 ND | tiling 校验通道与 N 一致。 |
| 复制参数 | `n1 <= 65535`、`m1 <= 65535`、`nzDstStride <= 65535`、`n1*m1 <= UINT32_MAX` | `DataCopyParams` 约束。 |
| UB 占用 | `58*N + 2*16*min(N,256)*2 + 128 + 512 <= 255 KB` 且不超过设备 UB | 不满足时 tiling 拒绝。 |
| 动态 shape | 依赖具体 `rows`/`hidden` 数值 | 不支持 -1 动态档。 |

### 3.2 不支持的场景

- `x1`/`x2` rank < 2、形状不一致、`M % 16 != 0`。
- `N < 16`、`N % 16 != 0`、`N > 4096` 或 `N > 256` 且非 256 倍数。
- `gate`/`scale` 不是 `[2, N]`、非 fp16 或非 ND。
- 非 Atlas 300I Duo 平台。
- 动态 shape（-1 维）与需要更高精度（fp32 统计以外的不同舍入链）的图契约。

### 3.3 数值/精度说明

- 语义与 `FusedModulatedResidualLayerNorm` 一致，保留 fp16 双舍入契约；`x2_scale` 只改变 `tanh(gate)` 的乘积系数，不改变运算顺序。
- 输出 `y` 仅为排布变换为 `FRACTAL_NZ`，逻辑值不变；测试以 fp32 golden 逐输出校验，覆盖 `eps`、`split_row`、`x2_scale` 及 `inf/nan/fp16_max` 等 pattern 的 smoke 检查。

## 4 参考资源

- CANN Ascend C 算子开发指南（FRACTAL_NZ 分形存储、tiling 与 aclnn 接口）。
- 同族算子：`fused_modulated_residual_layer_norm`（ND 输出版本）、`fused_rms_norm_nz`（NZ 布局与单格式注册先例）。
