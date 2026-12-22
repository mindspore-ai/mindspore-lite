# InnerBatchMatMulSwiGLU

## 1 功能说明

`InnerBatchMatMulSwiGLU` 是面向 MindSpore Lite 昇腾 Atlas 300I Duo 推理场景的融合算子，在手写 Cube `InnerBatchMatMul` 的 GEMM 基础上融合 SwiGLU 激活尾部（gate/up 双分支门控激活），并直接以 `FRACTAL_NZ` 排布写出结果，供下游 `InnerBatchMatMul`（down_proj）零 TransData 直接消费。

### 1.1 算子语义

输入 `x1`、`x2` 为 fp16 `FRACTAL_NZ` 张量，逻辑形状分别为 `[M, K]`（或多 batch 广播形式 `[..., M, K]`）与 `[K, N]`（或多 batch 广播形式 `[..., K, N]`）。先做 fp16 Cube 矩阵乘（内部 FP32 累加，一次 `Cast` 回 fp16）得到 `gu = fp16(x1 @ x2)`，其中 `x2` 的列按 128 列 gate/up 交错块排列：输出逻辑第 `j` 列对应 `b = j // 128`、`r = j % 128` 的 gate 列 `b*256 + r` 与 up 列 `b*256 + 128 + r`。

记 `gate = gu[..., :, b*256 + r]`、`up = gu[..., :, b*256 + 128 + r]`（两者均为 fp16），算子融合尾部按精确 fp16 舍入链计算：

```text
g32     = float(gate)
e32     = exp(-g32)
d32     = 1 + e32
sig32   = onesValue / d32                 # 默认 onesValue = 1.0
sig16   = fp16(sig32)
silu16  = fp16(gate * sig16)
y16     = fp16(up * silu16)
# out_scale != 1 且未折叠时：y16 = fp16(y16 * fp16(out_scale))
```

`out_scale` 折叠规则：当 `out_scale != 1.0`、`scaleF = float(fp16(out_scale))` 为正有限且 fp16 值尾数为 0（2 的幂）时，`onesValue = scaleF`，缩放折叠进 `sig32` 的分子，不再执行末尾乘法；否则（如 `0.1`、`3.0` 等非 2 的幂）走末尾 fp16 `Muls` 路径。默认 `out_scale = 1.0` 时不做任何缩放；例如 `out_scale = 0.0625`（1/16）走折叠路径。

输出 `y` 逻辑形状为 `[..., M, N/2]`，物理存储为 `FRACTAL_NZ`（`[N1_out][M1][16][16]`，输出逻辑列 `j` 对应第 `j` 个 gate/up 交错的配对列结果）。

### 1.2 实现要点

- 复用 `InnerBatchMatMul` 的手写 Cube 2x2 输出分块主循环（`baseM = baseN = 128`、`tileMul = 2`，超级块 256x256、四个 L0C 累加器、A/B 各复用两次），并在写回尾部直接执行 SwiGLU 融合 epilogue，输出 N/2 列的 NZ 结果，省去中间 ND 写回与独立的 `OptSwiGluNDSplit` 节点。
- 尾部链路与 `OptSwiGluNDSplit` 的数值链一致：`Cast(fp16→fp32) → Muls(-1) → Exp → Adds(1) → Div(onesValue) → Cast(fp32→fp16) → Mul(gate) → Mul(up)`，可选末尾 `Muls(fp16(out_scale))`；`foldScale` 判定在 kernel Init 中完成（`onesValue` 取 `scaleF` 或 `1.0`）。
- 2x2 路径开启条件：`K > 1536` 且 M/N 满足 256 超级块与均衡约束时 `tileMul = 2`；同时需要 `strideAssign = 1`（`K * baseN * tileMul * 2B > 768KB`）。最后一个硬门禁要求 `biasMode == 0`、`tileMul == 2`、`baseM == baseN == 128`、`N % 256 == 0`、`M % 16 == 0`、`batchCount == 1`、`strideAssign != 0`，否则 tiling 返回 `GRAPH_FAILED`。
- 2x2 路径支持 L1 slab 深预取（`bSlabK`）、跨 tile 预取、写回象限融合与延迟写回；SwiGLU epilogue 在下一 tile 的 K 循环期间按预算分步执行（`SwiStepPending`），掩盖在 Cube 主循环内。
- 算子源码：def [op_host/inner_batch_matmul_swiglu.cpp](op_host/inner_batch_matmul_swiglu.cpp)、infershape [op_host/inner_batch_matmul_swiglu_infershape.cpp](op_host/inner_batch_matmul_swiglu_infershape.cpp) 与 [op_host/inner_batch_matmul_swiglu_ref_shape_rules.h](op_host/inner_batch_matmul_swiglu_ref_shape_rules.h)、tiling [op_host/inner_batch_matmul_swiglu_tiling.cpp](op_host/inner_batch_matmul_swiglu_tiling.cpp)、tiling 数据 [op_kernel/inner_batch_matmul_swiglu_tiling_data.h](op_kernel/inner_batch_matmul_swiglu_tiling_data.h)、kernel [op_kernel/inner_batch_matmul_swiglu_kernel.h](op_kernel/inner_batch_matmul_swiglu_kernel.h)、[op_kernel/inner_batch_matmul_swiglu_kernel_tile2.h](op_kernel/inner_batch_matmul_swiglu_kernel_tile2.h) 与 [op_kernel/inner_batch_mat_mul_swi_glu.cpp](op_kernel/inner_batch_mat_mul_swi_glu.cpp)。

### 1.3 性能摘要

- 该算子把 gate/up GEMM 与 SwiGLU 激活合并为单节点，消除中间 ND 张量的写回、读入与激活 kernel 启动。
- 精度/功能单测见 `test_inner_batch_matmul_swiglu.py`（共 55 例 = 31 正例 + 24 拒绝），覆盖大 shape 与合法 shape/对齐边界（含 K=1552 尾块、K=4032、`base_m=256` 钳制）、`out_scale` 折叠与非折叠、19 种 pattern、stress 多次 launch 逐位一致性及拒绝矩阵。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | float16 | FRACTAL_NZ，`[..., M, K]`（rank 2..8） | `[..., M, K]` | 左矩阵；`M % 16 == 0`、`K % 16 == 0`、`M <= 65536`、`K <= 65536`。 |
| x2 | 必选 | float16 | FRACTAL_NZ，`[..., K, N]` | `[..., K, N]` | 右矩阵；列按 128 列 gate/up 交错块排列，`K % 16 == 0`、`N % 256 == 0`、`N <= 1048560`。 |
| bias | 可选 | float16 | FRACTAL_NZ，`[batch..., 1, N]` 或 `[batch..., M, N]` | 同左 | OpDef 声明为可选输入；当前 SwiGLU 融合契约不收敛 bias（`biasMode != 0` 时 tiling 返回 `GRAPH_FAILED`），调用方可不传 bias。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | FRACTAL_NZ，`[..., M, N/2]` | `[..., M, N/2]` | SwiGLU 结果，NZ 排布供下游 `InnerBatchMatMul` 直接消费。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| adj_x1 | 可选 | int | 0 | 非 0 显式拒绝（ONNX 无 BOOL 属性，声明为 INT 以便得到真实值并拒绝转置）。 |
| adj_x2 | 可选 | int | 0 | 非 0 显式拒绝。 |
| base_m | 可选 | int | 0 | 0 表示按 shape 自动选择；显式值按 16 对齐并钳制到 L0A 容量（256 会钳制为 128），当前融合契约最终要求 `baseM == 128`。 |
| base_n | 可选 | int | 0 | 0 表示按 shape 自动选择；当前融合契约最终要求 `baseN == 128`。 |
| out_scale | 可选 | float | 1.0 | 输出预缩放系数；2 的幂且为正有限 fp16 值时折叠进 sigmoid 分子，否则末尾 fp16 `Muls`。 |

### 2.4 Tiling 数据结构

共享头文件为 `op_kernel/inner_batch_matmul_swiglu_tiling_data.h`，命名空间 `InnerBatchMatMulSwiGLU`，`#pragma pack(push, 8)`，核心常量 `kIbmmMaxBatchDim = 6`、`kIbmmKL1Narrow = 128`、`kIbmmKL1Wide = 64`、`kTilingPackAlign = 8`。

`InnerBatchMatMulSwiGLUParams` 字段依次为：`m, n, k, batchCount, coreNum, usedCoreNum, baseM, baseN, tileMul, mTiles, nTiles, totalTiles, tilePerCore, batchDimNum, outBatchDim[6], x1BatchStride[6], x2BatchStride[6], cBatchStride[6], strideAssign, grpSched, biasMode, biasBatchStride[6], smallM, rowBiasMmad, bSlabK, coreGroups, fuseSwiGLU, outScale`；外层 `InnerBatchMatMulSwiGLUTilingData` 含 `cube` 与 `useCube`（恒为 1）。SwiGLU 路径 `fuseSwiGLU = 1`、`outScale` 来自属性。

## 3 约束说明

### 3.1 支持的限定条件

- 仅注册 fp16；输入/输出声明为 `FRACTAL_NZ`，输出 `AutoContiguous`。
- infershape 支持 rank 2..8、最多 6 个广播 batch 维（numpy 右对齐广播），输出末维为 `N/2`（要求 N 为偶数）；`adj_x1/adj_x2` 非 0、对齐不满足、超出维度上界均拒绝。
- 融合 SwiGLU tiling 最终契约：无 bias、`tileMul == 2`、`baseM == baseN == 128`、`M % 16 == 0`、`N % 256 == 0`、`batchCount == 1`、`strideAssign != 0`（大 K，`K > 1536`）。
- 尾部支持 `out_scale` 折叠（正有限 2 的幂 fp16）与非折叠两条路径；`x2` 列按 128 列 gate/up 交错块排列。

### 3.2 不支持的场景

| 场景 | 原因 / 行为 |
|------|------|
| 非 fp16（bf16 / int8 / fp32） | 仅注册 fp16；Cube 为 fp16 通道。 |
| bias 非空 | 当前融合契约显式返回 `GRAPH_FAILED`。 |
| `adj_x1 / adj_x2` 非 0 | tiling 显式返回 `GRAPH_FAILED`。 |
| M / N / K 非 16 对齐 | `ParseDims` 16 对齐门禁，返回 `GRAPH_FAILED`。 |
| N 非 256 倍数、M 非 16 倍数 | 融合硬门禁返回 `GRAPH_FAILED`。 |
| 小 K（`tileMul != 2` 或 `strideAssign == 0`，如 `K <= 1536`） | 融合契约要求 2x2 大 K 路径，`GRAPH_FAILED`。 |
| `batchCount != 1` | 融合契约显式返回 `GRAPH_FAILED`。 |
| 非 1x1/非 2x2 路径、`baseM/baseN` 非 128 | 融合硬门禁返回 `GRAPH_FAILED`。 |
| 动态 shape / 动态 rank | tiling 按静态 `OriginShape` 计算，动态维未验证。 |

### 3.3 数值/精度说明

- Cube 内 FP32 累加，输出一次 `Cast` 回 fp16；之后 SwiGLU 链路中的 `Exp/Div` 在 fp32 上执行，`sig16/silu16/y16` 每次乘法与 Cast 按 fp16 舍入，与 `OptSwiGluNDSplit` 的数值链一致。
- `out_scale` 折叠时 `onesValue = float(fp16(out_scale))`，`sigmoid` 分子为缩放值，省去末尾 fp16 乘法；非折叠时末尾按 `fp16(out_scale)` 执行 fp16 `Muls`。两条路径的舍入顺序不同，golden 按实际路径分别建模。
- 输出物理布局为 `FRACTAL_NZ` `[N1_out][M1][16][16]`；单测通过 `nz2nd` 解码到逻辑 `[M, N/2]` 后比较。

## 4 参考资源

- **CANN 算子开发**：Ascend C 算子开发指南（Cube/Vector 流水、`Mmad`/`LoadData`/`DataCopy` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **数据布局**：FRACTAL_NZ 格式与 `TransData` 转换规则，参见 CANN 文档“数据排布格式”章节。
- **同族算子**：[InnerBatchMatMul README](../inner_batch_matmul/README.md)（共享 Cube 主循环与双缓冲/调度契约）。
