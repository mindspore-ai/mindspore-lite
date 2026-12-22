# FusedQkProjNormRopeNdSplit

## 1 功能说明

`FusedQkProjNormRopeNdSplit` 是面向 MindSpore Lite 昇腾 Atlas 300I Duo 推理场景的融合算子，把 Q/K 投影 GEMM、每头 RMSNorm 与 GPT-J 风格 RoPE 融合到一次内核调用，并按 `text_len` 在输出侧直接拆出前缀分支与其余分支的 Q 以及前缀分支的 K，省去逐层 `StridedSlice`。算子原名 `OptFusedQkProjNormRopeNdSplit`，统一 `fused_*` 命名后改为 `FusedQkProjNormRopeNdSplit`（语义、属性与 tiling 不变）。

### 1.1 算子语义

输入 `x1` 为 fp16 `FRACTAL_NZ [1, S, K]`，`wq`、`wk` 为 fp16 `FRACTAL_NZ [K, N]`（`N = Nh * 128`），`gamma_q`、`gamma_k` 为 fp16 `[128]`，`cos`、`sin` 为 fp16 ND 张量（每个序列位置 64 个值，共 `S * 64` 个元素）。对 Q 与 K 分别计算：

```text
q_raw = x1 @ wq                       (fp16 GEMM, fp32 累加)
q_norm = q_raw * rsqrt(mean(q_raw^2, head_dim) + epsilon) * gamma_q
q = RoPE(q_norm, cos, sin)            (每头 [real64 | imag64] 交错旋转)
```

K 使用相同流程与 `gamma_k`。输出按行拆分（`text_len` 为前缀行数）：

- `q_img`: `[1, S - text_len, N]`，第 `[text_len, S)` 行的 Q；
- `q_txt`: `[1, text_len, N]`，前 `text_len` 行的 Q；
- `k`: `[1, S, N]`，全部行的 K；
- `k_txt`: `[1, text_len, N]`，前 `text_len` 行的 K。

所有输出均为 ND fp16；`q_img/q_txt/k/k_txt` 的每头 128 维按 RoPE 结果排列。

### 1.2 实现要点

- 单内核同时完成 Q/K 两个 GEMM、逐头 128 维 RMSNorm 与 RoPE epilogue，并把拆分输出与主输出一并写回。
- `x1/wq/wk` 为 `FRACTAL_NZ` 输入，直接从上游 NZ 输出（`FusedModulatedResidualLayerNormNz` / `FusedRmsNormSilu`）消费，避免额外 TransData；`gamma_q/gamma_k/cos/sin` 与输出为 ND。
- 调度按 head wave 组织：`coreNum = min(AIC 核数, Nh)`，`mTiles = ceil(S/256)`；默认 head wave 数 `W=2`（提升 x 与权重的 L2 复用），环境变量 `R8_QKWAVE` 可在 1..8 内覆盖（仅在满足整除与核数约束时生效）。
- 算子源码：def [op_host/fused_qk_proj_norm_rope_nd_split.cpp](op_host/fused_qk_proj_norm_rope_nd_split.cpp)、infershape [op_host/fused_qk_proj_norm_rope_nd_split_infershape.cpp](op_host/fused_qk_proj_norm_rope_nd_split_infershape.cpp)、tiling [op_host/fused_qk_proj_norm_rope_nd_split_tiling.cpp](op_host/fused_qk_proj_norm_rope_nd_split_tiling.cpp)、kernel [op_kernel/fused_qk_proj_norm_rope_nd_split.cpp](op_kernel/fused_qk_proj_norm_rope_nd_split.cpp)。
- 独立算子 `opt_fused_qk_proj_norm_rope_nd`（不拆分输出）保留原目录与接口，不与本算子合并。

### 1.3 性能摘要

- 融合替代“Q/K GEMM + RMSNorm 分解链 + RoPE + StridedSlice 拆分”多个内核与中间张量。
- 典型输入：`x1 = [1, S, K]`、`wq/wk = [K, N]`、`gamma_q/gamma_k = [128]`、`head_dim = 128`；支持 `S = 4128/4224`、`text_len = 32/128` 等组合；输出 `q_img`、`q_txt`、`k`、`k_txt`。
- 精度单测见 `test_fused_qk_proj_norm_rope_nd_split.py`，共 104 个用例（80 正向 + 24 拒绝），覆盖典型 shape（含 4128/4224、text_len 32/128）、S/K/Nh/text_len/epsilon/gamma/weight/pattern 扫描、属性推导与 stress；与 fp32 golden 对比最大 nrmse ≈ 1.04e-4。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x1 | 必选 | float16 | FRACTAL_NZ `[1, S, K]`（存储分形由框架管理） | `[1, S, K]` | 输入 hidden；`S % 16 == 0`、`K % 256 == 0`。 |
| wq | 必选 | float16 | FRACTAL_NZ `[K, N]` | `[K, N]` | Q 投影权重；`N = Nh * 128`。 |
| wk | 必选 | float16 | FRACTAL_NZ `[K, N]` | `[K, N]` | K 投影权重；形状须与 wq 一致。 |
| gamma_q | 必选 | float16 | ND `[128]` | `[128]` | Q 每头 RMSNorm 权重。 |
| gamma_k | 必选 | float16 | ND `[128]` | `[128]` | K 每头 RMSNorm 权重。 |
| cos | 必选 | float16 | ND，numel = `S * 64` | `[S, 64]`（或等价展平） | RoPE cos，按序列位置给出 64 个值。 |
| sin | 必选 | float16 | ND，numel = `S * 64` | `[S, 64]`（或等价展平） | RoPE sin，按序列位置给出 64 个值。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| q_img | 必选 | float16 | ND `[1, S - text_len, N]` | `[1, S - text_len, N]` | 其余行（第 `text_len` 行起）的 Q。 |
| q_txt | 必选 | float16 | ND `[1, text_len, N]` | `[1, text_len, N]` | 前缀行（前 `text_len` 行）的 Q。 |
| k | 必选 | float16 | ND `[1, S, N]` | `[1, S, N]` | 全部行的 K。 |
| k_txt | 必选 | float16 | ND `[1, text_len, N]` | `[1, text_len, N]` | 前缀行（前 `text_len` 行）的 K。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| num_heads | 可选 | int | 0 | 头数；0 表示由 `N / 128` 推导，非 0 时必须等于推导值。 |
| head_dim | 可选 | int | 0 | 头维；0 表示推导，非 0 时必须为 128。 |
| epsilon | 可选 | float | 1e-6 | 每头 RMSNorm epsilon。 |
| text_len | 可选 | int | 0 | 前缀分支行数；必须 `> 0`、`< S`、为 32 的倍数，infershape/tiling 均依赖该属性。 |

### 2.4 Tiling 数据结构

host 侧 `FusedQkProjNormRopeNdSplitTilingData`（[op_host/fused_qk_proj_norm_rope_nd_split_tiling.h](op_host/fused_qk_proj_norm_rope_nd_split_tiling.h)，与 [op_kernel/fused_qk_proj_norm_rope_nd_split_tiling_data.h](op_kernel/fused_qk_proj_norm_rope_nd_split_tiling_data.h) 字节镜像，`#pragma pack(8)`，40 字节）：

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际 LaunchBlockDim（`min(AIC, Nh)`） |
| m | uint32_t | 序列长度 S（行数） |
| k | uint32_t | 归约维 K |
| n | uint32_t | Q/K 输出列数 `Nh * 128` |
| nh | uint32_t | 头数 `n / 128` |
| mTiles | uint32_t | `ceil(m / 256)` |
| text_len | uint32_t | 写入拆分输出的前缀行数 |
| epsilon | float | RMSNorm epsilon |
| invD | float | `1.0f / 128` |
| reserved | uint32_t | 实际承载 head wave 数 W（默认 2） |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo | OpDef 仅注册 Atlas 300I Duo 对应 SoC 的 AICore 配置。 |
| 数据类型 | 7 个输入、4 个输出均为 float16 | tiling 校验输入/输出 dtype。 |
| batch | `B == 1` | 仅支持 `x1` rank-3 且第 0 维为 1。 |
| S | `S > 0`，`S % 16 == 0` | 行对齐；`S <= UINT32_MAX`。 |
| K | `K > 0`，`K % 256 == 0`，`K <= UINT32_MAX` | GEMM 归约维分块约束。 |
| N | `N > 0`，`N % 128 == 0`，`N <= UINT32_MAX` | 头维固定 128。 |
| wq/wk | 均为 `[K, N]` | tiling 校验形状一致。 |
| gamma_q/gamma_k | rank-1 `[128]` | 每头 RMSNorm 权重。 |
| cos/sin | numel 均为 `S * 64` | tiling 只校验元素总数，不限制 rank。 |
| text_len | `0 < text_len < S` 且 `text_len % 32 == 0` | infershape 与 tiling 均强制。 |
| 属性一致性 | `num_heads == 0` 或 `== N/128`；`head_dim == 0` 或 `== 128` | 不匹配时拒绝。 |
| head wave | W 默认 2（有效时），可由 `R8_QKWAVE=1..8` 覆盖 | 仅当 Nh 可整除、核数可分派且每头核数不超过 `mTiles` 时生效。 |

### 3.2 不支持的场景

- `B != 1`、`x1` 非 rank-3、`wq/wk` 非 rank-2。
- `S % 16 != 0`、`K % 256 != 0`、`N % 128 != 0`。
- `wq/wk` 形状不一致，`gamma_q/gamma_k` 不是 `[128]`，`cos/sin` 元素数不是 `S*64`。
- `text_len <= 0`、`text_len >= S` 或 `text_len % 32 != 0`。
- `num_heads`/`head_dim` 非 0 且与推导值不一致。
- 任意输入不是 fp16 ND/NZ 契约、或非 Atlas 300I Duo 平台。
- 动态 shape（-1 档）：tiling 依赖具体 S/K/N 数值。

### 3.3 数值/精度说明

- GEMM 以 fp16 输入、fp32 累加，结果按 fp16 staging 后再做每头 RMSNorm 与 RoPE；golden 与 kernel 保持同一舍入链。
- RMSNorm 在 fp32 下计算 `1 / sqrt(mean(x^2) + epsilon)`，再乘 gamma 与 RoPE；输出单次 fp16 舍入。
- 测试覆盖 `inf/nan/fp16_max` 等异常 pattern 的 smoke 检查，精度用例要求 nrmse ≤ 1e-3、cosine ≥ 0.9999，基线实测最大 nrmse ≈ 1.04e-4。

## 4 参考资源

- CANN Ascend C 算子开发指南（Cube GEMM、NZ 输入、RoPE/RMSNorm 向量 epilogue）。
- 同族算子：`opt_fused_qk_proj_norm_rope_nd`（不拆分输出的独立版本）、`fused_qk_norm_rope_interleaved`、`fused_qk_norm_rope_bsh`。
