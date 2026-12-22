# FusedRmsNormSilu

## 1 功能说明

`FusedRmsNormSilu` 是面向 MindSpore Lite 昇腾 Atlas 300I Duo 推理场景的融合算子，把 RMSNorm 与 SiLU 激活合并为一次向量计算，输入输出均为 `NC1HWC0` fp16 排布，避免中间排布转换与多次 kernel 启动。

### 1.1 算子语义

输入 `x` 为 fp16 `NC1HWC0` 存储张量 `[N, C1, H, W, 16]`（逻辑形状 `[N, C, H, W]`，`C = C1 * 16`），或 4D 逻辑描述 `[N, C, H, W]`（要求 `C % 16 == 0`，按 `C1 = C / 16` 解释存储）；`gamma` 为 fp16 ND 一维 `[C]`。对每个像素位置的 `C` 个通道做 RMSNorm 后接 SiLU：

```text
denom16 = fp16(max(sqrt_fp32(sum_c x16^2), 1e-12))     # fp32 累加，开方后钳制，再 Cast 回 fp16
div16   = fp16(x16 / denom16)                          # 原生 fp16 除法
t16     = fp16(div16 * gamma16)                        # gamma16 为预先折叠（取负）的系数
e       = exp_fp32(float(t16))
sig16   = fp16(-1 / (1 + e))                           # kernel 内部 onesF = -1
y16     = fp16(t16 * sig16)                            # 等价于 fp16(mul16 * sigmoid(mul16))
```

**gamma 契约说明**：OpDef 注释写为“gamma16 pre-folded `scale*gamma`”，但 kernel 实际实现把 `gamma` 当作**已取负的预折叠系数**使用：`onesF = -1.0f`，内部计算 `t16 = div16 * (-gamma_pre_folded)`、`sig16 = -sigmoid(mul16)`，最终 `t16 * sig16` 符号抵消得到 `fp16(mul16 * sigmoid(mul16))`。因此调用方必须传入 `gamma_pre = -(gamma * scale)` 的 fp16 值；单测 golden 按上述实际链计算，直接使用输入的 `gamma` 作为已取负的预折叠值。

### 1.2 实现要点

- 两遍扫描：第一遍在 fp32 上按通道累加平方和（`Cast` + `MulAddDst`），`WholeReduceSum` 归约后 `Sqrt/Maxs(1e-12)/Cast` 得到每像素 `denom16`，并用 `Brcb` 广播到 16 个通道 lane；第二遍在 fp16 上执行 `Div → Mul(-gamma) → Sigmoid 链 → Mul`，其中 `Exp` 在 fp32 上计算。
- 分块方式：按像素数 `pixels = H * W` 切块（每块 `pc` 个像素，支持尾块 `pixels % pc != 0`），按 `blockIdx` 均衡切分到 AIV 核（`chunkStart = blockIdx * chunks / coreNum`）。UB 预算 `usable = min(ubBytes - 4KB, 240KB)`，从候选 `{256, 224, 200, 160, 144, 128, 112, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16}`（均为 8 的倍数）中选择能容纳双缓冲的最大块，并优先选择使 `ceil(pixels / pc) >= AIV 核数` 的块；无可行双缓冲时回退单缓冲（`fallbackPc`），仍无可行块则 tiling 返回 `GRAPH_FAILED`。
- 事件 ID 按类型独立分配：`MTE2_V 0/1`、`V_MTE3 2/3`、`MTE3_MTE2 4/5`、gamma 加载 `6`、`S_V 7`，支持双缓冲流水与尾块；vector repeat 在 128 处拆分（repeatTime 上限 255）；gamma 每个 16-lane 块在 UB 中复制为 128 lanes（8 份）以使用满宽 fp16 向量。
- tiling 数据结构 24 字节（`#pragma pack(push, 8)`）：`FusedRmsNormSiluTilingData { uint32 coreNum, c1, pixels, pc, reserved0, reserved1 }`，`reserved0` 为双缓冲标志（1 = 双缓冲），workspace 为 0，`blockDim = min(totalChunks, aivNum)`。
- 算子源码：def/tiling 注册 [op_host/fused_rms_norm_silu.cpp](op_host/fused_rms_norm_silu.cpp)、infershape [op_host/fused_rms_norm_silu_infershape.cpp](op_host/fused_rms_norm_silu_infershape.cpp)、tiling 头 [op_host/fused_rms_norm_silu_tiling.h](op_host/fused_rms_norm_silu_tiling.h) 与 [op_host/fused_rms_norm_silu_tiling.cpp](op_host/fused_rms_norm_silu_tiling.cpp)、tiling 数据 [op_kernel/fused_rms_norm_silu_tiling_data.h](op_kernel/fused_rms_norm_silu_tiling_data.h)、kernel [op_kernel/fused_rms_norm_silu.h](op_kernel/fused_rms_norm_silu.h) 与入口 [op_kernel/fused_rms_norm_silu.cpp](op_kernel/fused_rms_norm_silu.cpp)。

### 1.3 性能摘要

- 该算子把 `RmsNorm + SiLU` 分解链与 NC1HWC0↔ND 排布转换合并为单次向量计算。
- 精度/功能单测见 `test_fused_rms_norm_silu.py`（共 63 例 = 49 正例/pattern/stress + 14 拒绝），覆盖典型 shape、4D 回退描述、通道/空间/尾块扫描、UB 单缓冲回退、负预折叠 gamma 语义、19 种 pattern、stress 多次 launch 逐位一致性及拒绝矩阵。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 | NC1HWC0 `[N, C1, H, W, 16]`；或 4D `[N, C, H, W]`（`C % 16 == 0`） | `[N, C, H, W]` | 要求 `N == 1`、`C1 > 0`、`H > 0`、`W > 0`。 |
| gamma | 必选 | float16 | ND `[C]` | `[C]` | 已取负的预折叠系数 `-(gamma * scale)`（见 §1.1 gamma 契约），长度必须等于 `C`。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | NC1HWC0，与 x 存储同形 | `[N, C, H, W]` | `silu(rmsnorm(x))` 结果，与输入同排布。 |

### 2.3 属性

无算子属性。

### 2.4 Tiling 数据结构

`op_kernel/fused_rms_norm_silu_tiling_data.h` 中定义（命名空间 `tiling_detail`，8 字节对齐，总长 24 字节）：

| 字段 | 类型 | 说明 |
|------|------|------|
| coreNum | uint32 | 实际使用的 AIV 核数（`min(totalChunks, aivNum)`）。 |
| c1 | uint32 | `C / 16`。 |
| pixels | uint32 | `H * W`。 |
| pc | uint32 | 每块像素数（候选集中选出，8 的倍数）。 |
| reserved0 | uint32 | 双缓冲标志：1 = 双缓冲，0 = 单缓冲回退。 |
| reserved1 | uint32 | 保留（恒为 0）。 |

## 3 约束说明

### 3.1 支持的限定条件

- 仅注册 fp16；`x/y` 为 `NC1HWC0` 且 `AutoContiguous`，`gamma` 为 ND `AutoContiguous`。
- tiling 接受 5D 存储 `[N, C1, H, W, 16]`（末维必须为 16）或 4D 逻辑 `[N, C, H, W]`（`C % 16 == 0`）；要求 `n == 1`、`c1 > 0`、`h > 0`、`w > 0`，`pixels = H*W <= 0xFFFFFFFF`。
- `gamma` 必须为一维且长度等于 `C`。
- 支持尾块（`pixels % pc != 0`）、小张量（块数少于 AIV 核数时按块数设 `blockDim`）以及双缓冲不可行时的单缓冲回退。
- 大通道数导致 UB 无法容纳任何候选块时 tiling 返回 `GRAPH_FAILED`。

### 3.2 不支持的场景

| 场景 | 原因 / 行为 |
|------|------|
| 非 fp16（bf16 / int8 / fp32） | 仅注册 fp16。 |
| `x` rank 非 4/5 | tiling 显式返回 `GRAPH_FAILED`。 |
| 5D 末维不等于 16 | tiling 显式返回 `GRAPH_FAILED`。 |
| 4D 时 `C % 16 != 0` | tiling 显式返回 `GRAPH_FAILED`。 |
| `N != 1` | 仅支持单 batch，`GRAPH_FAILED`。 |
| `C1/H/W` 为 0 或 `pixels` 为 0 | `GRAPH_FAILED`。 |
| `gamma` 非一维或长度不等于 `C` | `GRAPH_FAILED`。 |
| UB 预算内无可行块（通道过大） | `GRAPH_FAILED`。 |
| 动态 shape / 动态 rank | 按静态 `OriginShape` 计算，动态维未验证。 |

### 3.3 数值/精度说明

- 平方和归约在 fp32 上按通道累加（顺序与 GE small-H 一致），`Sqrt` 后 `Maxs(1e-12)` 再 Cast 回 fp16 得到 `denom16`。
- 第二遍 `Div`、`Mul(gamma)`、`Mul(gate)` 等均为原生 fp16 向量操作；`Exp` 用 fp32 计算并回 Cast；`onesF = -1.0f` 与负预折叠 gamma 抵消符号，最终结果等价于正向 `mul16 * sigmoid(mul16)`，但中间舍入按实际带符号链发生，测试 golden 逐位模拟该链。
- `denom` 钳制发生在开方后；全零输入得到 `denom16 = fp16(1e-12)`（下溢为 0 附近）时的行为由该实际链定义，单测中全零/极小 pattern 以 smoke/实际链 golden 覆盖。

## 4 参考资源

- **CANN 算子开发**：Ascend C 算子开发指南（Vector 流水、`Brcb`/`WholeReduceSum`/`DataCopy` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- **数据布局**：NC1HWC0 排布与 `TransData` 转换规则，参见 CANN 文档“数据排布格式”章节。
