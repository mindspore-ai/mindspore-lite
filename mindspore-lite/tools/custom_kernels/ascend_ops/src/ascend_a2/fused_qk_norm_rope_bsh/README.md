# FusedQKNormRopeBSH (A2)

## 1 功能说明

`FusedQKNormRopeBSH` 是 Atlas 300I Duo 同名算子在 Atlas 800I A2（arch22）上的纯 AIV 实现，接口与 300I Duo 版本保持一致：q/k 以 **BSH 扁平行** `[M..., H*D]` 进出，cos/sin 为 **NeoX rotate-half 半表** `[M..., ROT/2]`，D 由 `len(gamma_q)` 判定。它把全注意力层里的「逐头 q RMSNorm + 逐头 k RMSNorm + 2 次 Transpose + 部分 NeoX RoPE（Slice/Concat/Neg/Add/Mul/Add）」整条链融合成**一个纯 AIV 向量 kernel**。

与 300I Duo 版本的两处刻意差异：

- **部分 RoPE**：本算子支持 `ROT < D`（如 D=256、ROT=64），只旋转每行前 ROT 维；300I Duo 版本为全头旋转（ROT=D）。
- **gamma 语义**：本算子接受模型存储的**零中心权重**，内核按 `1 + gamma` 缩放；300I Duo 版本接受普通乘子。不能在调用侧预加 1 再传入：gamma 是 fp16，预加会把 `1 + gamma` 一起舍入，与模型 fp32 语义不一致。

### 1.1 算子语义

对 q 的每一行 `(m, hq)`、k 的每一行 `(m, hkv)`（行 = 该头 D 个元素，行内 fp32 计算）：

```text
ms   = (1 / D) * sum_d x[d]^2
rstd = rsqrt(ms + epsilon)
xn   = x * (1 + gamma[d]) * rstd            # Gemma 风格：零中心 gamma，缩放因子是 (1 + gamma)
# 部分 NeoX rotate-half，仅前 ROT 维，H = ROT / 2
out[0:H)   = xn[0:H)   * cos - xn[H:ROT) * sin
out[H:ROT) = xn[H:ROT) * cos + xn[0:H)   * sin
out[ROT:D) = xn[ROT:D)
```

- `cos/sin` 为半表（宽度 H=ROT/2），两半旋转共用同一行表。这与 300I Duo 算子以及标准 NeoX 半表形态一致；当调用方的 rotary 表按 `cat(freqs, freqs)` 构造时两半逐位相等，半表读取不改变数值。
- 全程 fp32，写回时只做**一次** fp16 舍入（`CAST_RINT`，RNE，与 torch `.half()` 一致）。
- `rstd` 是逐行标量且 RoPE 是线性变换，因此实现里把 `rstd` 提到旋转**之后**统一乘一次，数学等价、少一遍逐行乘。

### 1.2 实现要点

- **纯 AIV kernel**（`KERNEL_TYPE_AIV_ONLY`），无 Cube、无跨核同步、无 workspace、单 tiling key；
- **token-block 调度**：前导维展平为 `tokens`，一个 block = `tokenBlock` 个 token，即 `tokenBlock*Hq` 行 q 紧跟 `tokenBlock*Hkv` 行 k；同一 token 的 q/k 行共享同一行 rotary 半表。q/k 在 GM 中分别连续，因此每个 block 的 q、k、cos、sin 各一次 `DataCopyPad` 搬运，拼成一块连续的 `[nRows, D]` fp32 工作区；
- **批量行归约**：整块一次性 `Cast` 成 fp32、一次 `Mul` 求平方；先用逐行 repeat-strided 的 level-0 `Add` 把 `D/64` 个 64-lane 列块按二叉折叠成 1 块（每个 `(h, h+step)` 对一条指令覆盖全部 `nRows` 行），再发**一条**原始 `WholeReduceSum`（`mask=64`、`repeatTimes=nRows`、`srcRepStride=D/8` 个 32B block、`dstRepStride=1` 使部分和紧凑落位）——每 block 只有 1 条 vcadd + `D/64-1` 条 Add。vcadd 是这条链上最慢的向量指令，折叠后再归约是本算子最主要的提速点；
- **`rsqrt` 两次 Newton 迭代**（`y ← y·(1.5 − 0.5·ms·y²)`）：结果不继承硬件 rsqrt 近似误差，与 fp32 参考逐位可比；
- **`Broadcast<float, 2, 1>`** 把 `[nRows, 1]` 的 rstd 展成 `[nRows, D]`（无标量 GetValue 往返，操作数保持 32B 对齐）；
- **level-0 重复步长指令整批处理行**：`(1+gamma)` 的乘法每 64 lane 发一条、`repeatTimes` = 该流（q 或 k）的行数；旋转对每个 token 的 q/k 行各发 5 条（`Mul(B,sin)` → `Mul(B,cos)` → `MulAddDst(B, A, sin)` → `Mul(A,cos)` → `Sub(A, tmp)`，vmla 只发一条指令），cos/sin 行用 `src1RepStride=0` 复用；rstd 是逐行标量、旋转是线性变换，所以最后对整块发一遍 `Mul`；
- **`(1+gamma)` 每核只算一次**（fp16 载入 → fp32 `Adds 1.0` 常驻 UB）；
- **流水**：`VECIN` / `VECOUT` 队列深度 2，MTE2 预取下一 block 与当前 block 计算重叠，MTE3 在出口队列中排出；每 block 输出 q、k 各一次连续 `DataCopyPad`。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| q | 必选 | float16 | `[M..., Hq*D]` | q 投影输出，BSH 扁平行、头主序；前导维任意 |
| k | 必选 | float16 | `[M..., Hkv*D]` | k 投影输出；前导维与 q 一致 |
| gamma_q | 必选 | float16 | `[D]` | q_norm 权重，**零中心**（缩放用 `1 + gamma`，Gemma 约定）；长度即 D |
| gamma_k | 必选 | float16 | `[D]` | k_norm 权重，同样零中心 |
| cos | 必选 | float16 | `[M..., ROT/2]` | NeoX rotate-half 余弦半表；前导维与 q 一致 |
| sin | 必选 | float16 | `[M..., ROT/2]` | NeoX rotate-half 正弦半表 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| q_out | 必选 | float16 | `[M..., Hq*D]` | 与 q 同形状同布局 |
| k_out | 必选 | float16 | `[M..., Hkv*D]` | 与 k 同形状同布局 |

### 2.3 属性

| 属性名 | 是否必选 | 类型 | 默认值 | 说明 |
|--------|----------|------|--------|------|
| epsilon | 否 | float | 1e-6 | `mean(x^2)` 的稳定项，加在 fp32 均值上 |

### 2.4 Tiling 数据结构

`tiling_detail::FusedQKNormRopeBSHTilingData`（host / kernel 共享，声明于 `tiling_detail` 命名空间，注册宏使用限定名，8B 对齐）：

| 字段 | 说明 |
|------|------|
| tokens, hq, hkv, d, rot, half | 形状展开（`tokens` = 前导维乘积，`half = ROT/2`） |
| tokenBlock, coreNum, rowsPerToken, reduceHalves | 调度：每 block 的 token 数、实际启动核数、每 token 行数、`D/64` |
| epsilon, invD | 数值参数（`invD = 1/D`） |

## 3 约束说明

### 3.1 支持的限定条件

- dtype 全 fp16（6 输入 + 2 输出），内部 fp32 计算；
- q/k 秩 ≥ 2 且前导维一致；q/k 尾维分别是 D 的整数倍（D 由 `len(gamma_q)` 判定）；`cos/sin` 与 q 同秩、前导维一致、尾维同为 ROT/2；
- `D % 64 == 0`：行平方和按 64 lane 一条 vcadd 发，行必须是整数个 repeat；
- `H = ROT/2` 是 16 的倍数（`ROT % 32 == 0`）：半表行按 32B 对齐，fp32 cos/sin 轨道与 rotate-half 临时行都保持对齐向量操作数；
- `32 <= ROT <= D`：支持部分 RoPE，但两个旋转半行都必须非空；
- 前导维乘积不超过 `INT32_MAX / 2`；所有维度在 tiling 时必须为具体值（动态 S 由执行期 tiling 解析后进入，`-1` 直接拒绝）；
- A2（arch22）AIV 核数由 `GetCoreNumAiv()` 决定（40）；block 数少于核数时只启动 block 数个核。

### 3.2 不支持的场景（tiling 阶段 `GRAPH_FAILED`，不静默兜底）

- 秩/dtype/形状不一致，或输出形状不镜像输入；
- 任一维为动态 `-1` 或非正；
- `epsilon <= 0` 或 NaN（`rsqrt(ms + eps)` 不得见到非正参数）；
- 违反上述任一 32B/64 lane 对齐约束；
- 单个 token 的 fp32 工作区（`2*(Hq+Hkv)*D*4` 字节 + 双缓冲 in/out 队列）都放不进 176KB UB 预算（A2 单核 UB 192KB）。

### 3.3 数值/精度说明

- 参考实现为 fp32 数值流程：`(1+gamma)` 在 fp32 乘、最后一次性 fp16 RNE；
- 求和顺序与逐元素参考不同（列块折叠 + 64 lane 树形 vcadd），属正常 1e-3 量级差异；rstd 经 2 步 Newton 收敛到 fp32 精度，不引入硬件 rsqrt 近似偏差；
- 半表接口的等价性由构造保证：调用方的 cos/sin 按 `cat(freqs, freqs)` 构造时两半逐位相等，半表读取不改变数值。

## 4 参考资源

- CANN 算子开发指南（AscendC 编程模型、`WholeReduceSum` / `Broadcast` / `MulAddDst` / `DataCopyPad` / `TQue` 流水）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- 同仓参考实现：`src/ascend_a2/inner_gemma_rms_norm`（Gemma 零中心 gamma、逐行 rstd、`dstRepStride=1` 的部分和紧凑落位）、`src/ascend_a2/fused_qk_l2norm_chunk_gated_delta_rule`（`QKNormalizeRows`：批量 `WholeReduceSum` + `Broadcast` 展开）、`src/ascend_a2/fused_causal_conv_silu`（`MulAddDst` 单指令 vmla）；
- 300I Duo 版本 `src/ascend_300iduo/fused_qk_norm_rope_bsh`：同名、同 BSH/半表接口；差异见第 1 节。

## 5 当前状态与性能摘要

- **性能**：BSH 半表接口在 A2 上以 aclnn 直调实测（50 iter，热数据）：典型形状 `[1,2048,...]` median **85.3 µs**，state `[1,3072,...]` median **111.8 µs**；对照原先 8+ 节点的整条链 ~950 µs/层，约 **11×**；
- **守卫**：形状/dtype/对齐不满足时 tiling 直接 `GRAPH_FAILED`，不静默兜底；
- **测试**：单算子 ST 覆盖典型形状、`ROT = D` 与 `ROT < D`、短行（每用例 50 iter，nrmse/cosine 判定）。
