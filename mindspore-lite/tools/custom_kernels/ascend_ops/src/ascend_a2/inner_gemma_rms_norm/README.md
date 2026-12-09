# InnerGemmaRmsNorm

## 1 功能说明

`InnerGemmaRmsNorm` 是 CANN 内置 `GemmaRmsNorm` 的**优化变体**（`Inner<Ops>` 前缀规范），面向 MindSpore Lite 昇腾 Atlas 800I A2（arch22）云侧推理。内置实现按头维做 4D 分块，在逐头 4D 输入上的带宽利用率明显低于扁平 `[*, H]` 输入；本算子把前导维拍平、按行一次读入，内部 fp32 计算，走逐行带宽流水。

本算子同时支持把「残差 Add + 消费它的零中心 RMSNorm」融合成一个节点：`add_residual` 属性选中加和模式后，kernel 先算 `x1 + x2`，把 fp16 舍入后的和作为被携带的残差写回，再对**这个舍入值**做归一化。这样每层只读两个操作数、写回残差与归一化两路输出，节点数减半。

### 1.1 算子语义

```text
rows = numel(x1) / H                          # 任意前导维拍平，只按最后一维 H 逐行处理

# add_residual = 0（纯归一化）
norm_in = x1

# add_residual = 1（残差加 + 归一化）
sum     = x1 + x2                             # fp16 RNE 舍入一次，作为被携带的残差写回
norm_in = sum                                 # 归一化基于“舍入后”的 fp16 值提升到 fp32

rstd = rsqrt(mean(norm_in^2) + epsilon)       # [rows]，fp32
y    = norm_in * rstd * (1 + gamma)           # Gemma 风格：gamma 加 1 后乘
```

- 加和模式下 `sum` 与 `y` 的数值与 `Add → 本算子纯归一化模式` 两节点链**逐位一致**（fp32 求和后一次 RNE 舍入 = 正确的 fp16 加法；归一化在舍入后的值上按同一 op 顺序计算），替换不改模型精度；
- `sum` 作为第二路输出保留，下游残差链无需任何改动；纯归一化模式下 kernel 既不读 `x2` 也不写 `sum`，`sum` 输出悬空。

与内置 `GemmaRmsNorm` 的接口差异（GE 在 OM 构建时按 OpDef 精确校验 Custom 节点入参，可选输入不可用，故全部入参必选）：

- 增加 `x2` 输入与 `sum` 输出，由 `add_residual` 属性选择语义；纯归一化调用方把 `x1` 同时接到 `x2`、忽略 `sum`（与 `FusedCausalConvSilu` 的 `conv_state` 同一契约）；
- `rstd` 契约为扁平 `[rows]`（内置返回末维 1 的形状）；不需要该输出的调用方可悬空。

### 1.2 实现要点

- **纯 AIV kernel**（`KERNEL_TYPE_AIV_ONLY`），无 Cube、无跨核同步、无 workspace；两种模式是同一 tiling key 下的运行时分支；
- **逐行流水**：x 行经 `DataCopyPad` 进 UB（H 无需 64 对齐），fp32 工作行做平方和，二段 `WholeReduceSum`：
    - **stage 1**：`ceil(H/64)` 个 repeat，`dstRepStride=1` 把各 repeat 的部分和紧凑落在连续元素偏移（groupnorm 同款写法）；
    - **stage 2**：单 repeat（mask=reps1）折叠部分和，对 8 个结果 lane 整体做 `Muls/Adds/Rsqrt`，规避 reduce 结果复刻语义歧义，再 `GetValue` 取标量 rstd；
- **`(1 + gamma)` 每核只算一次**（fp32），主循环内 y 只需 `Mul + Muls` 两次向量乘；
- **reduce 尾部 `[H, ceil(H/64)*64)` 仅在 Init 时清零一次**（每行 Mul 只写 `[0,H)`，尾部永久保持 0），主循环零额外开销；
- 加和模式下残差 `sum` 的写回与归一化计算并行（V/MTE3 双队列流水）；
- 内部全程 fp32 计算，仅写回时做一次 fp16 舍入；rstd 每行落在独立的 VECOUT 队列块里，4B `DataCopyPad` 与 y 行走同一套队列握手（直接复用共享的 reduce 暂存行时，下一行的 reduce 可能抢在 MTE3 取数前覆写源，把下一行的 rstd 写进本行）。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| x1 | 必选 | float16 | `[*, H]` | 任意秩 ≥ 1，末维 H 为归一化维；加和模式下是残差流（上一层携带的 hidden） |
| x2 | 必选 | float16 | `[*, H]` | 加和模式的支路操作数（attention/MLP 输出）；纯归一化模式传与 `x1` 相同的张量 |
| gamma | 必选 | float16 | `[H]` | Gemma 缩放参数（零中心），kernel 内加 1 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| y | 必选 | float16 | `[*, H]` | 归一化输出，形状同 x1 |
| sum | 必选 | float16 | `[*, H]` | `x1 + x2`，被携带的残差；纯归一化模式不写、可悬空 |
| rstd | 必选 | float32 | `[rows]` | 每行 rstd；可悬空 |

### 2.3 属性

| 属性名 | 是否必选 | 类型 | 默认值 | 说明 |
|--------|----------|------|--------|------|
| epsilon | 否 | float | 1e-6 | rms 分母稳定项 |
| add_residual | 否 | int | 0 | 0 = 纯归一化；1 = 先算 `x1 + x2` 再归一化 |

## 3 约束说明

### 3.1 支持的限定条件

- `1 ≤ H ≤ 4096` 且 `H % 8 == 0`（fp32 工作行 32B 对齐）；上限来自 stage-2 单 repeat 折叠（64 个部分和）；
- `x1`、`x2`、`y`、`sum` 形状一致；dtype 仅支持 fp16，内部 fp32 累加；
- 前导维须在 tiling 时为具体值（与 `chunk_gated_delta_rule` 同契约，动态 S 在执行期 tiling）；
- tiling data：`tiling_detail::InnerGemmaRmsNormTilingData`（host/kernel 共享，声明于 `tiling_detail` 命名空间，注册宏使用限定名）。

### 3.2 不支持的场景（tiling 阶段 `GRAPH_FAILED`，不静默兜底）

- 非 fp16 的 `x1`/`x2`/`gamma`；
- `H` 超出 `[1, 4096]` 或 `H % 8 != 0`；
- `x1`/`x2`/`y`/`sum` 形状不一致，或前导维含动态 `-1`。

### 3.3 数值/精度说明

- 内部全程 fp32 计算，仅写回时做一次 fp16 RNE 舍入；
- 加和模式的 `sum` 是 fp32 求和后的一次 RNE 舍入，语义等价于 fp16 `Add` 节点，与两节点链逐位一致；
- 平方和按 `ceil(H/64)` 个 64-lane repeat 折叠，归约顺序与逐元素参考不同，属 1e-3 量级正常差异。

## 4 参考资源

- CANN 算子开发指南（AscendC 编程模型、`WholeReduceSum` / `DataCopyPad` / `TQue` 流水）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- 同仓参考实现：`src/ascend_a2/fused_qk_norm_rope_bsh`（批量行归约 + `Broadcast` 展开）、`src/ascend_a2/fused_causal_conv_silu`（必选输入的可选语义契约）。

## 5 当前状态与性能摘要

- **性能**：逐行带宽流水；扁平 `[*, H]` 场景与内置实现同为带宽受限，逐头 4D 输入下按行拍平可避免内置 4D 分块的带宽损失；加和模式把 `Add` 与本算子合成一次读写，节点数减半；
- **守卫**：上述 dtype/形状/H 约束在 tiling 直接 `GRAPH_FAILED`，不静默兜底；
- **测试**：单算子 ST 覆盖纯归一化/加和两种模式与 H 边界（每用例 50 iter）。
