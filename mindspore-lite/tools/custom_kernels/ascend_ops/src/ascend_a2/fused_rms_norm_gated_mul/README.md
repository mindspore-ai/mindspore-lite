# FusedRmsNormGatedMul

## 1 功能说明

`FusedRmsNormGatedMul` 是 Gated DeltaNet 门控 RMSNorm 链的**单 kernel 融合件**（`Fused<CustomOps>` 命名规范），面向 MindSpore Lite 昇腾 Atlas 800I A2（arch22，AIV-only）云侧推理。原链路为 CANN `RmsNorm` + `Sigmoid` + `Mul` + `Mul` 四个 kernel；在典型部署张量 `[65536, 128]` fp16 上单次约 **124us**（msprof 实测）。本算子将其融合为一次读 x/gate、一次写 y。

### 1.1 算子语义

```text
mean = (1/D) * sum_d float(x16[d])^2        # fp32 累加
inv  = 1 / sqrt(mean + epsilon)             # fp32
n16  = fp16(float(x16[d]) * inv)            # 舍入点 1（fp16）
t16  = fp16(float(w16[d]) * float(n16[d]))  # 舍入点 2（精确 fp16 乘）
y[d] = fp16(float(t16[d]) * silu(float(g16[d])))   # silu 在 fp32，最后一次 fp16 舍入
```

- 两个 fp16 舍入点是原网络链的真实舍入位置，必须逐位复现：n16 先舍入再参与第二次乘，t16 是 `w16 × n16` 的**真 fp16 乘法**（half×half 乘积在 fp32 中精确，等价于 fp32 乘后舍入）；
- 除这两处外全链路 fp32，最后乘积只做一次 fp16 舍入；不可把 silu 提前舍入到 fp16（会在 ~25% 元素上引入 1ulp 系统偏差）。

### 1.2 实现要点

- **纯 AIV kernel**（`KERNEL_TYPE_AIV_ONLY`），40 个 vector core，无 Cube、无跨核同步、无 workspace；
- **填充行布局**：每个 UB block 持 `blockRows=48` 行、每行 `dPad=ceil(D/64)*64` 个 lane 的填充 tile，使 64-lane chunk 边界与行边界重合；D=128 时 `dPad==D`，走整块 `DataCopy` 快路，D 非 64 倍数时逐行 `DataCopyPad`（慢路径，非常见形状）；
- **行平方和**：chunk 0 直接复用已转 fp32 的 x（一次 `Mul`），其余 chunk 用混合精度 `MulAddDst`（half×half 精确累加进 fp32 的 `[rows,64]` 累加器）；整个 block 只做一次 `WholeReduceSum`；
- **rstd 广播**：一次 `Brcb` 得到每行 8-lane rstd，x×inv 的 64-lane 乘直接用 `src1BlkStride=0` 读该行 8-lane 块，**不展开**整块 rstd tile；
- **无 Sigmoid/Silu 内建**（AscendC 仅 aclnn 层有）：silu 用 `Muls(-1) → Exp → Adds(1) → Div(g, 1+exp(-g))` 在 fp32 完成；
- **权重乘一条指令**：fp16 repeat 覆盖 128 lane，`Mul(yT, yT, wUb, mask=dPad, rep=rows)` 一次处理整行，权重 tile 每行从头部复用（`src1RepStride=0`）；
- **双 fp32 全块暂存**（bufG：gate→x→n16→y；bufD：silu），输入队列深度 3（提前 2 个 block 预取）、输出队列深度 2；UB 每元素约 26B，tiling 从 48 行起按 8 行递减直至装进 192KB UB；
- **数值验证**：设备 fp16 `Mul` 的 rint 行为先在 device 7 上用 375 万组随机 fp16 位型对（含 61 万组次正规数）验证与 `(a.float()*b.float()).half()` 逐位一致，才放心把舍入点 2 做成真 fp16 乘。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| x | 必选 | float16 | `[*, D]` | 任意秩 ≥ 1，末维 D 为归一化维（前导维拍平为 rows） |
| weight | 必选 | float16 | `[D]` | 普通 RMSNorm 权重（**不是** 1+gamma），长度必须等于 D |
| gate | 必选 | float16 | `[*, D]` | 门控输入，形状必须与 x 完全一致 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 说明 |
|--------|----------|----------|----------|------|
| y | 必选 | float16 | `[*, D]` | 形状同 x；AutoContiguous |

### 2.3 属性

| 属性名 | 是否必选 | 类型 | 默认值 | 说明 |
|--------|----------|------|--------|------|
| epsilon | 否 | float | 1e-6 | rms 分母稳定项 |

## 3 约束说明

### 3.1 支持的限定条件

- `D % 8 == 0`、`D >= 8`、`rows >= 0`、`D / 8 <= 255`（repeat-stride 字段为 uint8 个 block）；
- **空张量**：支持 `rows == 0`，此时输出为空张量，kernel 不做任何计算（仍启动 1 个 block 以保持 `SetBlockDim` 合法）；
- x 与 gate 形状完全相同，weight 长度等于 D，三者与 y 均为 fp16（kernel 单一实例化）；
- UB 预算：每元素约 26B，48 行块装不进 192KB 时 tiling 自动缩块；8 行块需 `194·dPad + 2816 <= 180224` 字节，即 `dPad <= 896`，故最大支持 `D = 896`；
- D 不是 64 的倍数时走逐行 `DataCopyPad` 填充路径（正确但慢，`D = 128` 不走）；
- tiling data：`tiling_detail::FusedRmsNormGatedMulTilingData`（host/kernel 共享，声明于 `tiling_detail` 命名空间，注册宏使用限定名；`blockRows`、队列深度、UB 预算等常量在该头文件单源维护）。

### 3.2 不支持的场景（tiling 阶段 `GRAPH_FAILED`，不静默兜底）

- `D > 896`（`dPad` 至少 960，8 行块已超出 UB 预算）；
- 非 fp16 的 x/weight/gate，或 x 与 gate 形状不一致、weight 长度不等于 D。

### 3.3 数值/精度说明

- 两个 fp16 舍入点是原网络链的真实舍入位置，必须逐位复现：n16 先舍入再参与第二次乘，t16 是 `w16 × n16` 的**真 fp16 乘法**（half×half 乘积在 fp32 中精确，等价于 fp32 乘后舍入）；
- 除这两处外全链路 fp32，最后乘积只做一次 fp16 舍入；不可把 silu 提前舍入到 fp16（会在 ~25% 元素上引入 1ulp 系统偏差）。

## 4 参考资源

- CANN 算子开发指南（AscendC 编程模型、`WholeReduceSum` / `Brcb` / `MulAddDst` / `DataCopyPad` / `TQue` 流水）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
- 同仓参考实现：`src/ascend_a2/inner_gemma_rms_norm`（逐行 rstd、`dstRepStride=1` 的部分和紧凑落位）、`src/ascend_a2/fused_qk_norm_rope_bsh`（批量行归约 + `Broadcast` 展开）。

## 5 当前状态与性能摘要

- **性能**：热数据（aclnn 直调，输入常驻）`[65536,128]` min 64.2us / median 65.0us；对照原 4-kernel 链约 124us/call，约 1.9×。冷数据（每次调用重传 50MB）kernel 时间约 90.7us，受 HBM 带宽地板限制；
- **守卫**：`D > 896`、dtype/形状不匹配在 tiling 直接 `GRAPH_FAILED`，不静默输出；
- **测试**：单算子 ST 覆盖典型形状与 D 边界（每用例 50 iter，nrmse/cosine 判定）。
