# FusedKvRowWrite

## 1 功能说明

`FusedKvRowWrite` 面向昇腾 Atlas 800I A2（arch22，纯 AIV）上 ragged decode 的 KV cache 更新：在一次 kernel launch 内，把当前 token 的 K/V 行原地写进两块预分配的 KV 池。它替代每层对整池做 `mask + where` 的读写方式，只搬需要更新的那一行。

### 1.1 算子语义

对每个 `(b, h)` tile：

```text
k_store[b, h, positions[b, 0], :] = k_row[b, h, 0, :]
v_store[b, h, positions[b, 0], :] = v_row[b, h, 0, :]
```

- `k_store` / `v_store` 的布局为 `[B, H, L, W]`，`k_row` / `v_row` 的布局为 `[B, H, 1, W]`，`positions` 为 `[B, 1]` int64。
- 算子**原地改写** `k_store`、`v_store`，**没有任何输出张量**；调用方在 launch 后直接复用这两块池。
- `positions` 在 kernel 内通过 `GlobalTensor::GetValue` 从**设备显存**读取，不烘进图；每次图 replay 前由调用方用 `copy_` 刷新即可更新位置。
- 位置以 device 数据的形式存在，host tiling 无法校验其取值；当 `positions[b, 0]` 不在 `[0, L)` 时，该 `(b, h)` tile 被**静默跳过**，两块池保持原样。
- 同一 batch 的所有 head 各有独立的 `[b, h]` 池切片，因此不同 batch 行出现重复位置也不会互相覆盖；重复写入同一行是幂等的。

### 1.2 实现要点

- **AIV-only 向量实现**：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，不使用 Cube/AIC，无 workspace，单 tiling key（恒为 0）。
- **按 `(b, h)` tile 轮转调度**：tile 序号 `u = b * H + h`，核 `bid` 从 `bid` 开始以 `usedCoreNum` 为步长处理（`for (u = bid; u < tiles; u += cores)`），`usedCoreNum = min(B * H, GetCoreNumAiv())`，并作为 `blockDim` 下发。
- **GM → UB → GM 搬运**：AscendC 不支持 GM → GM 直连 `DataCopy`，因此每一行先经一个共享的 UB staging buffer，再写回目标池；每次 `DataCopy` 前后通过 `MTE2_MTE3` / `MTE3_MTE2` 事件（`SetFlag` + `WaitFlag`）同步。
- **32B 对齐**：每个 bf16 行按 `AlignUp(W * 2)` 申请 UB，`W % 16 == 0` 保证每次搬运都是 32B 的整数倍；源偏移 `srcOff = u * W`，目标偏移 `dstOff = (u * L + pos) * W`。
- **两个池共用一套寻址**：host 只下发一个 `L`，kernel 对 K/V 池统一以长度 `B * H * L * W` 设置 `GlobalTensor` 并采用同一 `dstOff` 公式，因此 tiling 必须保证 `v_store` 与 `k_store` 形状完全一致（含 `L`）。
- **图捕获下的无输出取舍**：算子刻意不提供“输出 alias 输入”的接口：在 NPU 图捕获场景下，输出张量 alias 被原地改写的输入时，其写入可能随图 replay 丢失；若改为返回一份完整的新池，则需要把整个 `[B, H, L, W]` 复制一遍，正好抵消本算子只写一行的收益。因此接口约定为**原地、无输出**，调用方在捕获图中把 `k_store` / `v_store` 作为输入传入并在 replay 后继续使用；`InferShape` / `InferDataType` 均为不产出输出描述的空实现。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| k_store | 必选 | bfloat16 | `[B, H, L, W]` | `[batch, head, pool_len, head_dim]` | K 池，原地写入，作为输入传入。`B`/`H`/`L`/`W` 由该张量推导，同时作为 K/V 两个池的统一形状基准。 |
| v_store | 必选 | bfloat16 | `[B, H, L, W]` | `[batch, head, pool_len, head_dim]` | V 池，原地写入，形状必须与 `k_store` 完全一致（含 `L`），否则 tiling 拒绝。 |
| k_row | 必选 | bfloat16 | `[B, H, 1, W]` | `[batch, head, 1, head_dim]` | 当前 token 的 K 行；第 2 维必须为 1（`ROW_LENGTH`），`B`/`H`/`W` 与 store 一致。 |
| v_row | 必选 | bfloat16 | `[B, H, 1, W]` | `[batch, head, 1, head_dim]` | 当前 token 的 V 行；布局与约束同 `k_row`。 |
| positions | 必选 | int64 | `[B, 1]` | `[batch, 1]` | 每个 batch 行要写入的池槽位（`posGm.GetValue(b)`）。必须为 rank 2、宽度 1、第 0 维等于 `B`；kernel 从设备显存读取。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| （无） | — | — | — | — | 算子**无输出张量**：原池 `k_store` / `v_store` 通过**原地改写**产生效果。`InferShapeFusedKvRowWrite` 与 `InferDataTypeFusedKvRowWrite` 仅在 `context == nullptr` 时返回 `GRAPH_FAILED`，否则直接返回 `GRAPH_SUCCESS`，不设置任何输出 shape / dtype。ST 中把被改写的 `k_store` / `v_store` 作为 `outs` 传给 harness（带 decode 名称），以便读取写后的池内容做逐字节比对。 |

### 2.3 属性

无。算子没有属性参数，`tilingKey` 恒为 0（`context->SetTilingKey(0)`）。

### 2.4 Tiling 数据结构

host / device 共享的 `fused_kv_row_write_tiling_detail::FusedKvRowWriteTilingData`（`op_kernel/fused_kv_row_write_tiling_data.h`，`#pragma pack(push, 8)` + `alignas(8)`），位于命名空间 `fused_kv_row_write_tiling_detail`，kernel 入口通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 以限定名引用：

| 字段 | 类型 | 含义 |
|------|------|------|
| B | int64_t | batch（`k_store` 第 0 维） |
| H | int64_t | head 数（`k_store` 第 1 维） |
| L | int64_t | 池长度（`k_store` 第 2 维），K/V 共用 |
| W | int64_t | 行宽（`k_store` 第 3 维），单位元素个数（bf16） |
| usedCoreNum | int64_t | 实际启动的 AIV 核数 = `min(B * H, GetCoreNumAiv())`，同时作为 `blockDim` |

host tiling 内的编译期常量（`op_host/fused_kv_row_write_tiling.cpp`）：`KV_DIM_NUM = 4`（store/row rank）、`POS_DIM_NUM = 2`（positions rank）、`ROW_LENGTH = 1`（row 第 2 维）、`ALIGN_ELEMS_BF16 = 16`（32B 对齐）、`BYTES_BF16 = 2`、`BYTE_ALIGN = 32`、`UB_FIXED_OVERHEAD = 1024`（UB 固定开销与安全余量）、`INPUT_DESC_NUM = 5`。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22，Atlas 800I A2） | def 只注册了 Atlas 800I A2 的 `OpAICoreConfig`，纯 AIV。 |
| 输入数据类型 | k_store / v_store / k_row / v_row = bfloat16；positions = int64 | `CheckKvDtypes` 逐输入校验（前 4 个 BF16，第 5 个 INT64），不匹配返回 `GRAPH_FAILED`。 |
| 输入格式 | `FORMAT_ND` | def 声明 ND；kernel 按连续线性布局寻址，不处理 `FRACTAL_NZ` 等分形布局。 |
| B / H / L | 均 ≥ 1 | `CheckKvShape` 要求 `B >= 1`、`H >= 1`、`L >= 1`，`L = 0` 的空池在 tiling 拒绝。 |
| W（行宽） | ≥ 16 且为 16 的倍数 | 保证 bf16 行为 32B 的整数倍（`DataCopy` 对齐）；同时要求 `W <= INT32_MAX / 2`，避免 `W * 2` 转 int32 溢出。 |
| W 上界（UB） | `AlignUp(W * 2) + 1024 <= ubSize` | host 通过 `GetCoreMemSize(CoreMemType::UB)` 读取平台 UB 容量校验（`FitsUb`），固定开销 `UB_FIXED_OVERHEAD = 1024`；ST 在 A2 上以 W = 131072（256 KiB 行，超过约 192 KiB UB）验证拒绝。 |
| store 形状 | `k_store` 与 `v_store` 必须完全相同 | `SameKvShape` 交叉校验 B/H/L/W 四维，`L` 不一致会在 tiling 阶段失败而非越界写。 |
| row 形状 | `k_row` / `v_row` 第 2 维必须为 1 | 且 B/H/W 与 store 一致。 |
| positions 形状 | `[B, 1]` | rank 必须为 2，第 0 维等于 B，第 1 维等于 1；不符在 tiling 拒绝。 |
| 动态 shape | 支持 | def 打开 `DynamicCompileStaticFlag` / `DynamicFormatFlag` / `DynamicRankSupportFlag` / `DynamicShapeSupportFlag`（`NeedCheckSupportFlag(false)`）；tiling 在运行时按实际 shape 校验并计算 `usedCoreNum`。 |
| workspace | 0 | 无跨核依赖，`workspaces[0] = 0`。 |
| 任务类型 | `KERNEL_TYPE_AIV_ONLY` | 不使用 Cube/AIC。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

以下任一条件不满足时，`FusedKvRowWriteTilingFunc` 返回 `GRAPH_FAILED`（`GetKvShapes` / `CheckKvShape` / `CheckKvDtypes` / `FitsUb` / `FillTiling` 任一检查失败）：

- **tiling context 为空**：入口 `context == nullptr` 直接失败。
- **输入 shape 获取失败**：5 个输入中任一 `GetInputShape` 返回空指针。
- **rank 不符**：`k_store` / `v_store` / `k_row` / `v_row` 的 rank 不为 4，或 `positions` 的 rank 不为 2。
- **store 形状不一致**：`v_store` 的 B/H/L/W 任一维与 `k_store` 不同（含 `L` 不一致，如 `k_store` 为 `[1,1,8,16]`、`v_store` 为 `[1,1,4,16]`）。
- **row 形状不一致**：`k_row` / `v_row` 第 2 维不为 1（`ROW_LENGTH = 1`），或 B/H/W 与 store 不同。
- **positions 形状不符**：不是 `[B, 1]`（rank 或宽度错误）。
- **非法 / 空维度**：`B < 1`、`H < 1` 或 `L < 1`（`L = 0` 的空池）。
- **W 非法**：`W < 16` 或 `W % 16 != 0`（如 W=8、W=24）；以及 `W > INT32_MAX / 2`（`W * 2` 无法装入 int32）。
- **dtype 不符**：任一输入 desc 为空，或前 4 个输入不是 `DT_BF16`，或 `positions` 不是 `DT_INT64`（如 int32 positions）。
- **UB 不足**：`GetPlatformInfo()` 为空、`ubSize == 0`，或 `AlignUp(W * 2) + UB_FIXED_OVERHEAD > ubSize`（如 W = 131072）。
- **tiling 填充失败**：`GetTilingData` 返回空、平台信息为空、`GetCoreNumAiv() == 0`，或 `GetWorkspaceSizes(1)` 返回空指针。

### 3.3 数值与精度说明

- **逐比特相等**：算子只做逐字节搬运，不做任何算术，输出与输入行**逐比特相等**；ST 对已写行和未触碰行分别做逐字节比对（written rows 与 golden 相等，untouched rows 与原池相等）。
- **越界位置静默跳过**：`pos < 0` 或 `pos >= L` 时 `WriteTile` 直接返回，不写任何数据，池内容保持原样；host 无法校验，因为 `positions` 是设备数据。
- **K/V 同位置同步写**：K/V 两个池使用同一个 `positions[b, 0]`；一个位置合法则两个池都写，非法则两个池都不写。
- **重复位置幂等**：同一 batch 行的重复位置（或不同 batch 行在同一 `[b, h]` 切片外的重复值）是幂等的；ST 的 `repeat_check` 依赖这一性质。
- **不做类型转换与归一化**：全链路为 bf16 原始数据搬运（sizeof = 2 字节），inf / nan 等特殊位模式原样复制；ST 中 inf/nan 用例仅检查完成性（ABNORMAL）。

## 4 参考资源

- **单算子 ST**：[test_fused_kv_row_write.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_fused_kv_row_write.py)，覆盖部署形状（Qwen4 decode 池 W=256、L 至 32768）、W/L/H/B 边界、位置语义（越界/重复/全非法/乱序）、数据模式（zeros/tiny/large/huge/mixed/spike/denorm/negative/alt/inf/nan）与 tiling 拒绝矩阵（r01–r10）。
- **同族 A2 算子文档**：[fused_causal_conv_silu/README.md](../fused_causal_conv_silu/README.md)、[fused_qk_norm_rope_bsh/README.md](../fused_qk_norm_rope_bsh/README.md)、[inner_gemma_rms_norm/README.md](../inner_gemma_rms_norm/README.md)。
- **CANN Ascend C 算子开发指南**（`DataCopy`、`GlobalTensor`、TPipe/TBuf 与 MTE 事件同步）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
