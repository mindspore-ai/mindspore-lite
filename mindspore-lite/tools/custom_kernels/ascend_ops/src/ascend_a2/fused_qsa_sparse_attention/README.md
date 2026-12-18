# FusedQsaSparseAttention

## 1 功能说明

`FusedQsaSparseAttention` 是 QSA（Query-side Sparse Attention）索引器驱动的稀疏注意力前向算子，面向 MindSpore Lite 昇腾 Atlas 800I A2 推理场景。算子把原先的 host 侧链式调用（按行构造稀疏注意力 mask + GQA 展开 + bf16 矩阵乘链）融合为单个 Cube + Vector 混合 kernel：输入每个 query 行的 4-token 组选择列表 `topk_groups`，在一次 kernel 内完成稀疏可见性判定、缩放点积注意力与输出归一化。

### 1.1 算子语义

设 batch 索引为 `b`，query 行号 `r ∈ [0, Tq)`，KV token 号 `t ∈ [0, kv)`，组号 `g(t) = t // 4`（`GROUP_SIZE = 4`），`group_bit(r, g)` 表示组号 `g` 是否出现在第 `r` 行的 `topk_groups[b, r, :]` 选择列表中（列表长度固定 `TOPK = 512`，以 `-1` 填充，组号无序且每行内互不相同，所有头共享同一份选择）。缩放因子固定为 `1/√256 = 0.0625`。对每个 query 行、每个 query 头 `h`（对应 KV 头 `hkv = h // ng`，`ng = Hq / Hkv`）：

```text
# 可见性规则（因果带 AND 组选择并集形成组带）
visible(r, t) = (t <= r)
                AND ( group_bit(r, g(t))
                      OR (g(t) == r // 4 AND (r & 3) != 3) )

# 缩放点积注意力
score[r, t] = 0.0625 * dot(q[b, r, h, :], k[b, hkv, t, :])
out[b, r, h, :] = sum_{t: visible(r, t)} softmax_t(score[r, t]) * v[b, hkv, t, :]
```

可见性规则的第二项是“形成组带”（forming-group band）：当行号 `r % 4 != 3` 时，当前尚未闭合的组 `r // 4` 中截至 `r` 的 token（`[4*(r//4), r]`）总是可见，即使该组没有出现在 `topk_groups` 中；当 `r % 4 == 3` 时该带为空，形成组本身只有在被选中时（`group_bit` 为真）才可见。`(t <= r)` 的因果条件同时屏蔽了形成组的未来 token 与 KV 尾部 padding 行（`t >= Tq`）。

本算子采用**单遍 prefill 契约**：`Tq` 等于真实 query/KV token 数，调用方把 `k`/`v` 在尾部补齐到 `kv = Align64(Tq)`（补齐行数 `< 64`）。补齐行对所有 query 行均不可见（因果条件 `t <= r` 恒不成立），因此其内容不影响结果，只要求形状满足 64 对齐。

### 1.2 实现要点

- **单算子替代三段 host 路径**：框架侧原流程为 `build_topk_attention_mask`（int8 scatter 构造稀疏 mask）→ GQA 展开与 bf16 矩阵乘链 `_sparse_attention` → 输出整理。本算子把 mask 构造、软最大化、两次矩阵乘与归一化合并在一个 `KERNEL_TYPE_MIX_AIC_1_2`（1 AIC : 2 AIV）kernel 内完成，以 `topk_groups` 作为唯一稀疏元数据输入。
- **任务划分与网格步进**：一次算子调用共有 `B * ceil(Tq / 64)` 个 task，每个 task 负责一个 batch 元素的连续 64 个 query 行以及该 batch 的全部 `Hq` 个头（选择 mask 跨头共享）。task 在所有 `usedCoreNum` 个 MIX 核组的 `2 * usedCoreNum` 个 AIV 上按 `GetBlockIdx()`、`GetBlockNum() * GetTaskRatio()` 网格步进执行；`usedCoreNum = min(aicNum, task 总数)`，保证每个启动的核组都进入 KFC 循环，并作为 `blockDim`。
- **前缀遍历 + 密集 64×64 tile**：第 `tileIdx` 个 task（`tileIdx = r0 / 64`）的 KV 范围取连续前缀 `[0, 64 * (tileIdx + 1))`，即 `laneCount_ = tileIdx + 1` 个 64-token lane。由于 task 内任意 query 行的因果上界均不超过 `64 * (tileIdx + 1) - 1`，前缀对可见 token 总是安全超集；在真实 QSA 数据上，每行选择并集恰好等于该连续前缀，无需压缩或排序。因此 KV 迭代是稠密的 64×64 块，稀疏机制仅剩每行每 lane 的 16 位“组存在”位图展开。
- **BuildLanes（每行 512 个组号分桶为 16-bit lane）**：组号 `g` 映射到 lane `g >> 4`、位 `2^(g & 15)`。kernel 直接把 `(127 + (g & 15)) << 23` 写入 IEEE-754 指数域并重解释为 float，从而用纯浮点整数运算精确构造 `2^(g & 15)`（无需 libm，规避向量指令集缺少 int32 位与/或的限制）。每个 64 项 chunk 做比较/选择，再对每行求和；由于行内真实组号互不相同，不同 2 的幂之和恰好等于 16 位按位或。结果写入 GM 的 fp32 lane 表 `[maxLanes][64]`，供该 task 的所有头和 tile 复用。每个 task 512 个组号按 `kEntChunk = 64` 分 8 个 chunk 载入，lane 按 `kLaneBatch = 16` 分批归约，批间用 `SyncMte3ToV` 消除 `Duplicate(accP_)` 与上一批 MTE3 写回之间的 WAR 冒险。`-1` 哨兵落入 lane `-1` / bit 15，任何负数或越界组号都不会匹配真实 lane。
- **GatherQ**：逐头把 `[64, 256]` 的 q 行按 `Hq` 行步长用一次 2D `DataCopyPad`（MTE2）搬入 KFC workspace 的连续 `qG` 平面，使 Cube 读到的 A 矩阵连续；末尾不足 64 行的部分补 0。
- **整作业 Cube 矩阵乘 + 两遍向量 Softmax**：按 KV 头 `kvh` 和每组至多 `HEAD_CAP = 4` 个 query 头（`perCall_ = min(ng, 4)`）循环：
    - `bmm1`：整作业 `S[perCall*64, kv] = qG[perCall*64, 256] × k[kv, 256]^T`（bf16 输入、fp32 输出、transB，ND 格式）。
    - **Pass 1**：对每个 head 的每个 `[64, 64]` S tile 先 `S * scale` 再加掩码，用 `WholeReduceMax`（`ORDER_ONLY_VALUE`）刷新每行运行最大值；运行最大值初值为 `kMaxInitV = -1e20`。
    - **Pass 2**：重新载入 S tile、重新施加掩码、`Brcb` 广播行最大值后 `exp(S - rowMax)`，`WholeReduceSum` 累加每行分母，再用 `CAST_RINT` 把概率舍入为 bf16 写入 `P[perCall*64, kv]`。两遍分别手写（而非 `SoftmaxFlashV2`），因为融合 API 需要自带 tiling 且按自身基本块分组归约，而普通 reduce 算子每行打包一个 float，正好匹配本算子需要的逐行状态。
    - `bmm2`：整作业 `O[perCall*64, 256] = P[perCall*64, kv] × v[kv, 256]`（bf16 输入、fp32 输出）。
    - **NormalizeHead**：每头把 fp32 的 O 除以 fp32 行和（`Brcb` 广播），`CAST_RINT` 舍入为 bf16 后按 `Hq` 行步长写回 `out` 的有效行（`rowCount_` 行）。
- **掩码在 0/1 域构造再转加性**：`maskU_` 先按元素保存 1（可见）或 0（不可见）。每个 tile 由三部分组成：16 位 lane 的按列位提取（乘预计算的 `invPow[c][c'] = 2^-(c>>2)`、`CAST_FLOOR`、减 2 倍右移值取最低位）、形成组带（仅在对角 tile、`r % 4 != 3` 时把 `[4*(r//4), r]` 并入）与对角 tile 的因果项（`diagF`，`c <= r` 为 0、否则为 `kMaskV`）。组合用 `Max`（逻辑或）；若直接用加性掩码做“或”会在 `-inf` 语义下变成“与”，因此必须先在 0/1 域取并集，再线性映射为 `0` / `-1e30` 的加性掩码，最后仅在对角 tile 累加因果项。
- **双下限保护全屏蔽 tile**：不可见项加性掩码为 `kMaskV = -1e30`，运行最大值初值为 `kMaxInitV = -1e20`。全屏蔽 tile 上 `exp(-1e30 + 1e20) = 0`，对行和贡献为 0；若只用单一底限会得到 `exp(0) = 1` 而污染分母。
- **P 平面尾部清零**：`bmm2` 以 `K = kv`（等于 P 平面的行主距）执行，因此 P 的每一列都必须有定义。每个 task 的 Pass 2 只写前缀内 `[0, 64 * laneCount_)` 列，剩余列 `[64 * laneCount_, kv)` 对所有行都不可见、概率恒为 0，kernel 显式清零这些 tile，避免复用 workspace 中上一次调用残留的数据经 `bmm2` 混入输出。所有 tile 读写均为完整 64 列块（依赖调用方 `kv == Align64(Tq)` 的填充契约）。
- **同步与 KFC 协议**：Cube 由核组内两个 AIV 通过 KFC（`REGIST_MATMUL_OBJ`）共享。`IterateAll` 为同步调用（client 等待 fixpipe 信号），因此之后可直接从 GM 读取 S/O；client 的 `PostMessage` 排在所有在途 MTE3 store 之后，保证 `qG`/P 对 Cube 可见。其余向量搬运手写 `SyncMte2ToV`/`SyncVToMte2`/`SyncVToMte3`/`SyncMte3ToV`/`SyncMte2ToMte3`/`SyncMte3ToMte2` 事件同步，level-2 调用后通过 `NormMask()` 恢复 NORM 掩码模式。
- **UB 手工分窗与静态断言**：kernel 在 Vector 核可用的 188416 B UB 中使用 163840 B，剩余空间留给 KFC client 消息暂存（`kKfcParkBytes = 512` 保留一个 VECIN 基址）与 matmul。预计算常量 `invPow`、`diagF`、共享窗口（BuildLanes 的 `accP`/`redT`/`cmpU` 与注意力阶段的 `laneP`/`lane8`/`maxE`/`sumE`/若干小行缓存，两阶段复用同一偏移）、以及 6 个 16K 分阶段复用槽按存活区间排布，并对关键边界加 `static_assert`。注意 `Brcb` 会写满 `[64][8]` = 2048 B 的 `maxE_`/`sumE_`，窗口内 `ones_/zeros_/bandRow_` 必须落在 `sumE_ + 2048` 之后。
- **图捕获安全**：kernel 内无 `GetValue`/主机回读、无 `SyncAll`/跨 AIV 屏障、无 `SetSysWorkspace`（仅 `GetSysWorkSpacePtr` 供 KFC 暂存）；任务划分来自 `GetBlockIdx()/GetBlockNum()/GetTaskRatio()` 与 tiling 数据，所有分支均为编译期常量或读取 tiling 数据，主机 tiling 只依赖 shape/dtype，workspace 大小是 shape 的纯函数；def 中开启 `softsync.flag = true`。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| query | 必选 | bfloat16 | `[B, Tq, Hq, 256]` | `[batch, seq, q_head, head_dim]` | 查询张量，BSHD 投影布局。`Tq` 为真实 query 行数；`Hq` 为本地 query 头数；头维固定 256。`AutoContiguous` 保证连续存储。 |
| key | 必选 | bfloat16 | `[B, Hkv, kv, 256]` | `[batch, kv_head, kv_len, head_dim]` | 键张量，头优先布局（每个头的 `kv` 行连续，`Hkv == 1` 时与 BSHD 视图等价）。`kv = Align64(Tq)`，尾部 `(kv - Tq) < 64` 行由调用方补齐，补齐行对所有 query 不可见。 |
| value | 必选 | bfloat16 | `[B, Hkv, kv, 256]` | `[batch, kv_head, kv_len, head_dim]` | 值张量，布局与 key 相同；`B`、`Hkv`、`kv`、头维必须与 key 完全一致。 |
| topk_groups | 必选 | int32 | `[B, Tq, 512]` | `[batch, seq, topk_groups]` | 每行、跨头共享的 4-token 组号选择列表。有效组号在每行内必须互不相同（按 `2^(g & 15)` 求和实现位或的前提），可无序；`-1` 为填充哨兵，其它负数或越界组号同样不匹配任何真实组。由索引器输出 token 列表按 `token_idx[..., :2048].view(..., 512, 4)[..., 0] // 4` 推导得到。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| out | 必选 | bfloat16 | `[B, Tq, Hq, 256]` | `[batch, seq, q_head, head_dim]` | 每个 query 行的稀疏注意力输出，形状由 `InferShape` 直接镜像 `query`，dtype 由 `InferDataType` 固定为 BF16。`AutoContiguous` 保证连续存储。 |

### 2.3 属性

无。算子没有属性参数，`tilingKey` 恒为 0。算子任务类型固定为 `KERNEL_TYPE_MIX_AIC_1_2`（1 AIC : 2 AIV）。

### 2.4 Tiling 数据结构

host 侧与 device 侧共用同一头文件 `op_kernel/fused_qsa_sparse_attention_tiling_data.h` 中的镜像结构体 `fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData`，命名空间限定名引用，`#pragma pack(push, 8)` + `alignas(8)`。

| 字段 | 类型 | 含义 |
|------|------|------|
| bSize | int64_t | batch 数 `B`（`query` 第 0 维） |
| tqSize | int64_t | query 行数 `Tq`（`query` 第 1 维） |
| kvSize | int64_t | KV 长度 `kv`（`key` 第 2 维），等于 `Align64(Tq)` |
| hqSize | int64_t | 本地 query 头数 `Hq` |
| hkvSize | int64_t | 本地 KV 头数 `Hkv` |
| numGroups | int64_t | 每 KV 头对应的 query 头数 `ng = Hq / Hkv` |
| totalTasks | int64_t | 总任务数 `B * ceil(Tq / 64)` |
| bmm1Tiling | TCubeTiling | 第一次矩阵乘 `[ng*64, kv, 256]` 的 Cube tiling（bf16×bf16→fp32，transB） |
| bmm2Tiling | TCubeTiling | 第二次矩阵乘 `[ng*64, 256, kv]` 的 Cube tiling（bf16×bf16→fp32） |

编译期常量定义在命名空间 `qsa_sparse_attention`：`HEAD_DIM = 256`、`TOPK = 512`、`ROWS = 64`（每 task query 行数）、`MAX_KV = 16384`、`MAX_GROUPS = 64`（`ng` 上限）、`MAX_HKV = 8`、`SYS_WORKSPACE_SIZE = 16 * 1024 * 1024`（KFC 下限）。kernel 侧另有 `kTileN = 64`、`kHeadCap = 4`（每个 Cube 作业的头数）、`kLaneBatch = 16`、`kEntChunk = 64`、`kChunks = 8`、`kScaleV = 0.0625f`、`kMaskV = -1.0e30f`、`kMaxInitV = -1.0e20f`、`kIdxPerGroup = 4`、`kGroupLaneBits = 4`、`kKfcParkBytes = 512`。

Workspace 大小：`SYS_WORKSPACE_SIZE + QsaPerSlotBytes(hq, ng, tq, kv) * usedCoreNum * 2`，其中每个 AIV 槽位内各平面按 512 B 对齐：

```text
perSlot = Align512(hq * 64 * 256 * 2)             # qG   bf16
        + Align512(min(ng, 4) * 64 * kv * 4)      # S    fp32
        + Align512(min(ng, 4) * 64 * kv * 2)      # P    bf16
        + Align512(hq * 64 * 256 * 4)             # O    fp32
        + Align512(ceil(tq / 64) * 64 * 4)        # lane fp32
```

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22） | def 只为 Atlas 800I A2 注册 AICoreConfig。 |
| 任务类型 | `KERNEL_TYPE_MIX_AIC_1_2` | 1 个 AIC 配 2 个 AIV，Cube 与 Vector 通过 KFC 协同。 |
| 输入数据类型 | query/key/value = bfloat16；topk_groups = int32 | `CheckDtype` 逐输入校验，任何不匹配返回 `GRAPH_FAILED`。 |
| 输出数据类型 | out = bfloat16 | tiling 校验输出 desc 为 BF16；`InferDataType` 固定写出 BF16。 |
| 输入格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)` + `AutoContiguous()`。 |
| 秩与静态 shape | 固定 4 维输入（topk_groups 3 维），所有维度为确定正数 | `DynamicRankSupportFlag(false)`、`DynamicShapeSupportFlag(false)`、`DynamicCompileStaticFlag(true)`；`InferShape` 拒绝秩不是 4 或任一维为负（UNKNOWN_DIM），tiling 要求每个维度 ≥ 1。 |
| batch | `B ≥ 1` | `query`/`key`/`value`/`topk_groups` 的 batch 维必须一致。 |
| Tq | `Tq ≥ 1` | 每个 task 处理 64 行，末 task 可不足 64 行（`rowCount_`），输出只写有效行。 |
| KV 长度 | `kv == Align64(Tq)` 且 `Tq <= kv`，`kv <= 16384` | 必须由调用方补齐 KV 至 64 对齐，补齐行数 `< 64`。 |
| 头维 | 固定 256 | `query`、`key`、`value` 的最后一维必须均为 256，且 key/value 头维需相等。 |
| 选择宽度 | 固定 512 | `topk_groups` 第 2 维必须等于 512（`token_budget // 4`）。 |
| 头数关系 | `Hq % Hkv == 0`，`ng = Hq / Hkv <= 64`，`Hkv <= 8`，且 `ng <= 4` 或 `ng % 4 == 0` | `ng > 4` 时每个 Cube 作业固定 4 个头，末作业也必须满组，否则会越界写 O 平面。 |
| 组号唯一性 | 每行有效组号互不相同 | `topk_groups` 是设备数据，kernel 按 `2^(g & 15)` 求和实现位或，重复组号会导致进位污染 bit 位。 |
| qG 平面大小 | `B * Hq * 64 * 256 * 2 ≤ 2 GiB` | kernel 以 32 位偏移索引 qG 平面，超出则 tiling 拒绝。 |
| 动态 shape | 不支持 | 静态一档一图，tiling 运行时按实际 shape 计算 Cube tiling 与 workspace。 |
| workspace | 16 MiB + 每槽位 × `usedCoreNum * 2` | 见 2.4 公式。 |
| 核数 | `usedCoreNum = min(aicNum, totalTasks)` | 作为 `blockDim`；实际 task 以网格步进分配，空核组不启动。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

- **秩或维度非法**：`query`/`key`/`value` 不是 4 维、`topk_groups` 不是 3 维，或任一维 `< 1`；`InferShape` 阶段对 `query` 秩不为 4 或存在负维度（动态维）同样返回 `GRAPH_FAILED`。
- **shape 关系不一致**：`key`/`value` 的 batch 或头维与 `query` batch 不同，`key` 与 `value` 的 `Hkv`、`kv`、头维不同，`key`/`value` 头维与 `query` 头维不同，`topk_groups` 的 batch 或序列维与 `query` 不一致，`topk_groups` 最后一维不等于 512。
- **dtype 非法**：`query`/`key`/`value` 不是 BF16（如 FP16）、`topk_groups` 不是 int32、输出不是 BF16；def 也只声明了上述 dtype 组合。
- **头维/选择宽度非法**：`D != 256` 或 `topk_groups.shape[-1] != 512`。
- **KV 长度非法**：`kv > 16384`；`Tq > kv`；`kv != Align64(Tq)`（包括 `Tq` 未补齐的 `kv=300` 型未对齐，以及 `kv` 过补的 `Tq=300, kv=512`）。因此 decode/ragged（`Tq` 远小于 `kv`）不满足该接口，不在支持范围。
- **头数关系非法**：`Hq % Hkv != 0`；`ng = Hq / Hkv > 64`；`Hkv > 8`；`ng > 4` 且 `ng % 4 != 0`（如 `ng = 6`，最后一个不完整 Cube 作业会按 4 头形状越界写 O 平面）。
- **qG 平面过大**：`B * Hq * 64 * 256 * 2 > 2 GiB`（32 位偏移溢出保护）。
- **平台或 tiling 构建失败**：`PlatformInfo` 为空、AIC/AIV 核数为 0、`bmm1`/`bmm2` 的 `MultiCoreMatmulTiling` 返回失败。
- **动态 shape / 动态秩**：def 显式关闭 `DynamicShapeSupportFlag` 与 `DynamicRankSupportFlag`，仅接受完全静态的 4 维契约。
- **非 Atlas 800I A2 硬件**：无对应编译产物。
- **训练 / 反向**：仅前向推理算子，无梯度。
- **重复组号**：不在接口契约内（会破坏 16 位 lane 的按位或语义），调用方必须保证每行有效组号唯一。

### 3.3 数值与精度说明

- **与框架 golden 一致的舍入顺序**：bf16 的 q/k 载入后以 fp32 参与 scores 计算，`bmm1` 输出 fp32 的 S；缩放 `0.0625`（fp32 精确）与加性掩码在 fp32 中完成；行最大值、`exp`、行分母均在 fp32 中计算；概率 `P` 在送入 `bmm2` 前用 `CAST_RINT` 舍入为 bf16；`bmm2` 以 bf16 的 `P`/`v` 输入、fp32 累加 `O`；归一化用 **fp32 的 exp 行和**（而不是 bf16 舍入后的 P 行和）去除 `O`，最后 `CAST_RINT` 舍入为 bf16 输出。这与单测 golden 的数值链完全一致。
- **零头行的零填充**：当 `rowCount_ < 64` 时，`topk_groups` 的填充行按 `-1` 填充、`qG` 的填充行按 0 填充，但输出只写回 `rowCount_` 行；KV 尾部填充行受因果条件屏蔽，其 softmax 权重恒为 0，填充内容不参与结果。
- **全屏蔽行的 NaN 契约**：若某行所有组号均为 `-1` 且 `r % 4 == 3`（无可形成组带，也无任何选中组），则其可见集合为空，fp32 行和为 0，`O / 0` 得到 NaN。该行为属于接口契约边界，单测只断言 kernel 正常完成（completion），不参与精度门限。
- **掩码组合语义**：稀疏选择、形成组带与因果项的并集必须在 0/1 域用 `Max` 构造后统一转为 `0` / `-1e30` 的加性掩码，再在对角 tile 上叠加 `diagF` 的因果项（`c > r` 为 `-1e30`）。
- **双底限保数值稳定**：不可见项 `-1e30` 与运行最大值初值 `-1e20` 共同保证全屏蔽 tile 的 `exp(-1e30 - (-1e20)) = 0`，避免单底限下 `exp(0) = 1` 造成分母污染；该设计对全屏蔽 tile 与稀疏度很高的列都安全。
- **位图构造的精确性**：lane 位值通过 IEEE-754 指数域 `(127 + (g & 15)) << 23` 精确构造为 `2^0..2^15`，同行内组号唯一时求和无进位，等价于 16 位按位或；`invPow[c][c'] = 2^-(c>>2)` 同样由指数域精确生成，按列位提取用 `floor` 与整数奇偶判断完成，不引入浮点舍入误差。`-1` 哨兵映射到 lane `-1` / bit 15，不会匹配任何真实 lane。
- **精度对比（真实张量 dump）**：与 fp32 参考相比，本算子 `max|d|` 为 0.00972–0.01027，部署侧 eager 链为 0.03495–0.06500；本算子比 eager 链更接近 fp32 真值 3.4–6.3 倍，在 4608 行中有 4295–4582 行误差更小，误差主要来自两条路径共有的 bf16 P/V 矩阵乘舍入；可见性规则逐 `(row, token)` 校验失配数为 0。
- **单测精度门限**：`test_fused_qsa_sparse_attention.py` 使用 NRMSE ≤ `2e-2`、cosine ≥ `0.999`（参考输出 RMS ≥ `1e-6` 时才计算 cosine）；inf/nan 等 ABNORMAL 数据用例与全非法组号用例仅检查运行完成。

## 4 参考资源

- **框架参考**：QSA 稀疏注意力 eager 路径，即 `build_topk_attention_mask`（按行散写 int8 mask）+ `_sparse_attention`（GQA 展开 + bf16 矩阵乘链）；本算子以 `topk_groups` 驱动一次 kernel 等价完成。
- **验证用例**：[test_fused_qsa_sparse_attention.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_fused_qsa_sparse_attention.py)，覆盖上线形状（512/2048/4608 上下文及 4600 尾部对齐）、边界（`Tq=1`、64/65 行、`ng=1/2/4/8/16/32/64`、`Hq=64/Hkv=8` 上限、`kv=16384`、`B=2`）、路由语义（全选/仅形成组带/空选择/非法组号混合/全非法）、数据模式（0/极小/极大/常量/交替/混合头/尖峰/非规格化/负值/整行 0/inf/nan）以及 11 个 tiling 拒绝用例。
- **算子源码**：[`op_host/fused_qsa_sparse_attention_def.cpp`](op_host/fused_qsa_sparse_attention_def.cpp)、[`op_host/fused_qsa_sparse_attention_infershape.cpp`](op_host/fused_qsa_sparse_attention_infershape.cpp)、[`op_host/fused_qsa_sparse_attention_tiling.cpp`](op_host/fused_qsa_sparse_attention_tiling.cpp)、[`op_kernel/fused_qsa_sparse_attention.cpp`](op_kernel/fused_qsa_sparse_attention.cpp)、[`op_kernel/fused_qsa_sparse_attention_tiling_data.h`](op_kernel/fused_qsa_sparse_attention_tiling_data.h)。
- **CANN 算子开发**：Ascend C 算子开发指南（MIX Cube/Vector 流水、`Matmul`、`DataCopyPad`、`Brcb`、`WholeReduceMax`/`WholeReduceSum`、`Select`/`Compares`、跨核同步原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>。

## 5 当前状态与性能摘要

算子已实现、构建，并在合成张量与真实模型张量上完成精度验证与性能测量。

- **选择并集结构（真实张量实测）**：Qwen4-35B 生产 shape 为 q `[1, 4, 4608, 256]`（BHSD）、k/v `[1, 1, 4608, 256]`、`scaling = 0.0625`、`num_groups = 4`，模型共 10 个 QSA 层。以 128 行为块统计，稠密组数为 1152，每块选择并集中位/均值均为 592（占稠密 51.4%），最小/最大/90 分位为 32/1152/1040；全部 36 个块均满足 `union(b) = 32*(b+1)`，即恰好是连续前缀 `[0, ceil(block_end/4))` 且无空洞，每块最小组号恒为 0；并集相对精确需求的膨胀为 +48.7%。该结构支持本算子的连续前缀遍历与密集 64×64 tile 设计。
- **逐行语义验证**：真实 dump 上逐 `(row, token)` 对比权威 token mask 与 kernel 可见性规则，4 个 rank × 4608 行失配数为 0；行数 2048 以内为纯因果稠密选择，2048 以上为在 `[0, r//4]` 上的 topk-512 选择。
- **合成用例精度**：13 个契约内用例 op 对 fp32 参考的 `max|d|` 为 0.00220–0.00445（eager 链 0.00355–0.00637），覆盖 128–4600 行、GQA 布局、`B = 2` 与纯形成组带场景；3 个契约违例用例（KV 未对齐/`Tq > kv`/过度填充）均被 tiling 按预期拒绝。
- **真实用例精度**：TP4 各 rank 的 `max|d|` 为 0.00972–0.01027，eager 链为 0.03495–0.06500；rank 拼接后的 TP2/TP1 形状以及 `Tq = 4600, kv = 4608` 尾部填充场景误差一致（0.01021–0.01027），规则 mask 失配数为 0。
- **微基准（真实 rank-0 TP-4 shape，4608 上下文，单 rank 单层 QSA 注意力工作量，NPU event 计时，5 次预热 + 30 次计时取中位数）**：

| 实现 | 中位耗时 |
|------|----------|
| 仅 mask 构造（`build_topk_attention_mask`，int8 scatter） | 5.66–5.77 ms |
| eager 链（mask + `_sparse_attention`） | 10.30–10.41 ms |
| **本算子** | **2.65–2.77 ms** |

  单层节省 7.6–7.8 ms（3.7–3.9×），10 个 QSA 层合计约 76–78 ms/step/rank；不同重编译间轮次波动约 0.1 ms。P 尾部清零的实测开销约 0.02–0.06 ms（约 1%），处于轮次噪声底内。
- **当前边界**：仅支持单遍 prefill 契约（`Tq <= kv` 且 `kv == Align64(Tq)`），decode/ragged 接口不在范围内；`D = 256`、`TOPK = 512`、`GROUP_SIZE = 4` 为编译期固定；`ng > 4` 必须为 4 的倍数；`kv` 上限 16384（单测覆盖该上限）。模型侧以本算子替换 `build_topk_attention_mask` + `_sparse_attention` 属于后续集成工作，接口以 2.1 的输入契约为准（传入组号而非 token 下标，query 需为 BSHD 连续张量）。单测矩阵共 32 个精度/行为用例与 11 个拒绝用例。
