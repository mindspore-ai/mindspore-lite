# InnerMoeDecodeDown

## 1 功能说明

`InnerMoeDecodeDown` 是 MoE（Mixture-of-Experts）模型 decode 阶段（单 token，`T = 1`）的专家 down projection + 路由加权求和融合算子，面向昇腾 Atlas 800I A2（arch22）推理场景：纯 AIV 向量实现，一次 kernel 完成“按路由 id 逐专家取 down 权重行 → 与激活行做点积 → 舍入到 bf16 → 乘路由权重 → 跨 top-k 累加 → 输出 bf16”。

算子替代框架侧“先按 `idx` gather 选中专家的 down projection 权重切片（单 token 下约 8 MB），再做 bmm 与 routed reduce”的三段路径：不再把选中的权重切片搬成连续张量，而是让每个选中专家的每一行权重只被 GM→UB 读取一次，直接在 AIV 上完成点积与加权累加。路由 id 作为普通设备张量在 kernel 内读取（越界 id 在设备侧跳过），因此对 NPUGraph 捕获安全：图捕获后每次 replay 之间更新 `idx`/`topk_w` 内容即可生效。

### 1.1 算子语义

输入为激活行 `inter`（`[TOPK, I]`）、专家 down 权重 `w`（`[E, H, I]`）、路由专家 id `idx`（`[TOPK]` int32）与路由权重 `topk_w`（`[TOPK]`）；输出 `out`（`[H]`）。对每个输出行 `r ∈ [0, H)`，按 slot 顺序遍历 `e ∈ [0, TOPK)`：

```text
# 1. 路由权重与激活行预处理（未包含越界 id 的 slot 跳过，贡献为 0）
#    inter[e, :] 表示第 e 个 top-k slot 的激活向量，与 idx[e] 一一对应；
#    idx 允许重复，重复 id 的每个 slot 都会独立累加一项。

# 2. 逐输出行累加
acc[r] = 0.0                                              # fp32
for e in 0 .. TOPK-1:
    id = idx[e]                                           # int32，设备张量
    if id < 0 or id >= E:  continue                       # 越界/负 id 跳过
    d      = sum_{k=0}^{I-1} f32(inter[e, k]) * f32(w[id, r, k])   # fp32 点积
    d_bf16 = bf16(d)                                      # 一次 bf16 舍入（对齐 bmm 输出）
    acc[r] = acc[r] + f32(d_bf16) * f32(topk_w[e])        # fp32 累加

# 3. 输出
out[r] = bf16(acc[r])                                     # CAST_RINT 舍入到 bf16
```

API 约定（与 `op_host/inner_moe_decode_down_def.cpp` 一致）：

- 输入顺序：`inter`、`w`、`idx`、`topk_w`；输出顺序：`out`。
- 布局：全部 `FORMAT_ND`，按行主序连续存储；`idx`、`topk_w` 为长度 `TOPK` 的一维向量，`out` 为长度 `H` 的一维向量。
- dtype：`inter`/`w`/`topk_w` 为 bfloat16，`idx` 为 int32，`out` 为 bfloat16（`InferDataType` 直接沿用 `inter` 的 dtype）。
- 无属性参数（attrs），`tilingKey` 恒为 0。
- `TOPK` 由 `idx` 的元素个数推导；`E`/`H`/`I` 取自 `w` 的三维形状 `[E, H, I]`。

### 1.2 实现要点

- **AIV-only 向量实现，无 Cube、无 workspace**：kernel 声明 `KERNEL_TYPE_AIV_ONLY`，tiling 将 `workspaces[0]` 置 0；所有点积、折叠、归约、加权累加都在 Vector 单元的 UB 中完成。
- **输出行分块与核间切分**：tiling 将 `H` 行切成高度为 `rowsPerBlock` 的行块（候选块高从 `MAX_ROWS=64` 以 `MIN_ROWS=16` 为步长递减到 16，取能整除 `H` 且 UB 占用放得下的最高者），块数 `nBlocks = H / rowsPerBlock`，`usedCoreNum = min(nBlocks, AIV 核数)`。kernel 内按 `q = nBlocks / cores`、`rem = nBlocks % cores` 连续分配：前 `rem` 个核各拿 `q + 1` 个块，其余核拿 `q` 个块，起始行为 `startRow = (bid * q + min(bid, rem)) * rowsPerBlock`；每个核写出的是一段连续且 32B 对齐的输出区间。块高尽量取大，以减少 fold/reduce/copy 固定开销被重复支付的次数。
- **单 `TBuf<VECCALC>` 手工偏移排布 UB**：kernel 的 `InitScratch` 与 host 的 `MoeDownUbBytes` 一一镜像，所有 scratch 缓冲共用一块 `TBuf` 并按 32B 对齐手工排偏移：`xRep[I]`(fp32)、`tileF[rows*I]`(fp32)、`fold[rows*64]`(fp32)、`rowDot[rows]`(fp32)、`rowB[rows]`(bf16)、`rowF[rows]`(fp32)、`topkB[topkStage]`(bf16)、`topkF[topkStage]`(fp32)、`acc[maxRows]`(fp32)，其中 `topkStage = AlignUp(TOPK*2)/2`（按 32B 对齐后的 bf16 元素数）。此外三组 `TQue<..., 2>` 双缓冲队列也计入 host UB 预算：权重行队列 `2*rows*I` bf16、输出行队列 `2*rows` bf16、激活行预取队列 `2*I` bf16。
- **路由权重每核只暂存一次**：`topk_w` 通过 `DataCopyPad` 一次拷入 `topkB`（长度 `TOPK*2` 字节），`Cast(CAST_NONE)` 转成 fp32 到 `topkF`，之后只读取 fp32 标量（后端不支持标量 bf16 读取）。
- **激活行两级预取 + 权重块双缓冲**：`inter` 行放入深度 2 的 `interQue`，每个专家处理前预取下一条有效 slot 的 `inter` 行，使其 DMA 与当前专家的点积计算重叠；权重行块在 `tileQue` 中“先塞首块、再每处理一块预取下一块”，令 `k+1` 块的 GM→UB 搬运与第 `k` 块计算重叠。
- **点积实现：广播乘 + 64-lane 折叠 + 整行归约**：权重行块先 bf16→fp32，再用 `Mul` 按 64-lane repeat 把 `xRep` 广播乘到每一行（`src1RepStride = 0`，`I/64` 个 chunk），`Adds(0.0F)` 初始化 `fold[rows, 64]` 后逐 chunk `Add` 折叠；随后 `WholeReduceSum` 对每行 64 个 fp32 lane 做树形归约得到 `rowDot[rows]`。每个权重行只读一次、不物化逐行激活副本。
- **两次舍入与 bf16 往返**：`rowDot` 先 `Cast(CAST_RINT)` 到 bf16（`rowB`）再 `CAST_NONE` 转回 fp32（`rowF`），与 bmm 的 bf16 输出舍入对齐；随后 `Muls` 乘路由权重标量并 `Add` 进 fp32 累加缓冲 `acc`。所有专家处理完后，`acc` 每块 `CAST_RINT` 到 bf16 经 `outQue` 写回 `out`。
- **越界路由 id 设备侧跳过**：kernel 用 `NextValid` 跳过 `id < 0 || id >= E` 的 slot；全无效时 `acc` 保持全 0（`Duplicate(0.0F)`），输出全 0。因此 `H` 行输出在无有效专家时仍完整写出（不会越界或未初始化）。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| inter | 必选 | bfloat16 | `[TOPK, I]` | `[topk_slots, moe_intermediate]` | 每个 top-k slot 的激活行（MoE activate 输出）。第 `e` 行对应 `idx[e]` 选中的专家。tiling 校验 `inter.dim0 == TOPK`（与 `idx` 元素数一致）且 `inter.dim1 == I`（与 `w` 的最后一维一致）。 |
| w | 必选 | bfloat16 | `[E, H, I]` | `[experts, hidden, moe_intermediate]` | 全部专家的 down projection 权重。`E` 为专家总数，`H` 为输出隐藏维（输出行数），`I` 为每个专家的中间维（点积长度）。`w[id, r, :]` 为专家 `id` 第 `r` 行权重。 |
| idx | 必选 | int32 | `[TOPK]` | `[topk_slots]` | 每个 slot 的路由专家 id（设备张量）。允许重复 id；`id < 0` 或 `id >= E` 的 slot 在 kernel 内被跳过、不贡献输出。tiling 只校验其元素总数为 `TOPK`（不约束秩）。 |
| topk_w | 必选 | bfloat16 | `[TOPK]` | `[topk_slots]` | 每个 slot 的路由权重（通常为归一化后的 gate 权重，可为负）。kernel 中转为 fp32 后作为标量乘到对应专家的点积上。tiling 只校验其元素总数与 `idx` 一致（不约束秩）。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| out | 必选 | bfloat16 | `[H]` | `[hidden]` | 单 token 在所有 top-k 专家上的 down projection 加权和。dtype 由 `inter` 推导（`InferDataType`），shape 由 `w` 第 1 维 `H` 推导（`InferShape`）。`AutoContiguous` 保证连续存储。 |

### 2.3 属性

无。算子没有属性参数，`tilingKey` 恒为 0。

### 2.4 Tiling 数据结构

host 侧直接复用 device 侧头文件 `op_kernel/inner_moe_decode_down_tiling_data.h`（`op_host/inner_moe_decode_down_tiling.h` 引入它），结构体 `inner_moe_decode_down_tiling_detail::InnerMoeDecodeDownTilingData` 定义于命名空间 `inner_moe_decode_down_tiling_detail`，`#pragma pack(8)` + `alignas(8)`（`INNER_MOE_DECODE_DOWN_STRUCT_ALIGNAS = 8`），host/device 共享同一份字节布局。

| 字段 | 类型 | 含义 |
|------|------|------|
| I | int64_t | 每卡/每 rank 的 MoE 中间维（点积长度），必须为 64 的倍数且 `64 ≤ I ≤ 1024` |
| H | int64_t | 输出隐藏维（输出行数），必须为 16 的倍数且 `16 ≤ H ≤ 8192` |
| E | int64_t | 专家总数（`w` 第 0 维），`E ≥ 1` |
| TOPK | int64_t | top-k slot 数量（`idx` / `topk_w` 元素数），`1 ≤ TOPK ≤ 256` |
| usedCoreNum | int64_t | 参与计算的 AIV 核数（同时作为 `blockDim`），`min(H / rowsPerBlock, AIV 核数)` |
| rowsPerBlock | int64_t | 每个输出行块的块高（`H % rowsPerBlock == 0`），取值 `{64, 48, 32, 16}` 中能放下 UB 的最大者 |
| rowBlocksPerCoreMax | int64_t | 单核最多承担的行块数 `ceil((H / rowsPerBlock) / usedCoreNum)`，用于确定 `acc` UB 缓冲大小（`maxRows = rowBlocksPerCoreMax * rowsPerBlock`） |

编译期常量同样位于 `inner_moe_decode_down_tiling_data.h`：

| 常量 | 值 | 含义 |
|------|----|------|
| `INNER_MOE_DECODE_DOWN_MAX_ROWS_PER_BLOCK` | 64 | 行块高度上限（同时为 fp32 向量长度的最大 repeat 行数） |
| `INNER_MOE_DECODE_DOWN_MIN_ROWS_PER_BLOCK` | 16 | 行块高度下限与候选步长 |
| `INNER_MOE_DECODE_DOWN_RED_LANES` | 64 | 点积折叠的 fp32 lane 宽度（`I / 64` 个 chunk，`WholeReduceSum` 每行归约 64 lane） |

tiling 中另有校验/实现常量：`ALIGN_BYTES = 32`、`QUEUE_DEPTH = 2`、`MAX_H = 8192`、`MAX_I = 1024`、`MAX_TOPK = 256`、`W_DIM_NUM = 3`、`INTER_DIM_NUM = 2`。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22） | def 仅在 Atlas 800I A2 上注册 `AICoreConfig`。 |
| 输入数据类型 | `inter`/`w`/`topk_w` = bfloat16；`idx` = int32 | tiling 的 `CheckDtypes` 逐输入校验，任何不匹配返回 `GRAPH_FAILED`。 |
| 输出数据类型 | bfloat16 | `InferDataType` 直接沿用输入 0（`inter`）的 dtype。 |
| 输入/输出格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)`；输出 `AutoContiguous()`；tiling 按连续行主序寻址，不做格式校验。 |
| `I`（中间维） | `64 ≤ I ≤ 1024`，且 `I % 64 == 0` | 由 `INNER_MOE_DECODE_DOWN_RED_LANES = 64` 决定下界与对齐；`MAX_I = 1024` 保证 `I/8` 的块 stride 能放进 uint8 repeat stride。 |
| `H`（输出行数） | `16 ≤ H ≤ 8192`，且 `H % 16 == 0` | `MAX_H = 8192`（acc/预取占用上界），`MIN_ROWS = 16`。候选块高 `{64, 48, 32, 16}` 中须至少有一个能整除 `H` 且满足 UB 预算（`H % 16 == 0` 时 `rows = 16` 总能整除，但仍需 UB 放得下）。 |
| `E`（专家总数） | `E ≥ 1` | 无显式上限；`E` 来自 `w` 第 0 维，仅用于越界 id 判定。 |
| `TOPK`（slot 数） | `1 ≤ TOPK ≤ 256` | 由 `idx` 元素总数推导；`MAX_TOPK = 256`。 |
| shape 一致性 | `inter` 为 2 维 `[TOPK, I]`，`w` 为 3 维 `[E, H, I]`，`inter.dim0 == idx 元素数`，`inter.dim1 == I`，`topk_w 元素数 == idx 元素数` | `GetShapes` 做全部一致性校验；`idx`/`topk_w` 仅按元素总数校验，不约束秩。 |
| 动态 shape / 动态秩 | 不支持（静态 shape 契约） | def 中 `DynamicCompileStaticFlag(true)`、`DynamicRankSupportFlag(false)`、`DynamicShapeSupportFlag(false)`；`InferShape` 强制 `w` 为 3 维且 `H > 0`。 |
| workspace | 0 | 纯 AIV 向量算子，`workspaces[0] = 0`。 |
| 任务类型 | `KERNEL_TYPE_AIV_ONLY` | 不使用 Cube/AIC。 |
| 图捕获 | 支持 | `idx`/`topk_w` 为设备端数据，kernel 内读取；越界 id 在设备侧跳过，无需 host 回读。 |
| 数值语义 | 越界 id 跳过、重复 id 分别累加、全无效输出全 0 | `idx` 类 int32 设备数据；负值或 `>= E` 的 slot 不贡献。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

`GetShapes` / `CheckShape` / `CheckDtypes` / `PickRows` / `FillTiling` 中任一失败均返回 `GRAPH_FAILED`，具体包括：

- **上下文物为空**：`TilingContext`、`PlatformInfo`、四个输入 shape、四个输入 desc 或输出 tiling data/workspace 指针为空；或 `GetCoreNumAiv() == 0`。
- **输入秩不符**：`inter` 不是 2 维（`INTER_DIM_NUM != 2`），或 `w` 不是 3 维（`W_DIM_NUM != 3`）。如 `w` 以 2 维 `[H, I]` 传入会被拒绝。
- **shape 一致性不满足**：`inter.dim0 != TOPK`（`TOPK` 为 `idx` 元素总数，即 slot 数与 `inter` 行数不一致）、`inter.dim1 != I`（`inter` 列数与 `w` 最后一维不一致）、`topk_w` 元素总数 `!= TOPK`。
- **`H` 非法**：`H <= 0`、`H > 8192`（`MAX_H`）或 `H % 16 != 0`（`MIN_ROWS` 对齐）。`H` 不是 16 的倍数（如 100）时没有任何候选块高能整除，直接拒绝。
- **`I` 非法**：`I < 64`（`RED_LANES`）、`I > 1024`（`MAX_I`）或 `I % 64 != 0`（如 32、96 被拒）。
- **`E`/`TOPK` 非法**：`E < 1`、`TOPK < 1` 或 `TOPK > 256`（`MAX_TOPK`）。
- **dtype 不匹配**：任意输入不是 `inter=bfloat16`、`w=bfloat16`、`idx=int32`、`topk_w=bfloat16`（例如 fp16/fp32 输入或 int64 的 `idx`）。
- **UB 容量不足**：所有候选块高 `{64, 48, 32, 16}` 中没有任何一个能整除 `H` 且满足 `MoeDownUbBytes(I, rows, padded, topkStage) <= UB 容量`——`PickRows` 返回 0，tiling 拒绝。
- **InferShape 阶段失败**：`InferShapeContext` 为空、`w` 或 `out` shape 为空、`w` 不是 3 维、`w` 的 `H` 维 `<= 0`。
- **其它**：非 ND 分形布局（如 `FRACTAL_NZ`）不被支持；`idx`/`topk_w` 若以非一维张量但元素数正确传入不会在 tiling 被拒，但 kernel 按扁平向量寻址；训练/反向不支持，本算子仅前向。

### 3.3 数值与精度说明

- **点积归约顺序**：`I` 长点积按 64 个 fp32 lane 做 `I/64` 路折叠（`Mul` 广播求积 → `Add` 折叠），再用 `WholeReduceSum` 做树形归约，是确定性的 fp32 顺序，与 torch 在 Cube 上的 bmm 归约顺序不同；因此与“先 bmm 再 reduce”的参考实现只保证数值接近，不保证逐比特一致。
- **三次舍入点**：
  1. 每个专家每个输出行的点积在 fp32 中算完后 `CAST_RINT`（RNE）舍入到 bf16 再转回 fp32——复刻 bmm 输出为 bf16 的舍入语义；
  2. 乘路由权重（fp32 标量）与跨 top-k 累加全部在 fp32 中进行，按 `e = 0 .. TOPK-1` 的 slot 顺序累加；
  3. 最终累加结果 `CAST_RINT` 舍入到 bf16 写回 `out`。
- **路由权重 `topk_w`**：在 kernel 内先 bf16→fp32（精确转换）再作为标量相乘，无额外量化。
- **越界与重复 id**：跳过越界 id 与参考实现中 `if not (0 <= expert < E): continue` 一致；重复 id 的每个 slot 分别贡献一项（同一专家行会被多次读取，不做去重）；全无效时输出由 `acc = 0` 舍入得到 0。
- **ST 精度判定**：`test_inner_moe_decode_down.py` 的 golden 用 numpy 以 fp32 复现“每点积一次 bf16 舍入 + fp32 加权累加”的语义；门限为输出 bf16 的 `NRMSE ≤ 2e-2`、并在参考输出 RMS `≥ 1e-6` 时要求 `cosine ≥ 0.999`（tiny/denorm 等参考能量接近 0 的用例只由 nrmse 判定）；`inf`/`nan` 用例按 ABNORMAL 契约只检查执行完成与结果 smoke。`H`、`I`、`E`、`TOPK` 的边界值以及无对齐/越界、shape 不一致等 8 个非法场景由 `expect_error` 覆盖。

## 4 参考资源

- **ST 验证用例**：[test/st/ascend_custom_ops/ascend_a2/test_inner_moe_decode_down.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_inner_moe_decode_down.py)，覆盖部署形状（`H=2048/4096/1024/640`，`I=512/1024/256/320`，`TOPK=8/10/4/6`）、边界（`I=64/1024`、`H=16/8192`、`TOPK=1/256`、单专家与 48/32/80 行块）、路由 id 语义（重复、混合越界、全无效）、数据模式（zeros/tiny/large/huge/mixed/spike/denorm/负路由权重/inf/nan）及 8 个 tiling 拒绝场景（`I=32/96/1088`、`H=100`、`TOPK=257`、`inter` slot 数不匹配、`w` 2 维、`topk_w` 长度不匹配）。
- **Lite Boost 接口**：当前未注册 `torch.ops.lite_boost` 入口，无对应插件适配层；算子以自定义算子形式通过 CANN 算子库调用（`aclnnInnerMoeDecodeDown`）。
- **CANN 算子开发**：Ascend C 算子开发指南（AIV 向量流水、`DataCopy`/`DataCopyPad`/`Cast`/`Mul`/`Muls`/`Add`/`Adds`/`Duplicate`/`WholeReduceSum` 及 `TQue`/`TBuf` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
