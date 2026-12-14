# InnerMoeDecodeUp

## 1 功能说明

`InnerMoeDecodeUp` 是单 token（decode 阶段）Mixture-of-Experts 的 gate/up 投影 + SwiGLU 融合前向算子，面向昇腾 Atlas 800I A2（arch22）推理场景：一次纯 AIV kernel 完成 **路由专家行读取 + gate/up 两路点积（bf16 舍入）+ SwiGLU 激活**，替代框架侧"先按 `idx` gather 出选中的专家权重切片（约 8 MB 临时张量），再跑 bmm 并接 SwiGLU"的多段路径。专家 id 存放于设备显存并在 kernel 内读取，因此算子对图捕获（NPUGraph）安全，回放之间只需更新 `idx` 内容即可切换路由。

### 1.1 算子语义

输入 `x` 维度为 `[H]`（共享的 decode 隐藏向量），权重 `w` 维度为 `[E, 2*I, H]`（每个专家前 `I` 行为 gate 投影权重、后 `I` 行为 up 投影权重），`idx` 为 int32 的 top-k 专家 id 向量（逻辑形状 `[TOPK]`，也接受 `[1, TOPK]`）。输出 `out` 维度为 `[TOPK, I]`，按 slot 顺序打平存储（元素下标 `e * I + j`）。对每个路由 slot `e` 与每个 SwiGLU 列 `j`：

```text
gate_raw = Σ_{k=0}^{H-1} x[k] * w[idx[e],     j, k]     # fp32 累加
up_raw   = Σ_{k=0}^{H-1} x[k] * w[idx[e], I + j, k]     # fp32 累加

gate     = f32( bf16(gate_raw) )                        # 点积结果先舍入到 bf16
up       = f32( bf16(up_raw) )                          # 同上（模拟 bmm 输出舍入）
sig      = 1.0f / (exp(-gate) + 1.0f)                   # fp32 sigmoid（Exp/Adds/Div 链）
silu     = gate * sig                                   # gate * sigmoid(gate)
out[e, j] = bf16( silu * up )                           # 最终乘积再舍入到 bf16

# 非法路由 id（idx[e] < 0 或 idx[e] >= E）：
out[e, j] = 0                                           # 整个 slot 精确输出 0
```

非法 id 是设备数据，host 侧无法检查（图捕获场景下每次回放才更新），因此 kernel 不拒绝而是在 slot 上产生零贡献；重复的合法 id（多个 slot 指向同一专家）各自独立计算，结果逐位相同。

### 1.2 实现要点

- **单算子替代 gather + bmm + SwiGLU**：原路径先把 `topk` 份 `[2I, H]` 的权重行从 `w` gather 到临时缓冲区（部署形状约 8 MB）再读回做 batched matmul；本算子让每条被选中的 gate/up 行只从 GM 读一次（`GM -> UB`），点积与 SwiGLU 直接在 AIV 上完成，省掉 gather 写入与二次读取。
- **AIV-only 向量实现，无 Cube、无 workspace**：kernel 声明 `KERNEL_TYPE_AIV_ONLY`，`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，tiling 将 `workspaces[0]` 置 0，`tilingKey` 恒为 0。
- **以输出元素为 task 粒度的连续跨度划分**：一个 task 对应一个 `(expert slot e, swiglu 列 j)` 输出元素，`tasks = TOPK * I`（线性下标 `e * I + j`）。`usedCoreNum = min(tasks, aivNum)`，每个 AIV 核领取一段连续 span：`q = tasks / cores`、`rem = tasks % cores`，核 `bid` 负责 `start = bid*q + min(bid, rem)`、`count = q + (bid < rem ? 1 : 0)`。任务划分与路由器选中了哪些专家无关；因为各核持有连续输出区间，结果可以一次性打包写回 GM（标量 16-bit GM 写在核间不保证一致，因此不逐元素标量写 GM）。
- **两级 64-lane WholeReduceSum 归约**：`x` 与权重行转为 fp32 后逐元素相乘，先按 `RED_LANES = 64` 的窗口做第一级 `WholeReduceSum` 得到 `m = H/64` 个部分和（gate、up 各一路），再对 `m` 个部分和做第二级 `WholeReduceSum` 折叠出单个点积标量。要求 `H` 为 64 的倍数且 `H/64` 为 2 的幂（使 `m` 个部分和恰好落入一次整宽归约），上限 `H ≤ 4096`（`m ≤ 64`）。
- **一次 Cast/Mul 同时处理 gate 与 up 两路**：`x` 转为 fp32 后复制成 `xRep2 = [x, x]`（长度 `2H`）；每个 task 载入的 `[gate row, up row]`（bf16，`2H` 元素）一次 `Cast` 成 fp32 `tileF`，再做一次 `Mul(tileF, tileF, xRep2)`，前 `H` 个 fp32 车道做 gate 归约、后 `H` 个车道做 up 归约。
- **两级流水预取权重行**：`TQue<VECIN, 2>` 深度为 2 缓存 `[gate row, up row]`（`2H` bf16，按 32B 对齐），当前 task 做归约时预取下一个 task 的两条权重行，掩盖 HBM 访问延迟。`idx` 按专家索引读入标量并缓存于 `curExpert`，仅当下一个 task 的 `e = u/I` 变化时才重新调用 `idxGm.GetValue`，因此同一专家的连续列不重复读 id。
- **每 GROUP=8 个 task 批量做 SwiGLU 尾声**：每个 task 的点积写入 group 向量中自己 32B 槽位（`SCAL_LANES = 8` 个 fp32 车道）的第 0 车道，`GLANES = GROUP * SCAL_LANES = 64` 正好是一个向量 repeat。每满载 8 个（或尾部不满 8 个）task 后，对整个 64 车道组一次性执行：`Cast(CAST_RINT)` 将 gate/up 点积舍入到 bf16 再转回 fp32，随后 fp32 的 `Muls(-1) -> Exp -> Adds(1) -> Div(ones, den) -> Mul(gate*sig) -> Mul(*up) -> Cast(CAST_RINT)` 输出 bf16 再转回 fp32；最后 `SyncVToS` 后用标量循环把每个 task 的第 0 车道写入本核 `outSpan[base+i]`，再 `SyncSToV`。把逐元素的 bf16 往返与 SwiGLU 合并成组执行，使 per-task 的固定指令开销与 V/S 握手降到 1/8；每组开始前用 `Duplicate` 清零 `dotG`/`dotU` 全部 64 个车道，因此尾部不满组的 padding 车道与非法 id 的槽位都自然归零。
- **输出打包写回**：所有 task 的结果先以 fp32 累积在本核 `outSpan`（长度 `maxTasks = q + (rem > 0 ? 1 : 0)`），结尾一次性 `Cast(CAST_RINT)` 为 bf16 装入 `TQue<VECOUT, 2>`，再用 `DataCopyPad` 以 `count * 2` 字节写到 `outGm[start]`。
- **手工偏移的 UB 单缓冲 + TQue**：`x` 暂存、fp32 双份 `x`、`tileF`、gate/up 部分和、点积槽、bf16 往返、6 个 SwiGLU 中间向量（`SCAL_VECS = 6`：neg/exp/den/sig/silu/outv）、`ones`、`outB`、`outSpan` 共用一个 `TBuf<VECCALC>`，在 `InitScratch` 中按存活区间以 32B 对齐手工排布偏移；另有预取输入队列与输出队列两个 `TQue`（深度 2）。host 侧 `MoeUpUbBytes` 按同样的布局逐块累计 UB 占用，且对 TQue 逐块（先按 32B 对齐再乘深度）计数，用于 tiling 时的 UB 容量判定。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | bfloat16 | `[H]` | `[hidden]` | 单个 decode token 的共享隐藏向量，所有 task 共用。必须为 rank 1 且第 0 维等于 `w` 的最后一维 `H`；载入 UB 后只做一次 bf16→fp32 Cast 并复制为 `[x, x]`。 |
| w | 必选 | bfloat16 | `[E, 2*I, H]` | `[experts, 2 * intermediate, hidden]` | 全部专家的 gate/up 投影权重，必须为 rank 3。每个专家前 `I` 行为 gate 权重、后 `I` 行为 up 权重，即 `w[e, j, :]` 为 gate 行、`w[e, I + j, :]` 为 up 行。`E ≥ 1`，`I ≥ 1`，`2*I` 必须为偶数且 ≥ 2。 |
| idx | 必选 | int32 | `[TOPK]` 或 `[1, TOPK]` | `[topk]` | 设备侧的 top-k 路由专家 id 向量；tiling 只取 `GetShapeSize()` 作为 `TOPK`，不检查秩，因此一维 `[TOPK]` 与二维 `[1, TOPK]` 两种调用约定都进入同一 kernel。元素为设备数据，kernel 运行时读取：`< 0` 或 `>= E` 的 id 使对应 slot 输出精确 0，重复 id 各自独立计算。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| out | 必选 | bfloat16 | `[TOPK, I]` | `[topk, intermediate]` | 每个路由 slot、每个 SwiGLU 列的 `bf16(up * gate * sigmoid(gate))`，按 slot 优先（行主序，下标 `e*I + j`）连续存储。非法 id 的 slot 整行为 0。`InferShape` 输出形状由 `idx` 元素总数与 `w` 第 1 维的一半推导，`InferDataType` 沿用 `x` 的 dtype；`AutoContiguous` 保证连续。 |

### 2.3 属性

无。算子没有属性参数，`tilingKey` 恒为 0。

### 2.4 Tiling 数据结构

host 侧 tiling 与 device kernel 共用 `op_kernel/inner_moe_decode_up_tiling_data.h` 中的 `InnerMoeDecodeUpTilingData`（定义于命名空间 `inner_moe_decode_up_tiling_detail`，`#pragma pack(push, 8)` + `alignas(8)`，`static_assert` 校验 `sizeof == 40`）。该头文件被 host 侧 `op_host/inner_moe_decode_up_tiling.h` 直接包含，保证两边字节布局一致；device 侧通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 以限定名读取。

| 字段 | 类型 | 含义 |
|------|------|------|
| H | int64_t | 隐藏宽度 / 点积长度（`x` 第 0 维 = `w` 最后一维） |
| I | int64_t | 每卡 MoE 中间宽度（SwiGLU 的一半，`w` 第 1 维 / 2） |
| E | int64_t | 专家总数（`w` 第 0 维） |
| TOPK | int64_t | 路由 slot 数（`idx` 元素总数） |
| usedCoreNum | int64_t | 参与计算的 AIV 核数 = `min(TOPK * I, GetCoreNumAiv())`，同时作为 `blockDim` |

头文件中另定义编译期常量 `INNER_MOE_DECODE_UP_RED_LANES = 64`（一级归约窗口的 fp32 车道数），host tiling 与 device kernel 共用；其余 tiling 常量（`SCAL_LANES=8`、`GROUP=8`、`GLANES=64`、`SCAL_VECS=6`、`QUEUE_DEPTH=2`、`MAX_H=4096` 等）在 `op_host/inner_moe_decode_up_tiling.cpp` 与 `op_kernel/inner_moe_decode_up.cpp` 中分别以同值镜像声明。

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 800I A2（arch22） | def 只在 Atlas 800I A2 上注册了 `OpAICoreConfig`；其它平台（如 Atlas 300I Duo）无对应编译产物。 |
| 输入数据类型 | x / w = bfloat16；idx = int32 | def 固定声明 dtype，tiling 的 `CheckDtypes` 逐输入校验，不匹配返回 `GRAPH_FAILED`。 |
| 输出数据类型 | out = bfloat16 | `InferDataType` 直接沿用 `x` 的 dtype；def 声明为 `DT_BF16`。 |
| 输入 / 输出格式 | `FORMAT_ND` | def 声明 ND + `DynamicFormatFlag(true)`；输出 `AutoContiguous` 保证连续。 |
| H（隐藏宽度） | `0 < H ≤ 4096`，`H % 64 == 0` 且 `H/64` 为 2 的幂 | 即 `H ∈ {64, 128, 256, 512, 1024, 2048, 4096}`；对应 `m = H/64 ∈ {1, 2, 4, 8, 16, 32, 64}`，满足两级 `WholeReduceSum` 归约的结构。 |
| I（SwiGLU 半宽） | `I ≥ 1`，无对齐约束 | `2*I` 必须为偶数且 ≥ 2；`I = 1`、`I = 3` 等非 64 对齐宽度均支持（按 task 粒度划分，不要求 `I` 对齐）。 |
| E（专家数） | `E ≥ 1` | `E = 1` 支持；`w` 第 0 维必须 ≥ 1。 |
| TOPK（路由 slot 数） | `TOPK ≥ 1`，无固定上限 | 上限仅由 UB 中本核输出 span 与前缀队列容量决定：tiling 计算 `maxTasks = ceil(TOPK*I / usedCoreNum)` 并校验 `MoeUpUbBytes(H, maxTasks) ≤ UB`。ST 覆盖 `TOPK = 1` 与 `TOPK = 256`（以及 1500000 触发 UB 拒绝）。 |
| 形状关系 | `x` 为 rank 1 且长度 = `H`；`w` 为 rank 3；`idx` 任意秩（取元素总数） | `x` 长度不符、`w` 非 rank 3 均在 tiling 拒绝；`idx` 接受 `[TOPK]` 与 `[1, TOPK]`。 |
| 输出形状 | `[TOPK, I]` | 由 `InferShape` 推导；`idx` 形状、`w` 第 1 维不合法时 `InferShape` 直接 `GRAPH_FAILED`。 |
| 动态 shape / 动态秩 | 不支持 | def 中 `DynamicShapeSupportFlag(false)`、`DynamicRankSupportFlag(false)`（`DynamicCompileStaticFlag(true)`）；shape/rank 需在编译期固定。 |
| workspace | 0 | 纯 AIV 向量算子，`workspaces[0] = 0`。 |
| 任务类型 | `KERNEL_TYPE_AIV_ONLY` | 仅使用 AIV 向量单元，不使用 Cube/AIC。 |
| 设备侧路由 id | 支持，且图捕获安全 | `idx` 在 kernel 内读取，非法 id（`<0` 或 `>=E`）不报错，对应输出 slot 为精确 0；重复 id 各 slot 独立计算且结果逐位一致。 |

### 3.2 不支持的场景（tiling 阶段 GRAPH_FAILED）

- **`H` 不满足 64 网格对齐**（`H % 64 != 0`）：如 `H = 2080`，tiling `CheckShape` 返回 false → `GRAPH_FAILED`（ST 用例 `r02_h2080_unaligned`）。
- **`H/64` 不是 2 的幂**：如 `H = 192`（`H/64 = 3`），二级归约的部分和个数无法落入一次整宽 `WholeReduceSum`，tiling 拒绝（ST 用例 `r01_h192_not_pow2`）。注意 `H = 64`（`m = 1`）与 `H = 128`（`m = 2`）是下限与两级折叠边界。
- **`H > 4096`**：`MAX_H = 4096`，超上限直接拒绝（ST 用例 `r03_h8192_over_cap`）。
- **`x` 长度与 `w` 隐藏维不一致**：`x.GetDim(0) != H` 时 `GetShapes` 失败（ST 用例 `r04_x_len_mismatch`）。
- **`x` 非 rank 1**：`x.GetDimNum() != 1` 时 `GetShapes` 失败。
- **`w` 不是 rank 3**：`w.GetDimNum() != 3` 时 `GetShapes` 与 `InferShape` 均拒绝（ST 用例 `r06_w_rank2`）。
- **`w` 第 0 维 `E < 1`**：`w.GetDim(0) < 1` 拒绝（`CheckShape` 另有 `e < 1` 复查）。
- **`w` 第 1 维 `2*I` 为奇数或 `< 2`**：`w.GetDim(1) < 2 || w.GetDim(1) % 2 != 0` 时 `GetShapes` 失败，`InferShape` 同样要求 `twoI > 0 && twoI % 2 == 0`（ST 用例 `r05_w_odd_2i`）。
- **`I < 1` 或 `E < 1`**：`CheckShape` 拒绝。
- **`TOPK < 1`（`idx` 为空）**：`GetShapes` 要求 `s.topk >= 1`；`InferShape` 同样要求 `topk > 0`。
- **单核输出 span 超出 UB**：`MoeUpUbBytes(H, maxTasks) > UB` 时 `CheckShape` 拒绝。因 `outSpan`（fp32，`maxTasks` 元素）与深度 2 的 bf16 输出队列（`maxTasks` 元素）随每核任务数线性增长，`TOPK` 过大（如 ST 用例 `r07_topk_ub_overflow`：`H=4096, I=1, TOPK=1500000`，每核 span 与队列合计超过 UB）时 `GRAPH_FAILED`。`TOPK` 本身没有固定上限，上限由该 UB 校验动态给出。
- **输入 dtype 不符**：`x`、`w` 非 BF16 或 `idx` 非 int32（ST 用例 `r08_x_fp16` 用 fp16 `x`）→ `CheckDtypes` 失败 → `GRAPH_FAILED`。
- **`output` 形状与 `InferShape` 推导不一致**：`InferShape` 固定输出 `[TOPK, I]`，上游给定其它形状属于非法图。
- **非 Atlas 800I A2 硬件**：def 仅在 Atlas 800I A2 注册配置，无其它平台编译产物。
- **非 ND 格式**：kernel 按连续线性布局寻址 `w` 行与 `out`，不处理 `FRACTAL_NZ` 等分形布局。
- **动态 shape / 动态秩**：`DynamicShapeSupportFlag(false)`、`DynamicRankSupportFlag(false)`，shape 变化需在编译期固定。
- **训练 / 反向**：仅前向，无梯度。
- **fp16 / fp32 输入输出**：def 只声明 bf16（`idx` int32），不支持混合精度或 FP32 场景。

### 3.3 数值与精度说明

- **舍入点与参考实现对齐**：点积在 FP32 中累加后先 `CAST_RINT` 到 bf16（模拟框架 bmm 的输出 dtype），再转回 FP32；SwiGLU 全程 FP32：`neg = -gate`、`expv = Exp(neg)`、`den = expv + 1`、`sig = Div(ones, den)`（即 `1/(exp(-gate)+1)`，不用库函数 sigmoid）、`silu = gate * sig`、`outv = silu * up`，最后再 `CAST_RINT` 到 bf16 输出。ST 的 golden 按同样的舍入点（两次点积 bf16 舍入、FP32 SwiGLU、乘积一次 bf16 舍入）用 numpy FP32 求和复现。
- **归约顺序差异**：本算子的点积是对 H 做两级 64-lane `WholeReduceSum` 的确定性 FP32 树形归约，不是 torch Cube 的累加顺序，因此单个点积结果可能与参考实现相差至多 1 个 bf16 ulp（`2^-8` 相对量级）。ST 以 `nrmse <= 2e-2` 为硬门限，cosine 门限 `0.999`（当参考能量 RMS 低于 `1e-6` 时 cosine 无意义，由 nrmse 兜底）；另有非法 slot 精确为 0、重复 id 各 slot 逐位一致（`array_equal`）的契约断言。
- **非确定性与特殊值**：`inf/nan` 数据模式（ST 用例 `d13_inf`、`d14_nan`）只验证 kernel 正常完成（ABNORMAL 路径，不做精度门限）；`zeros`/`tiny`/`large`/`huge`/`denorm`/`negative`/`spike`/`mixed`/`constant`/`row_zero` 等模式按 nrmse/cosine 门限校验。
- **非法 id 与空槽**：每组开始前 `Duplicate(0)` 清零 `dotG`/`dotU` 全部 64 车道，非法 id 的 task 直接 `return` 不写点积；零 gate/up 经 `CAST_RINT` 与 SwiGLU 后输出精确 0（`0 * sigmoid(0) * 0 = 0`）。尾部不满 `GROUP` 的 padding 车道结果被忽略，不影响有效输出。
- **`x` 与权重读取**：`x` 每个核从 GM 读一次后全程以 FP32 复用（`Cast` 无舍入），权重行以 bf16 原样读入后 `Cast(CAST_NONE)` 到 FP32，不引入额外量化误差。

## 4 参考资源

- **验证用例**：[mindspore-lite/test/st/ascend_custom_ops/ascend_a2/test_inner_moe_decode_up.py](../../../../../../test/st/ascend_custom_ops/ascend_a2/test_inner_moe_decode_up.py)，覆盖部署形状（H=512/1024/2048/4096，I=256/512/2048，E=8/16/64，TOPK=4/6/8/10）、边界（H=64/128、I=1/3、TOPK=1/256、单专家、任务数少于核数、不满尾声组、`[1, TOPK]` id 布局）、路由语义（重复 / 非法混合 / 全非法 / 两端非法）、数据模式（零、微小、大、巨大、混合幅度、尖峰、denormal、负值、交替、常量、零权重行、inf/nan）以及 8 个 tiling 拒绝用例（`r01`–`r08`）。
- **接口调用**：`torch.ops` / aclnn 接口 `InnerMoeDecodeUp(x, w, idx) -> out`，输入顺序 `(x, w, idx)`、输出 `out`，形状见 2.1 / 2.2；`idx` 既可按 `[TOPK]` 也可按 `[1, TOPK]` 传入。
- **CANN 算子开发**：Ascend C 算子开发指南（AIV 向量流水、`DataCopy`/`DataCopyPad`/`Cast`/`Mul`/`Muls`/`Adds`/`Exp`/`Div`/`Duplicate`/`WholeReduceSum`/`TQue` 等原语），<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition>
