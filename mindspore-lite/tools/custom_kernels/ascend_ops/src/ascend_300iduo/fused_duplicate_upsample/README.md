# FusedDuplicateUpsample

## 1 功能说明

`FusedDuplicateUpsample` 是面向 MindSpore Lite 昇腾 Atlas 300I Duo 推理场景的 NC1HWC0 fp16 数据搬运融合算子，统一实现三种 2× 最近邻上采样/通道折叠模式，通过可选属性 `mode` 区分（默认 0）。原 `FusedDupUp`（plain）、`FusedDupUpSel`（sel）与 `FusedDupUpHalf`（half）三个算子已合并并更名为 `FusedDuplicateUpsample`，`mode` = 0/1/2 分别对应原三个算子的语义与输出，减少算子数量并保持统一接口。

### 1.1 算子语义

输入 `x` 为 fp16 NC1HWC0 张量，逻辑形状 `[N, C, H, W]`，物理存储 `[N, C1, H, W, 16]`（`C1 = C/16`）。可选裁剪属性 `oh/ow/lh/lw` 指定源窗口（起点 `oh/ow`，长度 `lh/lw`；`lh/lw == 0` 表示取完整的 `H/W`）。记裁剪后的窗口为 `xc`，形状 `[N, C, h, w]`（`h = lh 或 H`，`w = lw 或 W`）：

- `mode = 0`（plain）：2×2 最近邻空间上采样，通道数不变

  ```text
  y = repeat_interleave(repeat_interleave(xc, 2, H), 2, W)   # [N, C, 2h, 2w]
  ```

- `mode = 1`（sel）：保留奇数通道（`1::2`）后再做 2×2 空间上采样

  ```text
  y = repeat_interleave(repeat_interleave(xc[:, 1::2], 2, H), 2, W)  # [N, C/2, 2h, 2w]
  ```

- `mode = 2`（half）：通道对 `(2c, 2c+1)` 变成输出通道 `c` 的输出行 `(2r, 2r+1)`，再在宽度方向 2× 复制

  ```text
  y[c, 2r, 2w]     = xc[2c,   r, w]
  y[c, 2r, 2w + 1] = xc[2c,   r, w]
  y[c, 2r + 1, 2w] = xc[2c+1, r, w]
  y[c, 2r + 1, 2w + 1] = xc[2c+1, r, w]                       # [N, C/2, 2h, 2w]
  ```

三种模式均为纯数据搬运，输出与输入在比特级一一对应（不进行任何算术运算）。`mode 1/2` 要求输入 `C1` 为偶数（4D 回退路径下 `C` 为 32 的倍数）。

### 1.2 实现要点

- 统一接口：`x` 输入、`y` 输出、`oh/ow/lh/lw/mode` 属性；4D（NCHW 逻辑描述）与 5D（NC1HWC0 存储）均支持，4D 路径要求 `C % 16 == 0`，按 `C1 = C/16` 视作 NC1HWC0 字节布局处理。
- `mode = 0`：按裁剪后的输入行 `(plane, row)` 分工，每个任务用两次带步长的 MTE2 `DataCopy`（`blockCount=w, blockLen=1 pixel=32B, dstGap=1 pixel`）在 UB 中交替写入偶/奇像素构成 2W 像素行，再用两次连续 MTE3 写输出行 `2h/2h+1`；行级双缓冲（MTE2/MTE3 事件成对）重叠搬运。
- `mode = 1/2`：按输出 NC1 块与输入行 `(n, b, row)` 分工，输出块 `b` 使用输入块 `2b/2b+1`：MTE2 先把两个输入块各自按像素复制为 2W 像素行（A/B 行），随后用 `TransDataTo5HD` 做 16×16 分块转置得到 `T(A)/T(B)`（每行 16 lanes × 像素），再做第二次转置按虚拟 lane 行选择输出像素行：`mode 1` 取 `parity=1` 的奇数 lane（每 lane 输出 rows 2h/2h+1 复用同一行）；`mode 2` 分别取 `parity=0/1` 写入输出行 2h 与 2h+1。输入/输出双缓冲使用独立的 MTE2/V、V/MTE3、MTE3/V、V/MTE2 事件。
- **dav_m200 缺陷规避**：`TransDataTo5HD<half>` 在 `repeatTimes == 1` 时输出 UB 可能为未初始化垃圾且非确定；`mode 1/2` 的像素行填充宽度取 `nPixPad = max(32, ceil(2w/16)*16)`，保证 `nTiles = nPixPad/16 >= 2`，填充尾部不会写回输出。host tiling 与 kernel 使用同一规则。
- 算子源码：def [op_host/fused_duplicate_upsample.cpp](op_host/fused_duplicate_upsample.cpp)、infershape [op_host/fused_duplicate_upsample_infershape.cpp](op_host/fused_duplicate_upsample_infershape.cpp)、tiling [op_host/fused_duplicate_upsample_tiling.cpp](op_host/fused_duplicate_upsample_tiling.cpp)、kernel [op_kernel/fused_duplicate_upsample.cpp](op_kernel/fused_duplicate_upsample.cpp) 与 [op_kernel/fused_duplicate_upsample.h](op_kernel/fused_duplicate_upsample.h)。

### 1.3 性能摘要

- `mode = 0` 保持行级双缓冲热路径；`mode = 1/2` 使用纯 `TransDataTo5HD` 向量路径（无 vgather）并按 task 双缓冲输入/输出槽位。
- 精度/功能单测见 `test_fused_duplicate_upsample.py`（用例矩阵、逐位 golden 与拒绝矩阵均内联在该文件中），覆盖 mode 0/1/2 的 shape/边界、batch、通道/空间/crop 边界、最大宽度、4D 回退、19 种 pattern、stress 多次 launch 逐位一致性及拒绝矩阵；golden 以原始 uint16 比特比较，全部要求逐位相等。

## 2 参数说明

### 2.1 输入

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| x | 必选 | float16 | NC1HWC0 存储 `[N, C1, H, W, 16]`；或 4D NCHW 描述 `[N, C, H, W]`（`C % 16 == 0`） | `[N, C, H, W]` | `mode 0` 输出通道数等于 C；`mode 1/2` 要求 `C1 % 2 == 0`（4D 时 `C % 32 == 0`）。 |

### 2.2 输出

| 参数名 | 是否必选 | 数据类型 | 真实维度 | 逻辑维度 | 说明 |
|--------|----------|----------|----------|----------|------|
| y | 必选 | float16 | NC1HWC0，`[N, C1out, 2lh, 2lw, 16]` | `[N, Cout, 2lh, 2lw]` | `mode 0`：`Cout = C, C1out = C1`；`mode 1/2`：`Cout = C/2, C1out = C1/2`；`lh/lw = 0` 时取 `H/W`。 |

### 2.3 属性

| 属性名 | 是否必选 | 数据类型 | 默认值 | 说明 |
|--------|----------|----------|--------|------|
| oh | 可选 | int | 0 | 源窗口行起点，`>= 0` 且 `oh + lh <= H`。 |
| ow | 可选 | int | 0 | 源窗口列起点，`>= 0` 且 `ow + lw <= W`。 |
| lh | 可选 | int | 0 | 源窗口行数；0 表示完整 H；非 0 时必须 `> 0` 且 `oh + lh <= H`。 |
| lw | 可选 | int | 0 | 源窗口列数；0 表示完整 W；非 0 时必须 `> 0` 且 `ow + lw <= W`。 |
| mode | 可选 | int | 0 | 0 = plain（2×2 空间复制），1 = sel（奇数通道选择 + 2×2 复制），2 = half（通道对行交错 + 宽度 2×）；其他值拒绝。 |

### 2.4 Tiling 数据结构

host 侧 `FusedDuplicateUpsampleTilingData`（[op_host/fused_duplicate_upsample_tiling.h](op_host/fused_duplicate_upsample_tiling.h)，与 [op_kernel/fused_duplicate_upsample_tiling_data.h](op_kernel/fused_duplicate_upsample_tiling_data.h) 字节镜像，`#pragma pack(8)`，48 字节）：

| 字段 | 类型 | 含义 |
|------|------|------|
| coreNum | uint32_t | 实际 LaunchBlockDim（`min(tasks, AIV 核数)`） |
| mode | uint32_t | 0 plain / 1 sel / 2 half |
| n | uint32_t | batch N |
| c1In | uint32_t | 输入 NC1 块数 `C1` |
| c1Out | uint32_t | 输出 NC1 块数（mode 0 为 `C1`，mode 1/2 为 `C1/2`） |
| h | uint32_t | 裁剪后输入行数 lh |
| w | uint32_t | 裁剪后输入列数 lw |
| tasks | uint32_t | 任务数 `N * c1Out * h`（mode 0 即总行数） |
| srcH | uint32_t | 输入原始 H |
| srcW | uint32_t | 输入原始 W |
| oh | uint32_t | 裁剪起点行（mode 0 kernel 读取） |
| ow | uint32_t | 裁剪起点列（mode 0 kernel 读取） |

## 3 约束说明

### 3.1 支持的限定条件

| 约束项 | 支持范围 | 说明 |
|--------|----------|------|
| 硬件平台 | Atlas 300I Duo | OpDef 仅注册 Atlas 300I Duo 对应 SoC 的 AICore 配置。 |
| 数据类型 | x/y = float16 | 图契约。 |
| 输入存储 | 5D NC1HWC0 `[N,C1,H,W,16]`（末维必须 16）或 4D `[N,C,H,W]`（`C % 16 == 0`） | 5D/4D 均映射 `c1 = C1` 或 `C/16`。 |
| N/C1/H/W | 均 > 0 | tiling 拒绝 0 维。 |
| tasks | `1 <= N*c1Out*h <= UINT32_MAX`，且 `N, c1In, c1Out <= UINT32_MAX` | 防止 32 位溢出。 |
| mode 0 宽度 | 裁剪后 `w <= 1920`（`2*(2w*16)*2 <= 240KB`），且 `w <= 0xFFFF` | UB 双缓冲输出行上限；256KB UB 留余量。 |
| mode 1/2 通道 | `C1 % 2 == 0`（4D 时 `C % 32 == 0`） | 通道折叠要求成对。 |
| mode 1 宽度 | `nPixPad=max(32, ceil(2w/16)*16)`，`8*nPixPad*16*2 <= 240KB` 且 `nPixPad/16 <= 255` → `w <= 480` | UB：x 双缓冲 2行/槽 + y 1行/槽 + T(A)/T(B)。 |
| mode 2 宽度 | 同上规则，`10*nPixPad*16*2 <= 240KB` → `w <= 384` | UB：x 4行 + y 4行（双缓冲 2行/槽）+ T(A)/T(B)。 |
| 裁剪 | `oh/ow >= 0`, `lh/lw > 0`, `oh+lh <= H`, `ow+lw <= W`；`lh/lw == 0` 取完整 H/W | infershape 与 tiling 均校验。 |
| 4D 回退 | 字节布局仍为 NC1HWC0，仅 descriptor 为 4D | tiling 走 4D 分支，kernel 行为与 5D 相同。 |

### 3.2 不支持的场景

- 非法 `mode`（不在 0/1/2 内）。
- rank 非 4/5、5D 末维不是 16、4D 通道非 16 倍数。
- `N/C1/H/W` 为 0，裁剪越界/负值/`lh/lw <= 0` 且非 0 约定。
- `mode 1/2` 且 `C1` 为奇数（通道不能折叠成对）。
- 宽度超过对应 mode 的 UB 上限（plain 1920、sel 480、half 384；拒绝用例使用 `W_LIMIT+1`）。
- 任务数或通道数超过 32 位上限。
- 输入非 fp16 或非 Atlas 300I Duo 平台。

### 3.3 数值/精度说明

- 三种模式均为位级精确的数据搬运：输出每个 fp16 比特直接来自输入对应位置，无算术、无舍入、无 NaN/Inf 特殊处理；测试将输入/输出按 `uint16` 原始 payload 逐字节比较（同时覆盖 NaN payload 与 `-0.0`）。
- `TransDataTo5HD` 的 `nPixPad >= 32` 只增加转置内部填充列，填充列不参与输出拷贝（输出拷贝长度固定为 `outElemsRow_ = 2w*16`），不改变数值结果。

## 4 参考资源

- CANN Ascend C 算子开发指南（NC1HWC0 数据布局、`DataCopyParams` 32B 块单位、`TransDataTo5HD` 与事件同步）。
- 单元测试：`test/st/ascend_custom_ops/ascend_300iduo/test_fused_duplicate_upsample.py`。
