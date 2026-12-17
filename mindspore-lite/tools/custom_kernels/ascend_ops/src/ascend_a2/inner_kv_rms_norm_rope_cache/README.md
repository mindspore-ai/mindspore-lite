# InnerKvRmsNormRopeCache

把 decode 的
3×StridedSliceD + k RmsNorm + k RotaryMul + 2×Scatter（9 kernel）合并为单 kernel。

## 功能

```text
k_out[h, pos] = RoPE_rotate_half(RMSNorm(qkv_k[h]) * gamma)     # 全维 RoPE，对半旋转
v_out[h, pos] = qkv_v[h]                                        # 直通
k_out / v_out  = k_cache / v_cache 的全量拷贝，仅 [h, pos] 行被替换
```

- **scatter-copy 语义**：MS Lite GE 为输入/输出分配独立缓冲，算子必须做
  "全量拷贝 + 替换 pos 行"（CANN 内置 `KvRmsNormRopeCache` 是原地写，不适用）。
- gamma 为 RMSNorm 缩放权重；RMSNorm 全程 fp32，
  结尾单次 bf16 舍入。
- cos/sin 为全长对折复制表（[c,c]），内核只消费前 D/2。

## 参数

| 序号 | 名称 | 类型/形状 | 说明 |
|---|---|---|---|
| 0 | qkv | bf16, numel = q + 2HD | qkv linear 输出，k 块在尾部 2HD（head-major） |
| 1 | gamma | bf16 [D] | RMSNorm 缩放权重 |
| 2 | cos | bf16, numel D | 对折复制表 |
| 3 | sin | bf16, numel D | 对折复制表 |
| 4 | index | int64, numel 1 | 写入位置 |
| 5 | k_cache | bf16 [1,H,L,D] | 上一步 k 缓存 |
| 6 | v_cache | bf16 [1,H,L,D] | 上一步 v 缓存 |
| 出 0 | k_cache_out | bf16 [1,H,L,D] | 同输入形状 |
| 出 1 | v_cache_out | bf16 [1,H,L,D] | 同输入形状 |
| attr | epsilon | float (默认 1e-6) | RMSNorm eps |

## 约束

- batch=1（decode 专用）；k/v cache rank 4 且形状一致。
- D 为 2 的幂且 %16==0（32B 对齐 + 对半归约树），16 ≤ D ≤ 512。
- cos/sin/gamma numel == D；index numel == 1。
- 纯向量算子，无 workspace；单写者行划分（每核连续行区间）无跨核同步。

## 实现

- 行划分：flat 行 r = h*L+s；blockDim = min(AIC 数, ceil(HL/128))，每核约 128 行。
  pos 行由属主核计算（phase 1），其余行走 MTE2→MTE3 双缓冲流水拷贝（phase 2），
  pos 行为空洞跳过。
- RMSNorm 归约：对半 Add 树折到 8 个部分和（跨度 ≥8 保证 src1 32B 对齐），
  标量 GetValue 求和，`Duplicate` 注入 mean+eps，单元素 `Sqrt`，广播后 `Div`。
- 拷贝流水：`SetFlag/WaitFlag<HardEvent::MTE2_MTE3 / MTE3_MTE2>`（Atlas 800I A2 上
  GM→UB=MTE2、UB→GM=MTE3，已在 CANN 内置算子源码中实证），事件 ID 0–3。
- tile ≤ 32KB ×2 双缓冲；D=128时 tileRows=128。

## 参考资源

- CANN 内置 `kv_rms_norm_rope_cache`（opp/built-in/.../ops_transformer/ascendc/
  kv_rms_norm_rope_cache）：ND B1SD 语义参考；其 constexpr 预设
  （K=64/192、V=512/128）不覆盖 128/128，故另起本算子。
- `rotary_mul.py`（TBE）：rotate_half 对半旋转约定的数值验证依据。
- 本目录 `quant_matmul_w4a8` / `chunk_gated_delta_rule`：def / infershape /
  tiling / entry 模板来源。
