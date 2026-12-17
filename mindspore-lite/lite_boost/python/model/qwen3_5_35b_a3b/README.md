# Qwen3.5-35B-A3B LiteBoost 推理（fp16 / 300IDUO / TP-2 / 图模式 decode）

`Qwen3_5MoeForCausalLM`（40 层：每 4 层一个 full attention，其余 30 层为 GDN 线性注意力；hidden 2048；256 专家 top-8 加 shared expert；vocab 248320）在 Atlas 300I Duo（300IDUO）双卡上的 NPU 推理适配：按 TP rank 逐片加载 Hugging Face fp16 权重，叠加 LiteBoost 的 300IDUO 适配（PFA / IFA 注意力、GDN chunk / recurrent 自定义算子、融合 MoE、融合 RMSNorm、NZ 权重打包），prefill 走前置补零的 PFA 融合路径，decode 整步捕获为 ACL 图回放，重复出现的公共前缀可走前缀缓存，只把 suffix 送进 text model。

本文档按「部署环境 → 下载权重 → 运行验证 → 精度 → 优化内容 → 性能数据」组织，命令默认在模型工作区根目录执行。性能数据来自本机 2 卡 300IDUO 实测（fp16，无量化）。

---

## 0. 部署环境

| 组件 | 验证版本 | 说明 |
|------|----------|------|
| 硬件 | Atlas 300I Duo（300IDUO）×2 | 单卡 fp16 权重约 35.8 GB；TP-2 用双卡 |
| CANN | **9.2.0** | 自定义 GDN 算子与 `aclnnChunkGatedDeltaRule` 的验证版本 |
| Python | 3.11 | |
| PyTorch / torch_npu | 2.x（随 CANN 发布） | |
| transformers | 含 `Qwen3_5MoeForCausalLM` / `Qwen3_5MoeConfig` | 需要 `eager` attention 实现 |
| lite_boost | 本仓库 | 需构建 `liblite_boost_ops.so`（`lite_boost/build.sh`） |

> 环境的构建与安装见 [lite_boost/CLAUDE.md](../../../CLAUDE.md)，本文不重复。

## 1. 下载权重

模型 ID：`Qwen/Qwen3.5-35B-A3B`（bf16/fp16 权重，14 个 safetensors 分片，约 67 GiB）。

```bash
# 方式一：Hugging Face
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3.5-35B-A3B --local-dir /data/models/Qwen3.5-35B-A3B

# 方式二：ModelScope（国内网络）
pip install -U modelscope
modelscope download --model Qwen/Qwen3.5-35B-A3B \
    --local_dir /data/models/Qwen3.5-35B-A3B
```

无需离线格式转换：`load_qwen3_5_moe_tp` 按 rank 直接从 safetensors 读取、切分并转成 fp16；NZ 打包在权重搬到 NPU 之后由 `convert_*_weights_to_nz` 完成。

## 2. 运行与验证

端到端用例在 `test/models/qwen3_5_35b_a3b`，精度和性能都通过 pytest 调用；用例选项、参考数据生成方式和判据见该目录 README。

```bash
# 性能：一次加载扫完各 prefill 档位的 plain 图与 MTP 两条路径
python -m pytest test/models/qwen3_5_35b_a3b --mode perf -m ascend_300iduo -s \
    --model-dir /path/to/Qwen3.5-35B-A3B \
    --tp 2 --parallel-mode tp --device-ids 0,1

# 精度：与 128-token 参考数据比对
python -m pytest test/models/qwen3_5_35b_a3b --mode accuracy -m ascend_300iduo -s \
    --model-dir /path/to/Qwen3.5-35B-A3B --reference /path/to/accuracy_reference.npz \
    --tp 2 --parallel-mode tp --device-ids 0,1
```

性能口径：`prefill` 是预热后一次前向的 wall time；`decode` 每 token 不计首 token（首 token 由 prefill 产生）；图捕获成本单独记录在 startup 里，不算进被测请求。本文全部时延都是 ms/token，不再换算吞吐。

## 3. 精度

适配层只把等价计算换成融合实现，不改变模型数值路径的语义；端到端判据、参考数据和逐 id 比对都在 `test/models/qwen3_5_35b_a3b`，运行方式见第 2 节和该目录 README。本文件不再重复精度数字。

## 4. 优化内容

```text
boost_qwen3_5_35b_a3b()
├── 多卡：TP-2（注意力头 / GDN head / 专家 intermediate 切分 + 行并行 all-reduce，
│          词表并行）（model.py）
├── 算子融合：RMSNorm / gated RMSNorm / 融合 MoE（routing + grouped matmul +
│             swiglu + unpermute）/ 融合 QKV 与 GDN 投影 / chunk 与 recurrent
│             GDN 自定义算子 / q-k L2 归一化（model.py、boost.py）
├── 权重打包：线性层与专家权重 FRACTAL_NZ（model.py）
├── 图捕获：1-token decode 整图（decode_graph_300iduo.py）
├── MTP 投机解码：draft + 多行验证（mtp.py、spec_decode.py）
└── 前缀缓存：公共前缀的 KV / GDN 状态复用（prefix_cache.py）
```

### 4.1 张量并行（TP-2）

`load_qwen3_5_moe_tp` 逐片加载，`boost_qwen3_5_35b_a3b(..., shard_tp=False)` 只安装通信包装与自定义前向：

| 模块 | 切分方式 | 每卡形状（TP=2） |
|------|----------|------------------|
| full-attn `q/k/v_proj` | 列并行（按 head，16 q / 2 kv head） | q: 8 head，k/v: 1 head（head_dim 256） |
| full-attn `o_proj` | 行并行 + all-reduce | — |
| GDN `in_proj_qkv/z/b/a` + conv | 列并行（32 value / 16 key head） | 16 value / 8 key head |
| GDN `out_proj` | 行并行 + all-reduce | — |
| GDN `A_log` / `dt_bias` | 按 value head 切 | 16 个 value head |
| MoE `gate/up/down_proj` | 专家复制，intermediate 512 切半分列/行 | 256 / rank |
| 词表 `embed_tokens` / `lm_head` | 按词表切分（300IDUO 默认开） | 124160 / rank |

每层只有 `o_proj` / `out_proj` / `down_proj` 之后各一次行并行 all-reduce，decode 每步共 82 次（batch 1 每次 2048×2 B = 4 KB；3072-token prefill 时每次约 12.6 MB）。attention 要求 q head 与 kv head 都能被 TP 整除（2 kv head 决定 TP ∈ {1, 2}），GDN 的 key/value head 同理；`LB_TP_VOCAB_PARALLEL=0` 可退回两端各存全量词表。

### 4.2 算子融合

融合分两类：mslite 内置的 AscendC custom_kernels（本仓库编译，重点），以及 CANN / torch_npu 自带融合算子的接入（只做调用与布局准备）。

#### 4.2.1 mslite 内置 custom_kernels

本适配直接接入的 mslite 内置 custom_kernels 只有 GDN 的两个算子；RMSNorm、MoE、SwiGLU、attention 等融合都走 CANN / torch_npu 自带算子（4.2.2）。这两个算子来自 `tools/custom_kernels/ascend_ops`，由 `lite_boost/build.sh` 编译进 vendor 包，运行时经 `ASCEND_CUSTOM_OPP_PATH` 和 `op_api/lib` 暴露给 ACLNN：

| 算子 | 作用 | 覆盖范围 |
|------|------|----------|
| `InnerChunkGatedDeltaRule` | GDN 的 chunkwise 前向（chunk=64） | 30 层 prefill |
| `RecurrentGatedDeltaRule` | GDN 的逐 token 递推，支持 MTP 多 token 与状态槽索引 | 30 层 decode / MTP |

`torch.ops.lite_boost.chunk_gated_delta_rule` / `recurrent_gated_delta_rule` 是对应 aclnn 算子的封装，负责 BNSD → TND 布局转换、fp16 输入、`actual_seq_lengths` 和状态槽索引；prefill 快速路径不再对 q/k/v 做 `repeat_interleave`，直接把本 rank 的张量交给融合算子。

#### 4.2.2 CANN / torch_npu 融合算子接入

| 原始计算 | 融合后 | 覆盖范围 |
|----------|--------|----------|
| `RMSNorm`（统计 + 缩放）与 residual add | `npu_rms_norm` / `npu_add_rms_norm`，残差加融合进归一化 | 每层 input / q_norm / k_norm / final norm |
| gated RMSNorm（norm + silu(gate)） | `npu_rms_norm` + FP32 SiLU + mul | 30 个 GDN 层 |
| `gate_proj` + `up_proj` + `silu(gate)·up` | 权重拼接成单 GEMM + `npu_swiglu` | 40 层 + shared expert |
| 256 专家 routing + 两段专家 GEMM | `npu_moe_init_routing_v2` + `npu_grouped_matmul` ×2 + `npu_swiglu` + `npu_moe_token_unpermute` | 40 层 |
| decode attention | `npu_incre_flash_attention`（静态 mask） | 10 层 |
| RoPE | `npu_apply_rotary_pos_emb` | 40 层 |
| NZ 权重 | `npu_format_cast` | 线性层与专家权重 |

这些是框架自带算子，LiteBoost 只负责选型、准备权重布局和串起调用，不改 kernel。行并行输出在 A2 上可走 `npu_mm_all_reduce_base`；300IDUO 没有该算子，退回 matmul + HCCL all-reduce。

#### 4.2.3 LiteBoost 侧的组合融合

| 融合项 | 说明 |
|--------|------|
| full-attn 的 `q/k/v_proj` 与 output gate | 权重拼接成一次 QKV GEMM（10 层） |
| GDN `in_proj_qkv`、`in_proj_z/b/a` | 分别合成一次投影（30 层） |
| router 小 GEMM | 折进融合的 in-proj 投影（40 层） |
| chunk GDN 的 q/k L2 归一化 | 归一化融合进 chunk 递推（30 层） |
| short-conv 状态更新 | `torch_causal_conv1d_update_graph`，按图内静态 buffer 实现（30 层） |

### 4.3 NZ 权重

`convert_linear_weights_to_nz` / `convert_moe_weights_to_nz` 把 401 个线性层权重与 80 份专家权重原地转成 FRACTAL_NZ（format 29）。专家权重按 `[E, K, N]` 的 K 方向打包，与 `npu_grouped_matmul` 的权重布局一致；MoE 在 3072 档是权重流受限（每层每卡约 805 MB），NZ 化是让 grouped matmul 直接吃打包权重的前提。

### 4.4 图模式 decode

`DecodeGraph` / `StaticKVCache` 把 `embed -> 40 层 -> norm -> lm_head -> argmax` 捕获成一张 ACL 图：

- KV cache 换成形状不变的稠密缓冲；10 个 full-attn 层用 `index_copy_` 写入 position buffer，30 个 GDN 层的 conv / SSM 状态沿用 prefill cache 的静态张量。
- 300IDUO 的 IFA 在 gqa > 1 时拒绝 256 宽的 head，缓存按 query head 复制 KV，让 gqa == 1；每步只复制新 token。
- 因果 mask 在图内由 position buffer 推导，replay 只有两次小 host 写入。
- 3072 档 eager decode 94.5 ms/token，图模式 31.8 ms/token；捕获后纯 kernel 时间约 32.2 ms，这一步已经是设备受限。

prefill 不进图：3072 档 host 提交约 108 ms，设备执行约 1005 ms，提交已被完全掩盖；msprof 时间线上 2765 个 kernel/步、总空闲只有 2.2 ms（0.22%），捕获没有可回收的部分。

### 4.5 MTP 投机解码（decode）

`mtp.py` 从 checkpoint 加载 MTP 头（`mtp.*`：两个 pre-norm、`fc`、一层 full-attention decoder、`norm`，embed / lm_head / rotary 与主干共享），按 TP-2 切分并 NZ 化。`SpecDecoder` 每轮先由 MTP 起草 `num_spec` 个 token，再让主干一次前向验证 `1 + num_spec` 行，保留与主干 argmax 一致的最长前缀。

混合 GDN 栈没有便宜的“回滚”：recurrent 状态就是模型本身。验证因此让 recurrent 算子按行跑一遍，每个 token 写自己的状态槽位，下一轮从被接受行的槽位继续；conv 窗口从本轮保留的窗口里截取。full-attention 在 300IDUO 上没有可用的多头带 mask 内核（IFA 在 head_dim 256 拒绝 `q_len > 1`，PFA 只在 `Qs == Kvs` 时接受 mask），验证走 eager matmul 的稠密 cache；每条序列按自己的位置写 KV 行，同一 batch 内可以接受不同长度的前缀。

MTP 侧按 vLLM 的 Eagle 时序：token `u` 的条目是（`u` 的 embedding，`u-1` 的主干 hidden），存在 KV 行 `u-1`、RoPE 用位置 `u-1`，预测 `u+1`。每轮首遍用被接受块的 verify hidden，剩下的 draft 用 MTP 自己的 hidden 串联。

给定 draft 数，验证和 draft 首遍都是固定形状，可以整图捕获；host 每轮只写 token / position / start 三个小 buffer，GDN 的槽位索引、KV 写行和 per-sequence mask 都在图内由它们推导。`SpecDecoder(batch_buckets=[...])` 把每个桶的 cache 与图做成一份槽位：请求向上取到最小可容纳的桶，行用第 0 行补齐；桶内首个请求建 cache 并捕获，后续请求对同一批 buffer 原位 `reload`。3072 prompt、γ=4 下，b4 桶连同捕获的图在权重的 36.6 GB 之外约 +0.5 GB，再加 b8 桶约 +0.47 GB；没用到的桶不分配。性能见 5.4。

### 4.6 任意长度与长 suffix 的 prefill

300IDUO 的 `npu_prompt_flash_attention` 在带 mask 调用时要求 `Qs == Kvs`，而 `sparse_mode=2/3` 是固定形状的因果 mask，没有 `Qs != Kvs` 需要的右移；从前缀续写时 `Kvs = prefix + suffix`，正好落在 kernel 表达不了的形状上。

适配层把 Q 与 K/V 都**前置**补零到 `n = align128(kv_len)`：真实行落在末尾，pad 行与 pad 列被一个 `[n, n]` 的 bool mask `(col > row) | (col < pad)` 同时遮掉。真实行 `r` 看得到的列区间是 `[pad, r]`，也就是缓存前缀加上它自己，与不做 padding 的续写等价。

- 代价是 O(n²) 的 kernel 与 `n²` 字节的 mask；mask 按形状最多缓存 4 份，11k prompt 时单份约 120 MB，所以缓存上限有界。
- 分派按 `2 * q_len >= prefix`：suffix 占主体时用前置补零的 PFA；suffix 很短、prefix 很长时 kernel 的 n² 反而大过 eager 的 `S1 × Kvs`，回退到 repeated-KV-head 的 eager chunked 路径（fp32 softmax，512 token 一块）。
- 没有前缀的普通 prompt 也走这条路：`n = align128(prompt_len)`，4100 token 上 1602 ms，对比纯 eager 的 1748 ms；4096 档（1308 ms）只差补零多出的一个 128 块。

### 4.7 前缀缓存（PrefixCache）

线上请求常带约 2k 的公共前缀，只有 2–3 种且会重复出现。这类前缀之后的 full-attention KV 行与 GDN 的 conv / recurrent 状态对每个共享它的请求都相同（后面的 suffix 影响不到它们），`PrefixCache` 把它们算一次、按请求 fork，text model 只跑 suffix。

```python
from lite_boost.model.qwen3_5_35b_a3b import PrefixCache, SpecDecoder

cache = PrefixCache(decoder.text_model, max_entries=4)  # 2-3 种前缀，留 4 份
cache.capture(prefix_ids)      # [1, prefix_len]；每出现一种新前缀 capture 一次
decoder.prefix_cache = cache   # 或 SpecDecoder(..., prefix_cache=cache)

ids = decoder.decode(32)       # 命中时只有 suffix 进 text model
```

- 匹配是**精确最长前缀**：命中项必须与请求开头逐 token 相同，且至少留一个 suffix token；变长混批里还要短于每一行的真实长度。命中按最近使用排序，超过 `max_entries` 淘汰最久未用的。
- fork 是私有拷贝：full-attn 层复制前缀的 KV 行，GDN 层复制 conv 窗口与 recurrent 状态；捕获请求本身的 prefill 不受影响。
- MTP 侧前缀行 `0..P-2` 由缓存里的 hidden 直接 prime，suffix 前向从第 `P-1` 行开始，draft 时序与全量 prefill 一致。
- 内存：TP-2 下 2048-token 一项约 36 MiB（10 层 KV + 30 层 GDN 状态 + hidden），4 项不到 150 MiB。

实测见 5.5。

### 4.8 变长请求混批（ragged batch）

线上请求长度不一，而张量必须是矩形。`SpecDecoder.prefill` 接受逐行真实 token 数，把不同长度的请求放进同一个 batch：

```python
# token_ids: [rows, W]，第 b 行只有前 lengths[b] 个 token 是请求，其余为 pad
pending = decoder.prefill(token_ids, lengths=[96, 112, 128])
ids = decoder.decode(32)[:decoder.num_sequences]   # 只取真实行
```

- `lengths` 省略时每行都是完整 prompt；逐行给时要求 `1 <= lengths[b] <= W`，行数必须等于 `token_ids` 的行数。batch 桶补齐的额外行复制第 0 行，`lengths` 同样复制。
- **按长度排序、把相近长度凑一批是调度器的事**，适配层不假设行序：任何顺序、任何长度组合都必须正确。排序只影响收益——4.6 的 PFA 按 `align128(最长行)` 跑 `n²`，一批的 prefill 成本由最长行决定。
- 向右 padding 对真实行是因果安全的：真实 token 看不到自己后面的 pad，所以 logits 精确。会“记住” pad 的只有各行的尾部状态，适配层逐行处理：

  | 状态 | 处理 |
  |------|------|
  | full-attn KV cache | 整个矩形都写入；decode 的 per-row mask 按 `starts = lengths` 遮掉每行 pad 尾 |
  | GDN 递推状态 | chunk 算子按 `actual_seq_lengths` 每行停在自己的末 token，返回逐行 final state |
  | Conv 窗口 | 从矩形末尾把窗口逐行搬到真实末 token（`kernel` 个 tap），无历史时前补零 |
  | 首个 pending token | 取 `hidden[b, lengths[b]-1]`，不是矩形最后一列 |
  | MTP 首遍 | pending 写到该行第 `valid-1` 列（无前缀 `lengths[b]-1`，有前缀 `suffix`），`valid` 逐行声明 |
  | 前缀缓存匹配 | 命中前缀必须短于每一行，否则该行请求里根本没有完整前缀，退回全量 prefill |

- plain 路径同样支持：`text_forward(text_model, ids, positions, cache, lengths)` 做变长 prefill，`build_static_cache(model, past, lengths, max_len)` 接受逐行长度，`DecodeGraph.step(tokens, positions)` 的 `position` 可以是逐行列表。

## 5. 性能数据（Atlas 300I Duo，fp16，TP-2，最佳 fp16 预设）

### 5.1 阶段对比

3072 prompt、batch 1；除标注外生成 128 token。所有行都是 TP-2，因为单卡放不下 35.8 GB 的 fp16 权重加静态缓存。

| 阶段 | prefill (ms) | decode (ms/tok) |
|------|-------------:|----------------:|
| 框架 eager（不装 LiteBoost） | 9351.5 | 475.0 |
| CANN / custom_kernels 融合算子（eager decode） | 1004.9 | 90.3 |
| 图模式 decode（最终 fp16 路径） | 1004.9 | 31.8 |
| 图模式 + MTP（γ=4） | 1194.9 | 23.6 |

相对 eager：融合算子把 prefill 从 9351.5 降到 1004.9 ms（9.3×）、decode 从 475.0 降到 90.3 ms/tok（5.3×）；图模式把 decode 再降到 31.8 ms/tok（14.9×）；MTP γ=4 降到 23.6 ms/tok（20.1×）。eager 行生成 400 token，MTP 行生成 64 token（接受率随生成长度变化，见 5.4），其余行 128 token；plain 的逐 token 指标与生成长度无关。

### 5.2 长度扫描

3072 档以外，各长度 prefill 与 decode 的实测（生成 128 token）：

| length | prefill (ms) | decode (ms/tok) |
|-------:|-------------:|----------------:|
| 256    |  237.5 | 30.6 |
| 512    |  308.1 | 30.6 |
| 1024   |  445.7 | 30.9 |
| 2048   |  713.6 | 31.4 |
| 3072   | 1006.5 | 32.0 |
| 4096   | 1307.8 | 32.4 |

prefill 是“固定开销 + 每 token 线性”：256 档 237.5 ms 里约 167 ms 是 40 层专家权重流（与 token 数无关），之后每 token 约 0.26–0.29 ms。decode 与长度几乎无关，256 到 4096 只从 30.6 涨到 32.4 ms/tok，增量全部来自 IFA 的 context。

### 5.3 batch 对比

3072 档、每行同一段完整 prompt、生成 128 token。两条路径的 prefill 用的是同一套融合算子，差别在测量噪声内，所以只列融合算子路径的值；decode 对比融合算子（eager decode）与图模式：

| batch | prefill (ms) | 融合算子 decode (ms/tok) | 图模式 decode (ms/tok) | 图模式相对融合提速 |
|------:|-------------:|-------------------------:|-----------------------:|-------------------:|
| 1     | 1002.8 | 90.3 | 31.8 | 2.8× |
| 2     | 2130.8 | 48.1 | 18.6 | 2.6× |
| 4     | 4051.4 | 23.8 | 11.5 | 2.1× |
| 8     | 7758.2 | 12.3 |  8.1 | 1.5× |

batch 扩展性好：图模式 decode 每 token 从 31.8（b1）降到 8.1（b8），b8 的单 token 时延是 b1 的 1/3.9；batch 2 起 prefill 没有额外收益。上表每行是同一段 prompt，路由完全重叠、每层只命中一组专家，结果偏乐观；在 MTP 验证路径上把行内容改成各不相同后，b8 的每 token 从 42.4 涨到 58.3 ms（活跃专家并集从 29.2 涨到 57.6，专家权重流翻倍）。并集随 batch 次线性增长，增大 batch 仍能摊薄这部分开销。

### 5.4 MTP 投机解码

WikiText-2 连续文本、3072 prompt，生成 64 token，表内为 ms/token，与 5.3 同口径（batch 内摊到每个 token）；γ=0 是不带 MTP 的 plain 图模式 decode（5.3），其余列是图模式验证 + 图模式 draft：

| batch \ γ | 0（baseline） | 1 | 2 | 4 |
|----------:|--------------:|---:|---:|---:|
| 1 | 31.8 | 29.1 | 26.0 | 23.6 |
| 2 | 18.6 | 17.2 | 15.5 | 14.3 |
| 4 | 11.5 | 11.5 | 11.6 | 10.2 |
| 8 |  8.1 |  8.5 |  9.9 | 10.7 |

- γ 越大收益越高，但代价是每轮多验证 `γ` 行：b1 从 31.8 降到 23.6（γ=4，1.35×），b2 1.30×，b4 只有 γ=4 还有收益（1.13×），γ=1/2 与 plain 持平。
- b8 是转折点：plain 的每行边际成本已经压到接近固定值，验证多出来的行几乎按行计费，MTP 全部慢于 plain（γ=4 10.7 vs 8.1）。
- 64 token 跨度上的接受率：γ=1 82.9%、γ=2 75.0%、γ=4 65.3%。b8 在长 γ 上明显更低（γ=4 只有 40.0%）：同一 prompt 的多行在 fp16 批量前向里并不逐位相同，接受判定对这种翻转很敏感（第 7 章）。
- MTP 的 prefill 多一遍 MTP 头的 prompt 遍历：MTP 缓存按请求独立，`SpecDecoder.prefill` 要用 prompt 的 token 和 text model 的 hidden 把 MTP 的 KV 行写完（按 128 行分块），再做第一轮 draft；前缀缓存命中时，前缀部分用缓存里存的 hidden 重建。3072 档 b1 的实测是 1.03 s → 1.19 s（+0.17 s），128 档 +0.03 s；图捕获在预热里，不计入。
- b8 γ=4 的 decode 里，逐 token 的 GDN 递推（RGDR）约占 39%，MoE 的 routing 与 token 搬移约 19%，GEMM 约 27%；每轮 40 行验证前向的主要成本仍是权重流与状态读写。

### 5.5 前缀缓存

2048-token 前缀，MTP 路径。同一请求按两种方式各跑一次：

- **全量 prefill**：把 2048-token 前缀与 suffix 拼成一个完整 prompt，走一次普通 prefill；
- **前缀续写 prefill**：前缀的 KV / GDN 状态已经在 `PrefixCache` 里，text model 只对 suffix 做一次 prefill，再把缓存状态 fork 给本次请求。

| suffix | 全量 prefill (ms) | 前缀续写 prefill (ms) | 加速 |
|-------:|------------------:|----------------------:|-----:|
| 64     | 1091.6 | 300 | 3.6× |
| 1024   | 1142.0 | 659 | 1.7× |
| 4096   | 2350.8 | 1791 | 1.3× |
| 8960   | 4324.3 | 3958 | 1.09× |

前缀续写列取实测均值，同时包含固定开销（每 token 的专家权重流）和缓存状态拷贝，所以 64-token suffix 也要约 300 ms。短 suffix 拿满收益：2048 token 的前缀工作（投影、GDN chunk、attention）整体消失，只剩固定开销与 suffix 本身。长 suffix 时省下的是前缀的 GEMM/GDN 与 attention 中前缀那一块，而每 token 的专家权重流与 GEMM 仍要付，所以 9k 档只有 9%。

## 6. 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `TASK_QUEUE_ENABLE` | `2` | 异步任务队列；图捕获路径必须为 `1` |
| `LB_JIT_COMPILE` | 300IDUO 上 `0` | 关掉 jit 的 op-execute 路径，降低每 kernel 的 host 成本 |
| `LB_MOE_FUSED` | `2` | 专家流程：`0` 关、`1` sort 路由、`2` CANN grouped matmul |
| `LB_MOE_DECODE_GROUPED` | `1` | decode 的专家 GEMM 也走 grouped matmul |
| `LB_MOE_IN_PROJ` | `1` | router 折进融合的 in-proj 投影 |
| `LB_ADD_RMSNORM` | `1` | residual add 融合进 RMSNorm |
| `LB_FUSED_QKV` | 300IDUO 上开 | full-attn 的 QKV 与 GDN 投影融合 |
| `LB_FUSED_L2NORM` | `1` | chunk GDN 的 q/k 归一化融合 |
| `LB_FUSED_ROPE` | `1` | RoPE 走融合实现 |
| `LB_GDN_CUSTOM` | `1` | 使用自定义 chunk / recurrent 算子 |
| `LB_GDN_PREFILL` | `1` | GDN prefill 快速路径 |
| `LB_GDN_CONV_UPDATE` | `1` | conv 状态更新走自定义实现 |
| `LB_TP_VOCAB_PARALLEL` | 300IDUO 上开 | 词表并行 |
| `LB_BATCH_FULL_LEN` | `0` | `1` 表示调用方承诺 batch 内每行都是完整长度 prompt；存在 padding 时必须为 `0` |
| `LB_SPEC_MASK_CACHE_ENTRIES` | `8` | speculative verify/causal mask LRU 上限，显存允许时可调大 |

## 7. 常见问题

**启动报 `Qwen3.5-35B-A3B LiteBoost requires the AscendC ops ... not registered`**

`liblite_boost_ops.so` 没编或没加载。在 `lite_boost` 下跑 `bash build.sh`，并在启动前 `source` 匹配的 CANN `set_env.sh`（`LITE_BOOST_OPS_LIB` 指向该 so）。

**前缀缓存不命中，或命中后 ids 与全量 prefill 不同**

不命中只会发生在两处：请求开头与存入的 `prefix_ids` 不是逐 token 相同（哪怕差一个 token 也会整体退回全量 prefill），或者请求长度不比前缀至少多一个 token。命中后 ids 不同则是状态 fork 的问题：确认 `decoder.prefix_cache` 在请求之间没有被替换，且捕获用的 `prefix_ids` 与实际请求前缀一致；用例 `test/models/qwen3_5_35b_a3b` 会用同一条请求跑一遍缓存与不缓存做逐 id 比对。

**直接调用 `npu_prompt_flash_attention` 时非 128 对齐输出 NaN**

适配层不会把非对齐形状直接交给 kernel：它先前置补零到 128 对齐并加 mask（4.6），所以经 LiteBoost 的 prefill 在任意长度都正确。自行调用 kernel 时仍需按 `S1 % 128 == 0` 处理。

**`batch > 1` 报错或结果不对**

`LB_BATCH_FULL_LEN=1` 是对“每行都是完整长度 prompt”的承诺，存在 padding 时不能打开，且 GDN 状态需要把真实长度通过 `actual_seq_lengths` 传下去。同一 prompt 的多行在长生成中偶尔会分叉：batch GEMM 里每行的累加顺序不同，低余量的 argmax 会翻转，属于 fp16 数值粗筛的正常现象，不是 batch 前向的语义错误。

**图捕获报任务队列相关错误**

捕获拒绝 level-2 异步队列，启动前设 `TASK_QUEUE_ENABLE=1`。

**transformers 提示 `causal_conv1d_fn` 回退到参考实现**

300IDUO 没有 fused causal conv 内核，GDN 的 short-conv 走 HF 参考实现；这是已知的约 78 ms/step（3072 档）损耗，融合版需要自定义 AscendC 算子。

**一个进程里混用多种 decode 路径**

图捕获后必须 `adopt` prefill 的 cache，且不能再切换到不同的 `max_cache_len`；服务路径只允许“一次 prefill + 图 replay”。
