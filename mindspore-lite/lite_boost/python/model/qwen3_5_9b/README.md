# Qwen3.5-9B LiteBoost 推理（bf16 / 1P / TP / CP / 图模式）

`Qwen3_5ForConditionalGeneration`（32 层，每 4 层一个 full attention，其余为 GDN
线性注意力；hidden 4096）的 NPU 推理适配：加载 Hugging Face bf16 权重，叠加
LiteBoost 的 CANN 融合算子（short-conv+SiLU、GDN q/k 归一化、`npu_rms_norm` /
`npu_swiglu` / `npu_prompt_flash_attention`），对 128/256/512/1024/2048 五档
prefill 与 decode 做 NPUGraph 捕获与回放，支持 1P 与 TP / CP 多卡推理。

本文档按「部署环境 → 下载权重 → 跑推理脚本 → 精度验证」的顺序编写，命令默认在
仓库的 `mindspore-lite/lite_boost` 目录下执行。性能与精度数据来自
Ascend A2 280T 实测；测试用例的完整说明在
[test/models/qwen3_5_9b/README.md](../../../test/models/qwen3_5_9b/README.md)。

---

## 0. 部署环境

| 组件 | 版本要求 | 说明 |
|------|----------|------|
| 硬件 | Ascend A2 280T | 1P 单卡放 19 GiB 权重；TP-2 / CP-2 用双卡 |
| CANN | **9.2.0** | 8.5.2 缺少 decode 路径用到的 `aclnnRecurrentGatedDeltaRule` 参数，第一个 decode step 报 `gk parameter is not supported` |
| PyTorch | 2.13.0 | |
| torch_npu | 2.13.0 | |
| torchvision | 0.28.0 | |
| numpy | 1.25.2 | |
| transformers | 5.17.0 | 需要 `Qwen3_5ForConditionalGeneration` 与 `eager` attention 实现 |
| lite_boost | 0.3.0（本仓库） | |

上表为当前 CI 统一环境（与 `test/README.md`「环境」一节一致）。

> 环境的构建与安装见 [lite_boost/CLAUDE.md](../../../CLAUDE.md)，本文不重复。

## 1. 下载权重

模型 ID：`Qwen/Qwen3.5-9B`（bf16，约 19 GiB）。

```bash
# 方式一：Hugging Face
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3.5-9B --local-dir /data/models/Qwen3.5-9B

# 方式二：ModelScope（国内网络）
pip install -U modelscope
modelscope download --model Qwen/Qwen3.5-9B --local_dir /data/models/Qwen3.5-9B
```

无需格式转换：加载时用 `AutoModelForImageTextToText` + `attn_implementation="eager"`，
切分与算子替换都由 lite_boost 完成。

## 2. 运行推理 / benchmark 脚本

`test/models/qwen3_5_9b/perf_runner.py` 加载权重、施加选定的优化预设，启动时为
五档 prefill 各捕获一张图、再捕获一张 1-token decode 图，然后每档跑
「prefill + 32 步 decode」，默认还会按分辨率跑一遍图片请求。它和性能用例共用
同一个脚本：

```bash
source /path/to/ascend-toolkit/set_env.sh   # CANN 9.2.0 环境，路径以实际安装为准
cd mindspore-lite/lite_boost/test/models/qwen3_5_9b

# 1P
python perf_runner.py --model-dir /data/models/Qwen3.5-9B

# TP-2（--parallel-mode=tp，默认）/ CP-2（--parallel-mode=cp）
torchrun --nproc_per_node=2 perf_runner.py \
    --model-dir /data/models/Qwen3.5-9B --parallel-mode tp

# 只看图片 sweep（每个分辨率一张合成图，内容不影响时延；默认 text+image 都跑）
python perf_runner.py --model-dir /data/models/Qwen3.5-9B --kind image
```

正常输出（1P，rank 0）：

```text
Device: npu:0, world_size=1, parallel_mode=tp, opts=mid,
        lengths=[128, 256, 512, 1024, 2048], image_sizes=[256, 512, 1024]
STARTUP: prefill_init=2.91s decode_init=0.30s wall=3.24s
...
 prefill  bucket  prefill(ms)   TTFT(ms)  decode(ms/tok)  decode(tok/s)
     128     128        49.38      53.55           32.15          31.10
     256     256        64.20      67.51           32.02          31.23
     512     512        87.57      90.88           32.03          31.22
    1024    1024       140.97     144.31           32.03          31.22
    2048    2048       234.41     238.11           32.03          31.22

 image  vision  tokens  bucket   prep(ms)  prefill(ms)   TTFT(ms)  decode(ms/tok)
   256      64      87     128      53.84        45.88     102.61           32.12
   512     256     279     512      54.01        81.76     138.74           32.02
  1024    1024    1047    2048     469.11       219.93     692.06           32.01
```

口径说明：

- `prefill(ms)`：cache 复位 + 静态输入拷贝 + prefill 图回放之和
  （`reset + copy + replay`），不含启动时的捕获开销；
- `TTFT(ms)`：`prefill_total`，额外包含输入预处理与 `lm_head`；
- `decode(ms/tok)`：稳态 decode 每 token 时间，首 token 来自 prefill 不计入；
  每步包含输入拷贝、图 replay、stream 同步与 argmax。
- 启动捕获只发生一次（五档 prefill 的 warmup + 捕获合计约 2.9 s，decode 图
  约 0.3 s，其中 decode 图捕获前有 3 步 warmup），不计入性能数字。
- `--json-out` 写出 `{kind, lengths, image_sizes, buckets, world_size,
  parallel_mode, opts, startup, results[], image_results[]}`，用例读的就是
  这份 JSON；没跑的那一半是空列表。

常用参数：

| 参数 | 说明 |
|------|------|
| `--model-dir` | HF bf16 权重目录（必填） |
| `--lengths` | 逗号分隔的 prefill 档位，默认 `128,256,512,1024,2048` |
| `--kind` | `both`（默认）/ `text` / `image`：文本 sweep、图片分辨率 sweep，或两者 |
| `--image-sizes` | 图片 sweep 的方形分辨率，默认 `256,512,1024` |
| `--max-new-tokens` | 每档 decode 的 token 数（含 prefill 给出的首个），默认 32 |
| `--opts` | 优化预设：`none` / `new` / `mid`（默认）/ `1p`（1P 叠加） |
| `--parallel-mode` | 多卡方案：`tp`（默认）/ `cp` |
| `--device-id` | 1P 卡号，`ASCEND_RT_VISIBLE_DEVICES` 内的序号（默认 0） |
| `--json-out` | 结果写 JSON（供性能用例读取） |

选卡两种方式等价：`ASCEND_RT_VISIBLE_DEVICES=6 python perf_runner.py`，或
`ASCEND_RT_VISIBLE_DEVICES=4,5,6 python perf_runner.py --device-id 2`。

## 3. 精度验证

精度用例把加速路径的 pooled prefill 输出与**免 LiteBoost** 的离线参考数据
逐位置比对；参考数据由 `accuracy_runner.py --mode reference` 生成一次（文本
与图片两套键，图片侧存视觉塔输出的 float32 embedding，约 20 MB，缺失时用例
失败）。运行方式、参考数据内容和完整判据见
[test/models/qwen3_5_9b/README.md](../../../test/models/qwen3_5_9b/README.md)。

```bash
cd mindspore-lite/lite_boost
python -m pytest test/models/qwen3_5_9b --mode accuracy -m ascend_a2 -s \
    --model-dir /data/models/Qwen3.5-9B
```

1P 实测文本 cosine 0.999924、采样位置 decisive top-1 3/3、全 prompt 62/64，
图片 cosine 0.999551、4/4、670/727；TP-2 / CP-2 同量级。`--opts 1p`（1P 叠加
`fuse_ffn`）实测文本 0.999967、图片 0.999556，decode 均 32/32。权重、卡数与
`--reference` 等测试输入都走命令行参数；CI 只用 `LITEBOOST_MODEL_ROOT`
指定数据根，详见测试 README。

## 4. 优化内容

```text
boost_qwen3_5_9b()
├── 多卡：TP（头/MLP 切分 + 行并行 all-reduce）或 CP（Ulysses 序列并行）（model.py）
├── 算子融合：short-conv+SiLU / RMSNorm / gated RMSNorm /
│             gate_up+SWIGLU / in_proj_b+a / full-attn QKV 投影（model.py）
└── 图捕获：5 档 prefill 图 + 1-token decode 图（graph_decode.py）
```

### 4.1 张量并行（TP）

`boost_qwen3_5_9b(..., mode="tp")` 原地切分，不需要离线转换权重：

| 模块 | 切分方式 | 每卡形状（TP=2） |
|------|----------|------------------|
| full-attn `q/k/v_proj` | 列并行（按 head，16 q head / 4 kv head） | q: 8 head，k/v: 2 head（head_dim 256） |
| full-attn `o_proj` | 行并行 + all-reduce | `[4096, 8×256]` |
| GDN `in_proj_qkv` + conv | 列并行（16 key head / 32 value head，conv_dim 随切） | 8 key / 16 value head |
| GDN `in_proj_z/b/a` | 列并行 | — |
| GDN `out_proj` | 行并行 + all-reduce | — |
| GDN `A_log` / `dt_bias` | 按 value head 切 | 16 个 value head |
| MLP `gate/up/down_proj` | gate/up 列并行，down 行并行 + all-reduce | intermediate 6144 |

- attention 要求 `num_attention_heads(16)` 与 `num_key_value_heads(4)` 都能被 TP
  整除，GDN 要求 key/value head 能整除，所以 **TP ∈ {1, 2, 4}**。
- 每个 decoder 层只在 `o_proj` / `out_proj` / `down_proj` 后各做一次行并行
  all-reduce，其它通信为零。

### 4.2 上下文并行（CP）

`mode="cp"` 走 Ulysses：只把 8 个 full-attention 层的 forward 换成
`all_gather_seq`（按 head 切序列、attention 后按序列拼回），GDN 与 MLP 在每个
rank 上复制计算。

- 只并行 full-attention 的 prefill；decode 序列长度为 1、小于 world size，自动退回
  每 rank 的静态 full-attention，因此 CP 的 decode 时延与 1P 持平。
- CP 不减少权重显存，理论收益只在长序列 attention；实测各档都慢于 1P
  （2048 档 250.63 vs 234.63 ms），当前 9B 规模下不值得部署。

### 4.3 算子融合

| 开关 | 原始计算 | 融合后 | 覆盖范围 |
|------|----------|--------|----------|
| `opt_fused_conv_silu` | GDN short-conv（`conv1d + bias + silu`）与 conv_state 切片 | `FusedCausalConvSilu`（C++ 自定义算子，AIV） | 24 个 linear-attention 层，仅 1P |
| `fuse_rms_norm` | `RMSNorm`（统计 + 缩放） | `torch_npu.npu_rms_norm` | 每层 input / q_norm / k_norm + final norm |
| `fuse_rms_norm_gated` | gated RMSNorm（norm + silu(gate)） | `npu_rms_norm` + FP32 SiLU + mul | 24 个 GDN 层 |
| `fuse_ffn` | `gate_proj` + `up_proj` 两个 GEMM + `silu(gate)·up` | 权重拼接成单 GEMM + `npu_swiglu` | 32 个 decoder 层 |
| `fuse_inproj_ba` | GDN `in_proj_b` + `in_proj_a` | 两个小 GEMM 合成一次 | 24 层 |
| `opt_a_log_precompute` | `A_log` 的 `exp` 预计算 | 构造时预计算并缓存 | 24 层 |
| `opt_full_attn_proj_fuse` | full-attn 的 `q_proj`+gate / `k_proj` / `v_proj` | 权重拼接成一次 QKV GEMM + gate GEMM | 8 个 full-attention 层，仅 1P |
| （无，默认路径） | prefill / decode attention | `npu_prompt_flash_attention`（静态 mask） | 8 个 full-attention 层 |

`--opts` 与性能用例 `perf_runner.py` 的预设完全一致：

- `mid`（默认，1P / TP / CP 共用）= `new` + `fuse_rms_norm` /
  `fuse_rms_norm_gated` / `fuse_inproj_ba` / `opt_a_log_precompute`；
- `1p` = `mid` + `fuse_ffn`，只用于 1P；多卡保持 `mid`；
- `new` = `opt_fused_conv_silu` / `opt_full_attn_proj_fuse`；
- `none` = 可选融合全关（图捕获与分桶 prefill 仍在，不是未加速基线）。

`fuse_ffn` 在 1P 实测 prefill 1024/2048 档 141.5→131.3 / 234.9→230.2 ms，
decode 32.05→31.80 ms/tok；TP/CP 的基线不带它。

GDN 的 q/k L2 归一化默认在 Python 侧完成，再调用
`aclnnInnerChunkGatedDeltaRule`。`opt_chunk_qk_l2norm_sink` 打开的是把归一化
融进 chunk 递推的 `FusedQkL2NormChunkGatedDeltaRule`，舍入路径不同、会改变
端到端精度（`opt_chunk_out_zero_pad` 只在该分支内生效），因此它不属于任何
预设，只能显式传 `True` 做实验。

`none` / `new` 用于消融定位：`mid` 出现精度或性能回退时，用它们判断是哪组
融合引入的；CI 和本文性能数字统一使用 `mid`。

`fuse_vision_attn` **不在任何预设里**，需要时显式传 `True`。

标「仅 1P」的融合在 `world_size > 1` 时会打印 warning 并自动跳过，多卡走参考路径。
适配层还提供未进预设的实验开关（`opt_inproj_4way` / `opt_recurrent_op_f2` 等），
默认关闭。其中 `opt_inproj_4way` 在 1P 上 decode 约 −0.12 ms/tok，但 2048
prefill 回退约 46 ms；`opt_recurrent_op_f2` 在 decode 进图后测不到收益，
二者都不进预设。

### 4.4 图模式与服务化路径

- **prefill**：`init_bucket_pipelines` 为每档 bucket 捕获一张整图，真实 token 拷入
  静态输入后 pad 到档位；图内完成 32 层（含融合算子）与 KV / GDN 状态写入。
- **decode**：`init_decode_pipeline` 在 prefill 之后捕获一张 1-token 图
  （warmup 3 步再捕获，避免把首次编译带进图），之后每步只拷 token id / position
  并 replay，host 侧只做 argmax 与取回。
- `Qwen35GraphRunner` 把上面两步包成服务接口：
  `warmup()` 捕获一次 → 每个请求 `prefill()` + `decode()`。请求之间共享 pooled
  cache 与图静态 buffer，因此一次只处理一个请求。
- cache 容量为 `max(buckets) + max_new_tokens + 16`；超出时 `pooled_decode` 报错，
  需在启动时把 `max_new_tokens` 配大。
- eager PFA causal mask 默认按 LRU 保留 8 档（覆盖默认 6 个 bucket 并留有余量），
  显存允许时可通过 `LB_PFA_CAUSAL_MASK_ENTRIES` 调大。

## 5. 性能数据（Ascend A2 280T，CANN 9.2.0，bf16，`--opts mid`）

下表为 CANN 9.2.0 上 1P / TP-2 各 3 次、CP-2 各 8 次采样、逐格取中位数，
`128,256,512,1024,2048` 五档，prefill 单位 ms、decode 单位 ms/tok。
benchmark 在 warmup 后做一次卡间 barrier，保证各 rank 同时开始计时：

| length | 1P prefill | TP-2 prefill | CP-2 prefill | 1P decode | TP-2 decode | CP-2 decode |
|--------|-----------:|-------------:|-------------:|----------:|------------:|------------:|
| 128    | 49.38  | 59.58  | 61.14  | 32.15 | 34.03 | 32.21 |
| 256    | 62.92  | 69.18  | 73.48  | 32.03 | 33.88 | 32.09 |
| 512    | 87.60  | 88.50  | 98.89  | 32.05 | 33.88 | 32.10 |
| 1024   | 141.22 | 125.82 | 154.88 | 32.05 | 33.88 | 32.11 |
| 2048   | 234.63 | 198.26 | 250.63 | 32.05 | 33.87 | 32.10 |

结论：

- decode 时延与 prefill 档位无关（1P 32.03–32.15、CP-2 32.09–32.21、
  TP-2 33.87–34.03 ms/tok），符合「decode 图与起始长度无关」的设计。
- 9B 单卡算力足够：TP-2 在 512 档与 1P 打平（88.50 vs 87.60 ms），1024 档起
  反超（125.82 vs 141.22 ms，2048 档 198.26 vs 234.63 ms），短档被 all-reduce
  吃掉；TP-2 每 token 多约 1.8 ms（每层两次行并行通信）。
- CP-2 在各档都慢于 1P（2048 档 250.63 vs 234.63 ms），decode 与 1P 持平，
  整体不值得部署。
- 128 档跨进程波动最大（CP-2 8 次采样 60.2–64.2 ms），但不再出现首请求离群：
  benchmark 在 warmup 后同步各 rank 才开始计时，首个请求不会替对端尚未完成的
  图捕获买单。正式对比仍应固定进程/卡并重复多次。

### 图片请求

图片请求在 prefill 图回放之前多一段 `prep`：文本 embedding、vision 塔前向、
image embeds 拼接、3D position_ids 与 padding 到 bucket，全部 eager 执行。
`prep` 不计入 `prefill`（reset + copy + 图回放，纯 LLM 部分），但计入 TTFT：
`TTFT = prep + prefill + lm_head`。文本请求的 `prep` 只有 embedding 和
position/padding（几 ms），图片请求则以 vision 塔为主。vision 塔不分片，每个
rank 完整跑一遍，所以三套配置的 `prep` 基本相同。下表为合成图（内容与时延
无关）、`--opts mid`、单次测量：

| 分辨率 | vision tokens | 总 tokens | bucket | prep 1P/TP-2/CP-2 (ms) | TTFT 1P | TTFT TP-2 | TTFT CP-2 |
|--------|--------------:|----------:|-------:|-----------------------:|--------:|----------:|----------:|
| 256×256   | 64   | 87   | 128  | 51.2 / 54.0 / 52.2 | 99.9  | 111.4 | 111.1 |
| 512×512   | 256  | 279  | 512  | 52.2 / 54.2 / 53.4 | 136.6 | 140.0 | 149.0 |
| 1024×1024 | 1024 | 1047 | 2048 | 466.0 / 467.0 / 470.5 | 688.5 | 658.3 | 708.8 |

- 图回放部分（`prefill`，不含 `prep`）依次为 1P 45.8/81.5/219.4、TP-2
  54.4/82.8/188.1、CP-2 56.0/92.7/235.2 ms，趋势与文本表同 bucket 一致：
  图片路径只是多了一段 `prep`。
- `prep` 在三套配置下差 3 ms 以内，与「vision 塔未分片」一致；1024² 时它占
  TTFT 的三分之二，分辨率越大 TP/CP 越不划算。
- 同 bucket 文本 TTFT 为 53.6/90.9/238.1 ms，与上表相减即 vision 代价：
  64 token 约 46 ms，1024 token 约 450 ms，随 token 数增长明显快于线性。
- decode 不受图片影响：1P 32.0–32.2、TP-2 33.8–34.0、CP-2 32.0 ms/tok。

## 6. 常见问题

**第一个 decode step 报 `aclnnRecurrentGatedDeltaRule ... gk parameter is not supported`**
没有 `source` 9.2.0 的 `set_env.sh`（或 CANN 版本过低，8.5.2 即缺少该参数）。prefill 不经过该算子，
所以只跑精度（prefill-only）时不会暴露这个问题。

**多卡时 fused short-conv / QKV 投影没有生效**
这两项融合仅支持 1P，`world_size > 1` 时适配层打印 warning 并回退参考路径，属于
预期行为。

**一个进程里混用不同推理路径**
decode 图捕获后不能再走 `graph_generate` 等使用不同 `max_cache_len`
的路径，否则全局 decode mask 指针失效；服务路径只允许 pooled prefill/decode。
