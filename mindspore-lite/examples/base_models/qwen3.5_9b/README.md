# Qwen3.5-9B ONNX 导出与 MindSpore Lite 推理部署教程

本教程介绍如何将 Qwen3.5-9B 导出为 ONNX、转换为 MindSpore Lite MindIR，并在Atlas 300I Duo（单卡双芯）上以 **TP=2** 完成纯文本与图文推理。

## 模型架构

Qwen3.5-9B 是图文多模态模型，语言部分采用 GatedDeltaNet（线性注意力）+ 全注意力
混合架构，32 层中每 4 层一个 full attention。

| 参数 | 值 |
|------|-----|
| hidden_size | 4096 |
| num_hidden_layers | 32（24 linear_attention + 8 full_attention） |
| num_attention_heads / num_key_value_heads | 16 / 4 |
| head_dim | 256 |
| linear_num_key_heads / linear_num_value_heads | 16 / 32 |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 |
| linear_conv_kernel_dim | 4 |
| intermediate_size | 12288 |
| vocab_size | 248320 |
| tie_word_embeddings | false（独立 lm_head） |
| vision depth / hidden / intermediate | 27 / 1152 / 4304 |
| vision patch_size / spatial_merge_size | 16 / 2 |

模型拆分为三类 ONNX：

1. **Vision Tower**（`qwen3_5_vision.onnx`）：每个分辨率一张静态图
   （256px→64 token，512px→256 token），单芯执行；
2. **LLM Prefill**（`qwen3_5_llm_prefill_rank*.onnx`）：动态 seq，双 rank 各一张，
   输出 logits、conv/recurrent state 与 KV cache；
3. **LLM Decode**（`qwen3_5_llm_decode_rank*.onnx`）：每个 rank 只导出一张固定
   KV 容量的静态图（默认 4608），双 rank 各一张。

## 示例文件

| 文件 | 作用 |
|------|------|
| `export_qwen3_5_9b_tp_onnx.py` | TP=2 导出（Vision / 动态 seq Prefill / 单张固定容量 Decode，双 rank） |
| `infer_qwen3_5_9b_tp_mslite.py` | TP=2 推理（双进程 HCCL，Vision 在 rank0 执行） |
| `configs/config_vision.ini` | Vision 转换配置（单芯静态图） |

导出参数（`export_qwen3_5_9b_tp_onnx.py`）：

| 开关 | 默认 | 说明 |
|------|------|------|
| `--model-id` / `--output-dir` | `./Qwen3.5-9B` / `./qwen3_5_9b_tp2_onnx` | 模型目录 / 输出目录 |
| `--component` | `all` | `all` / `vision` / `prefill` / `decode`，便于分步重导 |
| `--seq-len` | 512 | Prefill 导出时 trace 用的序列长度（图本身是动态 seq） |
| `--max-seq-len` | 4608 | Decode 的固定 KV 容量（每个 rank 一张图）；`prompt + max_new_tokens` 须不超过该值 |
| `--vision-image-size` | 128 | Vision 导出分辨率（256/512 对应 64/256 image token） |
| `--image-tokens` | -1 | Prefill 的 image_embeds 行数；无图默认 16，有图按分辨率取 64/256 |
| `--no-vision` | off | 无图部署，不导出 Vision |
| `--rank` | -1 | 只导出某个 rank（-1 = 两个 rank） |
| `--disable-inner-bmm` | off | 投影回退到内置 BatchMatMulV3（默认使用 InnerBatchMatMul） |

推理参数（`infer_qwen3_5_9b_tp_mslite.py`）：

| 开关 | 默认 | 说明 |
|------|------|------|
| `--prefill-dir` / `--decode-dir` | 必填 | 含 `rank0`/`rank1` MindIR 的目录 |
| `--processor` | `./Qwen3.5-9B` | processor / tokenizer 目录 |
| `--vision-model` | 空 | Vision MindIR；`--no-image` 时可省略 |
| `--image` / `--image-size` | `./demo.jpeg` / 128 | 图片路径与分辨率（需与导出的 Vision 图一致） |
| `--no-image` | off | 纯文本推理 |
| `--prompt` / `--max-new-tokens` | `Describe this image.` / 32 | 文本与生成长度 |
| `--device-ids` | `0,1` | 两个 HCCL rank 的设备号 |
| `--work-dir` | `./qwen3_5_9b_tp_run` | `rank_table.json` 与每 rank GE 缓存目录 |

## 并行策略

- **Prefill / Decode**：TP=2。每芯独立 LPDDR，TP 同时切分权重与计算，
  是双芯下唯一可行的并行方式。
- **Vision**：不参与切分，在 rank0 芯上单独执行（单芯图），image embeds 由 Host
  分发给两个 rank。

TP 切分规则：

| 模块 | 切分方式 |
|---|---|
| 全注意力 q/k/v | 列并行：每 rank 8 q head、2 kv head |
| 全注意力 o_proj | 行并行 + AllReduce |
| GDN in_proj_qkv/z/b/a | 按 head 列并行；conv 按通道切分 |
| GDN out_proj | 行并行 + AllReduce |
| MLP gate/up | 列并行 |
| MLP down | 行并行 + AllReduce |
| Embedding / norms / Prefill lm_head | 复制 |
| **Decode lm_head** | **词表切分**：每 rank 只算一半词表（1.94 GB → 0.97 GB），一次 0.5 MB AllReduce 重组 logits |

## 1. 环境准备

### 依赖版本

| 软件包 | 版本 |
|--------|------|
| Python | 3.11 |
| torch | 2.9（CPU 导出，fp16） |
| transformers | 5.14.1（含 `Qwen3_5`） |
| onnx / onnxruntime | 1.22 / 1.24+ |
| Pillow / numpy | 12.x / 1.26 |
| CANN | 9.0.1 |
| MindSpore Lite | 2.11.0（源码构建） |
| Ascend 硬件 | Atlas 300I Duo（单卡双芯） |
| 自定义算子 vendor | `mslite_custom_ops`（InnerBatchMatMul / ChunkGatedDeltaRule / RecurrentGatedDeltaRule） |

```bash
# 1) CANN
source /path/to/cann-9.0.1/set_env.sh

# 2) MindSpore Lite（本仓库源码构建，或已安装的 2.11.0 发布包）
export MSLITE_HOME_PATH=/path/to/mindspore-lite/build/package/mindspore_lite
export CONV=/path/to/mindspore-lite/build/tools/converter/converter_lite/converter_lite

# 3) 自定义算子 vendor（TP 图在线编译必须能找到）
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_OPP_PATH}/vendors/mslite_custom_ops"
export MSLITE_OP_TILING="${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/op_tiling"
export LD_LIBRARY_PATH="${MSLITE_HOME_PATH}/lib:$(dirname "${CONV}"):${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${MSLITE_OP_TILING}/lib/linux/$(uname -m):${MSLITE_OP_TILING}:${LD_LIBRARY_PATH}"
```

要点：

- 后文的转换命令直接使用 `$CONV`。
- 继承自环境的 `MSLITE_HOME_PATH` 常指向旧安装包（旧 plugin），建议显式覆盖为本仓库
  `build/package` 或全新的 2.11.0 发布包。
- TP 图使用 `--optimize=none`，运行时由 `provider=ge` + HCCL 在线编译，因此必须把
  自定义算子 vendor 的 `op_api/lib`、`op_tiling` 放进 `LD_LIBRARY_PATH`；缺任何一项都会
  报 `No supported Ops kernel` 或 `NULL pointer returned`。

### 权重获取

```bash
git clone https://www.modelscope.cn/Qwen/Qwen3.5-9B.git ./Qwen3.5-9B
```

## 2. 模型导出 ONNX

### 2.1 纯文本部署

```bash
python export_qwen3_5_9b_tp_onnx.py \
  --model-id ./Qwen3.5-9B --output-dir ./qwen3_5_9b_tp_onnx \
  --component all --no-vision --image-tokens 16 \
  --max-seq-len 4608
```

产物：

```text
qwen3_5_9b_tp_onnx/
├── rank0/prefill/qwen3_5_llm_prefill_rank0.onnx
├── rank0/decode/qwen3_5_llm_decode_rank0.onnx
├── rank1/prefill/qwen3_5_llm_prefill_rank1.onnx
└── rank1/decode/qwen3_5_llm_decode_rank1.onnx
```

### 2.2 图文部署（512px）

```bash
python export_qwen3_5_9b_tp_onnx.py \
  --model-id ./Qwen3.5-9B --output-dir ./qwen3_5_9b_tp_img_onnx \
  --component all --vision-image-size 512 --image-tokens 256 \
  --max-seq-len 4608
```

一条命令同时导出 Vision、图文 Prefill 与 Decode：

```text
qwen3_5_9b_tp_img_onnx/
├── vision/qwen3_5_vision.onnx                    # 图像编码（单芯）
├── rank0/prefill/qwen3_5_llm_prefill_rank0.onnx  # 图文 Prefill（image_embeds 256 行）
├── rank1/prefill/qwen3_5_llm_prefill_rank1.onnx
├── rank0/decode/qwen3_5_llm_decode_rank0.onnx    # 与文本导出同构
└── rank1/decode/qwen3_5_llm_decode_rank1.onnx
```

- `--image-tokens 256` 与 512px 图像（256 image token）对应；256px 图像改用
  `--vision-image-size 256 --image-tokens 64`。
- Prefill 的 `image_embeds` 行数在导出时固定，**不同 image token 数需要各自导出一份
  Prefill**；Decode 与图片无关，图文推理时 `--decode-dir` 仍可指向纯文本导出的目录，
  这里多导出的一份可忽略。
- Vision 导出默认把 patch-embed 的 `Conv3d(kernel==stride)` 改写为等价 `F.linear`：
  512px 视觉塔从 246 ms 降到 **180.5 ms（−26.6%）**。

## 3. ONNX 转 MindIR

### 3.1 Vision（单芯，两个 rank 共用）

> 源文件：§2.2 导出的 `qwen3_5_9b_tp_img_onnx/vision/qwen3_5_vision.onnx`（纯文本部署跳过本节）。

```bash
mkdir -p qwen3_5_9b_tp_mindir
$CONV --fmk=ONNX \
  --modelFile=qwen3_5_9b_tp_img_onnx/vision/qwen3_5_vision.onnx \
  --outputFile=qwen3_5_9b_tp_mindir/qwen3_5_vision \
  --optimize=ascend_oriented --configFile=configs/config_vision.ini --saveType=MINDIR
```

### 3.2 Prefill / Decode（TP，每 rank 各一份）

```bash
mkdir -p qwen3_5_9b_tp_mindir
for r in 0 1; do
  mkdir -p qwen3_5_9b_tp_mindir/rank$r
  # 动态 seq Prefill
  $CONV --fmk=ONNX \
    --modelFile=qwen3_5_9b_tp_onnx/rank$r/prefill/qwen3_5_llm_prefill_rank$r.onnx \
    --outputFile=qwen3_5_9b_tp_mindir/rank$r/qwen3_5_llm_prefill_rank$r \
    --optimize=none --saveType=MINDIR
  # 固定 KV 容量 Decode（每 rank 一张）
  $CONV --fmk=ONNX \
    --modelFile=qwen3_5_9b_tp_onnx/rank$r/decode/qwen3_5_llm_decode_rank$r.onnx \
    --outputFile=qwen3_5_9b_tp_mindir/rank$r/qwen3_5_llm_decode_rank$r \
    --optimize=none --saveType=MINDIR
done
```

图文 Prefill（源文件：§2.2 导出的 `qwen3_5_9b_tp_img_onnx/rank*/prefill/*.onnx`；转换到独立目录）：

```bash
for r in 0 1; do
  mkdir -p qwen3_5_9b_tp_img_mindir/rank$r
  $CONV --fmk=ONNX \
    --modelFile=qwen3_5_9b_tp_img_onnx/rank$r/prefill/qwen3_5_llm_prefill_rank$r.onnx \
    --outputFile=qwen3_5_9b_tp_img_mindir/rank$r/qwen3_5_llm_prefill_rank$r \
    --optimize=none --saveType=MINDIR
done
```

- TP 图必须使用 `--optimize=none`；`rank_table.json`、`ge.dynamicDims`、每 rank GE
  缓存由推理脚本自动生成。
- 产物中的 `*_graph.mindir` + `*_variables/` 是 converter 对大权重（约 9 GB）自动改用
  外部权重的正常回退。
- 图文 Prefill 与文本 Prefill 是**不同的图**，转换到不同目录（如上）以避免权重文件
  互相覆盖。

## 4. 推理

### 4.1 纯文本

```bash
python infer_qwen3_5_9b_tp_mslite.py \
  --prefill-dir qwen3_5_9b_tp_mindir --decode-dir qwen3_5_9b_tp_mindir \
  --processor ./Qwen3.5-9B --no-image --prompt "你好，介绍一下你自己。" \
  --max-new-tokens 32 --device-ids 4,5
```

### 4.2 图文（512px）

```bash
python infer_qwen3_5_9b_tp_mslite.py \
  --prefill-dir qwen3_5_9b_tp_img_mindir --decode-dir qwen3_5_9b_tp_mindir \
  --vision-model qwen3_5_9b_tp_mindir/qwen3_5_vision.mindir \
  --image ./demo.jpeg --image-size 512 --prompt "描述这张图片。" \
  --max-new-tokens 32 --device-ids 4,5 \
  --work-dir ./qwen3_5_9b_tp_img_run
```

运行行为：

- Prefill 按 256/512/1024/2048/4096 选择最小可容纳档，并把序列**右补齐**到该档；
  pad 行 `attention_mask=0`、因果 mask 在 pad 列填 `-inf`，预测取最后一个真实 token
  （下标 `base-1`）。
- Decode 使用导出的**单张**固定容量图（`qwen3_5_llm_decode_rank*_graph.mindir`），
  容量从图中 `past_kv_cache` 输入形状读取；`prompt + max_new_tokens` 超过容量会直接报错。
- conv/recurrent/KV 状态常驻设备并在预分配输出缓冲间乒乓，每步只回读 rank0 的 logits。
- 两个 rank 必须同步执行 `predict`（AllReduce 在图中）；脚本会用 Barrier 协调。
- 首次运行需要 GE 在线编译（9B 双 rank 约 15~20 分钟，取决于机器负载）。
  设置 `TP_KEEP_GE_CACHE=1` 并复用同一 `--work-dir` 可命中 Prefill 图缓存；Decode 图
  每次重新编译（恢复其 HCCL task 会失败）。

## 5. 性能数据

测试环境：Atlas 300I Duo（单卡双芯，device 4/5），CANN 9.0.1，MindSpore Lite 2.11
（源码构建），fp16，batch=1（单序列）。下表包含 **2026-11-24 全流程重跑验证**
（文本 + 图文，8 token）与历史存量数据；未标注「本次验证」的档位为历史实测。

口径：

- `prefill`：双 rank 单次 `predict` 墙钟（含 HCCL 同步，不含首次 GE 在线编译）；
  预热 1 次后计时，取 min；
- `decode`：每 token 的 `predict` 均值（含双 rank 同步与状态处理），16 步统计；
- `vision`：单次 `predict` 墙钟（含首调模型加载）。

### 5.1 Vision（单芯，按分辨率）

| 分辨率 | image token | 优化前（Conv3d patch-embed） | **交付版（patch-embed→Linear）** | 变化 |
|---|---:|---:|---:|---:|
| 512px | 256 | 246.4 ms | **180.5 ms** | **−26.6%** |
| 256px | 64 | 40.8 ms | ≈26 ms（同比例估算，未实测） | −36%（估算） |

- 本次全流程验证实测 512px = **184.8 ms**（含首调模型加载），与历史 180.5 ms 一致。
- 512px 优化前 kernel 分解：Conv3D 64.2 ms（26.4%）、SoftmaxV2 45.3（18.6%）、
  GELU 分解链 45.2（18.6%）、MatMul 28.3（11.6%）；全局 MTE2 63.8%、scalar 26.2%、
  cube 仅 8.1%。
- 数值等价：新旧图 CPU 等价 cos **0.99954（512px）/ 0.99977（256px）**；
  端到端图像链路生成 token 与旧版完全相同。

### 5.2 TP=2 Prefill（各 seq 档位）

| seq | 256 | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|
| 耗时（ms） | **111.8** | **209.1** | **418.9** | **1021.2** | **2312.5** |
| 每 token（ms） | 0.44 | 0.41 | 0.41 | 0.50 | 0.56 |

- 256→4096 基本线性，双芯计算被有效利用；首次运行需 GE 在线编译，不计入上表。
- 128 档未编译进 TP 图（`BUCKETS` 为 256~4096）。
- 本次全流程验证实测：256 档 **115.6 ms**、512 档 **209.2 ms**（与上表历史值一致）。

### 5.3 TP=2 Decode（单图，固定 KV=4608）

| 项 | 数值 |
|---|---:|
| 优化前基线（host 状态往返 + 完整 lm_head，KV=4608 图） | **123.1 ms/token** |
| 交付版（状态设备驻留 + lm_head 词表切分，4608 单图） | **63.8 ms/token**（文本）/ **67.9 ms/token**（图文） |

- 交付版为 2026-11-24 全流程验证实测（8 token 均值）；历史 KV=1024 图实测为 59.0 ms/token。
- Decode 图容量固定为导出时的 `--max-seq-len`（默认 4608），`prompt + max_new_tokens`
  不得超过该值。
- 历史 KV 档位对比（同一优化路径，仅改变导出容量）：优化前 512/1024/2048/4608 =
  76.8 / 80.0 / 94.0 / 123.1 ms/token；优化后 1024 档 59.0、4608 档 63.8 ms/token。
- KV 档越大，每步需要搬运/参与的 cache 越多（约 1.6× 固定开销 + cache 线性项）。
- Decode 是纯带宽受限：优化前 1024 档每步每芯约读 9.4 GB 权重，MTE2 占 86%。

### 5.4 端到端

| 场景（2026-11-24 全流程验证，8 token） | 数值 |
|---|---|
| 文本，prompt 256 档 | prefill **115.6 ms** + decode **63.8 ms/token** |
| 图文，512px（256 image token）→ 512 档 | vision **184.8 ms** + prefill **209.2 ms** + decode **67.9 ms/token** |

> 历史数据（KV=1024 图）：文本 prefill 121~159 ms、decode 59~83 ms/token；
> 图文 vision 180.5 ms + prefill 253.2 ms + decode 66.1 ms/token。
> 早期版本（Conv3d patch-embed + 优化前 Decode）为 vision 249 + prefill 205 + decode 86.0。

## 6. 限制与注意事项

### 6.1 Shape 行为

| 部分 | Shape 行为 | 说明 |
|---|---|---|
| Vision | 固定 | 每个分辨率一张图（256→64 token，512→256 token）；换分辨率需换 MindIR |
| TP Prefill | 动态 seq + 固定 image token 数 | 运行时 `ge.dynamicDims` 编译 256/512/1024/2048/4096 五档；有图部署需按 image token 数（64/256）导出 |
| Decode | 固定容量，单图 | 每个 rank 一张，容量由 `--max-seq-len`（默认 4608）决定；`prompt + max_new_tokens` 不得超过该值 |

### 6.2 已知边界

1. **单芯不可部署**：9B 只提供 TP=2 路径；Vision 例外，它是单芯模型，仅在 rank0 执行。
2. **GDN 的 padding 语义**：与 transformers 的 `apply_mask_to_padding_states` 完全一致——
   该函数在 batch=1 时不会生效，因此 pad token 会进入 conv/recurrent 状态；推理脚本
   总是选择**能容纳 prompt 的最小档**，把 pad 数量压到最小。参考实现必须用同一 pad
   token（248044）与同一补齐长度，否则状态 cosine 会“看起来”不匹配（差的是 pad 行）。
3. **TP 的 pad 位置**：推理脚本把 pad 追加在序列**末尾**、attention_mask 置 0、2D mask
   在 pad 列填 `-inf`，预测取最后一个真实 token 的 logits（下标 `base-1`）。
4. **GE 动态输出的缓冲语义（重要）**：`predict(inputs, outputs)` 要求输出缓冲不小于
   **最大档**（否则 `predict failed`），但 GE 实际按**运行时档位**从基址连续写入。若按
   最大档形状直接读取，除第 0 片外全部错位。推理脚本的做法是：按最大档分配，predict 后
   按 `bucket` 重解释前段数据。
5. **首次运行在线编译**：`optimize=none` + `provider=ge`，首次 `build_from_file`
   会在线编译（9B 双 rank 约 15~20 分钟）；设置 `TP_KEEP_GE_CACHE=1` 且复用同一
   `--work-dir` 可命中 Prefill 缓存。切换 MindIR/配置后请删除 `model_build_cache_*`、
   `kernel_meta*` 与 `<work-dir>/ge_cache_*`。
6. **残留进程会让建图失败**：上一次 TP 进程被强杀后，它派生的
   `python -c from multiprocessing.spawn ...` 子进程不会随父进程退出，会在两张芯片上
   各留一个残留；下一次 `build_from_file` 会报 `session is nullptr, Create session failed`。
   重启前先确认并清理：

   ```bash
   npu-smi info | sed -n '/Process id/,$p'
   ```

7. **Decode 容量**：固定为导出时的 `--max-seq-len`（默认 4608）；`prompt + max_new_tokens`
   超过该值会直接报错，需要重新导出更大的图。
8. **内存**：TP 在线编译每 rank 约 15 GB；共享机器上建议串行执行，单任务 RSS 控制在
   100 GB 以内。
9. **图文与文本 Prefill 是不同图**：`image_embeds` 行数在导出时固定，必须使用独立的
   `--prefill-dir` / `--work-dir`，否则会命中错误的 GE 图缓存（表现为 `predict failed`）。

## 7. 参考

- [MindSpore Lite 文档](https://www.mindspore.cn/lite)
- [Qwen3.5-9B 官方文档](https://huggingface.co/Qwen/Qwen3.5-9B)
- [ONNX Runtime 文档](https://onnxruntime.ai/docs/)
