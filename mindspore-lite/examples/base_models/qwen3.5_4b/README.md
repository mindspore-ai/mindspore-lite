# Qwen3.5-4B ONNX 导出与 MindSpore Lite 推理部署教程

本教程介绍如何将 Qwen3.5-4B 导出为 ONNX，转换为 MindSpore Lite MindIR，并在
Atlas 300I Duo 上完成 1p 与 TP=2 推理部署。

## 模型架构

Qwen3.5-4B 是图文多模态模型，语言部分采用 GatedDeltaNet 线性注意力 + 全注意力混合架构。

| 参数 | 值 |
|------|-----|
| hidden_size | 2560 |
| num_hidden_layers | 32（24 linear_attention + 8 full_attention） |
| num_attention_heads / num_key_value_heads | 16 / 4 |
| head_dim | 256 |
| linear_num_key_heads / linear_num_value_heads | 16 / 32 |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 |
| linear_conv_kernel_dim | 4 |
| intermediate_size | 9216 |
| vocab_size | 248320 |
| image_token_id | 248056 |
| vision patch_size / spatial_merge_size | 16 / 2 |

模型拆分为三个 ONNX：

1. **Vision Tower**（`qwen3_5_vision.onnx`）：输出 `image_embeds`
2. **LLM Prefill**（1p: `qwen3_5_llm_prefill.onnx`；TP: `qwen3_5_llm_prefill_rank*.onnx`）：输出 logits、conv/recurrent state 与 KV cache
3. **LLM Decode**（1p: `qwen3_5_llm_decode.onnx`；TP: `qwen3_5_llm_decode_rank*.onnx`）：自回归单步生成

Vision 为独立模型，不参与 TP 切分；无图像输入时不导出、不加载 Vision。

### TP 切分策略

- 全注意力 q/k/v：列并行，每 rank 8 q head、2 kv head；o_proj 行并行 + AllReduce
- GDN in_proj_qkv/z/b/a：按 head 列并行；conv 按通道切分；out_proj 行并行 + AllReduce
- MLP gate/up：列并行；down：行并行 + AllReduce
- Embedding / norms / lm_head：复制

> `q_proj` 的行布局是每 head 的 `[q, gate]` 交错，按连续 8 个 head（4096 行）切分。

## 示例文件

| 文件 | 作用 |
|------|------|
| `export_qwen3_5_4b_onnx.py` | 1p 导出（Vision / Prefill / Decode，支持 `--no-vision`） |
| `export_qwen3_5_4b_tp_onnx.py` | TP=2 导出（Prefill + Decode，双 rank） |
| `infer_qwen3_5_4b_mslite.py` | 1p 推理（支持 `--no-image`） |
| `infer_qwen3_5_4b_tp_mslite.py` | TP=2 推理（双进程 HCCL） |
| `configs/config_vision.ini` | Vision 转换配置（patch 64/256/1024 三档，对应 128/256/512px） |
| `configs/config_prefill.ini` | Prefill 转换配置（seq 256~4096 五档，有图/无图共用） |
| `configs/config_decode.ini` | Decode 转换配置（固定 KV 容量 4608，单图） |

## 1. 环境准备

### 依赖版本

| 软件包 | 版本 |
|--------|------|
| Python | 3.11 |
| torch | 2.9 / 2.10（CPU 导出） |
| transformers | ≥5.6（脚本兼容 5.14 的 `block_type`） |
| onnx / onnxruntime | 1.19+ / 1.24+ |
| Pillow / numpy | 12.x / 1.26 |
| CANN | 9.0.1 |
| MindSpore Lite | 2.11.0（源码构建） |
| Ascend 硬件 | Atlas 300I Duo（单卡双芯） |
| 自定义算子 vendor | `mslite_custom_ops`（需已安装，含 InnerBatchMatMul / InnerChunkGatedDeltaRule / RecurrentGatedDeltaRule） |

```bash
source /path/to/CANN/set_env.sh
export MSLITE_HOME_PATH=/path/to/mindspore-lite-2.11.0-linux-aarch64
export PATH="$MSLITE_HOME_PATH/tools/converter/converter:$PATH"
export LD_LIBRARY_PATH="$MSLITE_HOME_PATH/tools/converter/lib:$MSLITE_HOME_PATH/runtime/lib:$LD_LIBRARY_PATH"
```

### 权重获取

```bash
git clone https://www.modelscope.cn/Qwen/Qwen3.5-4B.git ./Qwen3.5-4B
```

## 2. 模型导出 ONNX

### 2.1 1p

有图 / 无图共用同一次导出（Vision/Prefill 分档，Decode 固定 4608）：

```bash
python export_qwen3_5_4b_onnx.py \
  --model-id ./Qwen3.5-4B --output-dir ./qwen3_5_4b_onnx \
  --max-seq-len 4608
```

- **Vision**：动态 patch 轴，一个 MindIR 覆盖 128/256/512px（patch 64/256/1024）。
  导出时用固定占位尺寸 trace，不限制推理分辨率。
- **Prefill**：`inputs_embeds` 图 + seq 256/512/1024/2048/4096 五档；图像 embedding 由 Host
  合并，因此有图与 `--no-vision` 使用**同一张图、同一份转换配置**。
- **Decode**：固定 KV 容量 4608 的单步图（不随 prompt 选档）；prompt + 生成长度需 ≤ 4608。

导出参数：

| 开关 | 默认 | 说明 |
|---|---|---|
| `--model-id` / `--output-dir` | `./Qwen3.5-4B` / `./qwen3_5_4b_onnx` | 模型目录 / 输出目录 |
| `--max-seq-len` | 4608 | 固定 Decode KV 容量，同时是 Prefill KV 的补齐长度 |
| `--dtype` | `fp16` | 导出精度 |
| `--no-vision` | off | 无图部署，不导出 Vision |

### 2.2 TP=2

```bash
python export_qwen3_5_4b_tp_onnx.py \
  --model-id ./Qwen3.5-4B --output-dir ./qwen3_5_4b_tp_onnx
```

- TP Prefill 与 1p 一致使用 `inputs_embeds`（Host 合并图像），有图/无图共用同一张图。
- TP Decode 保留 KV 容量分档（256~4608），运行时按档 resize。

导出参数：

| 开关 | 默认 | 说明 |
|---|---|---|
| `--model-id` / `--output-dir` | `./Qwen3.5-4B` / `./qwen3_5_4b_tp2_onnx` | 模型目录 / 输出目录 |
| `--no-vision` | off | 无图部署，不导出 Vision |

每个 rank 输出独立目录：

```text
qwen3_5_4b_tp_onnx/
├── rank0/prefill/qwen3_5_llm_prefill_rank0.onnx
├── rank0/decode/qwen3_5_llm_decode_rank0.onnx
├── rank1/prefill/qwen3_5_llm_prefill_rank1.onnx
└── rank1/decode/qwen3_5_llm_decode_rank1.onnx
```

## 3. ONNX 转 MindIR

### 3.1 1p

```bash
Convert="$MSLITE_HOME_PATH/tools/converter/converter/converter_lite"
mkdir -p qwen3_5_4b_mindir

$Convert --fmk=ONNX --modelFile=qwen3_5_4b_onnx/vision/qwen3_5_vision.onnx \
  --outputFile=qwen3_5_4b_mindir/qwen3_5_vision \
  --optimize=ascend_oriented --configFile=configs/config_vision.ini --saveType=MINDIR

$Convert --fmk=ONNX --modelFile=qwen3_5_4b_onnx/prefill/qwen3_5_llm_prefill.onnx \
  --outputFile=qwen3_5_4b_mindir/qwen3_5_llm_prefill \
  --optimize=ascend_oriented --configFile=configs/config_prefill.ini --saveType=MINDIR

$Convert --fmk=ONNX --modelFile=qwen3_5_4b_onnx/decode/qwen3_5_llm_decode.onnx \
  --outputFile=qwen3_5_4b_mindir/qwen3_5_llm_decode --device=Ascend \
  --optimize=ascend_oriented --configFile=configs/config_decode.ini --saveType=MINDIR
```

- 三份配置对应三个模型：`config_vision.ini`（patch 64/256/1024）、
  `config_prefill.ini`（seq 256~4096，有图/无图共用）、`config_decode.ini`（固定 4608）。
- Prefill 只吃 `inputs_embeds`，不含 image token 分支。
- Decode 固定 4608 KV：decode 受权重带宽支配，KV 容量几乎不影响单步时延；
  prompt + 生成长度须 ≤ `--max-seq-len`。
- Prefill/Decode 权重约 9GB，日志中的 `ModelDef exceeded ... 2GB` 是 converter 自动改用
  **外部权重**的正常回退，产物为 `<name>_graph.mindir` + `<name>_variables/`。
- Decode 转换加 `--device=Ascend`；建议使用本仓库 `build/tools/converter` 构建的
  converter（FP16 状态 IO，对应 5.1 的 69.9 ms/step）。

### 3.2 TP=2

Vision 不参与 TP 切分，两个 rank 共用**同一份** Vision MindIR（只在 rank0 执行一次，
image embeds 由 Host 分发）。因此 Vision 只需转换一次，与 1p 完全相同：

```bash
mkdir -p qwen3_5_4b_tp_mindir
$Convert --fmk=ONNX \
  --modelFile=qwen3_5_4b_tp_onnx/vision/qwen3_5_vision.onnx \
  --outputFile=qwen3_5_4b_tp_mindir/qwen3_5_vision \
  --optimize=ascend_oriented --configFile=configs/config_vision.ini --saveType=MINDIR
```

> 该 ONNX 与 1p 导出的 Vision 是同一张动态图，也可以直接复用 1p 已转换好的
> `qwen3_5_vision.mindir`。无图部署（导出时 `--no-vision`）则跳过这一步与推理时的
> `--vision-model`。

Prefill / Decode 按 rank 各转一份：

```bash
for r in 0 1; do
  mkdir -p qwen3_5_4b_tp_mindir/rank$r
  $Convert --fmk=ONNX \
    --modelFile=qwen3_5_4b_tp_onnx/rank$r/prefill/qwen3_5_llm_prefill_rank$r.onnx \
    --outputFile=qwen3_5_4b_tp_mindir/rank$r/qwen3_5_llm_prefill_rank$r \
    --optimize=none --saveType=MINDIR
  $Convert --fmk=ONNX \
    --modelFile=qwen3_5_4b_tp_onnx/rank$r/decode/qwen3_5_llm_decode_rank$r.onnx \
    --outputFile=qwen3_5_4b_tp_mindir/rank$r/qwen3_5_llm_decode_rank$r \
    --optimize=none --saveType=MINDIR
done
```

TP 使用 `optimize=none`，运行时由 `provider=ge` + HCCL 编译，`rank_table.json` 与
`ge.dynamicDims` 由推理脚本生成。

> TP 动态 Decode 的输出在导出时 cast 为 FLOAT32，以匹配在线动态 GE 图的输出
> descriptor；计算仍在 fp16。

## 4. 推理

### 4.1 1p

有图（128/256/512px 共用同一套 MindIR，只改 `--image-size`）：

```bash
python infer_qwen3_5_4b_mslite.py \
  --vision-model qwen3_5_4b_mindir/qwen3_5_vision.mindir \
  --prefill-model qwen3_5_4b_mindir/qwen3_5_llm_prefill_graph.mindir \
  --decode-model qwen3_5_4b_mindir/qwen3_5_llm_decode_graph.mindir \
  --processor ./Qwen3.5-4B --image ./demo.jpeg --image-size 512 \
  --prompt "Describe this image." --max-new-tokens 128 --device-id 0
```

> Prefill 会按“文本 + 图像 token”总长补齐到最小档（256/512/1024/2048/4096，填充行 mask=0）；
> Decode 为固定 4608 KV 容量的单步图，prompt + 生成长度需 ≤ 4608。图像按正方形 padding
> 后送入，保证 patch 数落在 Vision 的 64/256/1024 三档之一。
> 推理脚本首次运行会从 `Qwen3.5-4B/*.safetensors` 以 memmap 方式读取
> `embed_tokens.weight`，在 Host 完成 token embedding 与图像向量合并（输出日志
> “Loading text embedding for host-side merge”）。

无图：

```bash
python infer_qwen3_5_4b_mslite.py \
  --prefill-model qwen3_5_4b_mindir/qwen3_5_llm_prefill_graph.mindir \
  --decode-model qwen3_5_4b_mindir/qwen3_5_llm_decode_graph.mindir \
  --processor ./Qwen3.5-4B --prompt "你好，介绍一下你自己。" \
  --max-new-tokens 128 --no-image --device-id 0
```

推理参数：

| 开关 | 默认 | 说明 |
|---|---|---|
| `--vision-model` / `--prefill-model` / `--decode-model` | — | 三个 MindIR 路径（`--no-image` 时 vision 可省略） |
| `--processor` / `--image` / `--image-size` | `./Qwen3.5-4B` / `./demo.jpeg` / 128 | 处理器目录、图片路径、图像尺寸（128/256/512 对应 Vision 三档） |
| `--prompt` / `--max-new-tokens` | `Describe this image.` / 128 | 文本与生成上限 |
| `--no-image` | off | 纯文本推理 |
| `--device-id` | 0 | Ascend 设备号 |

### 4.2 TP=2

```bash
python infer_qwen3_5_4b_tp_mslite.py \
  --prefill-dir qwen3_5_4b_tp_mindir --decode-dir qwen3_5_4b_tp_mindir \
  --processor ./Qwen3.5-4B --no-image --prompt "你好，介绍一下你自己。" \
  --max-new-tokens 32 --device-ids 0,1
```

有图时增加 `--vision-model`、`--image`、`--image-size`，TP Prefill/Decode 模型与无图完全相同
（Prefill 吃 Host 合并的 `inputs_embeds`，Decode 按 KV 档位 resize）。
Vision 仅在 rank0 执行一次，image embeds 通过 Host 分发给两个 rank。两个 rank 必须同步执行
`predict`（AllReduce 在图中）。脚本会在自身目录下生成 `tp_work/`（rank_table 与每 rank 的
GE 配置/缓存），删除该目录可强制重新编译。

推理参数：

| 开关 | 默认 | 说明 |
|---|---|---|
| `--prefill-dir` / `--decode-dir` | — | 含 `rank0`/`rank1` 的 MindIR 目录 |
| `--processor` / `--prompt` / `--max-new-tokens` | `./Qwen3.5-4B` / `Describe this image.` / 32 | 处理器、文本、生成上限 |
| `--vision-model` / `--image` / `--image-size` | — / `./demo.jpeg` / 128 | 有图时使用 |
| `--no-image` | off | 纯文本推理 |
| `--device-ids` | `0,1` | 两个 HCCL rank 的设备号 |

## 5. 性能数据

测试环境：Atlas 300I Duo，CANN 9.0.1，MindSpore Lite 2.11.0。
口径：热态（模型构建完成后），设备侧输出缓冲，不含 logits/states 回拷；每档 1~2 次
warmup 后取 min，不含首次 GE/自定义算子编译时间。

### 5.1 Vision（1p 与 TP 共用）

| 图像 | patch | image tokens | min (ms) | mean (ms) |
|---|---:|---:|---:|---:|
| 128px | 64 | 16 | 11.10 | 11.20 |
| 256px | 256 | 64 | 27.02 | 27.35 |
| 512px | 1024 | 256 | 168.52 | 168.65 |

### 5.2 1p Prefill（`inputs_embeds`，五档）

| seq | min (ms) | mean (ms) |
|---:|---:|---:|
| 256 | 162.66 | 162.89 |
| 512 | 279.47 | 279.91 |
| 1024 | 583.95 | 584.27 |
| 2048 | 1302.73 | 1304.28 |
| 4096 | 3042.48 | 3053.86 |

### 5.3 1p Decode（固定 KV 4608）

| 项目 | 数值 |
|---|---:|
| 单步时延 | 69.9 ms/step |

### 5.4 1p 端到端（8 token）

| 图像 | vision (ms) | prefill (ms) | decode 平均步 (ms) | 总时长 (ms) | tok/s |
|---|---:|---:|---:|---:|---:|
| 512px | 175.72 | 876.71 | 69.93 | 1605.42 | 4.98 |
| 256px | 30.82 | 652.87 | 69.55 | 1228.25 | 6.51 |

> 端到端 prefill 含 Host embedding 合并与输出回拷；kernel 口径见 5.2。

### 5.5 TP=2

**Prefill（动态 seq 五档）**

| seq | 256 | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|
| min (ms) | 77.48 | 137.69 | 284.17 | 658.72 | 1636.45 |

**Decode（动态 KV 分档）**

| KV 档位 | 512 | 其他档 |
|---|---:|---:|
| ms/step | 57.6 | 未单独实测 |

> 存量数据：2p 动态 Decode（静态 Prefill 喂状态）实测 **56.5 ms/step**。TP Decode 为
> 单一动态图，按 KV 档位 resize；本次只对 512 档做了端到端实测，其余档位未单独计时。

**端到端（512px 图像，prompt real_len=272，Prefill 512 档，Decode 512 档）**

| vision (rank0) | prefill | decode | 输出 |
|---:|---:|---:|---|
| 172.4 ms | 137.7 ms | 57.6 ms/token | 与 1p 完全一致 |

## 6. 限制与注意事项

### 6.1 固定 / 动态 shape 总览

| 部分 | Shape 行为 | 说明 |
|---|---|---|
| Vision | **动态分档** | patch 轴三档 64/256/1024（128/256/512px）；位置张量在 Host 计算后作为输入，一个 MindIR 切档推理 |
| 1p Prefill（有图/无图） | **动态 seq** | `configs/config_prefill.ini`，seq 256/512/1024/2048/4096 五档；图像 embedding 由 Host 合并，两类场景共用同一张图 |
| TP Prefill | **动态 seq** | 同样走 `inputs_embeds`，有图/无图共用一张图；seq 5 档由运行时 `ge.dynamicDims` 编译 |
| Decode（1p） | **固定容量** | step=1；KV 固定 4608，prompt + 生成长度需 ≤ 4608 |
| Decode（TP） | **动态 KV 分档** | step=1；KV 容量 256~4608 五档（双芯下小档更快） |

> **分档现状**：Vision 与 Prefill 为**档位化动态 shape**（`ge.dynamicDims`，非任意动态）；
> 1p Decode 为**固定 4608 单图**（权重带宽 bound，容量几乎不影响单步时延）；
> TP Decode 保留动态 KV 五档（双芯下小档有明显收益）。超出最大档需重新导出。

### 6.2 文本 + 图像混合输入

- 文本 token 与图像占位 token 在**同一条序列**中，Prefill 一次前向处理整条序列；总长度 =
  文本 token 数 + 图像 token 数（含模板 token）。
- 图像占位 token 数必须与 `image_embeds` 行数一致（16/64/256 分别对应 128/256/512 图像尺寸）。
- 位置编码为 4D mRoPE（`position_ids` 形状 `[4, 1, seq_len]`），图像 token 使用对应 grid 的
  t/h/w 位置。
- 仅支持单图；多图需要 Vision、processor 与导出脚本额外适配，当前未验证。

### 6.3 1p 图像 Prefill 的动态分档与补档

- 图像 embedding 合并在 Host 完成（Prefill 输入为 `inputs_embeds`），图内没有 image-token
  分支，因此可以编译五档动态 seq。
- 文本长度可以在不超过最大档的范围内变化；**推理脚本会自动补齐**到不小于实际总长的最小档
  （256/512/1024/2048/4096）。填充行 `attention_mask=0`、position 0，首 token 取
  `logits[real_len-1]`。填充 id 固定为 220（GDN 不消费 attention_mask，填充行会进入
  conv/recurrent state，不同档位的 state 略有差异，但 logits/argmax/token 一致）。
- 超出最大档的长度会直接报错，需要换更大的导出规格。
- TP 的 Prefill 为动态 seq 图，推理脚本按 256/512/1024/2048/4096 选档并补齐。

### 6.4 无图部署

- 使用 `--no-vision`（导出）/ `--no-image`（推理）时不导出、不加载 Vision。
- 默认 Prefill 图只接受 `inputs_embeds`，无图时 Host 只做 token embedding、不做图像 scatter，
  因此**与有图场景共用同一张图与同一份 `config_prefill.ini`**。

### 6.5 其他

1. Vision 不参与 TP 切分，TP 时仅在 rank0 执行一次，image embeds 通过 Host 分发给两个 rank。
2. TP 固定 batch=1；Decode 为单步图，按 KV 档位（256/512/1024/2048/4608）resize，
   prompt + 生成长度不得超过最大档。
3. 图像尺寸支持 128/256/512；1024 分辨率未验证。
4. 1p 与 TP 的 Prefill 均启用 `InnerBatchMatMul`（`in_proj_a/b`，N=32，保留内置）；
   TP 包含 k/v（每 rank N=512）。

## 7. 参考

- [MindSpore Lite 文档](https://www.mindspore.cn/lite)
- [Qwen3.5-4B 官方文档](https://huggingface.co/Qwen/Qwen3.5-4B)
- [ONNX Runtime 文档](https://onnxruntime.ai/docs/)
