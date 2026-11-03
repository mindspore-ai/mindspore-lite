# EmbeddingGemma-2 ONNX 模型导出与 MindSpore Lite 推理部署教程

本教程介绍如何将 EmbeddingGemma-2 导出为 ONNX，使用 ONNX Runtime 验证推理结果，并将 ONNX 转换为
MindSpore Lite MindIR 后在 Atlas 800I A2 上推理与测速。

EmbeddingGemma-2 是一个多模态 embedding 模型（270M 文本 / 170M 视觉 / 300M 音频），输出 768 维向量，
支持 Matryoshka 截断（768/512/256/128）。文本、图像与音频共享同一个 768 维向量空间，可用于检索、
聚类、分类与跨模态匹配。本教程覆盖**文本**、**图像**与**音频（文本 + 10 秒音频早融合）**三条链路，
三者可以任意组合。

模型流水线（与官方 SentenceTransformers 配置一致）：

1. 任务 prompt（如 `task: search result | query:`）拼接在文本前面；
2. processor 分词，并把 `<|image|>` / `<|audio|>` 占位符展开：每张图 N 个图像 soft token，
   每段 10 秒音频 250 个音频 soft token（`boa` + 250 × `<|audio|>` + `eoa`）；
3. 视觉塔把图片编码为 280 行 soft token（不足 280 的行为 padding，仅前 N 行有效）；
   音频塔把 `[1,999,128]` mel 特征编码为 250 行 soft token；
4. 文本塔把图像/音频 soft token 注入占位符位置，跑双向 Gemma 文本主干，按 attention mask 做 mean pooling；
5. 在宿主侧做 L2 归一化（不放进计算图）。

除了 fp32，导出脚本还支持 `--dtype bf16`：权重减半、MindIR 变成单文件，并在 Ascend 上以 bf16 计算
（视觉塔提速约 30%，精度损失约 1e-3，详见第 4、5 节）。

由于视觉塔、音频塔与文本塔的输入输出形态差异较大，这里拆成三个模型：

| 模型 | 输入 | 输出 |
| --- | --- | --- |
| `vision.onnx` | `pixel_values [1,2520,768]`、`image_position_ids [1,2520,2]` | `image_embeds [1,280,512]` |
| `audio.onnx` | `input_features [1,999,128]`、`input_features_mask [1,999]` | `audio_embeds [1,250,512]` |
| `text.onnx` | `input_ids [1,512]`、`attention_mask [1,512]`、`image_embeds [280,512]`、`audio_embeds [250,512]` | `embeddings [1,768]` |

如果 ASR 场景的文本请求固定，还可以用 `--fuse-asr` 把文本与音频塔融合成单个模型
`asr.onnx`：`input_features [1,999,128]` + `input_features_mask [1,999]` → `embeddings [1,768]`，
详见第 6 节。

---

## 1. 环境准备

### 依赖版本

| 软件包 | 版本 |
| --- | --- |
| Python | 3.11.15 |
| torch | 2.8.0 |
| torch_npu | 2.8.0 |
| transformers | 5.21.0 |
| sentence-transformers | 6.2.0 |
| onnx | 1.21.0 |
| onnxruntime | 1.24.4 |
| numpy | 1.26.4 |
| CANN | 9.1.0 |
| mindspore-lite | 2.11.0 |
| Pillow / soundfile / ml_dtypes | 随依赖安装（`ml_dtypes` 仅 bf16 推理需要） |

`numpy` 固定为 1.26.4，与仓库内多数示例保持一致；本示例只使用 numpy 1.x/2.x 通用 API，
1.26.4 已满足 mindspore-lite、onnx、onnxruntime 和 ml_dtypes 的依赖要求。

```bash
pip install torch==2.8.0 torch_npu==2.8.0 transformers==5.21.0 sentence-transformers==6.2.0 \
  onnx==1.21.0 onnxruntime==1.24.4 numpy==1.26.4 pillow soundfile ml_dtypes
# mindspore-lite 2.11.0 使用官方发布包的 whl 安装
pip install mindspore_lite-2.11.0-cp311-cp311-linux_aarch64.whl
```

`converter_lite` 位于发布包的 `tools/converter/converter/` 目录，若不在 `PATH` 中，需要同时设置动态库路径：

```bash
export MSPATH=/path/to/mindspore-lite-2.11.0-linux-aarch64
export PATH=$MSPATH/tools/converter/converter:$PATH
export LD_LIBRARY_PATH=$MSPATH/tools/converter/lib:$LD_LIBRARY_PATH
```

### 获取模型权重

```bash
# 从 ModelScope / HuggingFace 下载 google/embeddinggemma-2 到本地目录
modelscope download --model google/embeddinggemma-2 --local_dir /path/to/embeddinggemma-2
```

`MODEL_DIR` 需要包含以下关键文件：

```text
MODEL_DIR/
├── config.json                        # 模型结构（image_token_id=258880, audio_token_id=258881）
├── config_sentence_transformers.json  # 任务 prompt 表（query / Document / ...）
├── processor_config.json              # 图像/音频预处理参数（patch 16，pooling 3x3，40 ms/token）
├── preprocessor_config.json           # 音频 mel 特征参数（16 kHz，128 bins，hop=160）
├── chat_template.jinja                # 官方 prompt 模板，缺失会导致 apply_chat_template 报错
├── tokenizer.json / tokenizer.model
└── model.safetensors
```

### 测试输入

- 图像：任意 PNG/JPG，示例记为 `./test_image.png`。图像会被 `Gemma4ImageProcessor` 按
  `max_soft_tokens=280` 缩放，448x336 的图片有 2394 个有效 patch，得到 266 个有效图像 token，
  其余 14 行为 padding。
- 音频：16 kHz 单声道 WAV，**必须精确 10.000 s（160000 采样点）**，示例为
  `./samples/asr_10s_exact.wav`。9.96 s 只能得到 995 帧，不足 999 帧；推理脚本会按
  `--audio-seconds` 截断/补零到固定窗口。

```python
import numpy as np, soundfile as sf

SR, NUM_SAMPLES = 16000, 160000
audio, sr = sf.read("samples/asr_10s.wav", dtype="float32")
audio = audio[:NUM_SAMPLES] if len(audio) >= NUM_SAMPLES else np.pad(audio, (0, NUM_SAMPLES - len(audio)))
sf.write("samples/asr_10s_exact.wav", audio, SR, subtype="PCM_16")
```

---

## 2. 模型导出 ONNX

### 导出命令

```bash
cd mindspore-lite/examples/base_models/embeddinggemma_2

python export_embeddinggemma_2_onnx.py \
  --model-dir /path/to/embeddinggemma-2 \
  --output-dir ./outputs/onnx \
  --max-length 512 \
  --device cpu
```

bf16 导出（权重与图激活均为 bf16，其余参数不变）：

```bash
python export_embeddinggemma_2_onnx.py \
  --model-dir /path/to/embeddinggemma-2 \
  --output-dir ./outputs_bf16/onnx \
  --max-length 512 \
  --device cpu \
  --dtype bf16
```

ASR 场景还可以把固定的文本请求和音频塔融合成**一个**模型（输入只有音频，输出直接是
`[1,768]` embedding），使用 `--fuse-asr`，只导出 `asr.onnx`，详见第 6 节：

```bash
python export_embeddinggemma_2_onnx.py \
  --model-dir /path/to/embeddinggemma-2 \
  --output-dir ./outputs/onnx \
  --fuse-asr
```

### 参数说明

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--model-dir` | 权重目录 | `google/embeddinggemma-2` |
| `--output-dir` | ONNX 输出目录 | `./outputs` |
| `--max-length` | 文本固定序列长度 | `512` |
| `--device` | 导出设备（cpu/cuda） | `cpu` |
| `--dtype` | 模型权重与图数据类型：`fp32` / `bf16` | `fp32` |
| `--skip-vision` | 不导出视觉塔 | 关闭 |
| `--skip-audio` | 不导出音频塔 | 关闭 |
| `--fuse-asr` | 只导出融合 ASR 单模型（固定文本 + 音频 → `[1,768]`） | 关闭 |
| `--asr-text` | 融合 ASR 模型内置的固定文本请求 | `Transcribe the spoken sentence. <|audio|>` |

### 产出文件

```text
./outputs/onnx/
├── text.onnx      # 5.2 MB（图结构，权重在 text.data）
├── text.data      # 1.1 GB
├── vision.onnx    # 1.0 MB
├── vision.data    # 671 MB
├── audio.onnx     # 3.9 MB
└── audio.data     # 1.2 GB
```

导出日志：

```log
vision soft tokens per image: 280
audio frames: 999, audio soft tokens: 250
loading /path/to/embeddinggemma-2 in float32 for ONNX export
exported text: ./outputs/onnx/text.onnx
exported vision: ./outputs/onnx/vision.onnx
exported audio: ./outputs/onnx/audio.onnx

export completed:
  ./outputs/onnx/text.onnx  (5.2 MB)
  ./outputs/onnx/vision.onnx  (1.0 MB)
  ./outputs/onnx/audio.onnx  (3.9 MB)
```

### 导出注意事项

- 使用**旧版导出器**（`torch.onnx.utils.export`，opset 17，`do_constant_folding=False`，eager attention），
  不使用 dynamo 分支；图里没有自定义算子，ONNX Runtime 可以直接执行。
- 三个模型都是**固定 shape**：文本 `[1,512]`、视觉 `[1,2520,768]`、音频 `[1,999,128]`，与 Ascend 的
  `ascend_oriented` 编译要求一致；长文本在推理侧截断到 512。
- 音频塔导出需要三个临时 patch（脚本内 `_patch_gemma4_for_export` 自动完成）：
  1. 音频塔总会把滑窗 mask 与 padding mask 做 AND，使 `create_bidirectional_mask` 走 `vmap` 分支，
     而 `vmap` 无法被旧导出器跟踪；强制 `use_vmap=False` 走广播分支，mask 结果等价。
  2. `Gemma4AudioAttention._extract_block_context` 使用 `Tensor.unfold`，其 ONNX 导出要求输入 shape
     可在静态推导中确定；改为定长切片 + `torch.stack`，数值完全等价且可跟踪。
  3. 音频塔每层都有一个 depthwise causal `Conv1d`（`groups=1024`、kernel 5），Ascend bf16 图编译器
     会把它编译错（输出与参考几乎无关，余弦 0.005）；导出时把该卷积的激活与权重转成 float32 计算后
     再转回，fp32 导出下这两个 cast 是空操作，数值不受影响。
- 权重以**外部数据**（`.data`）形式落到 ONNX 同目录，`converter_lite` 会自动读取。
  脚本在导出前会删除旧的 `.onnx`/`.data`，避免二次导出时权重被重复写入。
- bf16 导出时旧导出器会把 mask 播撒用的 `Cast` 节点写成 `to=15`（torch 的 `JitScalarType.BFLOAT16`
  编号），而 ONNX 里 `15` 是 `COMPLEX128`，`converter_lite` 会直接报 `unsupported onnx data type: 15`。
  脚本在导出后把这类 `Cast` 的目标类型改写为 `16`（`BFLOAT16`），fp32 图不含此类节点。
- `image_embeds [280,512]` 与 `audio_embeds [250,512]` 都是文本模型的显式输入。纯文本请求传全 0 块：
  Ascend 不支持 size-0 张量，而这些行只会被 `image_token_id` / `audio_token_id` 位置读取，
  纯文本时不会影响结果。
- 视觉塔输出保留 280 行（含 padding 行），音频塔输出 250 行；推理脚本按 prompt 中占位符的个数取前 N 行。
- L2 归一化放在 numpy 侧完成，等价于 SentenceTransformers 的 `2_Normalize` 模块，同时避免在 Ascend
  图上引入额外的 ReduceL2 兼容性问题。

---

## 3. MindSpore Lite 转换（ONNX → MindIR）

### 转换命令

```bash
cd mindspore-lite/examples/base_models/embeddinggemma_2

converter_lite --fmk=ONNX \
  --modelFile=./outputs/onnx/text.onnx \
  --outputFile=./outputs/mindir/text \
  --optimize=ascend_oriented \
  --saveType=MINDIR \
  --configFile=./configs/config.ini

converter_lite --fmk=ONNX \
  --modelFile=./outputs/onnx/vision.onnx \
  --outputFile=./outputs/mindir/vision \
  --optimize=ascend_oriented \
  --saveType=MINDIR \
  --configFile=./configs/config.ini

converter_lite --fmk=ONNX \
  --modelFile=./outputs/onnx/audio.onnx \
  --outputFile=./outputs/mindir/audio \
  --optimize=ascend_oriented \
  --saveType=MINDIR \
  --configFile=./configs/config.ini
```

### 参数说明

| 参数 | 说明 |
| --- | --- |
| `--modelFile` | 输入 ONNX（同目录的 `.data` 会被自动加载） |
| `--outputFile` | 输出前缀 |
| `--optimize=ascend_oriented` | Ascend 定向优化，输入 shape 必须固定 |
| `--saveType=MINDIR` | 输出 MindIR |
| `--configFile` | 精度/编译配置，见下 |

### 配置文件

`configs/config.ini`（省略注释）：

```ini
[acl_init_options]
ge.exec.precision_mode=must_keep_origin_dtype
```

说明：Ascend 图编译器默认按 `enforce_fp16` 执行 fp32 算子，转换后数值误差会明显放大。改成
`must_keep_origin_dtype` 保留原始 fp32 后，文本塔与视觉塔的 ONNX vs MindIR 最大误差为 1e-7 / 6e-5，
输出与 `[ascend_context] precision_mode="enforce_origin"` 逐元素一致。
注意 `[acl_init_options]` 下的 `force_fp32` 在 MindSpore Lite 2.11 自带的 converter 中实测**不生效**，
请使用 `must_keep_origin_dtype`。

### 产出说明

```text
./outputs/mindir/
├── text_graph.mindir   # 文本模型图结构（模型 >2 GB 时拆分为 graph + variables）
├── text_variables/
│   └── data_0
├── vision.mindir       # 视觉模型（单文件）
├── audio_graph.mindir  # 音频模型图结构
└── audio_variables/
    └── data_0
```

> 文本模型 fp32 权重约 1.1 GB，音频模型 fp32 权重约 1.2 GB，加上图结构超过 2 GB，转换器会分别输出
> `*_graph.mindir` + `*_variables/`；推理时加载 `*_graph.mindir` 即可，`*_variables/` 必须与其保持同级目录。

bf16 模型的转换方式完全相同（`--modelFile` 指向 bf16 ONNX），体积减半后都低于 2 GB，因此都是单文件：

```text
./outputs_bf16/mindir/
├── text.mindir    # 554 MB（fp32 为 1.1 GB）
├── vision.mindir  # 343 MB（fp32 为 677 MB）
└── audio.mindir   # 626 MB（fp32 为 1.2 GB）
```

MindIR 的输入/输出 dtype 与 ONNX 一致：浮点张量全部是 `BFLOAT16`，`image_position_ids` /
`input_features_mask` 等整型输入按 Ascend 惯例声明为 `INT32`。

转换日志：

```log
CONVERT RESULT SUCCESS:0
```

音频模型转换时会出现 `node infer shape failed`、`LayerNorm has no attr stride`、常量折叠等 warning，
属于转换器的 shape 推导能力限制，最终产物正常，推理精度见第 4 节。

---

## 4. MindSpore Lite 推理

### 文本场景

```bash
python infer_embeddinggemma_2_mslite.py \
  --text-model ./outputs/mindir/text_graph.mindir \
  --vision-model ./outputs/mindir/vision.mindir \
  --audio-model ./outputs/mindir/audio_graph.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --device ascend --device-id 0
```

### 图文场景

```bash
python infer_embeddinggemma_2_mslite.py \
  --text-model ./outputs/mindir/text_graph.mindir \
  --vision-model ./outputs/mindir/vision.mindir \
  --audio-model ./outputs/mindir/audio_graph.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --image ./test_image.png \
  --device ascend --device-id 0
```

### 文本 + 10 秒音频场景

```bash
python infer_embeddinggemma_2_mslite.py \
  --text-model ./outputs/mindir/text_graph.mindir \
  --vision-model ./outputs/mindir/vision.mindir \
  --audio-model ./outputs/mindir/audio_graph.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --texts "Transcribe the spoken sentence. <|audio|>" \
  --documents "The northern lights are caused by charged particles from the sun." "A recipe for chocolate cake." \
  --audio ./samples/asr_10s_exact.wav \
  --raw-prompt "" \
  --audio-seconds 10.0 \
  --device ascend --device-id 0
```

### 参数说明

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--text-model` | 文本 MindIR（大模型为 `*_graph.mindir`） | 三图模式必填 |
| `--vision-model` | 视觉 MindIR | 三图模式必填 |
| `--audio-model` | 音频 MindIR（大模型为 `*_graph.mindir`） | 三图模式必填 |
| `--asr-model` | 融合 ASR MindIR；设置后只使用 `--audio`，不能再传三个单塔模型 | 无 |
| `--model-dir` | 权重目录（tokenizer/processor/prompt 表） | 必填 |
| `--texts` / `--documents` | query / 文档列表（`--asr-model` 模式下忽略） | 见脚本默认值 |
| `--image` | 可选图片路径或 URL | 无 |
| `--audio` | 可选 16 kHz WAV 路径或 URL | 无 |
| `--audio-seconds` | 音频固定窗口（`--asr-model` 模式下必须为 `10.0`） | `10.0` |
| `--device` | 推理设备 | `ascend` |
| `--device-id` | Ascend 设备 ID | `0` |

脚本不使用 torch：预处理只用 numpy/PIL/soundfile 与 HuggingFace 的 tokenizer/processor，输入按 MindIR
声明的 dtype 自动对齐（例如 Ascend 上 `image_position_ids`、`input_features_mask` 被声明为 int32）。

### 执行日志（纯文本）

```log
loading model from ./outputs/mindir/text_graph.mindir...
  inputs: input_ids(1, 512), attention_mask(1, 512), image_embeds(280, 512), audio_embeds(250, 512)
loading model from ./outputs/mindir/vision.mindir...
  inputs: pixel_values(1, 2520, 768), image_position_ids(1, 2520, 2)
loading model from ./outputs/mindir/audio_graph.mindir...
  inputs: input_features(1, 999, 128), input_features_mask(1, 999)
text seq_len=512, image_tokens=280, audio_tokens=250, audio_frames=999
============================================================
query embeddings:    (2, 768)
document embeddings: (3, 768)
============================================================

Query: What is the capital of China?
  [0.8776] The capital of China is Beijing.
  [0.6218] The Eiffel Tower is located in Paris, France.
  [0.5742] Gravity is a fundamental force of nature.

Query: Explain gravity
  [0.8253] Gravity is a fundamental force of nature.
  [0.5685] The Eiffel Tower is located in Paris, France.
  [0.5683] The capital of China is Beijing.

--- Performance ---
  Text inference:   16.44 ms (per call)
  Total:            112.54 ms
```

### 执行日志（图像 + 文本）

```log
query embeddings:    (2, 768)
document embeddings: (3, 768)
image embedding:     (768,) (266 soft tokens)

Query: What is the capital of China?
  [0.8160] The capital of China is Beijing.
  [0.6555] The Eiffel Tower is located in Paris, France.
  [0.6081] Gravity is a fundamental force of nature.

Query: Explain gravity
  [0.7521] Gravity is a fundamental force of nature.
  [0.5926] The Eiffel Tower is located in Paris, France.
  [0.5869] The capital of China is Beijing.

Multimodal-to-document similarity (cosine):
  [0.6042] The capital of China is Beijing.
  [0.5956] Gravity is a fundamental force of nature.
  [0.5903] The Eiffel Tower is located in Paris, France.

--- Performance ---
  Vision inference: 109.71 ms
  Text inference:   16.12 ms (per call)
  Total:            467.63 ms
```

### 执行日志（文本 + 10 秒音频）

```log
query embeddings:    (1, 768)
document embeddings: (2, 768)
audio embedding:     (768,) (250 soft tokens)

Query: Transcribe the spoken sentence. <|audio|>
  [0.8378] The northern lights are caused by charged particles from the sun.
  [0.5130] A recipe for chocolate cake.

Multimodal-to-document similarity (cosine):
  [0.8291] The northern lights are caused by charged particles from the sun.
  [0.5100] A recipe for chocolate cake.

--- Performance ---
  Audio inference:  12.01 ms
  Text inference:   16.26 ms (per call)
  Total:            128.67 ms
```

与 `test_case.md`（`EG2-NPU-MM-001`）逐项对齐：音频精确 10.000 s（160000 点）→ `input_features [1,999,128]`、
`input_features_mask [1,999]` 且有效帧 999 → 音频塔输出 **250** 个 soft token；文本 `Transcribe the spoken
sentence. <|audio|>` 展开后有效 token 数为 **261**（BOS + 8 个文本 token + `<audio>` + 250×`<|audio|>` +
`<audio|>` + EOS）。MindIR 文本图固定 512，其余位置由 attention mask 排除，不参与 mean pooling。

dtype 上，fp32 MindIR 的 `input_features` 是 `FLOAT32`，与 test_case 一致；`input_features_mask` 在图上声明为
`INT32`（图内部转 bool，语义等价）。bf16 MindIR 的 `input_features` 声明为 `BFLOAT16`，mel 在图入口被量化，
这是 bf16 部署变体与 test_case 的唯一差异，量化误差见下一节（最终 embedding ~1e-3）。

> `<|audio|>` 需要显式写在 `--texts` 中。若省略，脚本会在文本末尾直接拼接占位符，少一个空格 token（260），
> 与 test_case 的 261 不一致。

### bf16 MindIR 推理

推理脚本与 fp32 完全一致，只把三个 `--*-model` 指向 bf16 MindIR；输入按 MindIR 声明的 dtype 自动转成
bf16（`ml_dtypes.bfloat16`；脚本需要安装 `ml_dtypes`，`pip install ml_dtypes`）：

```bash
python infer_embeddinggemma_2_mslite.py \
  --text-model ./outputs_bf16/mindir/text.mindir \
  --vision-model ./outputs_bf16/mindir/vision.mindir \
  --audio-model ./outputs_bf16/mindir/audio.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --texts "Transcribe the spoken sentence. <|audio|>" \
  --documents "The northern lights are caused by charged particles from the sun." "A recipe for chocolate cake." \
  --audio ./samples/asr_10s_exact.wav \
  --raw-prompt "" \
  --device ascend --device-id 0
```

执行日志（文本 + 10 秒音频）：

```log
loading model from ./outputs_bf16/mindir/text.mindir...
  inputs: input_ids(1, 512), attention_mask(1, 512), image_embeds(280, 512), audio_embeds(250, 512)
loading model from ./outputs_bf16/mindir/vision.mindir...
  inputs: pixel_values(1, 2520, 768), image_position_ids(1, 2520, 2)
loading model from ./outputs_bf16/mindir/audio.mindir...
  inputs: input_features(1, 999, 128), input_features_mask(1, 999)
text seq_len=512, image_tokens=280, audio_tokens=250, audio_frames=999
============================================================
query embeddings:    (1, 768)
document embeddings: (2, 768)
audio embedding:     (768,) (250 soft tokens)
============================================================

Query: Transcribe the spoken sentence. <|audio|>
  [0.8377] The northern lights are caused by charged particles from the sun.
  [0.5136] A recipe for chocolate cake.

Multimodal-to-document similarity (cosine):
  [0.8296] The northern lights are caused by charged particles from the sun.
  [0.5098] A recipe for chocolate cake.

--- Performance ---
  Audio inference:  12.96 ms
  Text inference:   17.52 ms (per call)
  Total:            145.19 ms
```

三个场景的相似度分数与 fp32 基本一致，差异都在 `1e-3` 以内：纯文本 `0.8776/0.8253 → 0.8768/0.8263`，
图像 `0.7393/0.6767 → 0.7392/0.6769`，音频 `0.8378/0.8291 → 0.8377/0.8296`。也就是说 bf16 在相似度层面
不改变任何排序与阈值判断，量化误差只体现在最终 embedding 的 `max_abs`（见下一节）。

---

## 5. 性能数据

测试环境：Atlas 800I A2（32 GB HBM），CANN 9.1.0，MindSpore Lite 2.11.0，
`ge.exec.precision_mode=must_keep_origin_dtype`；所有 fp32/bf16 MindIR 均用 CANN 9.1.0 重新转换后测得。
三个塔分别独立测量，均为 3 次预热后 20 次测量取中位数：

| 模型 | fp32 (ms) | bf16 (ms) | 变化 |
| --- | ---: | ---: | ---: |
| 音频塔（999 帧 mel，250 soft token） | 11.31 | 12.18 | +8% |
| 文本塔（seq_len=512） | 16.27 | 17.10 | +5% |
| Vision 塔（2520 patch，280 soft token） | 108.96 | 76.42 | **-30%** |

结论：bf16 的收益集中在**计算密集**的视觉塔（-30%）和**模型体积**（-48%，且全部变成单文件）；
文本塔和音频塔在 batch=1 下由算子启动与访存开销主导，bf16 图多出的 bf16↔fp32 `Cast`（文本 430→620、
音频 1143→1301 个）反而带来 5%–8% 的额外耗时。若端到端吞吐允许，文本/音频场景用 fp32、
图像场景用 bf16 会更划算。

说明：

- 上表所有模型均为**固定 shape**，不是动态 shape：文本固定 `seq_len=512`、视觉固定 2520 个 patch、
  音频固定 999 帧 mel。`config.ini` 只配置 `ge.exec.precision_mode`，没有 `input_shape` /
  `dynamic_dims` 等动态分档；输入 shape 变化需要重新导出 ONNX 并转换 MindIR。
- fp32 与 bf16 由导出参数 `--dtype` 决定，分别生成两套 ONNX/MindIR，不是运行时切换。bf16 的价值在
  视觉塔速度和模型体积，文本/音频则用 fp32 更快；脚本支持按塔混用，推荐视觉塔用 bf16、文本/音频用
  fp32。如果只保留一套，建议保留 fp32 作为默认，bf16 作为视觉塔的可选产物。
- 文本模型固定 512 长度，短文本同样按 512 计算，吞吐不随文本长度变化；如需更低延迟可按实际业务
  长度导出更小的 `--max-length`。
- 图像 padding 到 2520 patch、音频 padding 到 999 帧都是固定计算，输入大小只影响有效 soft token 数，
  不影响耗时。
- ONNX Runtime 在 CPU 上运行（约 1–3 s/条文本），仅作精度基线，不作为性能参考。
- 融合 ASR 单模型的性能（fp32 推理 26.87 ms、端到端 45.22 ms；bf16 28.90 ms / 46.10 ms）见第 6 节，
  它只调用一次 `predict`，因此比上表的「音频塔 + 文本塔」略快。

---

## 6. 融合 ASR 单模型（音频 → embedding）

ASR 场景的文本请求是**固定**的（`Transcribe the spoken sentence. <|audio|>`，261 个有效 token，
其中 250 个音频占位符），因此不必每次推理都跑一遍文本 tokenize + embedding 拼接。`--fuse-asr`
把固定文本、音频塔、soft token 注入、文本主干、mean pooling 和 L2 归一化打包进**一个**模型，
部署侧只需要音频的 mel 特征：

```text
input_features [1,999,128] + input_features_mask [1,999]  ->  embeddings [1,768]
```

相比两模型（音频塔 + 文本塔）流水线，融合模型少一次 `predict` 调用、少一次 250×512 的 soft token
从设备拷回再拷入，并且不需要在 host 侧做 tokenize 和 embedding 拼接。

### 模型接口

| 名称 | 方向 | shape | fp32 dtype | bf16 dtype | 说明 |
| --- | --- | --- | --- | --- | --- |
| `input_features` | 输入 | `[1,999,128]` | `FLOAT32` | `BFLOAT16` | 10.000 s 音频的 128 维 mel 特征，999 帧 |
| `input_features_mask` | 输入 | `[1,999]` | `INT64`（ONNX）/ `INT32`（MindIR） | 同左 | 有效帧 mask，全 1 时表示音频未被 padding |
| `embeddings` | 输出 | `[1,768]` | `FLOAT32` | `FLOAT32` | 已做 mean pooling 与 L2 归一化，`norm = 1.0` |

固定文本在**导出时**确定：如需更换 prompt（例如换语言或换任务描述），要重新执行
`--fuse-asr` 导出并重新转换。音频长度同样固定为 10.000 s（999 帧），更短的在推理侧补零、
更长的截断，并按补零后的 `input_features_mask` 计算。

### 导出与转换

```bash
cd mindspore-lite/examples/base_models/embeddinggemma_2

# fp32 融合模型（--asr-text 可省略，默认即 ASR 请求）
python export_embeddinggemma_2_onnx.py \
  --model-dir /path/to/embeddinggemma-2 \
  --output-dir ./outputs/onnx \
  --fuse-asr

# bf16 融合模型
python export_embeddinggemma_2_onnx.py \
  --model-dir /path/to/embeddinggemma-2 \
  --output-dir ./outputs_bf16/onnx \
  --dtype bf16 \
  --fuse-asr

# ONNX -> MindIR（与两模型版本使用同一份 config.ini）
converter_lite --fmk=ONNX \
  --modelFile=./outputs/onnx/asr.onnx \
  --outputFile=./outputs/mindir/asr \
  --optimize=ascend_oriented \
  --saveType=MINDIR \
  --configFile=./configs/config.ini
```

导出日志：

```log
vision soft tokens per image: 280
audio frames: 999, audio soft tokens: 250
fused ASR request: 261 valid tokens, 250 audio placeholders
exported asr: ./outputs/onnx/asr.onnx

export completed:
  ./outputs/onnx/asr.onnx  (8.8 MB)
```

产出文件：

```text
./outputs/onnx/
├── asr.onnx      # 8.8 MB（图结构）
└── asr.data      # 1.7 GB

./outputs/mindir/
├── asr_graph.mindir   # 图结构
└── asr_variables/
    └── data_0         # 1.7 GB
```

bf16 版本体积约减半，且转换后是单文件：`outputs_bf16/onnx/asr.onnx`（8.6 MB）+
`asr.data`（845 MB），`outputs_bf16/mindir/asr.mindir`（871 MB）。

> **2 GB 限制**：Ascend 的 OM 构建受 protobuf 限制，超过 2 GB 会报
> `ge.proto.ModelDef exceeded maximum protobuf size of 2GB`。最初的融合实现直接调用
> `language_model(input_ids=...)`，会把 262144×512 的词表 `embed_tokens` 一起导出，fp32 达 2.33 GB。
> 现在的 wrapper 在 `__init__` 里就为固定请求算好 `inputs_embeds`，forward 不再引用
> `embed_tokens`；旧版导出器会裁掉未使用的参数，fp32 降到 1.7 GB，转换即可通过。
> 在 bf16 下模型本来就小于 2 GB，因此没有这个限制。

### 推理

```bash
python infer_embeddinggemma_2_asr_mslite.py \
  --model ./outputs/mindir/asr_graph.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --audio ./samples/asr_10s_exact.wav
```

融合模型也可以复用三图脚本，通过 `--asr-model` 切换到 ASR 模式（此时不需要
`--text-model/--vision-model/--audio-model`，只使用 `--audio`）：

```bash
python infer_embeddinggemma_2_mslite.py \
  --asr-model ./outputs/mindir/asr_graph.mindir \
  --model-dir /path/to/embeddinggemma-2 \
  --audio ./samples/asr_10s_exact.wav
```

fp32 执行日志：

```log
loading model from ./outputs/mindir/asr_graph.mindir...
  inputs: input_features(1, 999, 128), input_features_mask(1, 999)
============================================================
input features:  (1, 999, 128) (999 valid frames)
embedding:       (768,)
embedding norm:  1.000000
embedding[:4]:   [-0.02824  -0.017158  0.03666  -0.00925 ]
============================================================
--- Performance ---
  Preprocess:       43.01 ms
  Model inference:  27.38 ms
  Total:            70.38 ms
```

bf16 执行日志（`--model ./outputs_bf16/mindir/asr.mindir`）：

```log
loading model from ./outputs_bf16/mindir/asr.mindir...
  inputs: input_features(1, 999, 128), input_features_mask(1, 999)
============================================================
input features:  (1, 999, 128) (999 valid frames)
embedding:       (768,)
embedding norm:  1.000000
embedding[:4]:   [-0.028664 -0.01736   0.036536 -0.008831]
============================================================
--- Performance ---
  Preprocess:       52.76 ms
  Model inference:  29.84 ms
  Total:            82.61 ms
```

上面的日志是首次运行（含 processor 初始化），稳态数据见下面的性能表。

### 精度对齐

融合模型与两模型流水线的结果一致（同一音频、同一固定文本）：

| 对比 | max_abs | cosine |
| --- | --- | --- |
| Torch fp32 vs 融合 ONNX fp32 | 2.830e-05 | 1.000000 |
| Torch fp32 vs 融合 MindIR fp32 | 2.243e-06 | 1.000000 |
| 融合 ONNX fp32 vs 融合 MindIR fp32 | 3.041e-05 | 1.000000 |
| Torch bf16 vs 融合 MindIR bf16 | 2.194e-03 | 0.999964 |
| Torch fp32 vs 融合 MindIR bf16 | 1.388e-03 | 0.999978 |

fp32 MindIR 的 2.243e-06 与两模型流水线的 2.254e-06 基本一致，说明融合本身没有引入额外误差。
bf16 的误差来自权重量化：Torch 内 bf16 与 fp32 之间的基线误差就有 9.263e-04。

### 性能

单条 ASR 请求（10.000 s），20 次测量取中位数，3 次预热：

| 模型 | 预处理 | 模型推理 | 端到端 |
| --- | --- | --- | --- |
| 两模型流水线 fp32（音频塔 + 文本塔） | — | 27.57 ms | 47.1 ms |
| **融合模型 fp32** | 18.16 ms | **26.87 ms** | **45.22 ms** |
| 两模型流水线 bf16 | — | 29.29 ms | 47.4 ms |
| **融合模型 bf16** | 16.51 ms | **28.90 ms** | **46.10 ms** |

融合后模型推理略快于两模型之和（fp32 27.57 → 26.87 ms，bf16 29.29 → 28.90 ms），
主要节省在少一次调用与 host/device 之间的 soft token 搬运。两模型流水线为同一环境下的对照测量；
processor 预处理实测有 16–20 ms 的波动，因此端到端差值只作参考，模型推理一项是可比的。
表中的端到端**只包含一条 ASR 请求**，不含 query/doc 检索调用。

---

## 7. 参考资源

- 上游模型仓库：<https://www.modelscope.cn/models/google/embeddinggemma-2>
- MindSpore Lite 文档：<https://www.mindspore.cn/lite/docs/zh-CN/master/index.html>
- ONNX Runtime 文档：<https://onnxruntime.ai/docs/>

---

## 8. 许可证

- 本目录脚本遵循 MindSpore Lite 仓库许可证要求。
- 上游模型与代码许可证以其仓库为准。
