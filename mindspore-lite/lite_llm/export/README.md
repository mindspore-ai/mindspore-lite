# lite_llm 导出工具（export/）

一键把 Qwen2.5-0.5B / dense Qwen3 / MiniCPM-2B / Qwen3-VL-Embedding-2B 的
HF / GGUF 模型导出为单文件 `.msl`
（容器：资源表 + 数据区，manifest.json 作为包内资源，无外部文件）。打包由内置的
`msl_pack.py`（Python）完成，不依赖外部 C++ 工具。设计见
`../DESIGN.md` 与本文档。

## 目录结构

```text

export/
├── mslite_llm_export.py      # 唯一对外入口（唯一带 CLI 的导出脚本）
├── models/
│   ├── _base/                # 跨模型公共 NNRT wrapper 基类
│   │   └── nnrt_decoder_wrapper.py  # NnrtDecoderWrapper（forward 循环）+ NnrtOpSet（算子集策略）
│   ├── qwen2_5/              # 模型专属（纯内部 API，无 CLI）
│   │   ├── qwen2_5_wrapper.py     # Qwen2NnrtWrapper（继承基类，无 per-head norm）
│   │   ├── qwen2_5_exporter.py    # Qwen2Onnx 类 + export_qwen2_5 编排
│   │   └── qwen2_5_gguf_loader.py # GGUF Q4_0 / Q3_0 权重注入
│   ├── qwen3/                # Dense Qwen3（MiniMind-3 / Qwen3-4B），结构同 qwen2_5/
│   │   ├── qwen3_wrapper.py      # Qwen3NnrtWrapper（per-head q_norm/k_norm）
│   │   ├── qwen3_exporter.py     # Qwen3Onnx 类 + export_qwen3 编排
│   │   └── qwen3_gguf_loader.py  # MiniMind-3 GGUF Q4_0 权重注入
│   ├── qwen3_4b_dflash/      # Qwen3-4B DFlash
│   │   ├── merge_dflash_target_inject.py  # 合并 target 与 inject ONNX
│   │   ├── dflash_norm.py                 # encoder RMSNorm 转换
│   │   ├── dflash_manifest.py             # 生成双图 manifest
│   │   └── package_dflash_v2.py           # 打包已编译的 target+inject 和 predict
│   ├── minicpm/              # MiniCPM-2B（LLaMA 派生, scale_emb=12），结构同 qwen2_5/
│   │   ├── minicpm_wrapper.py    # MiniCpmNnrtWrapper（scale_emb 输入缩放）
│   │   ├── minicpm_exporter.py   # MiniCpmOnnx 类 + export_minicpm 编排
│   │   └── minicpm_gguf_loader.py  # GGUF Q4_0 权重注入（llama.cpp 标准命名，复用族内 map）
│   └── qwen3_vl_embedding/   # Qwen3-VL-Embedding-2B（文本 + 视觉双图）
│       ├── qwen3_vl_embedding_wrapper.py   # 文本图 NNRT wrapper
│       ├── qwen3_vl_vision_wrapper.py      # 视觉塔 NNRT wrapper
│       ├── qwen3_vl_embedding_exporter.py  # 双图导出编排
│       ├── qwen3_vl_embedding_gguf_loader.py # GGUF（LLM + mmproj）权重注入
│       ├── export_helpers.py               # 导出辅助
│       └── config.py                       # 模型配置
├── lora/                       # LoRA 布局 / 打包 / 图改写（三阶段导出的共享契约）
│   ├── lora_layout.py          # lora_meta.json 契约：字段、JCS 规范化、32B 对齐、rank / group 常量
│   ├── lora_pack.py            # GGUF → lora_weights.bin + lora_meta.json（含参考布局逐字节比对）
│   └── apply_lora.py           # 在量化 MatMul 上插入 MsLoraA / MsLoraB 与 lora_weights 图输入
└── utils/                    # 跨模型通用（均为内部 API，无 CLI）
    ├── onnx_postprocess.py   # MsAddRmsNorm 融合 / NNRT 契约校验 / 共享 initializer 复制
    ├── gguf_mapping.py       # Q4_0 g32 重排等模型无关 GGUF 张量映射
    ├── export_quant.py       # 量化导出：配置类 + 位打包内核 + 图变换
    ├── quantization.py       # 量化类型与预设注册表：QuantType / QuantPreset（q4_0 / q3_0 / s16s4）
    ├── export_tokenizer.py   # tokenizer → vocab.bin + policy（含 chat template IR 编译器）
    ├── omc_compiler.py       # DDK omg → .omc
    └── msl_pack.py           # .msl 单文件容器 pack/unpack + 资源组装（内置工具）
```

`export/` 的一键导出接口为 `mslite_llm_export.py`，只负责模型 -> `.omc` / `.msl`，
可以消费 GGUF，但不生产 GGUF。HF -> GGUF 由同级 `../quant/gguf_quant.py` 独立处理。
`models/`、`utils/` 下其余模块均为内部 API
（不承诺兼容，签名见各模块 docstring）。新增模型时在
`models/<model>/` 下建目录（文件以 `<model>_` 前缀命名），复用 `utils/` 通用件。

## 环境

```bash

pip install -r ../requirements.txt
# transformers >= 4.57：GGUF 骨架/tokenizer 加载依赖 4.57 的 gguf_file= 支持。
# forward 逻辑在独立 NNRT wrapper（models/_base + 子类）中，仅触碰稳定公开
# transformers API，不再 monkey-patch transformers 内部，故无 4.57.x 单 minor 锁定。

```text

omg 编译需要 Huawei DDK（AscendC）环境，且 DDK 里必须已注册 Ms\* 自定义算子，
见下方「附录 A：DDK 自定义算子安装」。

## 已支持模型与加载约束

| 模型 | model_type | 加载方式 |
|---|---|---|
| Qwen2.5-0.5B | `qwen2` | HF 目录 / GGUF（内置实现） |
| MiniMind-3（Qwen3 dense） | `qwen3` | HF 目录 / GGUF（内置实现） |
| Qwen3-0.6B / Qwen3-4B | `qwen3` | HF 目录 / GGUF（内置实现） |
| MiniCPM-2B | `minicpm` | HF 目录 / GGUF，均需 `trust_remote_code=True`（模型仓库自带 modeling） |
| Qwen3-VL-Embedding-2B | `qwen3_vl` | HF 目录（生产口径）/ GGUF（LLM+mmproj 双文件，`--mmproj` 或同目录 `mmproj*.gguf` 自动发现；**无官方源**——官方仅发布 Instruct 变体 GGUF，embedding 只有第三方 llama.cpp 转换包，端到端未实测） |

注意：transformers 已移除内置 `minicpm`（4.57 与 5.x 均无），MiniCPM 的 HF/GGUF
加载都依赖模型仓库自带的 `modeling_minicpm.py`（仅 4.5x 系列验证过）；导出侧
wrapper（`models/minicpm/`）本身不依赖该 custom code，仅加载层受影响。

## 一键导出（issue #416）

`mslite_llm_export.py` 是唯一入口，自动编排骨架导出 → GGUF 权重注入（GGUF 路径）→
omg 编译 → tokenizer 导出 → msl_pack 打包，直接产出单文件 `.msl`：

```bash

# GGUF Q4_0（可跑 NPU，<200MB）
python mslite_llm_export.py --target kirin9020 \
    --model ./Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf \
    --output ./Qwen2.5-0.5B-Instruct-Q4-0.msl

# HF 原始权重，导出为 Q4_0（`--quant-type q4_0`，旧名 W4A16 Group32）
python mslite_llm_export.py --target kirin9020 \
    --model ./Qwen2.5-0.5B-Instruct \
    --quant-type q4_0 \
    --output ./Qwen2.5-0.5B-Instruct-Q4-0.msl

# Qwen3-VL-Embedding-2B 多模态（HF原始权重，导出为 Q4_0）
python mslite_llm_export.py --target kirin9030 \
    --model ./Qwen3-VL-Embedding-2B \
    --output ./Qwen3-VL-Embedding-2B.msl \
    --vision-image-size 448x448 \
    --quant-type q4_0

# 注意：Qwen 官方未发布 Embedding-2B 的 GGUF，故 GGUF 路径未实测。

```

```text
必需：
  --model MODEL     基模输入：GGUF 文件(.gguf) 或 HF 模型目录（与 --lora 二选一）
  --lora FILE       任务权重输入：LoRA GGUF（与 --model 二选一）
  --output OUTPUT   输出文件路径（默认 .msl）
可选（均带默认值）：
  --target TARGET   部署目标芯片（默认 kirin9020），支持 kirin9020 / kirin9030
  --quant-type TYPE 量化方式：q4_0 / q3_0 / s16s4（默认 q4_0，也可写作 --quant_type）
  --max-length N    最大序列长度（默认 1024）
  --chunk-size N    prefill chunk 大小（默认 64）
  --vision-image-size HxW  按“高x宽”解析的固定尺寸，默认 256x256。高和宽均须为 64 的正整数倍，且 H×W ≤ 576×576；支持矩形，如 448x576。
  --mmproj FILE     输入视觉权重 GGUF，仅用于 GGUF 双文件导出。省略时在文本 GGUF 同目录查找 mmproj*.gguf。
  --input-lora-meta FILE   基模编译使用的 LoRA 布局；导出任务权重时用于匹配参考布局
  --output-lora-meta FILE  导出任务权重时同时输出可独立传递的布局
  --keep-artifacts  保留中间产物（ONNX / .omc）供核查
  --backend-sampling 图内 NPU 采样：图追加 13 个 sample_* 输入，唯一输出 token_id（默认关闭，主机侧采样、输出 logits）
  --verbose         详细日志

```

前置：`pip install -r ../requirements.txt`。基模编译必须在安装并启用 DDK 的容器内运行，禁止在宿主机直接执行 omg。
打包由内置 `msl_pack.py` 完成（无外部工具依赖）。中间产物位于输出文件同目录下的
`.msl_export_<随机后缀>/`。默认在导出结束时清理。使用 `--keep-artifacts` 可保留该目录，
日志中的 `Retained export artifacts` 会给出完整路径。

### Qwen2.5 LoRA

先导出任务权重和布局，再用该布局编译基模。LoRA 算子要求 Kirin 9030，
基模量化选择 `q4_0` 或 `q3_0`，并安装包含对应 9030 内核的统一算子包。
Q3_0 的 embedding 和 LM head 仍使用 Q4_0：

```bash
python mslite_llm_export.py --lora ./task_a.gguf \
    --output ./task_a.msl --output-lora-meta ./lora_meta.json
python mslite_llm_export.py --model ./qwen2.5-0.5b-pure-q3_0.gguf \
    --target kirin9030 --quant-type q3_0 --chunk-size 64 --max-length 1024 \
    --input-lora-meta ./lora_meta.json --output ./base.msl
python mslite_llm_export.py --lora ./task_b.gguf \
    --input-lora-meta ./lora_meta.json --output ./task_b.msl
```

布局可以只包含需要适配的投影，例如 q、v。其他投影保持原计算；
布局指定的每个投影必须在基模中唯一匹配。端到端 rank 为 16。

`lora_meta.json` 必须保持导出时的规范化字节，不要格式化、重排或添加尾换行。
非规范化输入在导出前报错，不会自动重写。

阶段②的 `base.msl` 只有在 KV 写了 `lora.present=true` 时才内嵌这份布局快照；
打包前会校验快照存在、非空且 SHA-256 与 `lora_id` 一致，不满足直接报错、不落产物。
未启用 LoRA 的原生导出不携带任何 LoRA 资源，也不会读取 `--input-lora-meta`。
单文件 `.msl` 部署从包内资源读取布局；目录部署未内嵌时才回退读同目录旁挂文件。

任务权重可以不同，但同一基模配套的
任务包必须使用完全相同的布局；偏移、形状或目标投影改变后需要重新编译基模。
适配器包是 `.msl` 容器（版本 1、`model.format_version` 1.0、`package.kind=lora`），
内嵌 `lora_meta.json` 与 `lora_weights.bin` 两个只读资源，不含模型图。
运行时比对基模和适配器包的 `lora_meta.json` 原始字节与 `lora_id`（规范化布局
字节的 SHA-256），并校验权重长度与基模声明一致。
任务权重不生成或校验摘要，加载时不会检测权重内容是否被修改。

运行时先调用 `MSLLMBuildModel` 加载 `base.msl`，再用 `MSLLMSetLora`
绑定任务包，`MSLLMResetLora` 恢复全零 LoRA 输入。
包校验失败时原权重不变；权重写入失败后句柄进入失败态，必须成功执行
`MSLLMResetLora` 清零全部 LoRA 目标后才能继续生成，Reset 失败可重试或销毁句柄。
同一句柄生成、Set 和 Reset 互斥，冲突返回 `kMSLLM_ERROR_BUSY`。
文件无法打开或读取失败返回 `kMSLLM_ERROR_IO`（路径不存在返回
`kMSLLM_ERROR_INVALID_ARGS`），内存不足返回 `kMSLLM_ERROR_OOM`，
绑定到其它基模返回 `kMSLLM_ERROR_MISMATCHED_LORA`，
损坏或格式不符的包返回 `kMSLLM_ERROR_MODEL_LOAD`。

---

## 独立 HF -> 纯量化 GGUF 工具

安装本 wheel 后使用 `mslite-llm-quantize-gguf`，无需 DDK、omg 或构建 HF model。
工具只读取本地 HF 配置、tokenizer 和 safetensors / pytorch_model.bin 权重。

```bash
mslite-llm-quantize-gguf --model ./Qwen3-0.6B \
    --quant-type q4_0 --output ./qwen3-0.6b-pure-q4_0.gguf
mslite-llm-quantize-gguf --model ./Qwen2.5-0.5B-Instruct \
    --quant-type q3_0 --output ./qwen2.5-0.5b-pure-q3_0.gguf
```

工具位于 `lite_llm/quant/`，wheel 把它装成 `mslite_llm_quant` 包（`package-dir` 映射），
该包不依赖 `export`，不包含工作区未跟踪的 `export/quant/` 校准代码。

参数：`--model`（本地 HF 目录）、`--output`（GGUF 路径）、
`--quant-type {q4_0,q3_0}`（默认 q4_0）、`--verbose`。
Q4_0 支持 dense Qwen2/Qwen3；Q3_0 保持 tied Qwen2.5-0.5B 的已有契约。
Q4_0 使用标准 32 值 / 18 字节块；Q3_0 使用 lite_llm 私有 type 41 的
32 值 / 14 字节块。所有 decoder 矩阵统一使用所选类型，embedding 始终为 Q4_0；
norm / bias 为 F32。tied output 省略，untied Q4_0 output 也采用 Q4_0。
不做 Q4_1 / Q6_K 提升，等价于 `llama-quantize --pure` 的纯类型策略。

**不支持直接使用社区混合类型 GGUF。** 文件名里的 Q4_0 不保证所有 decoder
都是 Q4_0；社区文件可能夹有 Q4_1 / Q6_K。请从原始 HF 权重生成纯版后再交给
`mslite-llm-export` 消费；Q3_0 导出时选择 `--quant-type q3_0`。
“纯 Q3_0” 指 decoder 纯 Q3_0，按 runtime 契约 embedding 仍为 Q4_0，
不代表标准 llama.cpp 能识别私有 type 41。

---

## 附录 A：DDK 自定义算子依赖

omg 编译需要 DDK 里注册默认图使用的全部 Ms\* 算子。
Torch eager/ONNX 适配器由 `mslite_llm_ops` wheel 安装提供，
应与版本匹配的算子 `.run` 配套安装和使用。
导出前须确认 DDK 已注册目标模型所需算子，且算子支持模型的量化布局与 shape。
本仓 `custom_ops/ascendc_ops` 不包含默认整网所需的全部内核，
Ms\* 算子统一从 AscendC 算子仓（`mslite_internal`）构建安装。

W4A16 默认量化链路需要 7 个算子：`MsQuant4N0Group32` /
`MsRotaryPosEmb` / `MsScatterND` / `MsGroupMatmul` / `MsAddSoftmax` /
`MsAddRmsNorm` / `MsRmsNorm`；`MsFloatCastInt` 为 W4A8
（`--embedding-quant W4A8`）额外所需。
W4A16 的 `MsQuant4N0Group32` 必须支持 `q4_0_nzf_compact_phase4`；
布局与兼容性要求见 [PROTOCOL.md](../docs/PROTOCOL.md)。

### 验证

```bash

source $DDK/tools/tools_ascendc/set_ascendc_env.sh
export PATH=$DDK/tools/tools_omg:$PATH
# 跑一键导出（omg 步骤），日志里应无 undefined symbol / fatal error，且 exit=0

```

Internal Python APIs use `QuantType.Q4_0`, `QuantType.Q3_0`, and `QuantType.S16S4`,
serialized as `q4_0`, `q3_0`, and `s16s4`. GGUF `Q3_0` is a lite_llm-private
type-41 extension (32 values / 14 bytes). Legacy `W4A16`, `W3A16`, and `S16S4`
arguments remain accepted.
Runtime embedding identifiers are `FP16` (unquantized), `W4A16`, and `S16S4`.
`FP16` requires `embedding_quant=false`; `W4A16` and `S16S4` require
`embedding_quant=true`.

Each name resolves to an immutable `QuantPreset` in `utils/quantization.py`.
The preset specifies weight and activation types, group size, scale encoding,
packing layout, custom operator, and supported export targets. Packing, graph
generation, compiler input sizing, and package metadata use this shared contract.
Group size is fixed at 32 for `q4_0` / `q3_0` and 128 for `s16s4`; there is no
`--group-size` override. Supporting another group size requires a matching
packing implementation and kernel. Legacy `w4a8` and `w2a16` presets remain
internal and are not exposed by the one-click exporter.

Use `--quant-type q4_0` (the default) or `--quant-type s16s4` to select
quantization for both the decoder and embedding/head.

`q4_0` uses W4A16 Group32 for Qwen2.5, dense Qwen3 and MiniCPM. GGUF input
uses byte-preserving Q4_0 repacking; HF input is quantized during export.
Both paths use compact phase4 NZF weights and write
`npu.q4_0_weight_layout=q4_0_nzf_compact_phase4`. Older planar or padded
Q4 packages must be re-exported together with their graphs.

`s16s4` currently requires a dense Qwen3 exporter (MiniMind-3, Qwen3-0.6B, or Qwen3-4B)
and `--target kirin9030`, with shared S16S4 CPU embedding/head buffers.
Use original F16/BF16 GGUF projection weights or an original HF model directory;
prequantized GGUF projections are rejected. Other model exporters reject
this mode before loading the model.

```bash
python mslite_llm_export.py --target kirin9030 \
    --model ./Qwen3-4B --quant-type s16s4 --output ./Qwen3-4B-S16S4.msl

python mslite_llm_export.py --target kirin9030 \
    --model ./Qwen3-0.6B-BF16.gguf --quant-type s16s4 \
    --max-length 1024 --chunk-size 128 --output ./Qwen3-0.6B-S16S4.msl
```

The `S16S4` embedding assets contain the signed-S4 NZ packed head
weights followed by two-byte FP16 effective Group128 scales. Both are runtime
inputs (`embedding_weight` and `embedding_scale`) backed by CPU-accessible
ION tensors shared between prefill, decode, and CPU lookup. Packages declare
`npu.embedding_format=S16S4`, `embedding_quant=true`, and
`scale_gp_size=128`; the Q4 layout marker is not required. CPU lookup reconstructs group scales
from the rounded effective scales. The head correction bias uses the same rounded scales
and applies only to the matrix multiplication. The exporter and
runtime select shared-head activation scale 128 for `arch.name=qwen3` with 36
layers, and 1024 otherwise. The two small
head constants remain compiled. Qwen3 has eight fixed inputs before KV
caches (nine with `npu.skip_lmhead=true`, 81 total for Qwen3-4B). W4A16 keeps seven fixed
inputs (eight with `npu.skip_lmhead=true`). Shared embedding inputs are required.
