---
name: mslite-model-support-table-update
description: Maintain the fixed 5-column x 5-row cloud-side model showcase tables in README_CN.md/README.md (LLM & VLM, Generative, Speech, Retrieval, Vision & Embodied AI). Invoke when a supported model needs to be added to its series row or names/links/&#9989; need syncing.
---

# MindSpore Lite 模型展示表格维护指南

## 目标

维护仓库根目录中英文 README 的“云侧推理模型支持列表 / Supported models for cloud-side inference”表格：

- `README_CN.md`
- `README.md`

表格为**固定 5 列 × 5 行内容**（加表头共 6 行；Markdown 另有分隔行），用于展示重点模型系列。**不要新增、删除或调整行数**，也不要再按目录清单无差别刷入全部模型。

## 固定表结构与系列槽位

| 列 | 中文标题 | 英文标题 | 行1 | 行2 | 行3 | 行4 | 行5 |
|---|---|---|---|---|---|---|---|
| 1 | 大语言模型与多模态理解 (LLM & VLM) | LLM & VLM | Qwen3.5 系列 | Qwen3 系列 | Qwen3-VL 系列 | Kev-4B | Qwen3.5-Omni（待适配） |
| 2 | 生成式 (图片 / 视频生成) | Generative (Image / Video) | Wan2.2 系列 | Wan2.1 系列 | Qwen-Image-Edit / Qwen-Image-2.1 | Boogu-Image-0.1-Turbo | FLUX.1-dev |
| 3 | 语音 (ASR / TTS) | Speech (ASR / TTS) | Qwen3-ASR 系列 | Qwen3-TTS 系列 | FireRedASR-AED-L | CosyVoice2 / CosyVoice3 | Higgs Audio V2/V3 |
| 4 | 检索增强 (Embedding / Reranker / NER) | Retrieval (Embedding / Reranker / NER) | Qwen3-Reranker 系列 | Qwen3-VL-Reranker 系列 | Qwen3-Embedding 系列 | Qwen3-VL-Embedding 系列 | jina-reranker-v3 / v3.5 |
| 5 | 视觉与具身智能 (Vision & Embodied AI) | Vision & Embodied AI | SAM 系列 | VGGT 系列 | Grounding-DINO-Base | YOLO 系列 | openpi-0.5 |

说明：

- 第 5 列由原“视觉感知”与“具身智能”两列合并而成。
- 表格只展示上表中的系列/模型；未列出的旧条目（如 GLM-OCR、bert-base-chinese、Qwen2/Qwen2.5、Qwen3Guard、UPerNet、FlashOCC 等）不再展示，也不要自行加回。
- 同一系列中**已经适配的模型都要列全**（例如 SAM 系列列 SAM2/SAM3，VGGT 系列列 VGGT/VGGT-Omega）。

## 新增模型规则（以后）

1. 在固定表结构中定位模型所属列与系列行，**直接追加到该系列单元格**，不新增行、不新增列。
   例：以后适配 `Wan2.2-TI2V-5B`，追加到第 2 列第 1 行；适配 `Wan2.2` 新变体同理。
2. 同一系列单元格采用紧凑写法：**首个模型用 HF/ModelScope 官方完整名称与大小写**，后续同系列型号可缩写为 `/后缀`：
   - `Qwen3-0.6B/1.7B/4B/8B`
   - `Qwen3-Reranker-0.6B/4B/8B`
   - 系列间/不同模型间也用 `/` 分隔，如 `SAM2/SAM3`、`Qwen-Image-Edit/Qwen-Image-2.1`。
3. 模型名称必须按 HuggingFace / ModelScope 官方大小写书写（如 `Qwen3-0.6B`、`Qwen3.5-35B-A3B`、`FLUX.1-dev`、`Kev-4B`），不要自行改成全小写或随意大小写。
4. 若新增模型不属于现有任何系列行，先与用户/PL 确认后再调整，不要擅自加行或另起列。

## 链接与支持标记规则

- 已适配且提供部署目录的模型：为**每个已支持型号**分别挂超链接，并在该组末尾追加 `&#9989;`。
  - MindIR 路径（`examples/base_models`）：
    `https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/<DIR>`
  - LiteBoost 路径（`lite_boost/python/model`）：
    `https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/lite_boost/python/model/<DIR>`
- **同时支持 MindIR 与 LiteBoost 的模型只链接 MindIR 路径**（如 Qwen3.5-9B、Wan2.1-T2V-1.3B），不要并列两个链接。
- 仅支持 LiteBoost 的模型链接其 `lite_boost/python/model/<DIR>` 目录。
- 尚未适配/规划中的模型只写纯文本，不加链接、不加 `&#9989;`（如 `Qwen3.5-Omni`、`CosyVoice3`、`Higgs Audio V2/V3`）。
- 系列单元格中部分已支持、部分未支持时，已支持模型带链接与 `&#9989;`，未支持模型保持纯文本。
- 中英文 README 必须同步：列名、行结构、模型名、链接与 `&#9989;` 完全一致。

## 自检

1. 表格固定为 5 列、5 行内容（表头 + 分隔行除外）：
   ```bash
   awk -F'|' '/云侧推理模型支持列表/,/^### 云侧推理算子支持列表/' README_CN.md \
     | awk -F'|' 'NF>1 && NF-2!=5 {print NR": "NF-2" cols — "$0}'
   ```
   英文版同样替换章节标题校验。
2. 表格模型行数必须为 5 行。
3. 所有超链接指向的仓库目录真实存在：
   ```bash
   grep -oE 'tree/master/mindspore-lite/[^)]+' README_CN.md README.md \
     | sed 's|.*tree/master/||' | sort -u \
     | while read -r p; do [ -e "$p" ] || echo "MISSING: $p"; done
   ```
