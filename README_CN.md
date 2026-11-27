
[View English](./README.md)

## MindSpore Lite简介

MindSpore Lite面向不同硬件设备提供轻量化AI推理加速能力，使能智能应用，为开发者提供端到端的解决方案，为算法工程师和数据科学家提供开发友好、运行高效、部署灵活的体验，帮助人工智能软硬件应用生态繁荣发展，未来MindSpore Lite将与MindSpore AI社区一起，致力于丰富AI软硬件应用生态。

## 效果示例

MindSpore Lite针对AIGC、语音类算法以及CV类模型推理，实现推理性能倍增，在华为多款旗舰手机落地商用落地。如下图所示，MindSpore Lite支持CV算法的图像风格迁移与图像分割。

<img src="docs/img/mindir_infer_case_1.gif" alt="mindir infer case 1" width="240"/> <img src="docs/img/mindir_infer_case_2.gif" alt="mindir infer case 2" width="240"/> <img src="docs/img/mindir_infer_case_3.gif" alt="mindir infer case 3" style="height: 135px;" width="240"/>

<img src="docs/img/screenshot_001.png" alt="original image for image segmentation" width="180"/> <img src="docs/img/screenshot_002.png" alt="image segmentation rendering" width="180"/> <img src="docs/img/screenshot_003.png" alt="image style transfer original image" width="180"/> <img src="docs/img/screenshot_004.png" alt="Image style transfer rendering" width="180"/>

## 快速入门

1. 编译

    MindSpore Lite支持多种不同的硬件后端，其中：

    - 针对服务侧设备，用户可以通过设置`MSLITE_ENABLE_CLOUD_INFERENCE`等编译选项，编译出动态库以及Python wheel包，用于昇腾、CPU硬件的推理，详细编译教程，可以参考[MindSpore Lite官网](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/use/build.html)。

    - 针对端、边设备，可以通过不同的交叉编译工具链编译出不同的动态库，详细编译教程，可以参考[MindSpore Lite官网](https://www.mindspore.cn/lite/docs/zh-CN/master/use/build.html)。

2. 模型转换

    MindSpore Lite支持将MindSpore、ONNX、TF等多种AI框架序列化出的模型转换成MindSpore Lite格式的IR，为了更高效地实现模型推理，MindSpore Lite支持将模型转换成`.mindir`格式或`.ms`格式，其中：

    - `.mindir`模型：用于服务侧设备的推理，可以更好地兼容MindSpore训练框架导出的模型结构，主要适用于昇腾卡，以及X86/Arm架构的CPU硬件，详细的转换方法可以参考[转换工具教程](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/mindir/converter_tool.html)。

    - `.ms`模型：主要用于端、边设备的推理，主要适用于麒麟NPU、Arm架构CPU等终端硬件。为了更好地降低模型文件大小，`.ms`的模型通过flatbuffers进行序列化与反序列化，详细的转换工具使用方式可以参考[转换教程](https://www.mindspore.cn/lite/docs/zh-CN/master/converter/converter_tool.html)。

3. 模型推理

    MindSpore Lite提供了Python、C++、Java三种API，并提供了对应API的完整使用用例：

    - Python API接口用例

        [`.mindir`基于Python接口推理用例](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/mindir/runtime_python.html)

    - C/C++完整用例

        [`.mindir`模型基于C/C++接口推理用例](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/mindir/runtime_cpp.html)

        [`.ms`模型基于C/C++接口推理用例](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/mindspore-guidelines-based-native)

    - Java完整用例

        [`.mindir`模型基于Java接口推理用例](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/mindir/runtime_java.html)

## 技术方案

<img src="docs/img/MindSpore-Lite-architecture-zh-cn.png" alt="MindSpore Lite Architecture" width="800"/>

- MindSpore Lite云侧推理导出`.mindir`模型，支持Atlas 300I Duo、Atlas 800IA3等昇腾系列加速卡及X86/ARM架构CPU；端侧推理导出`.ms`模型，支持通用CPU与Kirin NPU。

### MindSpore Lite技术特点

1. 端云一站式推理部署

    - 提供模型转换优化、部署和推理端到端流程。

    - 统一的IR实现端云AI应用一体化。

2. 超轻量

    - 支持模型量化压缩，模型更小跑得更快。

    - 提供超轻量的推理解决方案MindSpore Lite Micro，满足智能手表、耳机等极限环境下的部署要求。

3. 高性能推理

    - 自带的高性能内核计算库NNACL，支持`CPU`、`NNRt`、`Huawei Ascend`等专用芯片高性能推理，最大化发挥硬件算力，最小化推理时延和功耗。

    - 汇编级优化，支持`CPU`、`GPU`、`NPU`异构调度，最大化发挥硬件算力，最小化推理时延和功耗。

4. 广覆盖

    - 支持服务端`Huawei Ascend`、`CPU`等多硬件部署。

    - 支持`鸿蒙`、`Android`手机操作系统。

## 进一步了解MindSpore Lite

如果您想要进一步学习和使用 MindSpore Lite，可以参考以下内容：

### 云侧推理模型支持列表

| 大语言模型与多模态理解 (LLM & VLM) | 生成式 (图片 / 视频生成) | 语音 (ASR / TTS) | 检索增强 (Embedding / Reranker / NER) | 视觉感知 (检测 / 骨干 / 3D) | 具身智能 (VLA) |
| :-------------------------------: | :----------------------: | :--------------: | :----------------------------------: | :--------------------------: | :------------: |
| [Qwen3.5-0.8B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_5_0.8b) / [2B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3.5_2b) / [4B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3.5_4b) / 9B &#9989; | [Wan2.1-T2V-1.3B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/wan2_1_t2v_1_3b) &#9989; | [FireRedASR-AED-L](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/fireredasr_aed_l) &#9989; | [Qwen3-Embedding-0.6B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_embedding_0_6b) / [4B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_embedding_4b) &#9989; | [yolov8](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/yolov8) / [yolov10x](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/yolov10/yolov10-X) &#9989; / YOLO26 / YOLOv13 | [openpi pi 0.5](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/open_pi_0.5) &#9989; |
| [Qwen3-0.6B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_0.6b) / [1.7B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_1.7b) / [4B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_4b) / [8B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_8b) &#9989; | [FLUX.1-dev](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/flux1_dev) &#9989; | [Qwen3-ASR-1.7B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_asr_1.7b) &#9989; | [Qwen3-VL-Embedding-2B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_embedding_2b) &#9989; | [Grounding-DINO-Base](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/grounding_dino_base) &#9989; | OpenVLA |
| [Qwen2.5-0.5B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_0.5b) / [3B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_3b) / [7B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_7b) &#9989; | Stable-Diffusion-3.5-Large | [CosyVoice2-0.5B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/cosyvoice2_0.5b) &#9989; | [Qwen3-Reranker-0.6B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_reranker_0.6b) / [4B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_reranker_4b) / [8B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_reranker_8b) &#9989; | [vit-base-patch16-224](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/vit_base_patch16_224) &#9989; | RDT-1B |
| [Qwen2-0.5B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2_0.5b) / [1.5B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2_1.5b) / [7B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2_7b) &#9989; | SDXL | [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_tts_12hz_1.7b_customvoice) &#9989; | [Qwen3-VL-Reranker-2B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_reranker_2b) &#9989; | [convnext](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/convnext) &#9989; | SmolVLA |
| [Qwen2.5-Math-1.5B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_math_1.5b) / [1.5B-Instruct](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_math_1.5b_instruct) &#9989; | Kandinsky-3 / Kandinsky-5.0 (T2I/I2V/I2I) | SenseVoice-Small | [jina-reranker-v3](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/jina_reranker_v3) / [v3.5](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/jina_reranker_v3_5) &#9989; | [CLIP-ViT-Base-Patch32](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/clip_vit_base_patch32) &#9989; | CogACT |
| [Qwen3-VL-2B-Instruct](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_2b_instruct) / [2B-Thinking](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_2b_thinking) / [4B-Instruct](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_4b_instruct) / [4B-Thinking](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_4b_thinking) / [8B-Instruct](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3_vl_8b_instruct) &#9989; | Qwen-Image | Whisper-v3-Turbo | [GLiNER-Large-v2.5](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/gliner_large-v2.5) &#9989; | [bevdet-r50](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/bevdet) &#9989; | GR00T-N1 |
| [Qwen2.5-VL-3B-Instruct](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen2.5_vl_3b_instruct) &#9989; | GLM-Image | Paraformer-large | BGE-M3 | [vggt](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/vggt) / [vggt-omega](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/vggt_omega) &#9989; | Octo |
| [GLM-OCR](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/glm_ocr) &#9989; | HiDream-I1 | WeNet | gte-Qwen2-7B-instruct | [FlashOCC](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/flashocc) &#9989; | OpenVLA-OFT |
| [Qwen3Guard-Gen-0.6B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/qwen3guard_gen_0_6b) &#9989; | CogView4 | F5-TTS | Nemotron-3-Embed-8B | [SAM2](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/sam2) &#9989; | HPT |
| [bert-base-chinese](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/bert_base_chinese) &#9989; | Kolors | IndexTTS | stella | [SAM3](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/sam3) &#9989; |  |
| [Kev-4B](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/kev_4b) &#9989; | Wan2.2 (A14B) | Spark-TTS | nomic-embed | [UPerNet](https://atomgit.com/mindspore/mindspore-lite/tree/master/mindspore-lite/examples/base_models/upernet) &#9989; |  |
|  | HunyuanVideo | MaskGCT | BGE-VL | D-FINE |  |
|  | CogVideoX-5B | GPT-SoVITS | jina-clip-v2 | BEVFormer-v2 |  |
|  | Stable-Video-Diffusion |  | bge-reranker-v2.5-gemma2 | Far3D |  |
|  |  |  | BCE-reranker | Sparse4D-v3 |  |
|  |  |  | GoLLIE | Metric3D |  |
|  |  |  |  | DUSt3R / MASt3R |  |

### 云侧推理算子支持列表

| 算子 | 硬件后端 | 说明 |
|---|---|---|
| InnerChunkGatedDeltaRule ([Atlas 300I Duo](mindspore-lite/tools/custom_kernels/ascend_ops/src/ascend_300iduo/inner_chunk_gated_delta_rule/README.md) / [Atlas 800I A2](mindspore-lite/tools/custom_kernels/ascend_ops/src/ascend_a2/inner_chunk_gated_delta_rule/README.md)) | Atlas 300I Duo / Atlas 800I A2 | Gated Delta Rule（门控 Delta 规则）线性注意力 / 线性 RNN 前向算子，按固定 `chunkSize=64` 分块 |
| [InnerPromptFlashAttention](mindspore-lite/tools/custom_kernels/ascend_ops/src/ascend_300iduo/inner_prompt_flash_attention/README.md) | Atlas 300I Duo | Prompt Flash Attention 前向融合算子（仅 FP16），用于 prefill，支持 `S1 != S2` 与 GQA/MQA |
| [RecurrentGatedDeltaRule](mindspore-lite/tools/custom_kernels/ascend_ops/src/ascend_300iduo/recurrent_gated_delta_rule/README.md) | Atlas 300I Duo | Gated Delta Rule 逐 token 递归前向算子，用于 decode / 多 token 预测（MTP） |
| [QuantMatmulW4a8](mindspore-lite/tools/custom_kernels/ascend_ops/src/ascend_a2/quant_matmul_w4a8/README.md) | Atlas 800I A2 | W4A8（权重 INT4 / 激活 INT8）量化矩阵乘算子，用于 LLM Linear 层加速 |

### API与文档

1. API文档：

    - [C++ API文档](https://www.mindspore.cn/lite/api/zh-CN/master/api_cpp/mindspore.html)

    - [Java API文档](https://www.mindspore.cn/lite/api/zh-CN/master/api_java/class_list.html)

    - [Python API文档](https://www.mindspore.cn/lite/api/zh-CN/master/mindspore_lite.html)

    - [鸿蒙API文档](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/capi-mindspore)

2. [MindSpore Lite官网文档](https://www.mindspore.cn/lite/docs/zh-CN/master/index.html)

### 关键特性能力

- [支持昇腾硬件推理](https://www.mindspore.cn/lite/cloud_docs/zh-CN/master/mindir/runtime_python.html)

- [支持鸿蒙](https://developer.huawei.com/consumer/cn/sdk/mindspore-lite-kit)

- [训练后量化](https://www.mindspore.cn/lite/docs/zh-CN/master/advanced/quantization.html)

- [轻量化Micro推理部署](https://www.mindspore.cn/lite/docs/zh-CN/master/advanced/micro.html#模型推理代码生成)

- [基准调试工具](https://www.mindspore.cn/lite/docs/zh-CN/master/tools/benchmark.html)

> 此外，MindSpore Lite云侧推理提供了完全独立的加速组件Lite Boost，用于提升基于PyTorch接口的云侧推理的推理性能，有关Lite Boost的详细说明，请参考[Lite Boost](mindspore-lite/lite_boost/README.md)章节。

## 交流与反馈

- 欢迎您通过[AtomGit Issues](https://atomgit.com/mindspore/mindspore-lite/issues)来提交问题、报告与建议。

- 欢迎您通过[社区论坛](https://discuss.mindspore.cn/c/mindspore-lite/38)进行技术、问题交流。

- 欢迎您通过[Sig](https://www.mindspore.cn/sig/MindSpore%20Lite)来管理和改善工作流程，参与讨论交流。

## 周边社区

- [MindSpore](https://atomgit.com/mindspore/mindspore)

- [MindOne](https://atomgit.com/mindspore/mindone)

- [Mindyolo](https://atomgit.com/mindspore/mindyolo)

- [OpenHarmony](https://atomgit.com/openharmony/third_party_mindspore)

- [GraphEngine](https://gitcode.com/cann/ge)
