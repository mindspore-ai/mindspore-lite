# lite_llm 设计总览

> 本文档是 lite_llm 的**设计入口**：文档地图、模块定位、架构分层、关键设计决策、分层原则、LoRA 决策记录与术语表。
> 细节请查阅权威文档，避免重复维护导致漂移。下表标注 **SSOT** 的文档是对应主题的唯一事实源，其它文档只引用、不复述。

## 文档地图

| 文档 | 管什么 | 备注 |
|------|--------|------|
| [DESIGN.md](DESIGN.md)（本文） | 设计总览：定位（§1）、架构分层（§2）、关键设计决策（§3）、分层原则与字段归属（§4）、LoRA 决策记录（§5）、术语表（附录 A） | **SSOT**：设计决策、分层原则、术语 |
| [PROTOCOL.md](PROTOCOL.md) | `.msl` 容器字节格式、manifest 字段规范、角色注册表、蕴涵规则、导出者准则 | **SSOT**：容器格式、manifest 规范、角色注册表 |
| [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) | GraphNode / Pipeline 执行架构：接口定义、Compile 期固化、执行时序、硬编码迁移 | **SSOT**：执行架构；已知风险与待确认事项（§12） |
| [MSL_INTEGRATION.md](MSL_INTEGRATION.md) | 对接提炼：新模型接入、新硬件后端接入、装载流程、文档修订记录 | 操作步骤以配套 skill 为准 |
| [LLM-API.md](LLM-API.md) | 公共 C API（`MSLLM*`）行为契约：状态码、buffer 契约、生命周期 | **SSOT**：公共 API 契约 |
| [EXPORTER-GUIDE.md](EXPORTER-GUIDE.md) | 导出工具使用指南 | 命令行细节见 [../export/README.md](../export/README.md) |
| [examples/](examples/) | `manifest_template.json`（覆盖面最大的模板）、`qwen3_generation.json` 与 `qwen3_vl_embedding.json`（金样）、`manifest_template_annotated.md`（逐字段注释） | **SSOT**：manifest 字段字典（annotated） |
| skill `lite-llm-msl-integration` | 操作型 runbook 与检查清单：模型接入 / 后端接入（仓库 `.claude/skills/device/lite-llm-msl-integration/`） | 与 MSL_INTEGRATION.md 配套 |

按任务选文档：

| 要做的事 | 看哪里 |
|---------|-------|
| 了解模块边界与「为什么这样设计」 | 本文档 §1–§5 |
| 编写或修改 manifest，确认某个字段、角色是否合法 | [PROTOCOL.md](PROTOCOL.md)、[examples/manifest_template_annotated.md](examples/manifest_template_annotated.md)、[manifest.schema.json](manifest.schema.json) |
| 修改执行链路（Compile / Launch / binding / 节点 / 执行器） | [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) |
| 接入新模型或新硬件后端 | [MSL_INTEGRATION.md](MSL_INTEGRATION.md) 与配套 skill |
| 修改公共接口或确认状态码语义 | [LLM-API.md](LLM-API.md) |
| 导出模型 | [EXPORTER-GUIDE.md](EXPORTER-GUIDE.md)、[../export/README.md](../export/README.md) |

## 1. 定位

MindSpore Lite LLM（`mslite-llm`）是 MindSpore Lite 框架中的**端侧大语言模型推理模块**（HarmonyOS / Kirin NPU），由两部分组成：

| 部分 | 语言 | 目录 | 职责 |
|------|------|------|------|
| **推理引擎** | C++17 | `mindspore-lite/lite_llm/` | 模型加载、tokenize、prefill/decode 生成循环、采样，通过纯 C API 对外暴露 |
| **转换工具链** | Python | `mindspore-lite/lite_llm/export/` | HF/GGUF → ONNX 骨架 → omg 编译 → 单文件 `.msl`，入口 `mslite_llm_export.py` |

两者通过 `.msl` 单文件模型包衔接：Python 工具链生成，C++ 引擎加载运行。

### 适用平台

| 平台 | 后端 | 模型格式 |
|------|------|---------|
| HarmonyOS (Kirin NPU) | `nnrt` GraphExecutor（NNRT API） | `.msl`（内含 `.omc` 图） |
| CPU / Hetero | 已下线（产品线单轨 NPU） | — |

### 能力矩阵

| 能力 | 状态 |
|------|------|
| 文本生成（同步/流式 + Abort 中断） | 已接通 |
| 向量 embedding 公共接口（`MSLLMEmbedder*` / `MSLLMEmbed`） | 已接通 |
| Tokenize / Detokenize（BPE + SentencePiece，增量 UTF-8 流式解码） | 已接通 |
| 采样（greedy / top-k / top-p / temperature / repetition penalty） | 已接通；可选图内 NPU 采样（导出 `backend_sampling`，图输出 `token`） |
| Chat Template（导出时固化） | 已接通 |
| KV Cache | NNRT 设备侧管理 |
| W4A16 量化推理 | 已接通（`src/graph/embedding_table.*`） |
| LoRA（多轮切换 / Reset） | 已接通（`MSLLMSetLora` / `MSLLMResetLora`，决策记录见 §5） |
| 多模态 embedding（vision 图，scatter / whole 级联） | 已接通 |
| Chunk Prefill（`per_chunk` + 非尾部 chunk 跳过 lm_head） | 已接通 |
| 推测解码 / PD 分离 | 推测解码已接通（DFlash `dflash_target` / `dflash_predict`，见 [MSL_INTEGRATION.md](MSL_INTEGRATION.md) §4.7）；PD 分离未实现 |

## 2. 架构分层

```mermaid
flowchart TB
    L1[Layer 1: Public C API] --> L2[Layer 2: InternalEngine]
    L2 --> L3[Layer 3: Pipeline]
    L2 --> L4A[Tokenizer]
    L2 --> L4B[Sampler]
    L3 --> L4C[GraphNode / GraphExecutor]
    L4C --> L5[Layer 5: Backend]
    L5 --> L5A[NNRTGraphExecutor]
```

| Layer | 文件 | 核心职责 |
|-------|------|---------|
| L1 Public C API | `include/llm/llm.h` `embed.h` + `llm_types.h` | 纯 C ABI，opaque handle，`extern "C"`；生成接口（`MSLLMCreateModel` / `BuildModel` / `Generate` / `StreamGenerate` 等）与向量接口（`MSLLMCreateEmbedder` / `BuildEmbedder` / `Embed` 等） |
| L2 InternalEngine | `src/pipeline/engine.cc` `llm.cc` `embed.cc` `engine_internal.h` | 状态机（Created/Ready/Generating）、并发控制、持有 Tokenizer 与 Sampler、生成循环与 embedding 入口编排 |
| L3 Pipeline | `src/pipeline/pipeline.cc` `feature_scatter.*` `embed_pixels*` | 图编排：manifest 加载、sharing / binding 规划、按 stage 启动与散射 |
| L4 Subsystems | `src/graph/` `src/vision/` `src/manifest/` `src/tokenizer/` `src/sampler/` | GraphNode（`llm` / `vision` 节点、工厂、embedding 与 rope 查表）、图片解码与预处理、.msl 包读取与 manifest 解析、编解码、采样策略 |
| L5 Backend | `src/backend/common/` `src/backend/nnrt/` | 抽象 `GraphExecutor` 接口 + NNRT 实现（图编译/执行/KV 管理、W4A16 反量化） |

## 3. 关键设计决策

各决策的推理过程（为何如此选、否决了什么）记录如下；行为契约的权威定义在 [LLM-API.md](LLM-API.md) 与 [PROTOCOL.md](PROTOCOL.md)。

### 3.1 纯 C API（`MSLLM*`）

对外只有 `MSLLM*` C ABI（opaque handle + `MSLLMStatus`），无 C++ 符号暴露；ABI 面为 CreateModel / BuildModel / DestroyModel / Generate / StreamGenerate / Abort / ApplyChatTemplate / SetLora / ResetLora / Set-GetGenerationConfig（`llm.h`），以及 CreateEmbedder / BuildEmbedder / Embed / CosineSimilarity 等向量接口（`embed.h`）。理由：

- **端侧绑定语言多**（C/C++/Java/ArkTS），纯 C ABI 是唯一稳定的跨语言边界；C++ 符号在编译期就泄露实现细节，破坏 ABI 稳定性。
- **tokenize/detokenize 不开放**：责任边界（多字节截断归属调用方）与内部契约（词表/模板）不暴露；代价是调用方无法预估 token 数，库必须显式报上下文超限。
- **buffer 契约**：调用方预分配缓冲，不足返回 `BUFFER_TOO_SMALL` + `required_size` 回填，库不分配、无配对 free。
- 错误码 13 值（`kMSLLMStatus`）、`kMSLLMFinishReason` 6 值。

### 3.2 单文件 .msl 交付格式

`.MSL` header + KV 元数据 + 资源表 + 数据区，无外部 manifest，元数据内嵌。理由：

- **消灭格式漂移**：旧 KCAP v0 的打包端存 basename、运行时按完整相对路径查找，带子目录模型必挂；现统一完整相对路径，两侧单一事实源。
- **单文件自包含**：部署物只有一个 `.msl`，无外部 `manifest.json`。
- **消除外部工具依赖**：导出链路不再依赖预编译 C++ `mspacker_tool`（需 subprocess + staging 目录），改由 Python `packager.py` 直接写包。
- **前向兼容**：KV 加键不升版本，新增元数据字段无需改布局。

### 3.3 NPU 单轨（CPU 产品线下线）

产品聚焦 Kirin NPU 端侧推理；CPU 后端与旧导出工具链已删除，不留「本机 e2e 调试」后门。理由：

- 旧 `tools/mslite_llm/` 导出链（pip 包）是 `export/` 的过期拷贝且引用不存在的模块；运行时 `src/backend/cpu/` 长期失活、日常 OHOS 构建已是 NPU 单后端。
- 双轨维护成本大于收益：两套工具链两套后端，无真实用户。
- 验证策略改为：导出侧用 transformers 做精度对齐标杆；runtime 侧真机（HarmonyOS + Kirin NPU）验证（`examples/mslite-chat` 加载 .msl 跑公共 API 推理，ST 以模型为维度看护，见 tests/st/）。

### 3.4 多后端目录范式

后端按**运行时 API** 分目录：`src/backend/nnrt/`（现存），未来 `qnn/` `metal/` `gpu/`；共享契约（`GraphExecutor` 接口、`GraphExecutorFactory` 单例注册表）留在 `src/backend/common/`。编译期每后端一个开关（当前 `MSLITE_LLM_ENABLE_NNRT`）。

### 3.5 采样默认在主机侧，可选图内 NPU 采样

生成循环中采样默认在 CPU 完成，NPU 只做前向：`LlmGraphNode` 在每个 stage Launch 后暴露最终 logits 的只读设备视图，生成循环在下一次 forward 前立即交给 `Sampler`。视图随下一次执行或节点销毁失效，不复制整份 logits 到 host vector。无惩罚、无 bias、无需温度缩放的 greedy 路径直接扫描视图；需要修改 logits 的其他采样路径仍创建工作副本。

导出侧开启 `backend_sampling` 时改走**图内 NPU 采样**：图声明 13 个 `sample_*` 输入并以 `token` 输出替代 `logits`（见 [PROTOCOL.md](PROTOCOL.md) 角色注册表），`InGraphSampler` 每步只写入采样旋钮、读回设备选出的 token id，主机不再接触 logits。两条路径的公开 C ABI 不变。

DFlash 的 target 节点在 `OnCollectOutput` 内逐行采样并完成接受，通过 `PipelineOutput` 返回
已确认 token batch。它使用 `PipelineRequest.sampling` 中的 `sample_logits` 回调；回调由
`llm.cc` 在每次生成时连接到引擎拥有的 sampler，RNG 与 penalty 历史仍属于引擎。
公共生成循环消费 batch 并处理预算、EOS 与取消；普通 AR 的标量结果按长度为 1 的 batch 消费。
节点、pipeline 和采样上下文的接口及生命周期以 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 为准。

### 3.6 Chat template 导出时固化

Jinja 求值留在 Python 导出侧（用与 HF 相同的真 Jinja2 引擎），运行时不做 Jinja 求值（否决 minja 路线）：`.msl` 是离线预导出的不可变产物，模板在导出时已知固定（llama.cpp 必须运行时求值是因其是通用 GGUF 加载器）；导出时把模板编译为「受限 IR」（常量段 + 占位符 + 控制标志）序列化进包，运行时只解释 IR，不新增 C++ 三方依赖。

### 3.7 生命周期与并发

EngineState 原子状态机（Created/Ready/Generating）；生成中 Destroy/Build 返回 `BUSY`（禁止排队与阻塞等待）；Abort 仅置标志由生成循环响应。

### 3.8 节点 / 执行器工厂注册

`GraphNodeFactory::Instance()`（key = `graphs.<id>.kind`）与 `GraphExecutorFactory::Instance()`（key = `graphs.<id>.backend`）是单例注册表：内置 `llm` / `vision` 节点与 `nnrt` 执行器由首次 `Pipeline::Compile` 经 `std::call_once` 触发 `RegisterBuiltinGraphNodes()` 完成注册（NNRT 关闭时链接空 stub）；测试可向工厂 `Register` fake 节点 / 执行器，引擎级 UT 不依赖 NPU 硬件。

## 4. 分层原则与字段归属

本节回答一个问题：**一个值 / 一段逻辑应该放在哪一层**。依据是已确立的分层原则，并对照现行实现逐项检视（2026-12）。协议细节见 [PROTOCOL.md](PROTOCOL.md)，执行细节见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md)；JSON 模板见 [examples/manifest_template.json](examples/manifest_template.json)。

### 4.1 三层分工

| 层 | 载体 | 职责 | 明确不允许 |
|----|------|------|-----------|
| **A 域：om 契约** | `GraphDecl`（manifest 的 `graphs[]` 项）+ `GraphExecutor` | 表征 om 网络特性：文件与权重、档位、逐张量 I/O（名字 / 角色 / dtype / shape / 表 / 图片几何 / inplace），供 executor 校验、组装输入输出并执行 | 不含任何「何时跑、被谁喂数」的调度语义 |
| **B 域：AI 知识共性** | `GraphNodeBase` 派生类（`kind` 注册表选择） | 承载调度中模型背景知识：rope 取行方式、token 查表与反量化、像素拷贝、平面输出视图、KV inplace 管理等 | 不假设 manifest 之外的模型值；不感知其他节点 |
| **C 域：编排** | `PipelineDecl`（`pipelines[]` 项）+ `Pipeline` | 只编码 graphs 的调度关系（顺序、迭代粒度、跳过条件）、连边关系（binding 两种拷贝模式 + expand）、每图行为（选图、选档、prefill/decode/循环）；另设 `request` 子块承载请求协议字段 | 不含模型背景知识；不做命名推导；执行期零字符串 / 零 map 查找 |

配套纪律：

1. **编排连边与执行关系只能从 JSON 走**：字段转换编排语法必须稳定，禁止从 `role` 推导 `mode`、从名字（如 `{k}` 前缀、`text_*` 前缀）推导行为。
2. **身份与语义分离**：`id` 是开放值域的纯标签（唯一 + 标识符语法，解析器查重）；封闭枚举（`kind` `role` `backend` `mode` `iterate` `dtype`）才是规则所在，表外值加载期报错。
3. **两域接口面**：C 域只通过 `PipelineContext` 与能力查询（`FeatureSource` / `FeatureRows` / `HiddenSize` / `SequenceLimit` / `ChunkSize` / `NeedsMrope` / `OutputView` 等）对接 B 域，不 cast 具体节点类型；B 域在 Compile 末尾把名字全部换成下标（`StagePlan` / `CopyPlan` / `InputPlan`）。

### 4.2 字段归属总表

#### A 域：`graphs[]` 项（GraphDecl）

| 字段 | 消费者 | 归属依据 |
|------|--------|---------|
| `id` | `stages[].graph` 引用、`FindGraph` | 纯身份标签 |
| `kind` | 节点注册表 → GraphNode 派生类 | 选择 B 域实现 |
| `backend` / `backend_options` | 执行器工厂 / 该 backend 的 executor | om 编译契约 |
| `file` / `weights` | executor（mmap 喂 NNRT） | om 及外置权重资源 |
| `dims` | 本图 shape / `repeat.count` / 档位值 / `expand.count` | 图固有维度 |
| `gears` | executor 分档、stage 选档 | omc `--dynamic_dims` 的枚举值 |
| `inputs[].shape/dtype/name/inplace` | executor 组装与校验 | om I/O 契约 |
| `inputs[].table` | 节点查表（`rope_cos` 等表角色、host 查表的 `token_embeds`） | 值在图上，查表逻辑在 B 域 |
| `inputs[].image` | 节点预处理、shape 推导 | 视觉几何是图固有值 |
| `outputs[]`（个数 + `repeat` 平面组） | executor 校验、节点 `OutputView` | om 输出契约 |
| `options`（`rope_type` `mrope_section` `embedding_format` `embedding_activation_scale`） | 仅 `kind` 对应的节点实现 | 模型固有值必须显式声明；行为代码在 B 域。未知选项名加载期拒绝 |

字段的逐项含义与示例见 [examples/manifest_template_annotated.md](examples/manifest_template_annotated.md)。

#### B 域：已下沉的共性知识

| 共性知识 | 落点 |
|---------|------|
| rope 取行（连续窗口 / mrope 逐槽位） | `LlmGraphNode::WriteRope` + `mrope_table.h` |
| token 查表与反量化（fp16 / w4a16 / s16s4） | `LlmGraphNode` + `embedding_table.h` |
| 图片像素拷贝到 `request` 输入 | `VisionGraphNode::OnPrepareInput` |
| `repeat` 组打包输出的平面视图 | `GraphNodeBase::OutputView` |
| KV cache（共用内存 / Reset 清零 / 回写输出） | executor 的 inplace 输入管理 |
| zero_fill、scatter 行写入 | 节点按 `PipelineContext::image_row` 落行 |

#### C 域：Pipeline 机制清单

| 机制 | 代码 | JSON 字段 |
|------|------|----------|
| phase 划分（prompt / step，per_step 必须在末尾） | `RunStages` | `iterate` |
| 迭代粒度（once / per_image / per_chunk / per_step） | `RunStages` | `iterate` |
| 跳过条件 | `RunStages` | `when`（见 §4.3 待决项） |
| 连边：整张量直拷 | `PlanBindings` / `LaunchChunk` | `bindings[].mode = whole` |
| 连边：按图片 span 散射行 | 同上 + 特征槽位布局 | `mode = scatter_rows`、`expand` |
| 请求级校验（序列上限、image span 顺序与长度） | `PrepareRequest` | — |
| 请求协议字段 | 引擎 / API 层读 | `request.instruction` / `request.image_tokens` |
| decode 循环（采样→喂回→EOS） | 引擎层 `RunStep` 驱动 | 只声明 decode stage 与档位 |

### 4.3 检视结果

符合项：

| 检视点 | 结论 |
|--------|------|
| GraphDecl 是否只含 om 契约 + 图固有值 | 是；`options` 是唯一的节点行为参数子区，边界清晰（仅 `kind` 实现消费、未知键拒绝） |
| Pipeline 是否残留切片 / 模型知识 | 无。散射按图片 span 的通用语义走，mrope / 查表 / 像素拷贝 / 平面视图都在节点 |
| 执行期约束 | Compile 期完成名字→下标固化，执行期零字符串、零 map 查找、零堆分配 |
| 身份机制 | `graphs[].id` / `pipelines[].id` 全局唯一（解析期 `std::set` 查重），`stages[].id` / `bindings[].id` pipeline 内唯一；引用全部走 id 字段 |
| request 协议归属 | `instruction` / `image_tokens` 在 pipeline 的 `request` 子块；旧扁平位置解析期报迁移错误 |

已修复的不一致：字段注释示例曾使用扁平的 `instruction` / `image_tokens`（`request` 子块迁移前的旧布局），现已改为 `request` 子块。

待决项（不改协议，等指令）：

| 项 | 现状 | 说明 |
|----|------|------|
| 删除 `when: has_images` | 已审计可删：vision stage 是 `per_image`，0 图时循环 0 次自然跳过；embedding pipeline 必有文本 stage，`ran == 0` 报错不会误触发 | 删除则 `StageCondition` 枚举、解析分支、`RunStages` 跳过判断、示例 JSON 与三处文档一并清理。未收到删除指令前保留 |

### 4.4 JSON 模板使用规则

模板：[examples/manifest_template.json](examples/manifest_template.json)（覆盖面最大的形态：vision + llm 双图 embedding）。

| 场景 | 裁剪 / 扩展方式 |
|------|----------------|
| 纯文本生成（单 llm） | 删 vision 图与 `request` 子块内容；llm 图带 `logits` 输出；pipelines 换 `generation`：`per_chunk` + `per_step` 两 stage 共享同一 `graph` id（分档调度，om 合一） |
| 纯文本 embedding（单 llm） | 同上但输出为 `embedding`，stage 为单个 `per_chunk` |
| 多 llm（级联 / 决策 head） | `graphs[]` 追加第 2、3 个 `kind: "llm"` 项（`id` 唯一）；下游图用 `passthrough` 输入接 `whole` binding；纯前向的（无 per_step 阶段）走单趟 |
| 多视觉源 | 多个 vision 图，各自 `feature` 输出向同一目标 `scatter_rows`；每条绑定占一个槽位，`token_embeds` 槽是基准槽 |

静态可展开的编排用模板表达；带运行时反馈的循环（投机解码 draft/verify、weight offloading）不属于 JSON 编排的表达范围，归引擎驱动器与资源层。

## 5. 设计决策记录：LoRA

> 状态：**已实现**（Qwen2.5 LoRA on Kirin）。行为契约以 [LLM-API.md](LLM-API.md) 为准，`lora` 角色的合法性以 [PROTOCOL.md](PROTOCOL.md) 角色注册表为准；本节记录决策与取舍。
> 代码落点：`src/manifest/port_spec.h`、`src/manifest/graph_manifest.cc`、`src/graph/graph_node.*`、`src/pipeline/pipeline.*`、`src/pipeline/llm.cc`；导出侧 `export/lora/`。

### 5.1 目标与非目标

LoRA 是一种**图输入角色**（`role: "lora"`，`Feed::kLora`），不是独立的执行路径：

- 一个 pipeline 中可以有 0 个、1 个或多个 graph 带 LoRA；一个 graph 至多一个 `lora` 输入（导出时把所有 LoRA 对象合并成一张张量）。
- 公共接口只有两个：`MSLLMSetLora(handle, path)` 与 `MSLLMResetLora(handle)`。
- 多轮生成之间可反复切换 adapter（A → B → A），无需重建模型。
- 运行时不为 LoRA 引入字符串查找、运行期分配或按请求解析：LoRA 目标在 Compile 期固化为执行计划。

非目标：单次生成过程中切换 adapter；LoRA 与量化的联合精度策略；`lora` 输入参与 `sharing`。

### 5.2 决策

| # | 决策 |
|---|------|
| D1 | `lora` 输入可选：未声明的图按基础图运行，构建与执行路径零额外开销。 |
| D2 | 接口固定为 `MSLLMSetLora` / `MSLLMResetLora`。 |
| D3 | 支持多轮执行之间切换；同一 handle 上允许 A → B → A。 |
| D4 | 一个 pipeline 允许多个 graph 带 LoRA（如分离的 prefill / decode 图），`SetLora` 一次作用于全部。 |
| D5 | 全零 LoRA 不承诺任何语义：Build 完成时缓冲置零仅作初始占位，不赋予「全零 = 基础模型」的含义，也不做等价性校验。 |
| D6 | LoRA 输入恒定：与 `seq` / token / 请求无关，一次写入即服务所有 gear 与多轮生成。 |
| D7 | 无 `lora` 图输入时两个接口均返回 `NOT_SUPPORTED`；有图输入但基模无 `lora_id` 时，`SetLora` 返回 `NOT_SUPPORTED`，`ResetLora` 在未绑定时直接返回 `SUCCESS`。 |
| D8 | dtype 由导出决定：运行时不设 LoRA 专属 dtype 白名单，按 manifest 声明计算字节数并校验。 |
| D9 | 不支持 `sharing`：`lora` 输入不能跨图共享，解析期拒绝。 |
| D10 | 错误码与 `MSLLMBuildModel` 的校验风格一致：路径类问题 `INVALID_ARGS`，文件大小不符 `MODEL_LOAD`。 |
| D11 | 写入原子性：多图写入要求「全部成功或完全不变」。 |
| D12 | 两档读取：不超过 64 MiB 一次性读入宿主缓冲；超过则分块流式写入，降低内存峰值。 |

### 5.3 数据流

```text
MSLLMSetLora(path) / MSLLMResetLora()
        │  engine_mutex + 状态机守卫
        ▼
InternalEngine ── Pipeline（遍历 Compile 期收集的 lora_targets_）
        ├── GraphNode A（声明 lora）── 一块设备缓冲服务全部 gear
        └── GraphNode B（声明 lora）── 一块设备缓冲服务全部 gear
```

LoRA 输入被当作**跨 gear 共享的常量输入**，与 `embedding_weight` / `embedding_scale` 同一机制：`GraphNodeBase::BuildPlan` 把 `Feed::kConstant` 与 `Feed::kLora` 的槽位加入 `shared_inputs`，执行器只创建一份张量，所有档位复用。因此一次写入对 prefill / decode 的全部档位生效。

### 5.4 实现要点

| 层 | 行为 | 代码 |
|----|------|------|
| manifest 解析 | 端口规格表 `kInputPorts` 中 `lora` 对应 `Feed::kLora`；禁止 `inplace`；一个 graph 的 `lora` 输入多于 1 个则加载失败；`lora` 输入不能出现在 `sharing` 中 | `graph_manifest.cc` |
| 节点 Compile | 记录 `lora_slot_` 与 `lora_bytes_`；各 gear 的字节数必须一致；槽位加入 `shared_inputs` | `graph_node_base.cc` |
| 节点 Build 完成 | 取常量输入缓冲，校验字节数与 manifest 一致后清零（只做一次，不放在 `Reset()` 中） | `graph_node_base.cc` |
| 节点写入 | `SetLoraData(data, bytes)`：`bytes` 必须等于 `lora_bytes_`，整段覆盖；`ClearLora()`：全零 | `graph_node_base.cc` |
| Pipeline Compile 末尾 | 收集 `HasLora()` 的节点为 `lora_targets_`；多图字节数不一致则 Compile 失败（「all LoRA graphs must declare the same lora byte size」） | `pipeline.cc` |
| Pipeline 读取 | `SetLora(data, bytes)`：把权重块整段写入所有 `lora_targets_`；单图写入失败即停止循环（其余目标保持不变），调用方据此把引擎置为 `kFailed` | `pipeline.cc` |
| 公共 API | `MSLLMSetLora`：加载 `.msl` 适配器包（容器版本 1、`model.format_version` 1.0、`package.kind=lora`），解析内嵌 `lora_meta.json` 并与基模 manifest 记录的 `lora_id` / meta 字节 / `lora.total_bytes` 比对；包校验失败直接返回错误码（权重未动），写入权重失败才把引擎置入 `kFailed`，只有 `MSLLMResetLora`（全零并清除 `lora_bound`）能回到 `kReady` | `llm.cc`, `lora_package.cc` |

每轮生成前的 `Pipeline::Reset()` 只清 KV，不触碰 LoRA；执行器的 `Reset()` 只清 `inplace_inputs_`，LoRA 不在其中。

### 5.5 多图分发方案

`MSLLMModelHandle` 对应一个已编译的 entry pipeline，`SetLora` 天然作用于该 pipeline 内所有带 `lora` 输入的 graph。一个文件如何分发给多个图：

| 方案 | 规则 | 结论 |
|------|------|------|
| A | 所有 LoRA 图的 `lora` 输入字节数一致；同一个文件原样写入每个图 | **采用**。契约最简、无偏移；异构布局在 Compile 期拒绝 |
| B | manifest 增加 `lora.slices`（graph id 到 `{offset, bytes}` 的映射），文件为各图切片的拼接 | 备选，出现异构布局需求时再引入 |
| C | 文件自带文件头，运行时按 graph id 查找 | 不采用：违反「Compile 期固化、执行期无字符串查找」原则 |

### 5.6 生命周期

| 阶段 | LoRA 状态 |
|------|-----------|
| `MSLLMBuildModel` 完成 | 所有 `lora` 输入已清零（仅作初始占位，D5）；未声明 LoRA 的模型没有 LoRA 状态 |
| `Generate` / `GenerateStream` 开始 | 不清 LoRA |
| 一轮生成结束（回到 `kReady`） | 保持本轮使用的值 |
| 两轮之间调用 `MSLLMSetLora` | 全量覆盖，下一轮生效 |
| 两轮之间调用 `MSLLMResetLora` | 全量清零，下一轮生效 |
| `MSLLMDestroyModel` | 随 pipeline 释放 |

### 5.7 错误码

| 场景 | 返回 |
|------|------|
| handle / path 为空、非 generation 任务、未 Build | `INVALID_ARGS` |
| 生成中调用 | `BUSY` |
| 模型无 LoRA | `NOT_SUPPORTED` |
| 路径不是常规文件或无法打开 | `INVALID_ARGS` |
| 适配器包损坏 / 版本不符 / 布局不匹配 | `MODEL_LOAD` |
| 基模与适配器包 `lora_id` 不同 | `MISMATCHED_LORA` |
| 权重长度与声明不符 / 目标图写入失败 | `MODEL_LOAD`；写入失败后引擎进入 `kFailed`。大于 64MiB 的流式写入路径失败时会先清零全部 LoRA 目标；≤64MiB 的整包写入路径**不清零**，须由 `MSLLMResetLora` 恢复 |
| 多图 LoRA 字节数不一致 | `MSLLMBuildModel` 返回 `MODEL_LOAD`（Compile 内部判定 `INVALID_ARGS`，经引擎统一映射） |

公共枚举另定义了 `kMSLLM_ERROR_MISMATCHED_LORA`（两个合法包的 `lora_id` 不同），用于 §5.8 的适配器包校验。

### 5.8 适配器包格式

导出侧（`export/lora/`）把 LoRA adapter 打成独立的 `.msl` 包。适配器包**只复用 `.msl` 容器格式**（header + KV 区 + 资源表），与模型执行包内容完全不同：没有 `manifest.json`、没有可执行图，契约全部放在 KV 区与资源里。

- 容器版本与基模一致：`version = 1`（`msl_format::kVersion`）；KV `model.format_version = "1.0"`（`kFormatVersionV10`）。运行时 `LoadLoraPackage` 同时硬校验两者。
- KV 契约：`package.kind = "lora"`、`lora_id`、`lora.total_bytes`（权重块字节数）。`package.kind=lora` 的包不能作为模型加载（`graph_manifest.cc` 显式拒绝）。
- 资源只有两个只读项：`lora_meta.json`（规范化布局元数据）与 `lora_weights.bin`（合并后的 LoRA 权重块）。
- 布局元数据自身有独立版本：`lora_meta.json` 内 `format_name = "mslite_lora"`、`format_version = "0.1"`（`kLoraLayoutFormatVersion`），与容器版本无关。
- `lora_id` 是规范化（RFC 8785 JCS）后的 `lora_meta.json` 字节的 SHA-256，由 `lora_layout.py` 的 `lora_id_from_meta_bytes` 生成；基模 manifest 记录同一标识（步骤见 §5.4），`LoadLoraPackage` 比对两者，不一致返回 `kMSLLM_ERROR_MISMATCHED_LORA`。

包级校验（容器/KV/资源/布局/绑定）实现在 `src/pipeline/lora_package.cc`；绑定失败进入 `kFailed` 的状态机语义见 §5.4 与 `tests/ut/test_llm_lora.cc`。

### 5.9 风险与兼容性

- **前向不兼容**：旧运行时按未知角色拒绝含 `lora` 的包（角色注册表扩展的既有规则）。
- **零值语义不保证**：初始全零只是占位；产品侧应在首次生成前显式 `SetLora`，否则输出由导出图定义。
- **大文件原子性折衷**：分块路径 I/O 中断时退化为全零（D11 / D12）；需要严格回滚时使用不超过 64 MiB 的 staging 路径。
- **多图约束**：要求所有 LoRA 图字节数一致（方案 A）。
- **内存**：每个 LoRA 图各持一份缓冲，不支持 `sharing`（D9）。
- **ABI**：只新增函数与枚举末尾的状态码，不改既有结构体与枚举值顺序。

测试入口：导出与打包见 `tests/py/test_lora_pack.py`、`tests/py/test_apply_lora.py`；端到端、多轮切换与非法包拒绝见 `tests/st/lora_runner.cc`。

## 6. 目录导览

```text
lite_llm/
├── include/llm/       # 公共 C API 头（llm.h, embed.h, llm_types.h）
├── src/               # C++ 引擎
│   ├── backend/       # GraphExecutor 抽象（common/）与 nnrt 实现（nnrt/）
│   ├── graph/         # GraphNode（llm / vision）、节点工厂、embedding_table、mrope_table
│   ├── vision/        # 图片解码与预处理
│   ├── manifest/      # .msl 包读取、manifest 解析、port_spec 端口规格表
│   ├── pipeline/      # InternalEngine、Pipeline、embedding 入口、特征散射
│   ├── sampler/       # 采样策略（含图内 NPU 采样）
│   └── tokenizer/     # 编解码与 chat template
├── export/            # Python 转换工具链（mslite_llm_export.py + utils/ + models/ + lora/）
├── docs/              # 设计文档
│   ├── DESIGN.md          # 本文档
│   ├── PROTOCOL.md        # .msl 容器与 manifest 规范、角色注册表
│   ├── GRAPH_PIPELINE.md  # GraphNode / Pipeline 执行架构
│   ├── MSL_INTEGRATION.md # 模型接入与后端接入
│   ├── LLM-API.md         # 公共 API 规范
│   ├── EXPORTER-GUIDE.md  # 导出工具使用指南
│   ├── manifest.schema.json
│   └── examples/          # manifest 模板、金样 JSON 与逐字段注释
├── tests/             # ut（C++ gtest）/ py（pytest）/ st（模型级真机验证）/ data（golden）
└── examples/          # mslite-chat 示例（公共 API 真机验证入口）
```

## 7. 开发指南入口

- 构建与测试：`lite_llm/build.sh`（见 §8）及 `CMakeLists.txt`（`MSLITE_LLM_ENABLE_NNRT` / `MSLITE_LLM_BUILD_TESTS`）。
- 新增模型：在 `export/models/<model>/` 建目录（文件以 `<model>_` 前缀命名），复用 `utils/` 通用件。
- 变更原则：行为契约变更需同步 [LLM-API.md](LLM-API.md) / [PROTOCOL.md](PROTOCOL.md) / 能力矩阵；设计决策变更更新 §3；分层归属变更更新 §4；LoRA 相关变更更新 §5；新增术语更新附录 A。
- 文档变更原则：遵守文档地图的 SSOT 归属。角色注册表只改 [PROTOCOL.md](PROTOCOL.md)，字段字典只改 [examples/manifest_template_annotated.md](examples/manifest_template_annotated.md)，风险与待确认事项只改 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) §12，其它文档只改引用。

## 8. 构建与打包

lite_llm 独立构建（不集成主仓 `MSLITE_ENABLE_LLM`）：

```bash
bash mindspore-lite/lite_llm/build.sh -j8           # host x86, release + 单测 + 发布归档
bash mindspore-lite/lite_llm/build.sh -d -j8        # debug
bash mindspore-lite/lite_llm/build.sh -b nnrt -j8   # Kirin NPU 后端（OHOS 交叉编译，.so 面向 Kirin NPU）
```

打包产物（`lite_llm/output/`，host 与 OHOS 均产出）：

- `tool/mslite-llm-{version}.whl`（导出工具链）
- `tool/mslite_llm_ops-{version}-py3-none-any.whl`（Torch eager/ONNX 算子适配层）
- `mindspore-lite-llm-linux-x64-{version}.tar.gz`（发布归档，含运行时）

```text
mindspore-lite-llm-linux-x64-{version}/   # 归档内顶层目录（与包名同名）
    ├── lib/libmindspore-lite-llm.so      # 引擎动态库
    ├── include/llm/*.h                   # 公共 C API 头
    ├── bin/mslite-chat                   # 示例 CLI（ST 设备验证入口）
    └── tool/                             # 工具与算子产物
        ├── mslite_llm-{version}.whl      # mslite-llm-export 入口
        └── ascendc_ops/                  # CI 产出的算子产物（存在时收集）
            ├── mslite_llm_ops-*.whl      # 算子 wheel
            └── *.run                     # 算子二进制包
```

版本号单一来源：`lite_llm/export/version.txt`（CMake 的 .so VERSION、wheel、归档共用）。

## 附录 A. 术语表

> 术语定义以 [LLM-API.md](LLM-API.md)（公共契约）、[PROTOCOL.md](PROTOCOL.md)（manifest 与角色）和实际代码为准；文档与代码冲突时以代码为准并修订文档。

### A.1 概念与公共契约

| 术语 | 定义 |
|------|------|
| **Model** | 模型推理的资源集合及内部对象（Transformer 图 + Tokenizer + Sampler + LoRA 等）。接口对外无状态依赖，不处理多轮对话与多 Session 并发。 |
| **Session** | 推理会话，持有调用方的对话上下文，复用 Model 资源（如 Agent 场景多个 SubAgent 复用同一 Model，KV 上下文不同）。Session 是资源容器，不是对话历史。属于概念模型，当前运行时未实现。 |
| **PrefixCache** | KV cache 缓存池，复用历史 prompt 前缀的 KV，减少重复 prefill。纯优化：命中即快、可逐出、语义不变。属于概念模型，当前运行时未实现。 |
| **LLM API 三层级** | L1 服务化（Request / Response）；L2 文本生成（单文本进、单文本出）；L3 细粒度（Prefill / Append / Decode 与 Model / Tokenizer / Sampler 对象）。当前开放 L2：文本生成（`llm.h`）与向量 embedding（`embed.h`）。 |
| **接口边界（不开放）** | Tokenize / Detokenize 与第 3 层级要素对象不进入公开 API。理由：责任边界（多字节截断归属）、不暴露内部契约（词表 / 模板）。代价：调用方无法预估 token 数，库必须显式报上下文超限。 |
| **无状态 Generate** | 每次 `Generate` 独立完成一次生成，不保留跨调用状态；多轮对话由调用方拼接完整历史。 |
| **流式 / 非流式** | 流式：每 token 一次回调上报，终止原因经回调上报；非流式：一次性返回完整文本。 |
| **线程与循环归属** | 库拥有生成循环、调用方拥有线程：`MSLLMGenerate` 阻塞到生成结束，`MSLLMStreamGenerate` 在调用线程内逐 token 回调，返回即完成。 |
| **buffer 契约** | 调用方预分配缓冲；不足返回 `BUFFER_TOO_SMALL` 并回填 `required_size`，不写部分内容。库不分配、无配对的 free。 |
| **BUSY** | 已有在途生成时再次发起生成或修改配置，显式返回 `BUSY`，不排队、不阻塞等待。 |
| **CONTEXT_OVERFLOW 与 FINISHED_BY_MAX_CONTEXT_LENGTH** | 前者：prompt 本身超出上下文窗口，同步返回错误码，禁止静默截断；后者：生成中触及上下文上限，已有部分输出，经 finish reason 上报。 |
| **finish reason** | 生成终止原因（`kMSLLMFinishReason`，6 值），与函数返回值互不替代。 |
| **chat template** | 对话消息到 prompt 的渲染规则。导出时用 Jinja2 引擎固化进包，运行时只解释固化结果（见 §3.6）；`MSLLMApplyChatTemplate` 独立暴露。 |

### A.2 模型包与 manifest

| 术语 | 定义 |
|------|------|
| **.msl 包** | 单文件模型包：`.MSL` 头 + KV 元数据 + 资源表 + 数据区，内嵌 `manifest.json`。容器 `version` 与 manifest 的 `format_version` 是两个独立版本号，当前统一为 1 / "1.0"；LoRA 适配器包复用同一容器格式但不内嵌 manifest（见 §5.8）。 |
| **manifest 三层编排** | `graphs[]`（om 契约）→ `pipelines[].stages`（调度顺序与迭代粒度）→ `bindings[]` / `sharing[]`（图间连边）。另有顶层 `generation` 与 pipeline 内的 `request` 子块。 |
| **generation policy** | manifest 顶层 `generation`：`stop_token_ids`、`suppress_token_ids`。 |
| **GraphDecl / PipelineDecl** | manifest 中一个 `graphs[]` 项 / 一个 `pipelines[]` 项解析后的结构，分别是 A 域与 C 域的载体（见 §4.1）。 |
| **A / B / C 三域** | A 域 om 契约、B 域 AI 知识共性（GraphNode 实现）、C 域编排（Pipeline）。字段归属规则见 §4。 |
| **角色（role）** | 输入输出张量的语义标签，取值集合即角色注册表（[PROTOCOL.md](PROTOCOL.md)）。运行时由 `src/manifest/port_spec.h` 的静态规格表 `kInputPorts` / `kOutputPorts` 驱动校验与分派，是该表的唯一事实源。 |
| **Feed / Consume** | 喂数机制 / 消费机制枚举，由角色查规格表得到。`Feed` 取值：`kNone`、`kRequest`、`kTable`、`kScatter`、`kWhole`、`kConstant`、`kLora`；执行期按枚举分派，不做字符串比较。 |
| **inplace 输入** | `Feed::kNone` 的输入，张量由执行器常驻管理、运行中原位读写（如 `kv_cache`）。 |
| **stage 与 iterate** | pipeline 中的一次图启动步骤；`iterate` 决定调用次数：`once`、`per_image`、`per_chunk`、`per_step`。 |
| **binding** | 图间连边：`scatter_rows`（把源输出的行写入目标特征缓冲的槽位块）与 `whole`（整张量直拷到目标的 `passthrough` 输入）。 |
| **sharing** | 跨图零拷贝别名：多个图引用同一张量。 |
| **gear（档位）** | 一个图支持的一组输入 shape，对应 omc `--dynamic_dims` 的一个枚举值；stage 通过 `gear` 选档。 |
| **Compile 期固化** | `Pipeline::Compile` 把 manifest 中的名字全部换成下标并生成执行计划；执行期零字符串、零 map 查找、零堆分配。 |
| **GraphNode / GraphExecutor** | 节点（`GraphNodeBase` 派生，`kind` 选择，承载模型共性知识）与它一对一挂载的执行器（`backend` 选择，负责编译与运行 om）。两者经单例工厂注册（见 §3.8）。 |
| **Chunk Prefill** | 长 prompt 按 chunk 分批 prefill（`per_chunk`），非尾部 chunk 经 `skip_lmhead` 跳过 lm_head。 |

### A.3 运行时与后端

| 术语 | 定义 |
|------|------|
| **NNRT** | 华为端侧神经网络运行时（Neural Network Runtime），HarmonyOS Kirin NPU 的推理 API；当前唯一后端（`src/backend/nnrt/`，开关 `MSLITE_LLM_ENABLE_NNRT`）。 |
| **KV cache** | 图的 `kv_cache` inplace 输入，由 NNRT 设备侧管理；每轮生成前 `Pipeline::Reset` 清零，LoRA 缓冲不受影响。 |
| **主机侧采样 / 图内 NPU 采样** | 默认采样在 CPU 完成；导出 `backend_sampling` 时图声明 13 个 `sample_*` 输入并以 `token` 输出替代 `logits`，由 `InGraphSampler` 每步写入采样旋钮、读回 token（见 §3.5）。 |

### A.4 导出与验收

| 术语 | 定义 |
|------|------|
| **token 级 parity** | C++ 运行时编解码结果与 HF tokenizer 逐 token 对齐（中文 / 英文 / 代码 / 数字 / emoji 语料）。 |
| **E2E golden** | 真实 `.msl` 包 + 固定输出 golden，经公共 API 重复生成验证；ST 以模型为维度看护（`tests/st/`）。 |
| **层 1 / 层 2 精度归因** | 对齐量化模型精度时把误差分两层：层 1 = NPU 算子实现误差（NPU 与同一量化图的 CPU 参考对比）；层 2 = 权重量化固有损失（量化图与 fp16 golden 对比）。层 1 可修算子，层 2 只能换量化方案。 |
| **量化基准（fp16）** | 精度对齐的锚点取量化源的 fp16 权重，而非 bf16 原始权重，避免把 bf16 → fp16 舍入计入量化误差。 |
| **LoRA 适配器包与 lora_id** | 适配器包是导出侧生成的 `.msl`，只复用容器格式（容器 `version = 1`、`model.format_version` "1.0"，与基模同基线），契约在 KV 区（`package.kind=lora` 等）；`lora_id` 是其布局元数据规范化字节的 SHA-256。见 §5.8。 |
