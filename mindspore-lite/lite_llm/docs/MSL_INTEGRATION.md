# msl 对接设计文档：模型接入与后端接入

> 状态：运行时已实现且为唯一引擎实现（`src/manifest/graph_manifest.*`、`src/graph/*`、`src/pipeline/*`、`src/backend/common/graph_executor.*`、`src/backend/nnrt/nnrt_graph_executor.*`）。
> 旧引擎与其 pipeline 开关已整体删除（2026-12），见第 8 节修订记录。
> 本文是面向**对接者**的提炼文档：回答「怎么把一个新模型接到 msl 上」与「怎么给 msl 新增一个硬件后端」。
> 字节级容器格式见 [PROTOCOL.md](PROTOCOL.md)；执行架构细节见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md)；
> 字段逐项注释见 [examples/manifest_template_annotated.md](examples/manifest_template_annotated.md)；分层原则与字段归属见 [DESIGN.md](DESIGN.md) 第 4 节。
> 本文与代码同步（2026-12）；与旧文档冲突之处以本文为准，见第 8 节「文档待修正清单」。

## 1. 读者与场景

| 你要做的事 | 走哪条路径 | 关键章节 |
|-----------|-----------|---------|
| 把一个新模型（om 已导出）接到 msl 上跑起来 | 模型接入 | 第 4 节 + skill `references/model-onboarding.md` |
| 给 msl 新增一种硬件执行后端（非 NNRT） | 后端接入 | 第 5 节 + skill `references/backend-integration.md` |
| 新增一种图节点类型（既非 `llm` 也非 `vision`） | 后端接入的姊妹场景 | 5.4 |
| 查 manifest 某个字段的含义 | 字段速查 | [examples/manifest_template_annotated.md](examples/manifest_template_annotated.md) |

配套 skill：`.claude/skills/device/lite-llm-msl-integration/`（操作型 runbook 与检查清单）。

## 2. 架构总览

四个组件，一条链路：

```text
C API（MSLLMBuildModel / MSLLMBuildEmbedder / RunPrompt / RunStep / Embed，签名不变）
  └─ BuildEngine（engine.cc）── LoadModelResources → Pipeline::Compile（引擎直持 Pipeline）
       └─ Pipeline::Compile（warming up，只调一次）
            ├─ CreateStages：kind → GraphNodeFactory → 节点；gear 名 → 档位下标；role → InputPlan
            ├─ PlanBindings：bindings → BindingPlan（名字换下标；expand 文本替换展开）
            ├─ GraphNodeBase::Build：backend → GraphExecutorFactory → 执行器；
            │    ResolveInputShapes 逐档位求值 → GraphExecutor::Build（编译 om、建张量、传权重）
            └─ FinishBindings：特征槽位布局固化，BindingPlan → 各 stage 的 CopyPlan
执行期：RunStages → LaunchChunk → GraphNodeBase::Launch（PrepareInput → Run(gear) → CollectOutput）
        + 执行 stage 的 copies；除 Run(gear) 外无虚调用、无字符串、无 map、无堆分配
```

三层分工（摘自 [DESIGN.md](DESIGN.md) 第 4 节，以该文为准；下表是对接时的字段归属速查）：

| 层 | 载体 | 职责 | 不允许 |
|----|------|------|--------|
| A 域：om 契约 | `graphs[]` 项 + `GraphExecutor` | 文件与权重、档位、逐张量 I/O，供 executor 校验与执行 | 不含调度语义 |
| B 域：AI 知识共性 | `GraphNodeBase` 派生类（`kind` 选择） | rope 取行、token 查表、像素拷贝、平面输出视图、KV inplace | 不假设 manifest 之外的模型值 |
| C 域：编排 | `pipelines[]` 项 + `Pipeline` | 顺序、迭代粒度、跳过条件、binding 连边、`request` 协议子块 | 不含模型知识；执行期零字符串 |

扩展点只有两个，各管一个维度，组合自由：

| 抽象 | 注册键（manifest 字段） | 内置实现 |
|------|------------------------|---------|
| `GraphNodeBase` | `graphs.<id>.kind` | `llm`（LlmGraphNode）、`vision`（VisionGraphNode）、`dflash_target`（DFlashTargetGraphNode）、`dflash_predict`（DFlashPredictGraphNode） |
| `GraphExecutor` | `graphs.<id>.backend` | `nnrt`（NnrtGraphExecutor） |

## 3. 核心设计原则（对接时必须遵守）

1. **不写死 / 单一事实源**：执行域字段（张量的 name/shape/dtype、dims、gears）从 om 离线信息机械生成，人只写编排意图（`model.task`、`pipelines`）；运行时反方向对称——输出 shape/dtype 只从 executor 读，读不到即失败，不回退配置值。
2. **失败即失败**：manifest 解析失败、引用悬空、kind/backend 未注册、输入与 om 契约不符、输出属性读不到，一律直接失败（`NOT_SUPPORTED` / `INVALID_ARGS` / Build 失败），无默认值兜底。唯一回退：NNRT 找不到 `HIAI_F` 设备时回退 `device_id`（默认 0）。
3. **Compile 期固化**：一切可预计算的量（shape 求值、名字→下标、拷贝计划、槽位布局、mrope 槽位表）在 `Pipeline::Compile` 固化；执行期不访问 manifest。
4. **身份与语义分离**：`id` 是开放值域的纯标签（唯一 + 标识符语法）；封闭枚举（`kind` `role` `backend` `mode` `iterate` `when` `dtype`）才是规则所在，表外值一律报错（`kind` / `backend` 到 Compile 期工厂才报 `NOT_SUPPORTED`，其余加载期拒绝）。
5. **编排只能从 JSON 走**：禁止从 `role`、名字前缀（`{k}`、`text_*`）推导行为；pipeline 只做纯文本 `{var}` 替换，不知道「平面切片」的存在。
6. **模板化编排**：`pipelines` 只从已版本化的场景模板实例化（generation / embedding+vision / cascade），推广新场景 = 加模板与金样包，不改解析器。
7. **导出五准则 R1–R5 与蕴涵规则表**：见 [PROTOCOL.md](PROTOCOL.md)「导出者准则」——它是 exporter 的自检清单，也是加载器的校验范围，两者同源。

## 4. 模型接入（新模型对接 msl）

### 4.1 前置条件

- om 已按 `--dynamic_dims` 枚举序列长度导出（有动态维），或静态图；
- 离线 dump 得到 om 的输入/输出名、shape、dtype（R1：禁止手写执行域字段）；
- 包内资源齐备：omc、外置权重（如有）、rope/mask/embedding 表、tokenizer。

### 4.2 选场景模板

| 模板 | stages 形态 | 金样 |
|------|------------|------|
| generation（单 llm，prefill/decode 分档） | `[per_chunk, per_step]`，两 stage 引用同一 graph id | `docs/examples/qwen3_generation.json` |
| DFlash generation | `[per_chunk, per_step, per_step]`，prefill 和 verify 复用 target 图 | [qwen3_dflash_generation.json](examples/qwen3_dflash_generation.json) |
| embedding + vision（多模态） | `[per_image?, per_chunk]` | `docs/examples/qwen3_vl_embedding.json`、`docs/examples/manifest_template.json` |
| cascade（多 llm 级联） | `[per_image?, whole 级联段]`，下游图用 `passthrough` 输入 | 金样包缺失，见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 第 12 节 #21 |

### 4.3 manifest 编写顺序

1. **顶层**：`format_version: "1.0"`、`model.task`（`generation`/`embedding`，同时是入口 pipeline 的 id）、`model.tokenizer`（可选）、`generation`（可选）。
2. **每张图一个 `graphs[]` 项**：`id`（标识符、全局唯一）→ `kind` / `backend` → `file` / `weights` → `dims`（图固有维度自由命名，正整数）→ `gears`（档位名 → 变量表，变量名不得与 dims 重名；静态图省略）→ `options`（节点选项，未知键拒绝）→ `backend_options`（编译选项，未知键拒绝）→ `inputs` / `outputs`（数组顺序即图内顺序）。
3. **inputs 逐张量**：`role` 决定谁填充（角色注册表见 [PROTOCOL.md](PROTOCOL.md)）；查表角色（`rope_cos`/`rope_sin`/`attention_mask`/`embedding_weight`/`embedding_scale`）必带 `table`；`kv_cache` 必带 `"inplace": true`（KV 回写不进 outputs）；视觉输入 `role: pixels` 用 `image` 几何或 `shape`；成组张量用 `repeat`（`{var}` 只进 `name`）。
4. **outputs**：只声明要读的结果（`logits`/`embedding`/`feature`），DFlash 可按档位声明输出 `shape`，此时必须同时提供 `dtype`；`repeat` 组输出在 om 中打包为一个物理输出，节点提供平面视图。
5. **pipelines**：入口 `id == model.task`；`request` 子块必填（含 `per_image` 阶段时 `image_tokens` 必填）；`stages` 声明顺序即执行顺序；`bindings` 声明图间数据流（`scatter_rows` 按 span 散射 / `whole` 整张量直拷，`expand` 把一条绑定复制成 count 条普通边）。

### 4.4 加载期会发生什么校验

- Load（`ParseGraphManifest`）：format_version、id 唯一性与语法、封闭枚举、引用存在（graph/gear/stage/output/input/table/资源）、档位变量完备且不与 dims 重名、shape 表达式可解析（先档位变量后 dims）、`kv_cache` 必带 inplace、`mrope` 必须有 image 输入、binding / sharing 的 from 必须严格先于 to（按声明方向定位，不做物理顺序猜测）、expand 两端都含 `{var}`、`per_image` 必带 `image_tokens`、token id 不越词表。
- Build（节点 + executor）：各档位 `ResolveInputShapes`；文本图校验「各档 seq 整除 `dims.max_length`」（实际位于 `LlmGraphNode::OnInit`，见第 8 节 #4）；输入个数/shape/dtype 与 om 一致，否则失败；输出个数 = 物理输出数（repeat 组计一）或再加 inplace 输入数；输出 dtype 从 om 读取，shape 可由 DFlash 逐档指定，读不到即失败。
- Compile（`Pipeline::CreateStages` 等）：kind/backend 未注册 → `NOT_SUPPORTED`；`whole` 目标必须 `passthrough` 且与源同为 fp16、元素数相等；`scatter_rows` 源必须是特征源图（`FeatureSource`）且输出 `role: feature`。

### 4.5 验证方法

1. 目录形态加载实测：`LoadModelResources(path, ...)` 直接吃目录，`manifest.json` 放包根；用真实解析器跑一遍再打包。
2. Manifest 校验回归：`test_manifest_validate`（tests/ut）覆盖正向 binding 通过、反向 binding / sharing 在 Load 期拒绝；容器契约由 `test_msl_golden` 固定。
3. round-trip 门禁：出包前 `LoadGraphManifest` + 固定断言（graph 数、档位数、binding 展开数、I/O 契约比对）。

### 4.6 运行期语义（对接者最容易踩的点）

- **档位下标按 gear 名字典序**（`std::map`）：`{"prefill": ..., "decode": ...}` 的实际下标是 decode=0、prefill=1。stage 通过档位名间接引用，无感；但调试日志、fake 测试构造 `GearDesc` 时按下标。
- **位置唯一来源是 `request.position`**：执行期任何组件不维护历史长度；`valid_seq_len`、rope/mask 取行、mrope 三元组都由它推出。`RunStep` 要求 `input_len == 1`。
- **prefill/decode 共用同一节点与同一批 KV 张量**，区别只在档位；两 stage 引用同一 graph id。
- **各档 `seq` 必须整除 `max_length`**：最后一块不足 chunk 时 embeds 补 0、rope/mask 取满行。
- **scatter_rows 槽位布局**：每条绑定占一个槽、按源行数累计行偏移；`token_embeds` 槽是基准槽，image span 长度必须等于基准槽源行数。
- **视觉输出陈旧重试**：kirin9020 上后一张图输出与上一张逐位相同会重跑一次（`retry_on_stale_output`），由 executor 实现，Pipeline 不感知。
- embedding 任务无 `per_step` 阶段，`RunStep` 返回 `INVALID_ARGS`。

### 4.7 DFlash 生成

1. 用 `export/models/qwen3_4b_dflash/dflash_manifest.py --config` 提供模型维度、量化参数和 token 配置，
   将生成的 manifest 传给 `export/models/qwen3_4b_dflash/package_dflash_v2.py --manifest`。
2. `dflash_target` 合并 target 与 inject。prefill 按 chunk 执行，最后一块的最后一个有效位置产生首个 token。
   通过 `pipelines[].sharing` 将 target 写入的 draft KV 共享给 `dflash_predict`。共用 LM-head 时也可共享权重和 scale。
3. 每轮 decode 先运行 predict，再运行 verify。predict 用上一轮最后一个 token 和 mask token 构造候选块。
   target 取出候选 ID，按 `[anchor, candidates...]` 查表。验证行 i 的采样结果与候选 i+1 比较，
   首次不匹配时返回已接受的前缀和替换 token。全部匹配且上下文允许时，最后一行再生成一个 token。
4. `llm.cc` 在剩余预算内截取首个停止 token 之前的部分，按实际输出数量推进位置。
   已采样但未输出的后缀仍会推进随机数状态。下一轮从最后一个已输出 token 的位置开始，覆盖被拒绝的 KV。

`logical_context_length` 限制有效 token 数。末块仍按固定档位执行，各档位的物理容量至少为
`logical_context_length + seq - 1`。节点屏蔽补齐的位置，验证时只使用有效行。

## 5. 后端接入（新增 GraphExecutor 硬件后端）

### 5.1 接口契约（以代码为准）

```cpp
// src/backend/common/graph_executor.h
class GraphExecutor {
 public:
  virtual ~GraphExecutor() = default;
  // warming up：编译 om、按档位创建输入/输出张量、上传一次性权重，然后前置校验：
  //   输入个数/shape/dtype 与 om 不一致 → 失败；
  //   输出个数 = 物理输出数 或 物理输出数 + inplace 输入数；
  //   输出 dtype 从 om 读取，shape 可按 output_shapes 设置。属性读不到则失败。
  virtual MSLlmStatus Build(const GraphBuildPlan &plan) = 0;
  // 第 gear 档位第 index 个输入/输出张量；属性取自后端；越界返回空结构。
  // 节点在 Build 期逐槽位取走并缓存，执行期不再调用。
  virtual ExecutorBuffer Input(size_t gear, size_t index) = 0;
  virtual ExecutorBuffer Output(size_t gear, size_t index) = 0;
  // 用第 gear 档位的输入张量组做硬件同步执行
  virtual MSLlmStatus Run(size_t gear) = 0;
  // 清跨调用保留的状态（KV cache）
  virtual MSLlmStatus Reset() = 0;

  // 以下两个是可选扩展（基类带默认实现），服务于图间输入共享（manifest 的 sharing）：
  // 把提供方节点的张量挂到本执行器第 index 个输入槽位。该槽位必须在 plan.imported_inputs 中，
  // executor 不为它建张量；一块 buffer 服务所有档位，executor 不拥有、不释放它。
  // 须在 Build 之后、首次 Run 之前调用。不支持导入的后端保持默认实现，返回 NOT_SUPPORTED。
  virtual MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer);
  // 第 gear 档位第 index 个输入的后端张量句柄，由 sharing 的提供方节点交给借用方的 AttachInput；
  // 不暴露句柄的后端默认返回 nullptr（此时 Compile 期挂接失败）。
  virtual void *InputTensor(size_t gear, size_t index);
};
```

关键字段语义（`TensorAttr` / `ExecutorBuffer` / `GearDesc` / `GraphExecutorSource` / `GraphBuildPlan` 定义见 [graph_executor.h](../src/backend/common/graph_executor.h)）：

- `GearDesc.input_shapes/roles/dtypes/names` 均按 `GraphDecl.inputs` 顺序、repeat 已展开；`seq` 是该档位序列长度。
- `GearDesc.output_shapes`：DFlash 节点按 gear 求值，NNRT 在创建输出张量前设置描述符。未声明时使用 OMC 描述，校验范围见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 2.3。
- `GearDesc.inplace_inputs`：msl 标了 inplace 的输入下标。executor 负责三件事：**各档位共用同一块内存**、**Reset 清零**、**om 带回写输出时把该张量同时别名到图输出**（排在声明输出之后、按输入顺序）。
- `GraphBuildPlan.shared_inputs`：所有档位共用一份常量的输入下标（如上传的 embedding 表）——executor 只建一个张量。
- `GraphBuildPlan.imported_inputs`：图间共享（manifest `sharing`）的借用方输入下标——executor **不为这些槽位建张量**（只保留声明的 shape / dtype 等属性用于校验）；`Pipeline::Compile` 在全部节点 Build 之后由 `AttachSharedInputs` 把提供方节点的 `InputTensor` / `InputBuffer` 经 `AttachInput` 挂上，一块 buffer 服务全部档位。后端不支持导入时 `AttachInput` 保持默认实现返回 `NOT_SUPPORTED`，Compile 失败。
- `GraphBuildPlan.retry_on_stale_output` + `stale_outputs`：输出与上一次逐位相同时重跑一次，仍相同则失败；由节点按 kind 设置。
- `GraphExecutorSource`：`file`/`weights`/`device_id` 与 `backend_options` 的两个 bool（`extreme_performance`、`extract_sibling_weights`）。后端若需要专属选项，需扩展 `GraphExecutorSource` 并在 `graph_manifest.cc` 的 backend_options 解析分支加键（当前解析器只认两个键，未知键拒绝）。

### 5.2 实现与注册步骤（实际改动清单）

1. 新建 `src/backend/<name>/<name>_graph_executor.{h,cc}`：继承 `GraphExecutor`，实现 5 个纯虚方法；需要支持图间共享（manifest `sharing`）时再覆盖 `AttachInput` / `InputTensor`（默认实现返回 `NOT_SUPPORTED` / `nullptr`，见 5.1）。不继承、不包装旧的 `NnrtGraph`，也不依赖 `models/*`。
2. 注册：节点在 `graph_node_factory.cc` 的 `RegisterBuiltinGraphNodes()` 中注册；后端执行器由该函数末尾调用的 `RegisterBuiltinExecutors()` 注册（`nnrt` 的实现位于 `src/backend/nnrt/nnrt_executors_register.cc`）。两者都由 `Pipeline::Compile` 内的 `std::call_once` 触发（[pipeline.cc](../src/pipeline/pipeline.cc) L514），**不是静态初始化**——新的后端目标文件必须能被最终可执行链接到，否则注册不会发生。
3. CMake：`src/backend/CMakeLists.txt` 增加 `add_subdirectory(<name>)`；后端目录内仿照 `backend/nnrt/CMakeLists.txt` 产出 OBJECT library 并 append 到 `MSLITE_LLM_BACKENDS`。
4. 无需改动：`Pipeline`、`src/graph/`（GLOB 自动收录）、manifest 解析器（`backend` 名解析期不查表）。
5. 测试：仿照 `FakeGraphExecutor` 写行为测试；先以 fake 验证节点/编排，再接真硬件。

### 5.3 Build 的职责边界（参考 NnrtGraphExecutor 实现）

| 职责 | 归属 |
|------|------|
| 编译 om（mmap 零拷贝喂入；部分设备需落盘文件再建包） | executor |
| 按档位创建输入张量组（shape 来自求值后的 GearDesc）、输出张量（DFlash 可指定逐档 shape，dtype 以 om 为准） | executor |
| 外置权重加载（`weights`、`extract_sibling_weights`） | executor |
| KV inplace 张量（共享/回写/Reset 清零） | executor |
| 一次性常量输入上传（`shared_inputs`，一次） | executor |
| 共享输入挂接：`imported_inputs` 槽位不建张量，`AttachInput` 校验各档位字节数一致后挂接提供方 buffer；`InputTensor` 向提供方暴露句柄 | executor（Pipeline 在 Build 后经 `AttachSharedInputs` 发起） |
| 输入名校验（后端能报名时逐个比对，否则只比个数） | executor |
| 陈旧输出比较与重跑 | executor |
| token 查表、rope/mask 取行、像素拷贝、平面视图 | 节点（B 域），executor 不做 |
| 设备选择失败回退 `source.device_id` | executor（NNRT：按名找 `HIAI_F`） |

### 5.4 新增节点 kind（姊妹场景）

新文件放 `src/graph/`（GLOB 自动收录），继承 `GraphNodeBase`，覆盖钩子（`OnInit`/`OnBuild`/`OnPrepareRequest`/`OnPrepareInput`/`OnCollectOutput`）与能力查询（`FeatureSource`/`FeatureRows`/`HiddenSize`/`SequenceLimit`/`ChunkSize`/`NeedsMrope`/`ImageInput` 等），在 `RegisterBuiltinGraphNodes()` 注册 `Register("<kind>", ...)`。`Launch` 模板方法固定三段，`Run` 不可覆盖；`Pipeline` 只面向能力查询编排，不 `dynamic_cast` 具体节点。

## 6. 与引擎的衔接（两个域都要知道的装载流程）

`MSLLMBuildModel / MSLLMBuildEmbedder` → `BuildEngine`（[engine.cc](../src/pipeline/engine.cc)）：
状态机检查（kGenerating→BUSY）→ `LoadEngineResources`（`LoadModelResources`：解析 manifest + 校验所有被引用资源存在）→ `ValidateEngineTask`（task 与 handle 类型一致）→ tokenizer 异步加载 → `LoadEnginePipeline` → `Pipeline::Compile`（Pipeline 自持 manifest / resources 拷贝；embedding 元数据由 API 层实时读取）→ truncate_dim 校验 → join tokenizer。

`embedding_table`（`src/graph/embedding_table.*`）：`options.embedding_format`（fp16/w4a16/s16s4）编码的主机侧查表；`token_embeds` 带 `table` 时节点查表写入，否则图内查表；`embedding_activation_scale` 仅 s16s4 必填。旧实现写死的 scale 改为 manifest 提供。

`mrope_table`（`src/graph/mrope_table.*`）：`BuildMropePositions` 按 HF `get_rope_index` 语义从 `request.position` 起推三元组；`ComposeMropeRows` 按 `mrope_section` 逐槽位选轴取列、后半重复前半。每次请求由 `OnPrepareRequest` 重建。

## 7. 已知风险与能力边界

已知风险与待确认事项**统一登记在 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 第 12 节**，本文不另设清单。与模型接入直接相关的几项（括号内为该表编号）：

- `per_step` 阶段必须位于 `stages` 末尾是约定，当前未强制校验，写错不报错（#2）。
- `role` 已按方向（输入 / 输出）校验，但不校验 `kind` 是否接受该 role（#18）；有 vision 图但漏写 `options.rope_type: mrope` 时静默退回 default RoPE（#19）。
- pipeline 省略 `bindings` 时 `sharing` 不会生效，需要时显式写 `"bindings": []`（#22）。
- 视觉标记字符串写死在 API 层（`embed.cc`），token id 已走 `request.image_tokens`（#6）。
- `generation.suppress_token_ids` 已解析与校验，但采样器暂不消费（#20）。
- DFlash 通过 predict / verify 两个顺序 `per_step` 阶段生成 batch；任意图回边仍不支持（#17）；cascade 金样 `text_cascade.json` 与量化 embedding 模型示例缺失（#21）。

## 8. 文档修订记录（旧文档与代码不一致的修正）

> 以下各条已核对代码并于 2026-12-03 修订完成：`GRAPH_PIPELINE.md` 与 `PROTOCOL.md` 已同步为代码实际行为。保留本表作为修订记录。

| # | 位置 | 旧文档说法 | 代码实际 |
|---|------|-----------|---------|
| 1 | GRAPH_PIPELINE.md §7.1/§10.1 | CreateStages「拒绝 per_step 阶段不在末尾」 | 无此校验（PROTOCOL 蕴涵规则 #12 自述「约定未强制」，见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 第 12 节 #2） |
| 2 | GRAPH_PIPELINE.md §6 | 自由函数 `RegisterGraphNode/CreateGraphExecutor` + 宏 `MSLLM_REGISTER_*` | 单例 `GraphNodeFactory` / `GraphExecutorFactory`（`Instance().Register/Create`），无宏；注册在首次 `Pipeline::Compile` 的 `std::call_once` |
| 3 | GRAPH_PIPELINE.md §2.1 等 | `Launch(io, ctx, gear)` 三参 | `Launch(size_t gear, PipelineContext *ctx)` 两参，io 全在 ctx |
| 4 | PROTOCOL.md 蕴涵规则 #10 | 「max_length 整除」校验在 `OnBuild` | 在 `LlmGraphNode::OnInit()`（llm_graph_node.cc L189 起，整除校验在 L251） |
| 5 | PROTOCOL.md 蕴涵规则 #7/#8 | 引用函数 `ParseInput` | 实际函数为 `ParseTensor`（graph_manifest.cc L258 起） |
| 6 | PROTOCOL.md R5 | 金样 `text_cascade.json` | `docs/examples/` 中不存在（[GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 第 12 节 #21） |
| 7 | （文档缺失项） | 未记载 | gear 档位下标按名字典序排列（`std::map`） |
| 8 | PROTOCOL.md / 注释 | `kind`「加载期报错」 | 解析期只查标识符语法，未注册 kind 在 Compile 期节点工厂报 `NOT_SUPPORTED` |
| 9 | GRAPH_PIPELINE.md / MSL_INTEGRATION.md | 曾由 pipeline 开关二选一，旧引擎保留作回退 | 2026-12-03 起为唯一实现：旧引擎全部删除（`src/pipeline/*.cc` API 层、`backend/common/backend.*`、`nnrt_backend.*`、`backend/nnrt/models/*`、`nnrt_embedding/nnrt_graph/nnrt_kvcache/nnrt_config`、`manifest/model_resource_loader.cc`），CMake 开关移除，相关 UT（test_llm_engine、test_mrope、test_nnrt_external_weight、test_s16s4_embedding、test_nnrt_embedding_dequant）一并移除 |

## 9. 文档地图

| 文档 | 管什么 |
|------|--------|
| [PROTOCOL.md](PROTOCOL.md) | .msl 容器字节格式、manifest 字段规范、角色注册表、导出者准则 R1–R5、蕴涵规则总表、旧格式附录 |
| [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) | GraphNode/Pipeline 执行架构、接口定义、流程与时序、已知风险与待确认事项（第 12 节，唯一登记处） |
| [DESIGN.md](DESIGN.md) | 第 4 节：A/B/C 三层分工与字段归属；第 5 节：LoRA 设计决策；附录 A：术语表 |
| [examples/manifest_template_annotated.md](examples/manifest_template_annotated.md) | 模板 manifest 全字段逐项注释（字段字典）与字段下沉迁移记录 |
| [docs/examples/](examples/) | 模板与金样 JSON（`manifest_template.json`、`qwen3_generation.json`、`qwen3_vl_embedding.json`） |
| skill `.claude/skills/device/lite-llm-msl-integration/` | 操作型 runbook：模型接入 / 后端接入步骤与检查清单 |
