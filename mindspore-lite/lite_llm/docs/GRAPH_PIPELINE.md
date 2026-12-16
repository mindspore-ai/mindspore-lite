# GraphNode / Pipeline 编排设计

> 状态：**已实现，且为唯一引擎实现**（代码在 `src/graph/`、`src/speculative/dflash/`、`src/pipeline/`、`src/backend/common/graph_executor.*`、`src/backend/nnrt/nnrt_graph_executor.*`）。
> 依赖 [PROTOCOL.md](PROTOCOL.md) 的 manifest（结构体与解析器在 `src/manifest/graph_manifest.{h,cc}`）。
> 旧引擎（`src/pipeline/*.cc`、`backend/common/backend.*`、`nnrt_backend`、`models/*` 等）已整体删除。
> 文末「待确认事项」中未标「已定」的条目仍按当前假设执行。

## 1. 目标与范围

- 三个组件：`InternalEngine` 直接持有一个 `Pipeline`（无独立 model 实例层），`Pipeline` 编排多个 `GraphNodeBase`，每个 `GraphNodeBase` 内部挂一个硬件相关的 `GraphExecutor`。
- `GraphNodeBase` 只与执行的 om 类型相关（`llm`、`vision` 等），与硬件无关，由 `graphs.<id>.kind` 选择；`GraphExecutor` 由 `graphs.<id>.backend` 从工厂创建。一个 `GraphNodeBase` 对应一个 `GraphExecutor`。
- 一个 model 可以有多个 `GraphNode`，它们的执行编排由 `Pipeline` 负责，编排逻辑来源于 msl 导出的 `graphs` / `pipelines` / `bindings`。
- 编排生成与所有可预先计算的量在 warming up（`Compile`）阶段固化，执行阶段不访问 manifest、不做字符串 / map 查找、不堆分配。
- 对外 C API（`include/llm/llm.h`、`include/llm/embed.h`）签名与状态机不变。
- **不写死原则**：msl 导出阶段和模型固有的属性一律不允许在代码中写死，根据模型推导。导出阶段决定的参数只从 manifest 读取，模型自带的属性（输出 shape、dtype、字节数）只从 executor 获取；读不到时 Build 失败，不退回代码里的默认值。

不在范围内：decode 循环与停止条件（留在 `pipeline/llm.cc`）、采样（DFlash target 的逐行采样与验证除外）、tokenizer、图片解码与预处理。

## 2. 整体结构

```mermaid
classDiagram
    direction TB

    class CAPI["对外 C API（不变）"] {
        <<interface>>
        +MSLLMBuildModel(h, path) MSLLMStatus
        +MSLLMStreamGenerate(...) MSLLMStatus
        +MSLLMBuildEmbedder(h, path) MSLLMStatus
        +MSLLMEmbed(...) MSLLMStatus
    }

    class InternalEngine {
        +unique_ptr~Pipeline~ pipeline
        +TokenizerBase tokenizer
        +Sampler sampler
        +InGraphSampler in_graph_sampler  图内采样导出时非空
    }

    class Pipeline {
        -vector~StagePlan~ stages_
        -vector~GraphNodeBase~ nodes_
        -unique_ptr~FeatureScatter~ scatter_  scatter_rows 运行态（组合，无绑定时为空）
        -int64_t chunk_size_ / context_limit_
        +Compile(config) MSLlmStatus
        +Reset() MSLlmStatus
        +RunPrompt(request, output) MSLlmStatus
        +RunStep(request, output) MSLlmStatus
    }

    class FeatureScatter {
        -vector~size_t~ slot_offsets_  scatter 槽位行偏移
        -vector~uint16_t~ buf_  特征缓冲（image-major）
        -vector~int32_t~ row_of_token_  绝对 token 位置 → 特征行
        +Plan(slot_rows, hidden, context_limit) MSLlmStatus
        +PrepareRequest(request) MSLlmStatus
    }

    class StagePlan {
        +string id
        +size_t node_index  节点下标（同 graph 共享）
        +IterationMode iterate
        +StageCondition when
        +size_t gear  档位下标
        +vector~InputPlan~ inputs
        +vector~CopyPlan~ copies  Launch 后由 Pipeline 执行
    }

    class GraphNodeBase {
        <<abstract>>
        #GraphExecutor executor_
        #GraphBuildPlan plan_
        +Init(decl, resources, device_id) MSLlmStatus
        +Build() MSLlmStatus
        +PrepareRequest(request) MSLlmStatus
        +Launch(gear, ctx) MSLlmStatus
        +Reset() MSLlmStatus
        +FeatureSource() / FeatureRows() / HiddenSize() 能力查询
        +SequenceLimit() / ChunkSize() / NeedsMrope() / ImageInput() 能力查询
        #OnInit() / OnBuild() / OnPrepareRequest(request)
        #OnPrepareInput(ctx, gear) / OnCollectOutput(ctx, gear)
    }

    class LlmGraphNode {
        +HiddenSize() / SequenceLimit() / ChunkSize() / NeedsMrope()
        +SetImageGrid(grid_h, grid_w)
        #OnPrepareRequest(request)  重建 mrope 位置表
        #OnPrepareInput(ctx, gear)  级联时跳过查表
    }
    class VisionGraphNode {
        +FeatureSource() / FeatureRows() / ImageInput()
        +GridHeight() / GridWidth()
        +OutputView(gear, index)  repeat 组输出给平面视图
        #OnInit()  逻辑输出→物理输出，压缩 output_consumes
        #OnPrepareInput(ctx, gear)  拷贝像素
    }

    class GraphNodeFactory {
        <<singleton>>
        +Instance() GraphNodeFactory&
        +Register(kind, creator) bool
        +Create(kind) GraphNodeBase
    }

    class GraphExecutor {
        <<interface>>
        新建接口，不继承也不包装 NnrtGraph
        +Build(plan) MSLlmStatus
        +Input(gear, index) ExecutorBuffer
        +Output(gear, index) ExecutorBuffer
        +Run(gear) MSLlmStatus
        +Reset() MSLlmStatus
        +AttachInput(index, tensor, buffer) MSLlmStatus  可选，sharing 借用方
        +InputTensor(gear, index) void*  可选，sharing 提供方
    }
    class GraphExecutorFactory {
        <<singleton>>
        +Instance() GraphExecutorFactory&
        +Register(backend, creator) bool
        +Create(backend) GraphExecutor
    }
    class NnrtGraphExecutor

    class PipelineContext {
        +PipelineRequest request
        +size_t position
        +feature views
    }

    CAPI ..> InternalEngine : 使用
    InternalEngine o-- Pipeline : 直持 unique_ptr
    Pipeline o-- Stage
    Pipeline o-- GraphNodeBase : 每 graph 一个
    Pipeline ..> GraphNodeFactory : Compile 期按 kind 调用
    GraphNodeFactory ..> GraphNodeBase : 创建
    GraphNodeBase <|-- LlmGraphNode
    LlmGraphNode <|-- DFlashGraphNode
    DFlashGraphNode <|-- DFlashTargetGraphNode
    DFlashGraphNode <|-- DFlashPredictGraphNode
    GraphNodeBase <|-- VisionGraphNode
    GraphNodeBase o-- GraphExecutor : 一对一，Build 期创建
    GraphNodeBase ..> GraphExecutorFactory : Build 期按 backend 调用
    GraphExecutorFactory ..> GraphExecutor : 创建
    GraphExecutor <|.. NnrtGraphExecutor
    Stage ..> PipelineContext : 读写
```

抽象只有两个：

| 抽象 | 扩展点 | 派生 |
|------|--------|------|
| `GraphNodeBase` | 节点类型的前后处理（`OnInit` / `OnBuild` / `OnPrepareRequest` / `OnPrepareInput` / `OnCollectOutput`）与能力查询（`FeatureSource` / `FeatureRows` / `HiddenSize` / `SequenceLimit` / `ChunkSize` / `NeedsMrope` / `SetImageGrid` / `ImageInput` / `GridHeight` / `GridWidth`），`Pipeline` 只面向能力查询编排，不 `dynamic_cast` 具体节点 | `LlmGraphNode`、`VisionGraphNode` |
| `GraphExecutor` | 硬件执行 | `NnrtGraphExecutor`（新实现，不包装 `NnrtGraph`）、测试用 `FakeGraphExecutor` |

关系约束：

- `InternalEngine`（engine_internal.h）1 → 1 `Pipeline`，引擎直接持有 `std::unique_ptr<Pipeline>`，无独立 model 实例层。
- `Pipeline` 1 → N `GraphNodeBase`，节点数量等于入口 pipeline 引用的 graph 数。
- `GraphNodeBase` 1 → 1 `GraphExecutor`，由节点的 `Build` 按 `GraphDecl.backend` 从工厂创建，节点不持有具体硬件类型。
- 节点与执行器分别注册：`kind` 决定节点类型，`backend` 决定执行器，两者组合不受限制。

### 2.1 Launch 模板方法

`Launch` 在基类固定为三段，派生类只覆盖前后处理钩子，`Run` 不可覆盖。档位下标由 `Stage` 传入，节点和执行器都不自行判断当前是 prefill 还是 decode。

DFlash target 的前后处理是例外。它在最后一个 prompt chunk 完成后将 `prefill_complete_` 置为真，后续调用执行 verify，`Reset` 清除该标记。

```text
GraphNodeBase::Launch(gear, ctx)
  1. OnPrepareInput(ctx, gear)       基类默认：按 InputPlan 直接写入 Build 期缓存的该档位输入地址
  2. executor_->Run(gear)            执行期唯一的虚调用
  3. OnCollectOutput(ctx, gear)      基类默认：读 Build 期缓存的该档位输出地址，写入 ctx
```

### 2.2 GraphExecutor 接口

新定义，不继承也不包装现有的 `NnrtGraph`，也不考虑 extendrt 的 `LiteGraphExecutor`。接口只表达当前设计需要的四件事：编译一个 om、按档位取张量、执行、清状态。
NNRT 的编译、张量创建、权重加载逻辑在 `NnrtGraphExecutor` 内重新实现。

```cpp
// 张量的静态属性，节点在 Build 期从 executor 取到并缓存
struct TensorAttr {
  std::vector<int64_t> shape;
  TensorDtype dtype = TensorDtype::kFp32;  // manifest 的可移植类型，节点只用它判断
  bool dtype_known = false;                // 后端报的类型没有 manifest 对应项时为 false，此类输出使 Build 失败
  int32_t native_dtype = 0;                // 后端自己的数据类型编码，NNRT 为 OH_NN_dtype，只用于日志
  size_t bytes = 0;                        // shape 各维乘积 × dtype 大小
  size_t ElementCount() const;
};

// 第 gear 个档位、第 index 个输入 / 输出张量。节点在 Build 期逐槽位取到并缓存，执行期不再调用
struct ExecutorBuffer {
  TensorAttr attr;
  void *data = nullptr;  // 主机侧可直接读写的地址，执行期借用
};

// Build 期的一个档位，下标与 GraphDecl.inputs / outputs 同序（repeat 已展开）
struct GearDesc {
  int64_t seq = 0;                         // 该档位的 seq，如 prefill = chunk_size，decode = 1
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<Feed> input_feeds;
  std::vector<TensorDtype> input_dtypes;
  std::vector<std::string> input_names;    // repeat 已展开；能报出张量名的后端用它校验
  std::vector<Consume> output_consumes;
  // 物理输出：manifest 的 repeat 组输出在 om 中打包为一个张量，节点 OnInit
  // 把本表压缩为物理顺序（组计为一）；逻辑输出经 OutputView 取平面视图
  std::vector<std::vector<int64_t>> output_shapes;  // DFlash 的可选逐档输出形状
  // msl 标了 inplace 的输入下标，按输入顺序：图就地写入并跨调用保留的状态（KV cache）。
  // executor 让各档位共用一个张量、把它同时作为图输出、Reset 时清零
  std::vector<size_t> inplace_inputs;
};

// 一个 graph 的来源，字段沿用现有 NnrtGraphSource 的含义，与具体 backend 无关。
// 两个编译选项取自 graphs.<id>.backend_options，代码里不设默认值
struct GraphExecutorSource {
  const ModelResources *resources;
  std::string model_entry;   // om 在 msl 包内的条目，或相对包根目录的路径（目录形态）
  std::string weight_entry;  // 外部权重文件名，图内自带权重时为空
  std::string weight_dir;    // 外部权重所在目录，相对包根目录
  int32_t device_id = 0;     // NNRT 找不到 HIAI_F 时的回退设备号
  bool extreme_performance = false;
  bool extract_sibling_weights = false;
};

// Build 的全部输入。只用于编译与前置校验，Build 返回后 executor 不再持有它
struct GraphBuildPlan {
  GraphExecutorSource source;
  std::vector<GearDesc> gears;
  // 所有档位共用一份常量的输入下标（如上传的 embedding 表）：executor 只建一个张量
  std::vector<size_t> shared_inputs;
  // 图间共享（manifest 的 sharing）的借用方输入下标：executor 不为这些槽位建张量，
  // Pipeline 在全部节点 Build 之后（AttachSharedInputs）用提供方节点的张量经 AttachInput 挂上，
  // 一块 buffer 服务全部档位。Pipeline 保证共享两端的角色 / 表 / dtype / shape 一致。
  // 借用方槽位若同时标 inplace（共享 KV cache），AttachInput 会一并把它的 inplace 回写
  // 输出别名到挂上的 tensor。
  std::vector<size_t> imported_inputs;
  // 输入不同而输出与上一次逐位相同时重跑一次（kirin9020 的视觉图），重跑仍相同则 Run 失败。
  // 由节点按 kind 设置，Pipeline 不感知
  bool retry_on_stale_output = false;
  std::vector<size_t> stale_outputs;       // 参与比较的输出下标
};

class GraphExecutor {
 public:
  virtual ~GraphExecutor() = default;

  // warming up：编译 om，按每个档位创建一组输入 / 输出张量，上传一次性权重。
  // 编译后先对 plan 做前置校验，再创建张量：
  //   - 输入的个数、shape、dtype 必须与 om 的输入描述一致，不一致直接失败
  //   - 输出的个数必须与 plan 声明一致（inplace 输入的回写输出另计）；dtype 以 om 为准，shape 可由 plan 按档位指定
  //   - 任一输出的 shape 或 dtype 从输出描述符读不到，Build 直接失败，不退回配置值
  virtual MSLlmStatus Build(const GraphBuildPlan &plan) = 0;

  // 第 gear 个档位的输入 / 输出张量，属性取自后端。gear 或 index 越界返回空结构
  virtual ExecutorBuffer Input(size_t gear, size_t index) = 0;
  virtual ExecutorBuffer Output(size_t gear, size_t index) = 0;

  // 用第 gear 个档位的输入张量组做硬件同步执行
  virtual MSLlmStatus Run(size_t gear) = 0;

  // 清跨调用保留的状态（KV cache）
  virtual MSLlmStatus Reset() = 0;

  // 以下两个是可选扩展（基类带默认实现），服务于图间输入共享（manifest 的 sharing）。
  // 把提供方节点的张量挂到本执行器第 index 个输入槽位（须在 plan.imported_inputs 中），
  // executor 不为它建张量、不拥有也不释放它；Build 之后、首次 Run 之前调用。
  // 不支持导入的后端保持默认实现，返回 NOT_SUPPORTED
  virtual MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer) {
    (void)index;
    (void)tensor;
    (void)buffer;
    return MSLLM_ERROR_NOT_SUPPORTED;
  }

  // 第 gear 档位第 index 个输入的后端张量句柄，由 sharing 的提供方节点交给借用方的 AttachInput；
  // 不暴露句柄的后端默认返回 nullptr
  virtual void *InputTensor(size_t gear, size_t index) {
    (void)gear;
    (void)index;
    return nullptr;
  }
};
```

msl 与 executor 的分工：

| 信息 | 来源 | 用途 |
|------|------|------|
| 每个档位的 `seq`、输入 shape、输入 feed / 输出 consume | msl | Compile 期创建张量的前置声明与校验 |
| 输入张量的实际 shape、dtype、字节数 | executor | 与 msl 声明比对，不一致则 Build 失败 |
| 输出张量的 shape、dtype、字节数 | executor | DFlash 可声明逐档输出 shape，见 2.3 |
| KV cache 输入（`inplace`）各档位共用一块内存，om 带回写输出时该张量同时作为图输出 | executor（按 `inplace_inputs`） | 档位间共享，跨调用保留，Reset 清零 |
| 一次性权重（如 `embedding_weight`） | msl 资源 | Build 期上传一次 |
| 图间共享输入（`pipelines[].sharing`） | msl 声明别名；`PlanSharing` 校验后登记为借用方的 `imported_inputs` | executor 不为该槽位建张量；Build 后经 `AttachInput` 挂接提供方 buffer，执行期零拷贝直读；借用方槽位若标 `inplace`（共享 KV cache），其 inplace 回写输出同时别名到该 tensor |

与原实现功能等价的约定：

| 原实现 | 新接口的对应 |
|--------|-------------|
| `NnrtGraph::Build` 编译 omc | `Build` |
| `CreateGenerationInputs` 创建 `prefill_inputs_` / `decode_inputs_` 两套张量 | `Build` 按 `gears` 逐档位创建 |
| `out_key_{layer}` 与 `past_key_{layer}` 是同一张量对象 | msl 在 `past_key_{layer}` 上声明 `"inplace": true`，`outputs` 不再列回写张量；`inplace_inputs` 里的槽位在各档位间指向同一块内存，om 带回写输出时排在声明输出之后、按输入顺序别名到该输入，由 executor 保证 |
| `embedding_weight` 从 prefill 组拷到 decode 组 | 节点把它列入 `shared_inputs`，executor 只建一个张量、所有档位共用，上传一次 |
| `WriteTensor` / `graph_.Run` | 节点直接写 `Input(gear, index)` 返回的地址，然后 `Run(gear)` |
| `ReadLogits` 等 | 节点直接读 `Output(gear, index)` 返回的地址 |
| `ReadModelVocab`：输出 shape 从 om 读，读不到退回 `vocab_size` | `Output(gear, index)` 返回 executor 创建的 buffer 属性。普通图使用 om 描述，DFlash 的逐档 shape 路径见下文；均无默认词表宽度兜底 |
| `history_` | 不进入 executor，位置只来自 `request.position` |
| 文本图 `source.extreme_performance = true`、视觉图 `source.extract_sibling_weights = true` | `graphs.<id>.backend_options` → `GraphExecutorSource`，由 `NnrtGraphExecutor::Build` 消费；msl 未声明时为 false |
| `CompileWithPlan` 里的 MRoPE 逐槽位取行 | `options.rope_type = mrope`，节点在 Build 期固化槽位表，见 5.3 |

### 2.3 DFlash 逐档输出 shape

[示例](examples/qwen3_dflash_generation.json)中的 target 复用同一张图，prefill 和 verify 的 logits 分别为
`[1, 64, 151936]` 和 `[1, 16, 151936]`。一次图级输出描述查询只返回一组形状，无法据此确定两个档位各自的分配大小。

[DFlashGraphNode::ConfigureExecutorPlan](../src/speculative/dflash/dflash_graph_node.cc) 按 gear 解析
`outputs[].shape`，写入 `GearDesc.output_shapes`。[NNRT](../src/backend/nnrt/nnrt_graph_executor.cc)
在 `CreateDeclaredOutput` 中先设置声明的 shape，再读回属性并分配张量。省略 shape 时沿用 OMC 描述。
实际 dtype 从 OMC 读取，executor 不与声明的 dtype 比对。

`CacheBuffers` 检查 logits 为 fp32、形状为 `[1, seq, vocab]`，并缓存各档位的 buffer。
读回刚设置的 shape 无法独立验证 OMC 各档的实际输出形状，见第 12 节 #1b。

## 3. 目录规划

```text
src/
  graph/                      新增
    graph_node_base.h / .cc   GraphNodeBase、PipelineContext、InputPlan、能力查询
    graph_node_log.h          节点层日志函数（GraphLogError）
    graph_node_factory.h/.cc  注册表（key = kind），并注册内置的 nnrt 执行器
    llm_graph_node.h / .cc    LlmGraphNode
    vision_graph_node.h / .cc VisionGraphNode
    embedding_table.h/.cc     量化 embedding 查表（逻辑拷贝自 nnrt_embedding）
    mrope_table.h/.cc         mrope 位置表（逻辑拷贝自 models/mrope.h）
  backend/common/
    graph_executor.h / .cc    GraphExecutor 接口 + 注册表（key = backend）
  backend/nnrt/
    nnrt_graph_executor.h/.cc NnrtGraphExecutor（新实现：NNRT 编译 / 张量 / 权重 / KV 张量）
    nnrt_wrapper / nnrt_log   执行器复用
  pipeline/
    pipeline.h / .cc          Pipeline、StagePlan、BindingPlan / CopyPlan、特征缓冲布局
                              （Pipeline 自持 manifest / resources 拷贝，无独立 model_instance 层）
    engine / llm / embed   对外 C API 实现
    engine_internal.h      InternalEngine（直持 std::unique_ptr<Pipeline>）
```

`src/CMakeLists.txt` 固定编译 `pipeline/*.cc` 与 `graph/*.cc`。旧引擎（`pipeline/*.cc` API 层、
`backend/common/backend.*` 契约、`nnrt_backend`、`models/*`、`nnrt_embedding`、`nnrt_graph`、`nnrt_kvcache`、
`nnrt_config`）已整体删除；其能力由 `graph/` 节点 + `NnrtGraphExecutor` 承接
（embedding 查表 → `graph/embedding_table`，mrope → `graph/mrope_table`，KV/权重 → executor 内部）。

## 4. 数据结构

### 4.1 请求与输出（执行期）

```cpp
struct PipelineImage {
  const uint16_t *data;   // 预处理后的像素值，shape 取自 vision graph 的 inputs
  size_t size;            // 字节数，必须等于 vision graph 的 image 输入的 shape × dtype 大小
  int32_t token_start;    // 在 input_ids 中的起始位置
  int32_t token_len;      // 必须等于 binding 推导出的 rows
};

struct PipelineRequest {
  const int32_t *input_ids = nullptr;
  size_t input_len = 0;
  int32_t position = 0;              // input_ids[0] 的绝对位置
  const PipelineImage *images = nullptr;
  size_t image_count = 0;
};

// 借用视图，下一次 Launch 前有效
struct PipelineOutput {
  const float *logits = nullptr;
  size_t logits_size = 0;  // 每行词表宽度
  size_t logits_rows = 1;
  const float *embedding = nullptr;
  size_t embedding_size = 0;
  const int32_t *generated_token_ids = nullptr;
  size_t generated_token_count = 0;
};
```

DFlash predict 通过 `logits` 和 `logits_rows` 传递整块候选分布。target 在 `OnPrepareInput` 中
跳过 anchor 行，对其余有效行取 argmax 并准备候选 embedding，在 `OnCollectOutput` 中通过 `SamplingParams::sample_logits`
逐行采样和验证。`llm.cc` 将该回调绑定到引擎的采样器，按顺序更新随机数状态与惩罚历史。
返回的 token 数组借用节点存储，可包含停止 token。生成循环在剩余预算内只消费首个停止 token 前的部分。

### 4.2 Compile 期固化的计划（执行期只读）

```cpp
// 各档位的 shape / feed / dtype / seq 已在节点的 Build 期求值并写入 GraphBuildPlan.gears
// （GearDesc，见 2.2 节），执行期只读

// 节点在 Build / OnBuild 期用 InputBuffer / OutputBuffer 取各档位张量地址，
// 缓存到节点自己的成员（如 embeds 槽、zero 槽），执行期不再查询执行器；
// 逻辑输出经 OutputView 读取——普通输出 1:1，repeat 组输出由节点给平面视图

// 一个输入槽位的填充方式，执行期 switch (feed) 即可，无字符串
struct InputPlan {
  size_t index;            // 图的输入槽位下标
  Feed feed;               // 喂数机制（kRequest / kTable / kScatter / kWhole / kConstant / kLora / kNone），来自 port spec 表
  bool bound = false;      // 被 scatter_rows binding 覆盖；passthrough 由 whole binding 填充，不会标记
  int32_t slot_delta_rows; // 相对基准槽（token_embeds 槽）的行偏移
};

struct StagePlan {
  size_t node_index;                     // Pipeline::nodes_ 下标；同一 graph 的多个 stage 共用一个节点
  IterationMode iterate;
  StageCondition when;
  size_t gear;                           // 本 stage 选中的档位在节点档位表中的下标
  std::vector<InputPlan> inputs;         // 与 GraphDecl.inputs 同序
  // 本 stage 启动后执行的拷贝（binding 编译产物），由 Pipeline 统一执行
  std::vector<CopyPlan> copies;
};

// 一条运行时拷贝：源节点逻辑输出（经 OutputView，repeat 组输出取对应平面视图）
// → scatter_rows 写特征缓冲的槽位块，whole 整块写目标输入
struct CopyPlan {
  size_t from_node, from_gear, from_output;
  size_t to_node, to_gear, to_input;
  size_t dst_offset;       // scatter_rows：相对单图特征块；whole：0
  size_t count;            // uint16 元素
  BindingMode mode;        // scatter_rows / whole
};
```

## 5. Pipeline 接口

### 5.1 prefill / decode 的设计

prefill 和 decode 是同一个 graph 的两个 stage，共用同一个 `GraphNode` 和同一个 `GraphExecutor`，区别只在档位。以 generation 为例：

```json
"stages": [
  { "id": "prefill", "graph": "text", "gear": "prefill", "iterate": "per_chunk" },
  { "id": "decode",  "graph": "text", "gear": "decode",  "iterate": "per_step" }
]
```

| 原实现 | 新设计 |
|--------|--------|
| `phase = kPrefill` / `kDecode` 枚举 | stage 的 `iterate`：`per_chunk` 归 `RunPrompt`，`per_step` 归 `RunStep` |
| `SingleGraphDecoder`（一个 omc） | 一个 `LlmGraphNode`，挂一个 `GraphExecutor` |
| `prefill_inputs_` / `decode_inputs_` 两套张量 | executor 在 `Build` 期按 `gears` 创建的两套张量组 |
| `RunChunks` 的分块循环 | `Pipeline::RunPrompt` 对 `per_chunk` stage 的循环 |
| backend 内部的 `history_` | `PipelineRequest.position`，由 `llm.cc` 传入 |

两个 stage 引用同一个节点，所以 `Pipeline` 持有的节点数等于 graph 数，不是 stage 数。

两种档位的输入规则可以统一，`seq` 取自 stage 档位求值后的 shape：

| 输入 | prefill（块内） | decode | 统一规则 |
|------|-----------------|--------|----------|
| `valid_seq_len` | 块起始偏移 `k × chunk_size` | 历史长度 | `position` |
| `lmhead_idx` | `valid - 1` | `0` | `valid - 1`（decode 的 `valid = 1`） |
| `inputs_embeds` | 查表，不足一块右侧补 0 | 写入该 token 一行 | 从 `position` 起查 `valid` 行，右侧补 0 到 `seq` |
| `rope_cos` / `rope_sin` | 表的 `[start, start + cs)` 行 | 表的历史行 | 按 `options.rope_type` 取行，见 5.3 |
| `attention_mask` | 表的 `[start, start + cs)` 行 | 表的历史行 | 表的 `[position, position + seq)` 行 |
| `embedding_weight` | 常量 | 共用 prefill 组 | `Build` 期上传一次 |
| `past_key/val` | KV 张量 | 同一批张量 | executor 持有，跨调用保留 |

`valid_seq_len` 的含义是设备端 `MsScatterND` 的全局写入偏移，图内用它决定 KV 写到哪一行。

需要保持一致的行为：

- logits 只取最后一块（原实现全部块跑完才读）。
- 最后一块不足 `chunk_size` 时，embeds 补 0，rope 和 mask 仍取满 `chunk_size` 行，因此要求 `max_length % chunk_size == 0`。
- `RunStep` 要求 `input_len == 1`。
- embedding 模型只有 prefill 档位，没有 `per_step` stage，`RunStep` 返回 `INVALID_ARGS`。
- `Reset` 清 KV cache，开始新序列前调用。

### 5.2 接口定义

```cpp
struct PipelineConfig {
  const GraphManifest *manifest;
  const ModelResources *resources;
  int32_t npu_device_id;
};

class Pipeline {
 public:
  // warming up：解析入口 pipeline、创建并编译全部节点、固化计划、预分配 buffer。
  // 完成后执行期不再访问 manifest。
  MSLlmStatus Compile(const PipelineConfig &config);

  // 清 KV cache 与节点状态，开始新序列前调用
  MSLlmStatus Reset();

  // 跑 prompt 段（所有 iterate != per_step 的 stage，按序）
  MSLlmStatus RunPrompt(const PipelineRequest &request, PipelineOutput *output);

  // 跑 step 段（所有 iterate == per_step 的 stage）；要求 input_len == 1；无 per_step 阶段时返回 INVALID_ARGS
  MSLlmStatus RunStep(const PipelineRequest &request, PipelineOutput *output);
};
```

位置约定：`PipelineRequest.position` 是唯一的位置来源。执行期任何组件不再自行维护历史长度，executor 只保留 KV cache 张量。
`RunPrompt` 的每块位置为 `request.position + 块下标 × chunk_size`，`RunStep` 的位置为 `request.position`。MRoPE 的位置三元组也由 `request.position` 与 `request.images` 推出，见 5.3。

调用约定：

| 任务 | 调用序列 |
|------|----------|
| generation | `Reset` → `RunPrompt` → 消费已确认的 token →（将最后一个 token 喂给 `RunStep` → 消费下一批）* |
| embedding（纯文本） | `Reset` → `RunPrompt` |
| embedding（多模态） | `Reset` → `RunPrompt`，`when = has_images` 的 stage 自动执行 |

图间输入共享（manifest `pipelines[].sharing`）：把提供方 stage 的某个输入同时给借用方 stage 直读（借用方槽位若标 `inplace` 则原地写回），与 binding 的区别是不做拷贝。`Compile` 期 `PlanSharing` 逐条校验——提供方 stage 必须先于借用方、两者不能是同一个 graph、输入名存在且两端列表等长、该输入在两端所有档位求得的 shape 完全一致、借用方同一槽位只能被共享一次——通过后把提供方的输入登记为跨档位共享（`shared_inputs`，各档位同一张量），把借用方的槽位登记为 `imported_inputs`（executor 不建张量）。全部节点 Build 完成后 `AttachSharedInputs` 按借用方 stage 顺序取提供方 gear 0 的 `InputTensor` / `InputBuffer`，经借用方节点的 `AttachInput` 挂到对应槽位；提供方给不出后端张量句柄时 Compile 返回 `NOT_SUPPORTED`。

### 5.3 rope 取行模式

由 msl 的 `options.rope_type` 决定，两种模式都保留原实现的行为。

| `rope_type` | 原实现 | 每个 token 的取行 |
|-------------|--------|-------------------|
| `default`（默认） | `SingleGraphDecoder` | 表的 `[position, position + seq)` 连续行，整块拷贝 |
| `mrope` | `Qwen3VlEmbeddingModel` + `models/mrope.h` | 槽位 `s` 取「该槽位所属轴的位置」那一行的第 `s` 列，后半 `head_dim / 2` 重复前半 |

`mrope` 模式的位置三元组沿用 `BuildMropePositions` 的算法（HF `get_rope_index` 语义），只把起点从 0 改为 `request.position`：

- 文本 token：`t == h == w`，三轴同时递增。
- 图片内第 `i` 个 token：`t = base`，`h = base + i / grid_w`，`w = base + i % grid_w`；`grid_h` / `grid_w` 取自视觉图 `pixel_values` 输入的 `image` 几何。
- 一张图片之后位置基准前进 `max(grid_h, grid_w)`。
- `RunStep` 只有一个 token，三元组为 `(position, position, position)`，与表的第 `position` 行等价。

Compile 期固化、执行期只读的内容（全部归属 `LlmGraphNode`，经请求级 `OnPrepareRequest` 钩子在每次
`RunPrompt` / `RunStep` 前重建，`Pipeline` 不感知）：

| 内容 | Build 期 | 执行期 |
|------|----------|--------|
| 槽位 → 轴的映射 `slot_axis_[s]` | 按 `options.mrope_section` 算一次 | 查表 |
| 位置三元组 buffer | 按 `dims.max_length` 预分配 | `OnPrepareRequest` 按 `request` 填一次，块内按下标取 |
| rope 表指针与行宽 | 从资源取 | 直接寻址 |

`default` 模式不分配三元组 buffer，也不算槽位表。

与原实现保持一致的补齐规则：

- `default`：最后一块不足 `chunk_size` 时 rope 和 mask 仍取满 `chunk_size` 行。
- `mrope`：只写 `valid` 行，其余行保持为 0（原 `PrepareRows` 先清零再写前 `valid` 行）。原实现的纯文本路径对同一个模型是取满行的，两种做法只在补齐的 token 上不同。

msl 里 `options.rope_type = mrope` 时必须有带 `image` 几何的输入，否则解析失败。

### 5.4 多模型级联的可扩展性

**单个 om 的 llm 模式适用**：一个 `LlmGraphNode` 挂一个 `GraphExecutor`，prefill / decode 两个 stage 引用同一个节点、共享 KV cache 张量，行为与原 `SingleGraphDecoder` 等价，见 5.1。

**多模型级联（已覆盖的部分）**：

- `Pipeline` 是通用的 stage 序列，不限制 graph 数量；节点按 `kind`、执行器按 `backend` 分别注册，新增模型类型只需新增节点文件并注册。
- 每个 graph 自带 `backend` 与 `device_id`，级联的各个模型可以落在不同硬件上。
- Compile 期固化的 `Stage` / `CopyPlan` 与 graph 数量无关。
- binding 有两种模式（见 `PROTOCOL.md` 的 bindings 一节）：`scatter_rows`（视觉 → 文本，按图片 span
  散射行，多视觉图可各自作为源，槽位按行偏移布局）与 `whole`（整张量直拷，om 级联）。
  级联的下游文本图用 `passthrough` 输入替代 `token_embeds`，节点不做 token 查表、不需要 embedding 表。

**现有能力覆盖不到的场景**：

| 场景 | 现状 | 缺口 |
|------|------|------|
| 视觉 → 文本（多 om 流水线） | 可用 | 无，`scatter_rows` 即为此设计 |
| 多视觉图喂同一文本图 | 可用 | 无，`scatter_rows` 支持多源，槽位按行偏移寻址 |
| 多 LLM 级联（prefill） | 可用 | 无，`whole` 模式整张量直拷到下游 `passthrough` 输入 |
| 多 LLM 级联（decode） | 需要采样节点 | `Pipeline` 不采样，A 的 logits 要先变成 B 的 token；且 `per_step` 阶段按约定位于 `stages` 末尾（当前未强制校验），两个模型不能交替 step |
| 多模型输出 | 需扩展输出结构 | DFlash 通过 `PipelineOutput.logits` 传递 draft logits，尚无独立的 reward 分数等槽位 |
| 投机解码（draft + verify） | DFlash 已支持 | predict / verify 顺序执行，target 后处理返回已确认 batch，下一次请求带回 anchor 与有效位置 |

以上缺口只影响多模型级联，单个 om 的 llm 模式与多模态 embedding 不受影响。对应待确认项见第 12 节的 15、16、17。

## 6. 工厂

两个独立的单例注册表，各自只管一个维度。注册统一写在 `graph_node_factory.cc` 的 `RegisterBuiltinGraphNodes()`，由 `Pipeline::Compile` 首次执行时的 `std::call_once` 触发——不是静态初始化，后端与节点的编译产物必须被最终可执行链接到，注册才会发生。没有 `MSLLM_REGISTER_*` 注册宏。

### 6.1 节点工厂：key = kind

```cpp
using GraphNodeCreator = std::function<std::unique_ptr<GraphNodeBase>()>;

// graph_node_factory.h；类内 map + mutex，不受静态初始化顺序影响
class GraphNodeFactory {
 public:
  static GraphNodeFactory &Instance();
  // 重复注册返回 false 并保留首次注册；空 kind 或空 creator 返回 false
  bool Register(const std::string &kind, GraphNodeCreator creator);
  // 未注册的 kind 返回 nullptr，调用方转为 MSLLM_ERROR_NOT_SUPPORTED
  std::unique_ptr<GraphNodeBase> Create(const std::string &kind);
};
```

内置注册（`RegisterBuiltinGraphNodes()` 内逐个调用 `Register`）：

| kind | 实现 |
|------|------|
| `llm` | `LlmGraphNode` |
| `vision` | `VisionGraphNode` |
| `dflash_target` | `DFlashTargetGraphNode` |
| `dflash_predict` | `DFlashPredictGraphNode` |

### 6.2 执行器工厂：key = backend

```cpp
using GraphExecutorCreator = std::function<std::unique_ptr<GraphExecutor>()>;

// graph_executor.h；结构与节点工厂相同
class GraphExecutorFactory {
 public:
  static GraphExecutorFactory &Instance();
  bool Register(const std::string &backend, GraphExecutorCreator creator);
  // 未注册的 backend 返回 nullptr，调用方转为 MSLLM_ERROR_NOT_SUPPORTED
  std::unique_ptr<GraphExecutor> Create(const std::string &backend);
};
```

内置注册（与节点注册写在同一个 `RegisterBuiltinGraphNodes()`，保证执行器随节点一起链接）：

| backend | 实现 |
|---------|------|
| `nnrt` | `NnrtGraphExecutor` |

### 6.3 使用约定

- `Pipeline::Compile` 按 `graphs.<id>.kind` 从节点工厂创建节点；节点的 `Build` 按 `graphs.<id>.backend` 从执行器工厂创建执行器。
- 同一个 `kind` 可以搭配任意已注册的 `backend`，同一个 `backend` 也可以搭配任意已注册的 `kind`，组合不需要单独注册。
- `kind` 字段解析期只校验标识符语法，不查注册表；未注册的 `kind` 在 `Pipeline::Compile` 期由节点工厂报 `NOT_SUPPORTED`，未注册的 `backend` 在节点 `Build` 期由执行器工厂报。
- 新增节点类型或新增硬件都只需新增文件并在 `RegisterBuiltinGraphNodes()` 写一行 `Register`，`Pipeline` 与 API 层（`engine_internal.h` 直持 `Pipeline`）不改；注意新目标必须能被链接进来。

## 7. 流程图

### 7.1 Build（warming up）

```mermaid
flowchart TD
    A[MSLLMBuildModel / MSLLMBuildEmbedder] --> B[LoadModelResources + ParseGraphManifest]
    B -->|失败| E1[kMSLLM_ERROR_MODEL_LOAD]
    B --> C{manifest.task 与 handle 类型一致?}
    C -->|否| E1
    C -->|是| D[Pipeline::Compile]
    D --> D1[取入口 pipeline = pipelines.model.task]
    D1 --> D3[CreateStages：逐 graph GraphNodeFactory.Create kind + Init<br/>逐 stage 固化 id / 节点下标 / 档位下标 / InputPlan]
    D3 -->|kind 未注册| E2[NOT_SUPPORTED]
    D3 --> D2[PlanSharing：sharing[] 校验后登记<br/>提供方 → shared_inputs，借用方 → imported_inputs]
    D2 -->|校验失败| E3[INVALID_ARGS]
    D2 --> D6[PlanBindings：逐 binding 编译 BindingPlan<br/>scatter_rows 槽位块 / whole 整张量]
    D6 --> D6a[mrope 节点接视觉网格]
    D6a --> D3b[逐节点 Build：GraphExecutorFactory.Create backend]
    D3b -->|backend 未注册| E2
    D3b --> D4[node.Build：按 gears 逐档位求值 shape<br/>executor 编译 omc / 创建各档位张量组 / 上传权重]
    D4 -->|失败| E1
    D4 --> D4a[AttachSharedInputs：提供方 InputTensor / InputBuffer<br/>→ 借用方 AttachInput]
    D4a -->|无后端句柄 / 不支持| E2
    D4a --> D7[FinishBindings：固化特征缓冲槽位布局<br/>BindingPlan → 各 stage CopyPlan]
    D7 --> F[kReady]
```

### 7.2 RunPrompt

```mermaid
flowchart TD
    S["RunPrompt(request)"] --> PR["逐节点 PrepareRequest<br/>（llm 节点重建 mrope 位置表）"]
    PR --> V{"校验 request<br/>span 长度 == 基准槽行数<br/>图片 token 位置有序"}
    V -->|失败| E1["INVALID_ARGS"]
    V --> L1["遍历全部非 per_step 的 stages_"]
    L1 --> W{"when == has_images<br/>且无图片?"}
    W -->|是| L1
    W -->|否| M{"iterate?"}
    M -->|per_image| I1["逐图片：Launch 后执行该 stage 的 copies<br/>（scatter_rows 写槽位块）"]
    M -->|per_chunk| I2["按档位 seq 分块<br/>块位置 = position + k × chunk<br/>逐块：Launch 后执行 copies"]
    M -->|once| I3["Launch 后执行 copies"]
    I1 --> O
    I2 --> O
    I3 --> O
    O["收集 consume = logits / embedding 的输出到 PipelineOutput"]
    O --> L1
```

### 7.3 RunStep

```mermaid
flowchart TD
    S["RunStep(request, input_len = 1)"] --> PR["逐节点 PrepareRequest"]
    PR --> L["遍历 stages_ 中 per_step 的阶段"]
    L --> I["Launch（档位 = decode），后执行 copies"]
    I --> O["logits 写入 PipelineOutput"]
```

## 8. 时序图

### 8.1 generation

```mermaid
sequenceDiagram
    autonumber
    participant API as llm.cc
    participant P as Pipeline
    participant S as Stage
    participant N as LlmGraphNode
    participant X as GraphExecutor

    Note over API,P: llm.cc 经 InternalEngine::pipeline 直调（无独立 model 实例层）
    API->>P: Reset()
    API->>P: RunPrompt(input_ids, position=0)
    P->>N: PrepareRequest(req)（重建 mrope 位置表）
    loop stage prefill，per_chunk
        P->>N: Launch(gear = prefill, ctx)
        N->>N: OnPrepareInput（feed 填充，位置 = position + k × chunk）
        N->>X: Run(gear)
    end
    P-->>API: logits 视图
    loop 采样 → 喂回，直到 EOS
        API->>P: RunStep({token}, position)
        P->>N: Launch(gear = decode, ctx)
        N->>X: Run(gear)
    end
```

### 8.2 多模态 embedding

```mermaid
sequenceDiagram
    autonumber
    participant API as embed.cc
    participant P as Pipeline
    participant V as VisionGraphNode
    participant N as LlmGraphNode

    API->>API: 图片解码 + 预处理，标记展开为 PipelineImage
    API->>P: RunPrompt(input_ids, images)
    P->>N: PrepareRequest(req)（重建 mrope 位置表）
    loop stage vision，when=has_images，per_image
        P->>V: Launch(gear, ctx)
        P->>P: 执行 vision stage 的 copies：槽位块写入特征缓冲
    end
    loop stage prefill，per_chunk
        P->>N: Launch(gear = prefill, ctx)
        N->>N: OnPrepareInput：查表 + 按 image_row 散射槽位块
        N-->>P: embedding 写入 PipelineOutput
    end
    API->>API: truncate / L2 归一化
```

## 9. Compile 期固化 vs 执行期

| 内容 | warming up（Compile） | 执行期 |
|------|----------------------|--------|
| 节点创建与编译 | 按 `kind` 创建节点，`Build` 内按 `backend` 创建执行器并编译 | 只调 `Launch` |
| stage 顺序 | 展开为 `vector<StagePlan>`，`iterate == kPerStep` 的为 step 段 | 按声明顺序遍历 |
| 输入 shape | `ResolveInputShapes` 对每个档位求值为整数 | 直接使用 |
| 输入填充路径 | 每个槽位固化 `InputPlan`（feed 枚举 + 绑定标记 + 槽位行偏移） | `switch (feed)` 写入 |
| 档位与输入张量组 | 对每个档位求值 shape、创建该档位的输入张量组、固化 `seq` | 按 stage 的 `gear` 取张量组 |
| 位置 | 无（由请求给出） | 只读 `request.position` |
| binding | `PlanBindings` / `FinishBindings` 编译为 `CopyPlan`（源/目标节点与档位下标、偏移、字节数、mode） | 每次 `Launch` 后由 Pipeline 执行：`scatter_rows` 写特征缓冲槽位块，`whole` 写目标节点输入张量 |
| sharing（图间输入别名） | `PlanSharing` 校验并登记 `SharedPair`：提供方输入进 `shared_inputs`（各档位同一张量），借用方槽位进 `imported_inputs`；`AttachSharedInputs` 经 `AttachInput` 挂接提供方 gear 0 的张量 | 无拷贝：借用方直接读提供方的张量 |
| 中间特征 buffer | 布局固化（`FeatureScatter::Plan`）：各 scatter 槽按其源行数累计行偏移，`stride = 总行数 × hidden`；`base_rows` = 基准槽（token_embeds 槽）源行数 | 按 `request.image_count × stride` 增长分配，容量保留复用 |
| 分块步长 | 固化 `chunk_size_` | 只算循环次数 |
| stage / binding / tensor 名称 | 只用于校验 | 不保留 |

执行期每个 stage 的虚调用只有一次 `Launch` 和一次 `Run(gear)`，其余为直接调用。
`per_chunk` 的块数与 `per_image` 的次数由请求决定，只能在执行期计算，其中只有循环次数是变量，分块步长已固化。

档位下标在 Compile 期按档位名的字典序固化（`std::map` 遍历序）：`{"prefill": ..., "decode": ...}` 的实际下标是 `decode = 0`、`prefill = 1`。stage 只写档位名，由 `CreateStages` 换算，manifest 书写顺序不影响运行时；但调试日志与测试构造 `GearDesc` 时按下标。

## 10. 函数调度关系

```text
MSLLMBuildModel / MSLLMBuildEmbedder          // 签名不变
└─ BuildEngine                                // engine.cc；状态机检查 → LoadEngineResources → ValidateEngineTask
   ├─ LoadModelResources / ParseGraphManifest    // 解析 manifest 并校验被引用资源存在
   └─ LoadEnginePipeline                       // engine.cc；构造 PipelineConfig（引擎直持 Pipeline，无 model 实例层）
      └─ Pipeline::Compile                     // warming up 入口，固化全部编排
         ├─ CreateStages                       // 按 kind 创建节点并 Init，
         │                                     // stage.gear 名 → 档位下标，inputs[].feed → InputPlan
         ├─ PlanSharing                        // sharing[] → SharedPair：提供方登记 shared_inputs，
         │                                     // 借用方登记 imported_inputs（executor 不建张量）
         ├─ PlanBindings                       // bindings[] → BindingPlan（名称换算为下标）
         ├─ SetImageGrid                       // mrope 节点接第一个视觉源的合并网格几何
         ├─ GraphNodeBase::Build               // 每节点一次：求值各档位 shape，创建执行器并编译
         │  ├─ BuildPlan                       // 对本图每个档位 ResolveInputShapes → GraphBuildPlan
         │  └─ GraphExecutor::Build            // 硬件相关：编译 omc / 按档位创建张量组 / 权重上传
         ├─ AttachSharedInputs                 // 提供方 InputTensor / InputBuffer → 借用方 AttachInput
         └─ FinishBindings                     // 固化特征缓冲槽位布局，BindingPlan → 各 stage 的 CopyPlan

RunGeneration                                 // llm.cc；decode 循环保留在此
├─ PrepareGeneration                          // 编码 prompt → pipeline->Reset() → 采样器复位
└─ StepForward(e->pipeline, tokens, position, prompt, …)   // 首块 prefill，其后 decode
   ├─ Pipeline::RunPrompt                     // prompt = true：跑 prompt 段
   └─ Pipeline::RunStep                       // prompt = false：跑 step 段
      └─ RunStages                            // 按 iterate / when 驱动各 stage
         └─ LaunchChunk                       // 填 PipelineContext → Launch → 执行本 stage 的 copies
            ├─ GraphNodeBase::Launch          // 模板方法：Prepare → Run → Collect，档位下标由 stage 传入
            │  ├─ OnPrepareInput              // 虚钩子，派生类可覆盖；基类按 InputPlan 写该档位输入张量
            │  ├─ GraphExecutor::Run(gear)    // 纯虚，不可覆盖，执行期唯一的虚调用
            │  └─ OnCollectOutput             // 虚钩子，派生类可覆盖
            └─ 执行 stage.copies              // scatter_rows 写特征缓冲槽位块，whole 写目标节点输入张量

EvaluateEmbedSample                           // embed.cc；纯文本与多模态走同一条路径
└─ RunEmbedding                               // 构造 PipelineRequest（可带 images）
   └─ Pipeline::RunPrompt
      └─ （同上）
```

### 10.1 函数说明

| 函数 | 职责 |
|------|------|
| `Pipeline::Compile` | 读取入口 pipeline，创建并编译全部节点，把 manifest 的声明换算为下标化的计划。只调一次。 |
| `CreateStages` | 按 `graphs.<id>.kind` 从节点工厂创建节点并 `Init`；把 stage 的 `gear` 档位名换算为节点档位表下标（下标按档位名字典序，见第 9 节），把 `inputs[].feed` 固化为 `InputPlan` 并标记被 binding 覆盖的槽位。`per_step` 位于 `stages` 末尾是约定，当前不在此处校验（见第 12 节 #12）。 |
| `PlanBindings` | 把 binding 的 stage / output / input 名称换算为下标，生成 `BindingPlan`。`expand` 是纯文本替换：`from.output` 与 `to.input` 里的 `{var}` 用同一下标同步替换，展开成 `count` 条普通边，每条占自己的槽位；pipeline 不知道「平面切片」的存在 |
| `PlanSharing` | 校验 `pipelines[].sharing`（提供方 stage 先于借用方、不同 graph、输入名存在且两端列表等长、该输入在两端所有档位 shape 一致、借用方槽位只被共享一次），登记 `SharedPair`，并调各节点 `ShareInputs`：提供方输入进 `shared_inputs`，借用方槽位进 `imported_inputs`。 |
| `AttachSharedInputs` | 全部节点 Build 之后按借用方 stage 顺序取提供方 gear 0 的 `InputTensor` / `InputBuffer`，经借用方节点的 `AttachInput` 挂接；提供方给不出后端句柄时返回 `NOT_SUPPORTED`。 |
| `FinishBindings` | 按各特征源的输出行数固化特征缓冲槽位布局（组合的 `FeatureScatter`：各槽按源行数累计行偏移、`stride`、基准槽的 `base_rows`），把 `BindingPlan` 编译为各 stage 的 `CopyPlan`。 |
| `PrepareRequest` | 校验序列范围与 image span（span 长度须等于基准槽源行数且按顺序排列），特征缓冲按请求数量增长分配（容量保留），并调各节点的 `OnPrepareRequest`（如重建 mrope 位置表）。 |
| `RunStages` | 按 `iterate` 决定每个 stage 的调用次数，按 `when` 决定是否跳过。 |
| `LaunchChunk` | 为一次启动填充 `PipelineContext`，调 `GraphNodeBase::Launch`，随后执行该 stage 固化的 `copies`：`scatter_rows` 把源输出的行写入特征缓冲槽位块，`whole` 整张量写目标节点的输入张量。 |
| `GraphNodeBase::BuildPlan` | 对本图每个档位调用 `ResolveInputShapes` 把维度表达式求值成整数，记下该档位的 `seq`，生成 `GraphBuildPlan`。 |
| `GraphNodeBase::Build` | 按 `GraphDecl.backend` 从执行器工厂创建执行器，一对一挂载，调 `GraphExecutor::Build`，再用 `Input` / `Output` 把各档位的张量地址缓存。节点本身不依赖具体硬件。 |
| `GraphNodeBase::Launch` | 模板方法，固定三段，`Run` 不可覆盖。档位下标由 `Stage` 传入并透传给执行器。 |
| `GraphExecutor::Run(gear)` | 用第 `gear` 个档位的输入张量组做硬件同步执行，唯一的后端调用点，也是执行期唯一的虚调用。 |

## 11. 硬编码迁移表

| 现有硬编码 | 现位置 | 新归属 |
|-----------|--------|--------|
| prefill / decode 用 `phase` 枚举区分 | `pipeline/llm.cc` `StepForward` | `RunPrompt` / `RunStep`，由 `iterate` 决定 |
| backend 内部维护的 `history_` | `backend/nnrt/models/single_graph_decoder.cc` | 去掉，唯一位置来源为 `PipelineRequest.position` |
| `Embed` 与 `EmbedMultimodal` 两条路径 | `pipeline/embed.cc` | 统一为 `RunPrompt`，有无图片由 stage 的 `when` 决定 |
| 视觉 → 文本的顺序与散射 | `backend/nnrt/models/*` | `pipelines.embedding.stages` + `bindings` |
| 固定下标 `kIdx*`、按 `num_layers` 推导 I/O | `backend/nnrt/models/*` | `GraphDecl.inputs / outputs`（`repeat` 已展开） |
| 档位 shape | `backend/nnrt` | `gears` + `stage.gear` → `GraphBuildPlan` 档位描述 |
| 按 task / 模型名选实现 | `backend/nnrt/nnrt_backend.cc` | `graphs.*.kind` → `GraphNodeFactory`；`graphs.*.backend` → `GraphExecutorFactory` |
| 视觉标记字符串 `<\|vision_start\|>` 等 | `pipeline/embed.cc` | 待确认，见第 12 节 |
| decode 循环、停止条件 | `pipeline/llm.cc` `RunGeneration` | 不动 |

## 12. 待确认事项

以下各项在编码前需要定稿；未定稿前按「当前假设」执行。

本表是已知风险与待确认事项的**唯一登记处**：#18–#21 由原 `MSL_INTEGRATION.md` 风险表并入，其它文档只引用本表，不另设风险清单。

| # | 问题 | 当前假设 |
|---|------|----------|
| ~~1a~~ | `max_length % chunk_size == 0` 的校验位置 | 已定：`chunk_size` 不再是 manifest 独立字段，由 `LlmGraphNode` 在 `OnInit`（Compile 期）校验「各档位的 `seq` 整除 `dims.max_length`」 |
| 1b | 动态输出的档位形状与容量 | 当前 DFlash 按声明设置逐档 shape，读回描述符未独立校验 OMC 各档输出。目标是由后端提供可靠的逐档属性；运行后查询还需解决分配容量与节点缓存刷新，见 2.3 |
| 2 | `per_step` 阶段必须位于 `stages` 末尾 | 约定接受，但当前未强制校验：多个 `per_step` 会顺序进入 decode 段，写错不报错（与 PROTOCOL 蕴涵规则 #12 同步） |
| ~~3~~ | 中间特征缓冲的尺寸如何确定 | 已定：各 scatter 槽按其源行数累计行偏移，多视觉图可各自作为源；`FeatureScatter` 的 `base_rows` = 基准槽（喂 `token_embeds` 的绑定；没有时取第一条 `scatter_rows` 绑定）的源行数，span 长度必须等于它；缓冲按 `request.image_count × stride` 增长分配、容量保留，不设 `max_images` 上限字段 |
| ~~4~~ | `Backend` / `BackendFactory` / `NNRTBackend` / `models/*` 是否整体退役 | 已定：退役。保留 `src/backend/` 目录结构，`NnrtGraphExecutor` 放在 `backend/nnrt/`，去留见第 3 节；测试的 `FakeBackend` 改为 `FakeGraphExecutor` |
| 5 | 图片解码与预处理的位置 | 留在 API 层（`embed.cc`），`Pipeline` 只接收像素值 |
| 6 | 视觉标记字符串的来源 | 未定。当前仍留在 API 层（`embed.cc` 写死 `<\|vision_start\|>` 等字符串）；token id 已走 `pipelines.<task>.image_tokens`。是否把字符串也放进 manifest 需要定 |
| ~~7~~ | `src/graph/` 是否需要调整 `src/CMakeLists.txt` 的 glob 范围 | 已定：`src/CMakeLists.txt` 无条件 GLOB `pipeline/*.cc` + `graph/*.cc`（pipeline 开关已删除，为唯一引擎） |
| 15 | ~~binding 的新模式~~ | 已定：`BindingMode = scatter_rows | whole`。`whole` 为整张量直拷，目标输入 `feed = passthrough`（节点不写、不需要 embedding 表），支持 om 级联与多视觉图源。拷贝统一为 `CopyPlan`，由 Pipeline 在每次 Launch 后执行 |
| 16 | 多模型中间输出与最终结果 | DFlash predict 和 verify 通过 `PipelineOutput` 传递多行 logits，verify 返回已确认的 token 数组。其他模型的输出角色按需扩展 |
| 17 | 多图 decode 与图回边 | DFlash 使用顺序 per_step 阶段及节点前后处理；公共循环支持 token batch。任意图回边尚无调度协议 |
| 18 | `role` 已按方向校验（输入、输出分别查 `port_spec.h` 的角色表），但不校验 `kind` 是否接受该 role，KV key / val 也无配对校验 | 只影响报错早晚，正确性由 exporter 自查保证（PROTOCOL 导出者准则）。是否把校验前移到加载期待决策 |
| 19 | `rope_type` 无交叉校验：有 vision 图与散射 binding，但漏写 `options.rope_type: mrope` | 静默退回 default RoPE，多模态位置计算错误不报错，只能靠导出器写对 |
| 20 | `generation.suppress_token_ids` 无运行时消费者 | 解析与校验存在，采样器只消费 stop 相关字段；作为语义字段预留给采样器 |
| 21 | 金样与示例缺口 | cascade 模板的金样 `text_cascade.json` 未落盘，级联场景只有 Fake 行为测试与 PROTOCOL 文字语义；量化 embedding（`s16s4` / `w4a16`）模型也缺 msl 示例 |
| 22 | pipeline 省略 `bindings` 时 `sharing` 不生效 | `ParsePipeline` 在 `bindings` 缺省时直接返回，其后的 `sharing` 解析被跳过：这样的包能通过加载，但别名静默失效，消费方自行分配输入内存。规避写法：需要 `sharing` 时显式写 `"bindings": []`。是否改为「缺省视为空数组后继续解析」待决策 |

### 12.1 与原实现对照后发现的缺口

以下各项是现有实现里有、设计文档里还没定义的行为，切换到 msl 驱动前需要补齐，否则功能不等价。

| # | 行为 | 现有实现 | 需要定的事 |
|---|------|----------|-----------|
| ~~8~~ | MRoPE 的 rope 取行 | `models/mrope.h`：按 `options.mrope_section` 逐槽位从 t / h / w 三个位置各取一行，位置三元组由图片 span 和网格高宽推出 | 已定：保留原功能。msl 新增 `options.rope_type`（`default` / `mrope`），节点按它选取行方式，见 5.3。`PipelineRequest` 不变，三元组由节点从 `request.position` 与 `request.images` 推出 |
| ~~9~~ | 视觉输出陈旧重试 | `EncodeVisionBatch`：后一张图的输出与上一张逐位相同时重跑一次（kirin9020 上观察到） | 已定：`VisionGraphNode` 置 `GraphBuildPlan.retry_on_stale_output` 并列出 `stale_outputs`，`NnrtGraphExecutor::Run` 比较、重跑一次，仍相同则失败。输入相同（两张图像素一致）时接受相同输出。`Pipeline` 不感知 |
| ~~10~~ | 输入名校验 | `ValidateInputNames`：NNRT 能报名字时逐个校验输入名；输出被 DDK 改名，只校验个数 | 已定：`GearDesc.input_names` 带展开后的输入名，`NnrtGraphExecutor::Build` 在 NNRT 有 `TensorDesc_GetName` 时逐个比对，不一致即失败；没有该接口时退化为只校验个数（与旧实现一致） |
| ~~11~~ | 文本图的 `extreme_performance`、视觉图的 `extract_sibling_weights` | 写死在 C++，示例 msl 没有对应字段 | 已定：导出到 msl，`graphs.<id>.backend_options`，经 `GraphExecutorSource` 传给执行器。解析器与示例已更新；`msl_pack.py` 导出时一并写出 |
| ~~12~~ | 设备选择 | `InitDeviceId`：忽略传入的设备号，按名字选 `HIAI_F` | 已定：留在 `NnrtGraphExecutor::Build`，按名字选 `HIAI_F`；找不到或接口不可用时回退到 `GraphExecutorSource.device_id`（`PipelineConfig.npu_device_id`，默认 0），与旧实现的回退值一致 |
| ~~13~~ | 位置越界校验 | `RunChunks` 校验输入长度不超过 `max_length`，`Decode` 校验 `history < max_length` | 已定：`LlmGraphNode` 在 Launch 前校验 `position + valid <= max_length`（取自 attention_mask 输入的最后一维），mrope 三元组也须小于 `max_length`；越界返回 `INVALID_ARGS`，不执行 |
| ~~14~~ | 量化 embedding 的输入 | `embedding_weight`（int8）与 `embedding_scale` 两个输入 | 已定：`graphs.<id>.options.embedding_format`（`fp16` / `w4a16` / `s16s4`，默认 `fp16`）与 `embedding_activation_scale`（`s16s4` 必填，其他格式不允许）；查表逻辑在 `graph/embedding_table`。生成图允许 `token_embeds` 带 `table`（host 查表用）。旧实现写死的 scale（默认 1024.0，qwen3 36 层 128.0）改为由导出写入 manifest |
