# 新硬件后端接入 Runbook（GraphExecutor）

> 设计背景与职责边界表见 [MSL_INTEGRATION.md](../../../../../mindspore-lite/lite_llm/docs/MSL_INTEGRATION.md) 第 5 节。接口唯一权威定义：`mindspore-lite/lite_llm/src/backend/common/graph_executor.h`。

## Step 1 实现执行器

新建 `mindspore-lite/lite_llm/src/backend/<name>/<name>_graph_executor.{h,cc}`：

- 命名空间与类：继承 `GraphExecutor`（`mslite_llm`）。
- **不继承、不包装** 旧 `NnrtGraph`，不依赖 `backend/nnrt/models/*`。
- 实现 5 个纯虚方法（签名以 graph_executor.h 为准）：

```cpp
MSLlmStatus Build(const GraphBuildPlan &plan) override;   // 编译 om + 按档位建张量 + 传权重 + 前置校验
ExecutorBuffer Input(size_t gear, size_t index) override;  // 越界返回空结构
ExecutorBuffer Output(size_t gear, size_t index) override;
MSLlmStatus Run(size_t gear) override;                     // 第 gear 档位输入组的硬件同步执行
MSLlmStatus Reset() override;                              // 清 KV cache
```

另有 2 个**带默认实现的可选覆盖**（pipeline 级图间输入零拷贝共享 `sharing` 用；后端不支持共享时不用覆盖，缺省返回失败即可）：

```cpp
MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer);  // 把外部 buffer 挂到 plan.imported_inputs 的槽位
void *InputTensor(size_t gear, size_t index);                                        // 返回输入槽位的后端张量句柄（供别挂载方读取）
```

### Build 必须做到（失败即失败，禁止兜底）

1. 编译 om：mmap 零拷贝喂入（`source.model_entry`）；部分设备只能从文件建包时先落盘（参考 NnrtGraphExecutor 的 `BuildFromExtractedFile` 与临时目录管理）。
2. 逐档位创建输入张量：shape/role/dtype 来自 `plan.gears[gear]`（repeat 已展开）；**输入的个数、shape、dtype 必须与 om 的输入描述一致，不一致直接失败**；后端能报输入名时逐个比对 `input_names`，不能则退化为只比个数。
3. 输出张量：个数必须等于「物理输出数」（`repeat` 组计一）或「物理输出数 + inplace 输入数」；**shape 与 dtype 以 om 的输出描述为准**（plan 不声明）；任一输出 shape/dtype 从 om 读不到 → Build 失败，**不退回配置值**。
4. inplace 输入（`plan.gears[gear].inplace_inputs`）：各档位**共用同一块内存**；om 带回写输出时把该张量同时别名到图输出（排在声明输出之后、按输入顺序）；`Reset()` 清零。
5. 跨档位输入（`plan.shared_inputs`）：只建一个张量服务所有档位——Build 期上传一次的常量（如 embedding 表），或 sharing 提供方要转交给别图的输入。
6. 导入输入（`plan.imported_inputs`）：**跳过张量创建**（Pipeline 会在所有节点 Build 后、节点 `OnBuild` 之前经 `AttachInput` 挂载别图张量），但 om 的输入名/dtype/静态维度仍要与声明逐项比对；`AttachInput` 校验挂载 buffer 的字节数与槽位声明一致；Run 前校验全部输入张量已就绪（含导入槽位），缺失直接失败。
7. `plan.retry_on_stale_output`：`Run` 时比较 `stale_outputs` 与上一次逐位是否相同，相同则重跑一次，仍相同则 Run 失败（kirin9020 视觉图 workaround，executor 实现，Pipeline 不感知）。
8. 设备选择失败时回退 `source.device_id`（默认 0）——这是全系统唯一的默认值回退。

### 唯一执行期约束

执行期每节点每 stage 只有一次 `Run(gear)`；`Input/Output` 在节点 Build 期被取走缓存，**执行期不会再被调用**；`data` 指向主机侧可直接读写的地址（借用语义，生命周期归 executor）。

## Step 2 注册

在 `src/backend/<name>/<name>_executors_register.cc` 中定义 `RegisterBuiltinExecutors()`（声明见 `src/backend/common/builtin_executors.h`），并在其中注册执行器：

```cpp
void RegisterBuiltinExecutors() {
  GraphExecutorFactory::Instance().Register("<name>",
      []() -> std::unique_ptr<GraphExecutor> { return std::make_unique<NameGraphExecutor>(); });
}
```

`src/graph/graph_node_factory.cc` 的 `RegisterBuiltinGraphNodes()` 只负责**调用** `RegisterBuiltinExecutors()`，**不要**在该函数里内联注册执行器；未启用任何后端时由 `src/backend/common/builtin_executors_stub.cc` 提供空实现。

要点：

- 该函数由 `Pipeline::Compile` 首次执行时的 `std::call_once` 触发，**不是静态初始化**——后端的目标文件必须被最终可执行链接到（进 `MSLITE_LLM_BACKENDS`），否则注册静默不发生。
- CMake（`src/backend/CMakeLists.txt`）按 `MSLITE_LLM_ENABLE_<NAME>` 选择 `<name>_executors_register.cc` 并排除 stub；同一构建只能有**一个** `RegisterBuiltinExecutors` 定义。
- **没有** `MSLLM_REGISTER_GRAPH_EXECUTOR` 宏（执行器注册统一委托给 `RegisterBuiltinExecutors()`，见 `GRAPH_PIPELINE.md` §6）。
- 重复注册返回 false 并保留首次注册。

## Step 3 CMake

1. `src/backend/CMakeLists.txt`：`add_subdirectory(<name>)`。
2. `<name>/CMakeLists.txt`：仿照 `backend/nnrt/CMakeLists.txt` 产出 OBJECT library 并 `list(APPEND MSLITE_LLM_BACKENDS ...)`。
3. 需要跑 NNRT 执行器时开启 `MSLITE_LLM_ENABLE_NNRT`（pipeline 开关已删除，为唯一引擎；新增第二后端后可评估约束调整）。

## Step 4 manifest 侧（如需后端专属选项）

- 解析器对 `backend_options` 只认 `extreme_performance` / `extract_sibling_weights`，未知键**加载期拒绝**。
- 新增键：`GraphExecutorSource`（graph_executor.h）加字段 → `graph_manifest.cc` 的 backend_options 解析分支加键（当前 L519-533 附近）→ `PROTOCOL.md` backend_options 表 → 示例 JSON。
- `backend` 字段解析期不查注册表，新名字无需改解析器。

## Step 5 验证

1. 先用 `FakeGraphExecutor` 语义对照：节点/编排逻辑与后端解耦，Fake 测试过了再接真硬件。
2. Build 校验测试：故意错一个输入 shape → 必须失败；删掉 om 输出 shape 来源 → 必须失败（不允许静默）。
3. 多档位：验证各档位张量独立、inplace 跨档位共享、`Reset` 后 KV 清零。
4. lint：`bash scripts/pre_commit/githooks/pre-push` 全绿后才能 commit。

## 新增节点 kind（姊妹场景）

1. 新文件放 `src/graph/`（GLOB 自动收录，无需改 CMake），继承 `GraphNodeBase`。
2. 只覆盖钩子：`OnInit` / `OnBuild` / `OnPrepareRequest` / `OnPrepareInput` / `OnCollectOutput`；`Launch` 模板方法固定三段，`Run` 不可覆盖。
3. 实现能力查询（`FeatureSource`/`FeatureRows`/`HiddenSize`/`SequenceLimit`/`ChunkSize`/`NeedsMrope`/`ImageInput` 等）——`Pipeline` 只面向能力查询编排，不 `dynamic_cast`。
4. 在 `RegisterBuiltinGraphNodes()` 注册 `GraphNodeFactory::Instance().Register("<kind>", ...)`。
5. 注意：`kind` 解析期只查标识符语法，未注册值要到 Compile 期节点工厂才报 `NOT_SUPPORTED`（PROTOCOL「加载期报错」的说法偏早，见 MSL_INTEGRATION.md 第 8 节 #8）。
