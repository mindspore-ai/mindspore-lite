# LoRA 运行时契约（lite_llm）

> 适用范围：`lite_llm` 运行时（C++）侧的 LoRA 接入、排障与改动。
> 导出侧三阶段流程、CLI、打包规则见 `nnrt-torch-custom-export` 的 `SKILL.md` §7 与 `references/manifest-principles-and-constraints.md` §8。
> 对外行为契约的 doc 单一来源：`lite_llm/docs/DESIGN.md` §5、`lite_llm/docs/LLM-API.md`「LoRA 接口」、`lite_llm/docs/PROTOCOL.md` 角色 / Feed 表。
> 本文只收敛 **runtime 实现层的精确约束**（KV 类型、meta 校验、严格 JSON、代码地图、测试入口）。与代码冲突时以代码为准。

## 1. 角色与 Feed

- LoRA 是图输入角色 `role: "lora"`，映射到 `Feed::kLora`；不是独立执行路径。
- 一个 graph 至多一个 `lora` 输入；`lora` 输入禁止 `inplace`，不参与 `sharing`。
- `Pipeline::Compile` 末尾收集所有 `HasLora()` 节点为 `lora_targets_`；多图声明的 LoRA 字节数必须完全一致，否则 Compile 失败（Compile 内部判定 `INVALID_ARGS`，经引擎统一映射为 `MSLLMBuildModel` 的 `MODEL_LOAD`）。
- 执行器把 `Feed::kConstant` 与 `Feed::kLora` 槽位加入 `shared_inputs`，只创建一份张量，所有 gear 复用；一次写入对 prefill / decode 全部档位生效。

## 2. 基模 KV 契约（`GraphManifest` / `ReadLoraKv`）

实现：`src/manifest/graph_manifest.cc` `ReadLoraKv`（L1158 起），常量在 `src/manifest/msl_format.h`。

| 键 | 类型 | 约束 | 违反时 |
|----|------|------|--------|
| `lora.present` | bool | 缺省即「无 LoRA」；存在但非 bool 视为契约损坏 | `INVALID_ARGS` |
| `lora.input_name` | string | 非空；Build 时还必须等于 `lora_weights`（`kLoraWeightsInputName`，`engine.cc` `ValidateLoraBaseFields`） | `INVALID_ARGS` / Build `MODEL_LOAD` |
| `lora.total_bytes` | uint32 或 uint64 | 必须 > 0；Build 时另要求 ≤ `INT32_MAX` | `INVALID_ARGS` / Build `MODEL_LOAD` |
| `lora.rank` | uint32 | 必须 > 0 且 ≤ `INT32_MAX` | `INVALID_ARGS` |
| `lora_id` | string | 非空；Build 时必须为 64 位小写十六进制（`IsLoraId`） | `INVALID_ARGS` / Build `MODEL_LOAD` |

- `lora.group_size`（`kLoraGroupSize`）已在头文件定义但**运行时未使用**，不得当作有效契约。
- 有 `lora` 图输入但基模 KV 无 LoRA 契约（`lora_base_meta` 为空）时，`MSLLMSetLora` 返回 `NOT_SUPPORTED`；`MSLLMResetLora` 只以「无 `lora` 图输入」判 `NOT_SUPPORTED`，若存在图输入但无基模契约，未绑定时直接返回 `SUCCESS`。

## 3. 基模布局加载（`LoadEngineLora`）

实现：`src/pipeline/engine.cc` `LoadEngineLora`（L131 起）。

- 只有 `manifest.RequiresLora()` 为真才建立 LoRA 契约，否则引擎保持无 LoRA 状态。
- `lora_meta.json` 来源：
  - 单文件 `.msl`：从容器资源表读内嵌的 `lora_meta.json`；
  - 目录部署：读 `path + "/lora_meta.json"` 旁挂文件，缺失或为空即 `MODEL_LOAD`。
- 读到的 meta 必须通过 `ValidateLoraBaseMetadata`（严格 JSON + `format_name=mslite_lora` / `format_version=0.1` + `total_bytes == manifest.lora.total_bytes`）。
- Build 成功后引擎固化只读契约：`lora_id`、`lora_total_bytes`、`lora_base_meta`，并置 `lora_bound=false`。Build 失败重试会先清空这些字段。

## 4. 适配器包校验（`LoadLoraPackage`）

实现：`src/pipeline/lora_package.cc` `LoadLoraPackage`（L311 起）。校验顺序固定，任一失败都不写权重。

| 步骤 | 校验 | 失败返回 |
|------|------|----------|
| 1 | 能打开 `.msl` 容器 | IO / OOM |
| 2 | 容器版本 `== 1` | `MODEL_LOAD` |
| 3 | KV `package.kind == "lora"` | `MODEL_LOAD` |
| 4 | KV `model.format_version == "1.0"` | `MODEL_LOAD` |
| 5 | KV `lora_id` 为 64 位小写十六进制 | `MODEL_LOAD` |
| 6 | 资源 `lora_meta.json` 存在且非空 | `MODEL_LOAD` |
| 7 | 严格 JSON 解析 + 布局校验（见 §5、§6） | `MODEL_LOAD` |
| 8 | `format_name=mslite_lora`、`format_version=0.1` | `MODEL_LOAD` |
| 9 | 适配器 KV `lora.total_bytes` 若存在，必须等于内嵌 meta 的 `total_bytes` | `MODEL_LOAD` |
| 10 | 资源 `lora_weights.bin` 实际大小 == meta `total_bytes` | `MODEL_LOAD` |
| 11 | 基模绑定：`lora_id` 相等；基模 meta 非空；基模 `total_bytes != 0` 时权重长度相等；meta 原始字节逐字节相等 | `MISMATCHED_LORA` / `MODEL_LOAD` |

读取策略（两档）：

- `total_bytes ≤ 64 MiB`（`kLoraStreamThresholdBytes`）：整包 staging 到 `package.weights`，写图时 all-or-nothing。
- `total_bytes > 64 MiB`：不 staging，`Pipeline::SetLora(path, total_bytes)` 按 4 MiB（`kLoraStreamChunkBytes`）分块 `ReadEntryRange` → `WriteLoraChunk`，峰值仅一个块。
- 流式路径（> 64 MiB）任一分块或写入失败：先 `ResetLora()` 清零全部目标，再返回错误；≤ 64 MiB 的整包路径写入失败**不清零**，仅把引擎置 `FAILED`，须由 `MSLLMResetLora` 恢复。

## 5. `lora_meta.json` 运行时布局校验

实现：`lora_package.cc` `ParseMeta` / `ParseTensor` / `ValidateEntries`（L113 起）。

- 根对象**恰好 6 键**：`format_name`、`format_version`、`rank`、`num_tensors`、`total_bytes`、`tensors`；多键或少键都失败（严格 JSON 解析器已拒绝重复键与未知结构）。
- 每个 tensor **恰好 5 键**：`name`、`shape`、`dtype`、`offset`、`size`。
- `rank` 必须等于 `kLoraEndToEndRank`（16）；`total_bytes > 0`。
- `tensors` 为非空数组，且 `num_tensors == len(tensors)`。
- `shape` 恰为 2 维，每维 `1..INT32_MAX`。
- `dtype ∈ {int8, float16}`（`DtypeWidth` 只认这两种），字节宽分别为 1 / 2。
- `size == dtype 字节宽 × shape[0] × shape[1]`，乘法做溢出保护。
- `offset % 32 == 0`（`kLoraAlignment`）；`offset + size ≤ total_bytes`。
- tensor 名非空且唯一；排序后字节区间两两不重叠。

## 6. 严格 JSON 解析器（`ParseStrictJson`）

实现：`src/manifest/strict_json.h`（`strict_json.cc`）。相对通用 JSON 收紧：

- 只接受无符号整数，数字以原始 token 保存（64 位字段不丢精度）；**拒绝浮点数**。
- **拒绝重复键**。
- 嵌套深度 ≤ 32。
- 单个 token ≤ 1 MiB。
- 拒绝 UTF-8 BOM 与 NUL 字节。
- 首个违规即返回 false 并给出原因。

用途：让畸形或恶意 meta 在进入权重校验前就被拒绝。修改解析器时不得放宽这些约束，否则会削弱包校验前置防线。

## 7. 状态机与错误语义

唯一合法迁移：`READY --(SetLora 权重写入失败)--> FAILED --(ResetLora 成功)--> READY`。

- **只有权重写入失败**才把句柄置 `FAILED`；包校验失败直接返回错误码，权重与状态都不变。
- `FAILED` 下 Generate / StreamGenerate 返回 `INVALID_ARGS`，直到 `ResetLora` 成功。
- 无 LoRA 契约 → `NOT_SUPPORTED`；生成中或引擎锁被占 → `BUSY`（不写入）。
- 基模与适配器 `lora_id` 不同 → `MISMATCHED_LORA`；包损坏 / meta 不符 / 长度不符 → `MODEL_LOAD`。
- 完整错误码表见 `lite_llm/docs/DESIGN.md` §5.7 与 `lite_llm/docs/LLM-API.md`「LoRA 接口」。

## 8. 测试入口

| 层 | 文件 |
|----|------|
| 适配器包校验 UT | `lite_llm/tests/ut/test_lora_package.cc` |
| 引擎级 SetLora / ResetLora UT | `lite_llm/tests/ut/test_llm_lora.cc` |
| manifest 基模 LoRA KV UT | `lite_llm/tests/ut/test_manifest_lora.cc` |
| 打包 / 解包 Python UT | `lite_llm/tests/py/test_lora_pack.py`、`lite_llm/tests/py/test_apply_lora.py` |
| 导出 KV 契约 UT | `lite_llm/tests/py/test_msl_pack_unpack.py` |
| 量化 LoRA UT | `lite_llm/tests/py/test_q3_lora.py` |
| omc 输入顺序 UT | `lite_llm/tests/py/test_omc_lora_input_order.py` |
| 端到端 / 链路 | `lite_llm/tests/st/lora_runner.cc`、`lite_llm/tests/st/test_lora_full_chain.py`、`lite_llm/tests/py/test_lora_st.py` |

## 9. 代码地图

| 层 | 文件 | 职责 |
|----|------|------|
| 公共 API | `include/llm/llm.h`、`include/llm/llm_types.h` | `MSLLMSetLora` / `MSLLMResetLora` 声明与错误码 |
| API 实现 | `src/pipeline/llm.cc` | 参数校验、状态机、调用 pipeline |
| 包校验 | `src/pipeline/lora_package.h` / `lora_package.cc` | 容器 / KV / 布局 / 基模绑定全量校验、`IsLoraId` |
| 严格 JSON | `src/manifest/strict_json.h` / `strict_json.cc` | 无重复键、无浮点、深度受限解析 |
| KV 键定义 | `src/manifest/msl_format.h` | `lora.*` 键与 `package.kind` 常量 |
| 基模 KV 读取 | `src/manifest/graph_manifest.cc` `ReadLoraKv` | 读取基模 LoRA 契约 |
| Build 阶段 | `src/pipeline/engine.cc` `LoadEngineLora` / `ValidateLoraBaseFields` | 加载基模 `lora_meta.json`、校验身份字段 |
| 引擎状态 | `src/pipeline/engine_internal.h` | `lora_id` / `lora_total_bytes` / `lora_base_meta` / `lora_bound` |
| 多图分发 | `src/pipeline/pipeline.cc` / `pipeline.h` | `lora_targets_`、`SetLora` / `ResetLora`、分块流式写入 |
| 单图槽位 | `src/graph/graph_node.cc` | `Feed::kLora` 共享输入、`SetLoraData` / `WriteLoraChunk` / `ClearLora` |
| 后端共享 | `src/backend/nnrt/nnrt_graph_executor.cc` | 跨 gear 复用同一缓冲 |
| 导出 | `lite_llm/export/lora/` + `lite_llm/export/utils/msl_pack.py` | 布局生成、权重合并、适配器打包、KV 契约 |
