# manifest 契约（skill 侧单一消费副本）

> 本文件是 manifest schema 在 **skill 侧的唯一知识点**：其它 skill（本 skill 的 runbook、`nnrt-torch-custom-export` 的 exporter delta）只**引用**本文件，不得复制字段表 / 注册表 / 约束表。
>
> 权威来源（权威 > 本文件，本文件第 2 节「代码事实速查」 > 权威文档）：
> - 字段规范与蕴涵规则总表：[PROTOCOL.md](../../../../../mindspore-lite/lite_llm/docs/PROTOCOL.md)
> - 原则 / 运行期语义 / 已知风险：[MSL_INTEGRATION.md](../../../../../mindspore-lite/lite_llm/docs/MSL_INTEGRATION.md)
> - 执行架构细节：[GRAPH_PIPELINE.md](../../../../../mindspore-lite/lite_llm/docs/GRAPH_PIPELINE.md)
> - 角色枚举（closed vocabulary，27 输入 / 4 输出）的**代码单一来源**：[port_spec.h](../../../../../mindspore-lite/lite_llm/src/manifest/port_spec.h)；声明结构体见 [graph_manifest.h](../../../../../mindspore-lite/lite_llm/src/manifest/graph_manifest.h)

## 1. 设计原则（对接时必须遵守）

| 原则 | 含义 | 违反后果 |
|---|---|---|
| 单一事实源 | 执行域字段（name/shape/dtype/dims/gears）从 om 离线 dump 机械生成；输出 shape/dtype 只从 executor 读 | 手填值会被静默接受或错读 |
| 失败即失败 | 解析失败、引用悬空、kind/backend 未注册、契约不符 → 直接失败，无默认值兜底 | NOT_SUPPORTED / INVALID_ARGS / Build 失败 |
| Compile 期固化 | 名字→下标、shape 求值、拷贝计划全部在 `Pipeline::Compile` 固化 | 执行期零字符串 / 零 map / 零堆分配（除 `Run(gear)` 外无虚调用） |
| 编排只能从 JSON 走 | 不从 role、名字前缀推导行为；`expand` 是纯文本 `{var}` 替换 | 隐式行为无法被校验 |
| 身份与语义分离 | `id` 是纯标签（唯一 + 标识符语法）；kind/role/backend/mode/iterate/when/dtype 是封闭枚举 | 表外值拒绝（kind/backend 到 Compile 期工厂才报 `NOT_SUPPORTED`，其余加载期） |
| 事实放在所属层 | 张量级事实在 graph（`dims`/`options`/`table`/`image`），请求级事实在 pipeline（`request`） | 顶层无 `architecture`/`npu`/`assets` 段 |
| 容错分两档 | 未知字段忽略（加字段不升版本）；未知语义值拒绝 | typo 字段被静默丢弃，靠 strict lint 拦截 |

## 2. 代码事实速查（与文档冲突时以这里为准）

- 工厂是**单例** `GraphNodeFactory::Instance()` / `GraphExecutorFactory::Instance()`；节点在 `RegisterBuiltinGraphNodes()` 注册，后端执行器由该函数末尾调用的 `RegisterBuiltinExecutors()` 注册（`nnrt` 实现位于 `nnrt_executors_register.cc`），两者由首次 `Pipeline::Compile` 的 `std::call_once` 触发；**没有** `MSLLM_REGISTER_*` 宏。
- `GraphNodeBase::Launch(size_t gear, PipelineContext *ctx)` 两参；模板方法固定 PrepareInput → `Run(gear)` → CollectOutput，`Run` 不可覆盖。
- **档位下标按 gear 名字典序**（`std::map`）：`{"prefill", "decode"}` 实际 decode=0、prefill=1。
- `per_step` 末尾位置**未强制校验**（已知风险，写 manifest 时自查）。
- 整除校验（各档 seq 整除 `max_length`）在 `LlmGraphNode::OnInit()`，非 `OnBuild`。
- 解析器函数名是 `ParseTensor`（无 `ParseInput`）。
- `kv_cache` 输入必须 `"inplace": true`；KV 回写不进 `outputs`；`kv_cache_out` 已废弃（解析期拒绝并提示重导出）。
- pipeline 的 `request` 子块必填；旧扁平 `instruction`/`image_tokens` 加载报迁移错误（解析后仍扁平存回 `PipelineDecl`）。
- `sharing`（图间输入零拷贝别名）声明在 **pipeline 层**，与 bindings 分工：数据流（拷贝语义）用 bindings，内存复用（纯别名）用 sharing；**仅禁止共享 `lora` 输入**（LoRA 按图绑定，不走 sharing），`inplace`（如 KV cache）与常量表输入**可共享**。查表角色须同源（同一 `table`），消费方槽位不得同时是 binding 目标（`scatter_rows` 目标槽位在 sharing 任意一侧都禁止），共享槽位在双方**所有档位**下 shape 必须一致（配对规则在加载期校验，档位 shape 一致性在 Compile 期由 `PlanSharing` 校验）。

## 3. 容器与顶层

- `.msl` 容器：头部 24B（magic `.MSL`、`version=1`、`kv_count`、`resource_count`、`alignment=4096`、1 个 reserved）；资源表每项 88B（`name[64] | offset u64 | size u64 | access u32 | reserved u32`）；载荷 4096 对齐。普通模型包 KV 区写空（`kv_count=0`），元数据全部走 `manifest.json`。**LoRA 例外**（键注册表见 PROTOCOL.md「KV 键注册表」）：① **LoRA 基模包**（`--input-lora-meta`）在 KV 写 `lora.present=true`、`lora.input_name`、`lora.rank`、`lora.total_bytes`、`lora_id`，内嵌 `lora_meta.json` 资源，文本图多一个 `role=lora` 输入；② **LoRA 适配器包**在 KV 写 `package.kind=lora`、`model.format_version="1.0"`、`lora_id`、`lora.total_bytes`，资源只有 `lora_meta.json` 与 `lora_weights.bin`，没有 `manifest.json`。
- `manifest.json` 是包内一个资源：名字固定、只出现一次、`access=1`（读）；`file` 指向的 omc 资源 `access=0`（mmap）。
- 目录形态与单文件使用同一份 JSON，放在包根。
- **容器 `version`（字节布局，`1`）与 manifest `format_version`（JSON 模式，`"1.0"`）是两个独立版本号，不要混淆。**

顶层字段：

| 字段 | 约束 |
|---|---|
| `format_version` | 固定 `"1.0"` |
| `model` | `name` `version` `task`（`generation` / `embedding`）`tokenizer`（资源名，如 `vocab/vocab.bin`） |
| `generation` | `stop_token_ids`、`suppress_token_ids`；取值不得超过文本图的 `vocab_size`。`suppress_token_ids` 目前无消费者，写了不生效 |
| `graphs[]` | 每项一张 om 图，`id` 唯一 |
| `pipelines[]` | 入口为 `id == model.task` |

- `model.tokenizer`、`file`、`weights` 和各输入的 `table` 引用的资源，必须能在资源表里按完整路径找到。

## 4. graphs[]

| 字段 | 约束 |
|---|---|
| `id` | 唯一，标识符语法 |
| `kind` | `llm` / `vision` / `dflash_target` / `dflash_predict`（或已注册扩展）。开放标识符，到 Compile 期节点工厂才报错，写方自查白名单 |
| `backend` | `nnrt`（注册表值） |
| `backend_options` | 键封闭：`extreme_performance`（bool）、`extract_sibling_weights`（bool）。未知键加载期拒绝 |
| `file` | omc 资源名，如 `npu_offline/model.omc` |
| `weights` | 外置权重资源名，如 `weights/SubGraph_0.weight`。漏写无报错，运行时才暴露 |
| `dims` | 图内常量变量（正整数），如 `num_layers` `hidden_size` `num_kv_heads` `head_dim` `vocab_size` `max_length`。名字不得与 gear 变量重名 |
| `gears` | 档位表，见 §6；图没有 `gears` 时 stage 不得写 `gear` |
| `options` | kind 专属，键封闭，见 §7 |
| `inputs` / `outputs` | 逐张量声明，见 §5；数组顺序即图内顺序 |

## 5. 张量声明与 role

字段：`name` `role` `dtype` `inplace` `shape` `table` `image`（`repeat` 见 §5 末）。**无 `kind` 字段**（旧 KvKind 机制已删除）。

- `dtype` 取 `int32` `fp16` `fp32` `uint8` `int8`。输出的 `dtype` 与 `shape` 不参与校验，以 executor 读到的为准。
- `shape` 每一维是整数、名字（先按 gear 变量解析，再按 `dims`）、或 `a * b`（如 `"vocab_size * hidden_size"`）。每个变量在所有档位下都必须能解析。
- 输入按名字和个数校验；输出只按个数校验、按声明顺序绑定（麒麟 DDK 会重命名输出）。输出 `name` 可选，不写 `shape`/`dtype`。

### role（封闭枚举，单一来源 port_spec.h）

输入 27 种 / 输出 4 种。加载期按 `port_spec.h` 的静态表查 feed 机制，据此推导 `table`/`inplace` 要求（见 `NeedsTable` / `IsInplace`），**不按 role 字符串硬编码**。

| 类别 | role | feed | 约束 |
|---|---|---|---|
| 请求负载 | `seq_len` `lmhead_index` `skip_lmhead` `pixels` | kRequest | `pixels` 用 `image` 几何或 `shape` |
| 查表 | `rope_cos` `rope_sin` `attention_mask` | kTable | `table` 必填 |
| 常量表 | `embedding_weight` `embedding_scale` | kConstant | `table` 必填；可参与 sharing（须同源 `table`） |
| 散射 | `token_embeds` `zero_fill` | kScatter | `token_embeds` 的 `table` 可选（带则主机查表） |
| 整块直拷 | `passthrough` | kWhole | 由 `whole` binding 填充 |
| LoRA | `lora` | kLora | 不支持 `inplace` |
| KV 缓存 | `kv_cache` | kNone | 必须 `"inplace": true`；不进 `outputs` |
| 采样旋钮 | `sample_*`（13 个） | kRequest | 图内 NPU 采样：必须全声明或全不声明，且与输出 `token` 成对 |

输出 4 种：`logits` `embedding` `feature` `token`。图内采样图以 `token` 替代 `logits`。

- `inplace` 是 bool，仅输入有效；`kv_cache`（feed kNone）必须为 true，`lora` 禁止。
- `image` 几何（仅 `pixels`）：`height` 必填；`width` 默认等于 `height`；`patch_size=16`、`temporal_patch_size=2`、`spatial_merge_size=2`、`in_channels=3`。行数 `(h/ps)*(w/ps)`，列数 `in_ch*tps*ps²`。例：`height 32` → `[4, 1536]`。`image` 里未知键拒绝。
- `repeat {var, count}`：成组张量（逐层 KV、DeepStack）。`{var}` 只在 `name` 和 `shape` 的替换里生效，`shape` 里不得把循环变量当维度使用。`outputs` 里的 repeat 组打包成**一个**物理输出。

## 6. gears 与 dims

- 来源是 `--dynamic_dims`，每个档位给出 shape 变量的取值，如 `prefill{seq:32}`、`decode{seq:1}`。
- **档位下标按 gear 名字典序**（见 §2）。
- gear 变量名不得与 `dims` 名重名；每个档位必须定义 shape 用到的全部变量。
- 文本图各档 `seq` 必须整除 `max_length`（Init 期校验）。

## 7. options 与 backend_options

`options`（kind=llm / dflash_target / dflash_predict）：

| 键 | 约束 |
|---|---|
| `rope_type` | `default` / `mrope`。漏写 `mrope` 无报错，位置编码静默错 |
| `mrope_section` | `[t, h, w]`，默认 `[24, 20, 20]` |
| `embedding_format` | `fp16` / `w4a16` / `s16s4` |
| `embedding_activation_scale` | 正数，仅 `s16s4` 必填，其他格式禁止 |
| `logical_context_length` | 正整数 int32；dflash 逻辑上下文长度，缺省（0）回退到图 `max_length` |
| `mask_token_id` | 非负 int32 且 `< vocab_size`；`dflash_predict` 构造候选块的 mask token，缺省（-1）时该图 Build 失败 |

`rope_type=mrope` 要求存在 vision 几何段（`image`）和 `rope_cos` / `rope_sin` 表。

`backend_options`：`extreme_performance`（llm 典型）、`extract_sibling_weights`（vision 典型）。未知键拒绝。

## 8. 与 om 的契约

- 输入按名字和个数校验；输出只按个数校验，按声明顺序绑定。
- om 输出个数 = 物理输出个数（repeat 组计 1），或物理输出个数 + `inplace` 输入个数。`inplace` 回写输出跟在声明输出之后，顺序与 `inputs` 一致。

## 9. pipelines

| 字段 | 约束 |
|---|---|
| `id` | 等于 `model.task` 的为入口 |
| `request` | 子块**必填**（可为 `{}`）。旧扁平 `instruction`/`image_tokens` 在顶层 → 迁移报错 |
| `request.instruction` | 可选（请求未携带时的默认值） |
| `request.image_tokens` | `{image, vision_start, vision_end}`，三项均为正 int32、不超过 `vocab_size`；存在 `per_image` stage 时**必填** |
| `stages[]` | `id` `graph` `gear` `iterate`（`once` `per_image` `per_chunk` `per_step`）`when`（仅 `has_images`）。`gear` 必须存在于所引图的 `gears` |
| `bindings[]` | 见 §10 |
| `sharing[]` | 见 §11，声明在 pipeline 层 |

`per_step` 至多一个且必须位于 `stages` 末尾。这条**未强制**（待确认 #17），多个 `per_step` 会顺序进入 decode 段，写方自查。

## 10. bindings

| mode | 语义 | 约束 |
|---|---|---|
| `scatter_rows`（默认） | 按行偏移拷贝特征块 | 可带 `expand`；源图必须是 `FeatureSource` 且源输出 `role=feature` |
| `whole` | 整张量直拷 | 目标输入 `role` 必须是 `passthrough`；fp16 元素个数一致；禁止 `expand` |

- `from.stage` 必须存在，`to.stage` 必须存在且排在其后。
- `from.output` `to.input` 必须存在；带 `expand` 时两端都含 `{var}`，展开后的每个名字都存在。`expand.count` 为正整数或目标图 dim 名。
- binding 的目标槽位不得出现在 sharing 的消费方一侧；`scatter_rows` 的目标槽位在 sharing 任意一侧都不得出现。

## 11. sharing（零拷贝别名）

`from` / `to` 各是一个 `inputs` 列表，纯别名、无拷贝。七条约束：

1. `from.stage` `to.stage` 存在，`to` 严格在 `from` 之后；两个 stage 不得引用同一张图。
2. 配对输入的 `role` 与 `dtype` 相同；查表角色必须同一 `table` 资源。
3. 仅禁止共享 `lora` 输入；`inplace`（KV cache）与常量表（`embedding_weight` `embedding_scale`）可共享。
4. 双方所有档位下解析出的 shape 一致。
5. 单一写入方：`token_embeds` `zero_fill` 每次 Launch 被重写，不得作为 sharing 的提供方。
6. 同一提供方输入可出现在多条 sharing（一对多、链式）；同一消费方槽位只能被共享一次。
7. 所有 executor Build 完成后、节点缓存输入指针之前挂载；挂载时校验字节大小，RunSync 前校验共享槽位已就绪，缺失直接报错。

零拷贝 = 消费方不为共享输入创建设备张量，但两端节点各自的 providers 每次 Launch 前仍写这块 buffer，配对规则保证内容一致。

## 12. 静默错误清单

下列问题运行时不报错，写方自查（exporter 侧对应自检见 nnrt skill 的 exporter delta）：

| 漏写 | 后果 |
|---|---|
| `options.rope_type: mrope` | 位置编码按 default 取行，输出静默错误 |
| `per_step` 不在 `stages` 末尾 | 顺序进入 decode 段，未校验 |
| `backend_options` | 性能或权重抽取行为偏离预期 |
| `when: has_images` | vision stage 在无图请求上照跑 |
| `weights` | 外置权重缺失到运行时才暴露 |
| `suppress_token_ids` 写了但无消费者 | 以为生效实际无效 |

## 13. 报错速查

| 报错 | 根因 | 处理 |
|---|---|---|
| `NOT_SUPPORTED`（format_version） | manifest 非 `"1.0"` | 重新导出 |
| `NOT_SUPPORTED`（Compile 期） | kind/backend 未注册 | 查 `RegisterBuiltinGraphNodes()` 注册表 |
| `INVALID_ARGS`（unknown name） | shape/`expand.count`/`repeat.count` 引用了档位变量与 dims 之外的名字 | 补 dims 或改字面量 |
| `INVALID_ARGS`（expand） | 两端未同时含 `{var}`，或展开后名字不存在 | 检查 expand 两端 |
| `INVALID_ARGS`（request 迁移） | `instruction`/`image_tokens` 写在 pipeline 顶层 | 移入 `request` 子块 |
| Build 失败（I/O 契约） | 输入个数/shape/dtype 与 om 不一致；输出 shape/dtype 从 om 读不到 | 以 om dump 为准修 manifest，禁止改代码兜底 |
| 静默行为错误 | `rope_type` 漏写 mrope、`per_step` 不在末尾、`backend_options` 漏写 | 无报错，靠 §12 清单自查 |
