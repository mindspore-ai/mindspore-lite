# manifest_template.json 逐字段注释（字段字典）

- 对象：[manifest_template.json](manifest_template.json)。它是覆盖面最大的 manifest 模板（vision + llm 双图做 embedding，带 LoRA 输入和 DeepStack 展开绑定），数值都是占位值，导出时按模型替换。
- JSON 不能带注释，所以说明单独写在本文档，模板保持可直接加载的形态。
- 「必选」表示解析器强制，缺失即加载失败；「可选」表示缺省时取默认值；「条件必选」表示出现某个前提时才强制。
- 取了不支持的值（枚举表外、不认识的选项键）返回 `MSLLM_ERROR_NOT_SUPPORTED`；结构错误、引用了不存在的名字返回 `MSLLM_ERROR_INVALID_ARGS`。两者都导致加载失败。
- 本文只回答「每个字段是什么、缺了会怎样」。角色注册表与导出者准则见 [PROTOCOL.md](../PROTOCOL.md)，字段归属哪一层的依据见 [DESIGN.md](../DESIGN.md) 第 4 节，已知风险见 [GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 第 12 节。
- 解析与加载期校验在 [graph_manifest.cc](../../src/manifest/graph_manifest.cc)，角色规格表在 [port_spec.h](../../src/manifest/port_spec.h)，Compile 期补充校验在 [pipeline.cc](../../src/pipeline/pipeline.cc)。第 1 至 5 节的字段在解析期检查；解析通过后才报错的约束集中列在第 6 节。

## 1. 顶层

| 字段 | 必选 | 可选值与约束 | 含义与作用 | 主要消费点 |
|------|------|--------------|------------|-----------|
| `format_version` | 必选 | 只接受 `"1.0"` | 协议版本 | `LoadGraphManifest` |
| `model` | 必选 | 对象 | 包元信息与任务类型 | 无 |
| `model.name` | 可选 | 任意字符串 | 模型名，只是元信息。解析后 `src/` 内没有代码读取它 | 无 |
| `model.version` | 可选 | 任意字符串 | 包版本，只是元信息。解析后 `src/` 内没有代码读取它 | 无 |
| `model.task` | 必选 | `generation` / `embedding` | 任务类型，同时指定入口 pipeline | 加载期要求存在 `id` 等于它的 pipeline；[pipeline.cc](../../src/pipeline/pipeline.cc) 的 `Compile` 用 `FindPipeline` 取入口 |
| `model.tokenizer` | 可选 | 包内相对路径 | 分词器资源名 | 声明了就检查资源存在，由引擎加载 |
| `generation` | 可选 | 对象 | 采样策略 | `ParseGenerationPolicy` |
| `generation.stop_token_ids` | 可选 | token id 数组 | 每批只输出首个停止 token 之前的部分 | `llm.cc` 的生成循环 |
| `generation.suppress_token_ids` | 可选 | token id 数组 | 禁止采样出的 token | 已解析并校验，采样器暂不消费（[GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 第 12 节 #20） |
| `graphs` | 必选 | 非空数组，每项一张图，见第 2 节 | 图声明 | 每项的 `id` 必须是标识符且全局唯一 |
| `pipelines` | 必选 | 非空数组，每项一条流水线，见第 5 节 | 编排声明 | 每项的 `id` 必须是标识符且全局唯一 |

token id 数组有三个约束：元素是非负整数且不重复；`stop_token_ids` 与 `suppress_token_ids` 不相交；每个 id 小于所有声明了 `dims.vocab_size` 的图的词表大小。

模板是 embedding 任务，不采样，`generation` 段只用来展示字段位置。

## 2. `graphs[]`：图声明

| 字段 | 必选 | 可选值与约束 | 含义与作用 | 主要消费点 |
|------|------|--------------|------------|-----------|
| `id` | 必选 | 标识符，全局唯一 | 图的名字 | `stages[].graph` 用它引用 |
| `kind` | 必选 | 标识符，内置 `llm` / `vision` / `dflash_target` / `dflash_predict` | 选择执行这张图的节点实现。解析期只检查是不是标识符，未注册的值到 Compile 期由节点工厂报 `NOT_SUPPORTED` | [graph_node_factory.cc](../../src/graph/graph_node_factory.cc) |
| `backend` | 必选 | 非空字符串，内置 `nnrt` | 选择执行器。解析期只要求非空，未注册的值到 Compile 期报 `NOT_SUPPORTED` | 执行器工厂 |
| `backend_options` | 可选 | 对象，只接受下面两个键，值必须是布尔值 | 传给执行器的编译选项 | [graph_node_base.cc](../../src/graph/graph_node_base.cc) 把它写入 `GraphExecutorSource` |
| `backend_options.extreme_performance` | 可选 | 默认 `false` | 为真时把 NNRT 性能模式设为 Extreme | [nnrt_graph_executor.cc](../../src/backend/nnrt/nnrt_graph_executor.cc) |
| `backend_options.extract_sibling_weights` | 可选 | 默认 `false` | 为真时除 `weights` 指定的文件外，还解包同目录下全部 `SubGraph_*.weight` | [nnrt_graph_executor.cc](../../src/backend/nnrt/nnrt_graph_executor.cc) |
| `file` | 必选 | 包内相对路径 | om 文件 | mmap 后交给执行器编译 |
| `weights` | 可选 | 包内相对路径 | 外置权重文件 | 执行器加载权重 |
| `dims` | 可选 | 对象，键是标识符，值是正整数 | 本图的具名维度 | `shape`、`repeat.count`、档位变量的值、`expand.count` 按名字引用 |
| `gears` | 可选 | 非空对象，每个档位也是非空对象 | 动态分档。键是档位名，值是「变量名 到 正整数或 `dims` 名」；变量名不能与 `dims` 重名 | `ResolveInputShapes` 按档位解析 shape |
| `options` | 可选 | 对象，只接受下列键 | 传给节点实现的选项 | `kind` 对应的节点 |
| `options.rope_type` | 可选 | `default`（默认）/ `mrope` | rope 行的取法。任何一张图写了 `mrope`，包里就必须有带 `image` 的输入 | [llm_graph_node.cc](../../src/graph/llm_graph_node.cc) |
| `options.mrope_section` | 可选 | 3 个正整数 `[t, h, w]`，默认 `[24, 20, 20]` | mrope 时前半维按 t / h / w 切分的比例 | [llm_graph_node.cc](../../src/graph/llm_graph_node.cc) |
| `options.embedding_format` | 可选 | `fp16`（默认）/ `w4a16` / `s16s4`，不区分大小写 | token embedding 表的编码格式 | [llm_graph_node.cc](../../src/graph/llm_graph_node.cc) |
| `options.embedding_activation_scale` | 条件必选 | 正数 | `s16s4` 反量化的激活系数。`embedding_format` 为 `s16s4` 时必须写，其他格式不允许写 | [llm_graph_node.cc](../../src/graph/llm_graph_node.cc) |
| `options.logical_context_length` | 条件必选 | 正 int32 | DFlash 有 `seq > 1` 的档位时必需，物理容量还需覆盖尾块补齐 | [dflash_graph_node.cc](../../src/speculative/dflash/dflash_graph_node.cc) |
| `options.mask_token_id` | 条件必选 | 非负 int32，小于词表大小 | `dflash_predict` 构造候选块时必需 | [dflash_predict_graph_node.cc](../../src/speculative/dflash/dflash_predict_graph_node.cc) |
| `inputs` | 必选 | 非空数组，见第 3 节 | 输入张量声明 | 数组顺序就是图内输入顺序 |
| `outputs` | 必选 | 非空数组，见第 4 节 | 输出张量声明 | 数组顺序就是图内输出顺序 |

- `mrope_section` 的默认值定义在 [graph_manifest.h](../../src/manifest/graph_manifest.h)。
- `dims` 名只在一张图内有效，别的图要用必须在自己的 `dims` 里再声明一次。
- 每张图最多一个 `lora` 输入，多个适配器在导出时合并成一个张量。

## 3. `inputs[]`：输入张量声明

### 3.1 通用字段

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `name` | 必选 | 标识符，图内唯一（`repeat` 展开后的名字也要唯一） | 图内张量名，binding 的 `to.input` 和 sharing 的 `inputs` 按它定位 |
| `role` | 必选 | 输入角色，取值见 [PROTOCOL.md](../PROTOCOL.md) 的角色注册表 | 决定这个输入由谁填、要不要表。输入角色表与输出角色表分开查找，在输入上写输出角色会加载失败 |
| `dtype` | 必选 | `int32` / `fp16` / `fp32` / `uint8` / `int8`，不区分大小写 | 输入精度 |
| `shape` | 条件必选 | 非空数组，见下文 | 输入形状。没有写 `image` 时必须写 |
| `table` | 条件必选 | 包内资源路径 | 输入数据的来源表。`rope_cos`、`rope_sin`、`attention_mask`、`embedding_weight`、`embedding_scale` 必填；`token_embeds` 可填；其他角色不允许写 |
| `inplace` | 条件必选 | 布尔值，默认 `false` | 为真表示图会就地写入并跨调用保留这个张量。`kv_cache` 必须为 `true`，其他角色不允许为 `true` |
| `image` | 可选 | 对象，见 3.2 | 代替 `shape` 描述图片批的几何。只有 `pixels` 角色可用，与 `shape` 不能同时写 |

`shape` 的每一维有三种写法：正整数字面量；维度名；`"a * b"` 形式的乘积，`a`、`b` 是字面量或维度名。维度名先查档位变量，查不到再查本图 `dims`。

### 3.2 `image`

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `height` | 必选 | 正整数 | 图片高度（像素） |
| `width` | 可选 | 正整数，默认等于 `height` | 图片宽度（像素） |
| `patch_size` | 可选 | 正整数，默认 16 | patch 边长 |
| `temporal_patch_size` | 可选 | 正整数，默认 2 | 每个 patch 叠加的帧数 |
| `spatial_merge_size` | 可选 | 正整数，默认 2 | 合并的 patch 边长 |
| `in_channels` | 可选 | 正整数，默认 3，且只接受 3 | 图片通道数 |

`image` 只接受上面这些键，并且有三条几何约束：`height` 与 `width` 都能被 `patch_size` 整除；按 patch 数算出的行数与列数都能被 `spatial_merge_size` 整除；各项乘积不溢出 int32。

执行器不直接读 `image`。解析器用它推导出输入 shape：行数等于 `(height / patch_size) * (width / patch_size)`，列数等于 `in_channels * temporal_patch_size * patch_size * patch_size`。模板的值是 448 / 14 = 32，所以 `pixel_values` 的 shape 是 `[1024, 1176]`。

### 3.3 `repeat`

`repeat` 把一组张量声明复制多份，每份把成员 `name` 里的 `{var}` 换成该份的下标。

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `repeat.var` | 必选 | 标识符 | 循环变量名 |
| `repeat.count` | 必选 | 正整数，或本图 `dims` 里的名字；不超过 65536 | 复制份数 |
| `tensors` | 必选 | 非空数组，每项是一个张量声明 | 每份里的成员 |

展开后成员的排列顺序是：第 i 份的第 j 个成员，排在第 i + 1 份的第 j 个成员之前。展开后的名字里不能再有 `{`。

输出侧的 `repeat` 组多一条约束：成员的 `role` 必须是 `feature`，整组对应 om 的一个物理输出，展开后的每个成员是它的一个平面。

### 3.4 模板输入速查

| 图 | 输入 | role | 说明 |
|----|------|------|------|
| text | `valid_seq_len` | `seq_len` | 本 chunk 的有效 token 数 |
| text | `lmhead_idx` | `lmhead_index` | 取 lm_head 的哪一行 |
| text | `rope_cos`、`rope_sin` | `rope_cos`、`rope_sin` | 位置编码表，`table` 必填 |
| text | `inputs_embeds` | `token_embeds` | token embedding。模板带了 `table`，由节点在主机侧查表；它同时是散射的基准槽 |
| text | `attention_mask` | `attention_mask` | 注意力掩码表 |
| text | `lora_weights` | `lora` | 全部 LoRA 适配器合并成的一个一维张量，设计见 [DESIGN.md](../DESIGN.md) 第 5 节 |
| text | `deepstack_embeds_{k}` | `zero_fill` | 默认全 0，由 `scatter_rows` 绑定覆盖图片 span 内的行 |
| text | `past_key_{layer}`、`past_val_{layer}` | `kv_cache` | 设备侧 KV cache，必须写 `"inplace": true` |
| vision | `pixel_values` | `pixels` | 每张图片的像素矩阵，由请求直接提供，用 `image` 代替 `shape` |

`kv_cache` 输入不带 `table`，只靠 `"inplace": true` 声明它在多次运行之间保留。

## 4. `outputs[]`：输出张量声明

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `role` | 必选 | `logits` / `embedding` / `feature` / `token` | 输出的去向。`feature` 表示中间特征，可以被 binding 取走 |
| `name` | 可选 | 标识符，图内唯一 | manifest 内部的引用名，binding 的 `from.output` 按它定位。不需要被引用的输出可以不写 |
| `repeat` | 可选 | 同 3.3 | 把一组 `feature` 输出声明为一个物理输出的多个平面 |

输出可声明非空的 `shape`，此时必须同时提供 `dtype`。DFlash 节点按 gear 求值并设置输出 shape。
实际 dtype 从 OMC 读取，校验范围见 [GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 2.3。`table`、`image`、`inplace` 写在输出上会加载失败。

模板声明了三个输出：text 图的 `embedding`（任务输出），vision 图的 `image_embeds`（`feature`），以及 vision 图的 `deepstack_embeds_{k}`（`feature` 的 `repeat` 组）。

## 5. `pipelines[]`：编排声明

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `id` | 必选 | 标识符，全局唯一 | pipeline 的名字，`id` 等于 `model.task` 的是入口 |
| `request` | 必选 | 对象，可以为空 | 请求协议字段。`instruction`、`image_tokens` 只能写在这里，写在 pipeline 这一层会加载失败并提示重新导出 |
| `request.instruction` | 可选 | 任意字符串 | 请求没有带 instruction 时使用的默认指令，消费点在 [embed.cc](../../src/pipeline/embed.cc) |
| `request.image_tokens` | 条件必选 | 对象，恰好 `image`、`vision_start`、`vision_end` 三个键，值都是正整数 | 定位输入序列里图片 span 的三个 token id。pipeline 含 `per_image` 阶段时必须写 |
| `stages` | 必选 | 非空数组，见 5.1 | 阶段序列 |
| `bindings` | 可选 | 数组，见 5.2 | 图到图的数据拷贝 |
| `sharing` | 可选 | 数组，见 5.3 | 图到图的零拷贝别名 |

`request.image_tokens` 的三个 id 都要小于所有声明了 `dims.vocab_size` 的图的词表大小。

### 5.1 `stages[]`

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `id` | 必选 | 标识符，pipeline 内唯一 | 阶段的名字，binding 与 sharing 用它引用 |
| `graph` | 必选 | 已声明的 graph `id` | 这个阶段运行的图 |
| `gear` | 条件必选 | 该图 `gears` 里的档位名 | 图有 `gears` 时必须写且必须存在；没有 `gears` 的图不允许写 |
| `iterate` | 必选 | `once` / `per_image` / `per_chunk` / `per_step` | 运行次数，见下表 |
| `when` | 可选 | 只接受 `has_images` | 请求没有图片时跳过这个阶段 |

| `iterate` | 运行次数 |
|----------|----------|
| `once` | 整个请求运行一次 |
| `per_image` | 每张图片运行一次，没有图片时运行零次 |
| `per_chunk` | 把输入按所选档位的 `seq` 分块，每块运行一次 |
| `per_step` | 每轮解码运行一次，输入长度为 1。[DFlash 示例](qwen3_dflash_generation.json)中 predict 和 verify 各运行一次，返回一批已确认的 token |

阶段按数组顺序运行。约定 `per_step` 阶段放在 `stages` 末尾，解析器不强制（[GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 第 12 节 #2）。

### 5.2 `bindings[]`

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `id` | 必选 | 标识符，pipeline 内唯一 | binding 的名字 |
| `from.stage` | 必选 | 已声明的阶段 id | 源阶段 |
| `from.output` | 必选 | 源图的输出名 | 数据从哪里来 |
| `to.stage` | 必选 | 排在 `from.stage` 之后的阶段 id | 目标阶段 |
| `to.input` | 必选 | 目标图的输入名 | 数据到哪里去 |
| `mode` | 可选 | `scatter_rows`（默认，可以省略）/ `whole` | 拷贝方式，见下表 |
| `expand` | 可选 | 对象 `{var, count}`，只用于 `scatter_rows` | 把一条绑定复制成 `count` 条 |

| 约束 | `scatter_rows` | `whole` |
|------|----------------|---------|
| 拷贝方式 | 把源的特征行写进目标输入中图片 span 对应的行，span 外的行保持默认值 | 把源输出整张量拷进目标输入 |
| 源输出 | 特征源图的输出（当前即视觉图） | 任意输出 |
| 目标输入的 role | `token_embeds` 或 `zero_fill` | `passthrough` |
| `expand` | 支持 | 不支持 |
| 目标输入已被 sharing 占用 | 拒绝 | 拒绝，只限借用方一侧 |
| Compile 期的额外要求 | 同一目标图的各散射目标行宽一致 | 两端都是 fp16 且元素个数相等 |

`passthrough` 只能作 `whole` 绑定的目标，不能接收散射。

`expand` 有两条约束：`from.output` 与 `to.input` 都必须含 `{var}`；`count` 是正整数或目标图 `dims` 里的名字。第 k 条边连接第 k 个输出与第 k 个输入。

基准槽：同一个目标图有多条 `scatter_rows` 绑定时，每条占特征块的一个槽。喂 `token_embeds` 的那条是基准槽，图片 span 的长度必须等于它的源行数；没有绑定喂 `token_embeds` 时，取第一条 `scatter_rows` 绑定。

模板声明了两条绑定。`vision_to_inputs_embeds` 把 `image_embeds` 散射进 `inputs_embeds`，它是基准槽。`vision_to_deepstack` 展开 `num_deepstack` 条，第 k 条把 `deepstack_embeds_{k}` 散射进 text 图的 `deepstack_embeds_{k}`。

### 5.3 `sharing[]`

sharing 是零拷贝别名：提供方阶段的输入张量直接挂给借用方阶段，借用方不为这个输入另分配设备内存。bindings 拷贝数据，sharing 共用内存。

| 字段 | 必选 | 可选值与约束 | 含义与作用 |
|------|------|--------------|-----------|
| `id` | 必选 | 标识符，pipeline 内唯一 | sharing 的名字 |
| `from.stage` | 必选 | 已声明的阶段 id | 提供方阶段 |
| `from.inputs` | 必选 | 非空字符串数组 | 提供方图里被共用的输入名 |
| `to.stage` | 必选 | 排在 `from.stage` 之后的阶段 id | 借用方阶段 |
| `to.inputs` | 必选 | 非空字符串数组，与 `from.inputs` 等长 | 借用方图里对应的输入名，按位置一一配对 |

每一对输入在加载期要满足四个条件：

1. 两个阶段运行不同的图。
2. 两端的 role 相同、dtype 相同。
3. 表角色的两端引用同一张表。
4. `lora` 不能共享；`kv_cache`（inplace）与常量表输入（`embedding_weight`、`embedding_scale`）可以共享。

pipeline 省略 `bindings` 时解析器不会再读 `sharing`，别名静默失效。需要 sharing 时要显式写 `"bindings": []`（[GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 第 12 节 #22）。

## 6. 解析通过之后才报错的约束

加载期只检查 manifest 自身是否自洽。下面这些约束依赖节点或执行器，在 `Pipeline::Compile` 时才检查。

| 约束 | 检查位置 |
|------|----------|
| `kind` 与 `backend` 已注册 | `CreateStages`，由节点工厂与执行器工厂报错 |
| 跨角色、依赖图类型的语义约束（llm 图的必选角色、`rope_cos` 与 `rope_sin` 成对等），规则见 [PROTOCOL.md](../PROTOCOL.md) 的蕴涵规则总表 | 节点的 `OnInit` / `OnBuild` |
| 各档位的 `seq` 整除 `max_length` | `LlmGraphNode::OnInit` |
| sharing：一对输入在每个档位下解析出的 shape 都相同；同一个目标输入只能被共享一次 | `PlanSharing` |
| binding：5.2 表中的各项约束 | `PlanBindings` |
| `whole` 绑定的两端元素个数相等 | `FinishBindings` |
| 输入的 dtype 与静态维度与 om 实际描述一致 | 执行器编译 om 之后 |

## 7. 字段归属哪一层

[DESIGN.md](../DESIGN.md) 第 4 节把 manifest 字段分到三层，依据见该文档的归属总表。这里只列出结论。

| 层 | 职责 | 模板里与它相关的字段 |
|----|------|----------------------|
| A 域 om 契约 | 让执行器能编译并运行一个 om | `backend`、`backend_options`、`file`、`weights`、`dims`、`gears`，以及 `inputs[]` 的 `name`、`dtype`、`shape`、`image`、`inplace`、`repeat` |
| B 域 AI 知识共性 | 由 `kind` 选中的节点实现，负责模型相关的取数逻辑 | 不独占字段。`kind` 决定用哪个实现；`options.*`、`inputs[].table`、`inputs[].role` 的值由它读取 |
| C 域编排 | 决定运行顺序与图间数据流 | `model.task` 与 `pipelines[]` 的全部字段；`inputs[].role` 决定一条 binding 能否指向某个输入 |

## 8. 一图流

```text
manifest.json（本模板）
  |
  | 解析与加载期校验（graph_manifest.cc）
  |     format_version、model.task 对应的入口 pipeline、graphs / pipelines 的 id 查重
  |     每个张量的 role / dtype / table / inplace / image / shape
  |     stage 引用的图与档位、binding 两端的名字、sharing 的配对
  v
GraphManifest
  |
  | Compile（pipeline.cc）
  |     kind 选节点，backend 选执行器并编译 om
  |     stages 生成 StagePlan，bindings 生成 CopyPlan，sharing 生成共享输入对
  |     第 6 节列出的补充校验
  v
Pipeline
  |
  | 运行（RunStages，依次经过 LaunchChunk 与节点 Launch）
  |     vision 阶段：每张图片拷入 pixel_values 后运行，得到 image_embeds 与 deepstack 平面
  |     拷贝：按 CopyPlan 把特征行散射进 inputs_embeds 与 deepstack_embeds_{k}
  |     prefill 阶段：节点填入 seq_len、rope、mask、token_embeds，按 chunk 运行
  |     输出：embedding 写入 PipelineOutput
  v
结果
```

模板是 embedding 任务，没有解码阶段。生成任务的形态见 [qwen3_generation.json](qwen3_generation.json)。

## 9. 附录

### 9.1 旧布局到现行布局的迁移

| 旧字段 | 现在写在哪 |
|--------|-----------|
| `architecture.*` 下的维度、`npu.max_length` | `graphs.<id>.dims` |
| `npu.chunk_size` | `gears.<档位>.seq` |
| `rope_type`、`mrope_section` | `graphs.<id>.options` |
| `assets.embedding`、`rope_cos`、`rope_sin`、`attention_mask` | 对应输入上的 `table` |
| `architecture.name` | 删除，由 `kind` 取代 |
| `architecture.vision.*` 的几何参数 | `pixel_values` 输入上的 `image` |
| `architecture.embedding_instruction`、三个 vision token id | `pipelines[].request.instruction`、`request.image_tokens` |
| `assets.tokenizer` | `model.tokenizer` |
| KV 输出 `out_key_{layer}`、`out_val_{layer}` | 删除，改为在 `kv_cache` 输入上写 `"inplace": true` |
| 直接写在 pipeline 层的 `instruction`、`image_tokens` | 移入 `request` 对象 |

迁移时用 `LoadGraphManifest` 做过回归，有三条记录：两份金样都能加载；只写 `image: {"height": 32}` 时推导出的 `pixel_values` shape 是 `[4, 1536]`，与迁移前的字面量一致；30 个变体里该失败的 26 个都按预期失败。

### 9.2 解析器不强制、但决定运行时行为的字段

下面这些字段省略后能通过加载，运行行为却会改变。导出器必须写对。

| 字段 | 省略后的后果 |
|------|--------------|
| `options.rope_type: mrope` | 退回 `default` rope，多模态的位置编码出错且不报错（[GRAPH_PIPELINE.md](../GRAPH_PIPELINE.md) 第 12 节 #19） |
| `backend_options` | 两个编译选项都按 `false` 处理 |
| `stages[].when: has_images` | 没有图片的请求也会运行视觉阶段 |
| `weights` | 不加载外置权重 |
| `request.instruction` | 请求没有带 instruction 时回退为空字符串 |

### 9.3 与 manifest.schema.json 的两处差异

[manifest.schema.json](../manifest.schema.json) 比解析器多要求了两处。冲突时以解析器为准。

| 位置 | schema 的要求 | 解析器的行为 |
|------|---------------|--------------|
| `model` | `name`、`version`、`task` 都必填 | 只强制 `task` |
| `bindings[]` | `id`、`from`、`to`、`mode` 都必填 | `mode` 可以省略，默认 `scatter_rows` |
