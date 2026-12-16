# .msl Model Format Specification

> 状态：规范与运行时均已实现（`src/manifest/graph_manifest.*`、`src/graph/*`、`src/pipeline/*`，
> 含 vision→text 散射、多视觉图源与文本 whole 级联的 Fake 行为测试）。
> 格式只有一种：`.msl` 容器 + 包内 `manifest.json`，元数据是一份结构化 JSON。

## 容器 + manifest.json

### 设计目标

- **单文件自包含**：一个 `.msl` 即完整交付物；元数据是一份结构化 JSON，不再压平成 KV
  （LoRA 契约为例外：导出器把少量 LoRA 契约键写入 KV 区，见「容器字节参考 › KV 键注册表」）。
- **编排显式化**：多个 omc 之间的级联关系（含视觉输出按 span 散射到文本图）在 manifest 里声明，
  运行时加载后据此生成执行编排器，不在 C++ 里按模型硬编码。
- **稳定**：布局与语义分离。改容器布局必须升 `version`；manifest 只加字段不升版本。
- **清晰**：字段按「模型是什么 → 有哪些图 → 怎么串 → 数据怎么流」分层，每层只回答一个问题。
- **可扩展**：未知字段忽略；新增图、档位、pipeline、绑定都不需要改容器布局。

### 容器布局（小端，多字节字段为 u32/u64 LE）

```text
+------------------+----------------------------------------------------+
| MslHeader (24B)  | magic ".MSL" | version u32 | kv_count u32           |
|                  | resource_count u32 | alignment u32 | reserved u32   |
+------------------+----------------------------------------------------+
| KV 区            | kv_count 条元数据（编码见「容器字节参考」）；       |
|                  | 普通模型包为 0；LoRA 基模/适配器包写 LoRA 契约键     |
+------------------+----------------------------------------------------+
| 资源表           | resource_count 条 × 88B                             |
|                  | name[64] | offset u64 | size u64 | access u32 | rsv |
+------------------+----------------------------------------------------+
| 数据区           | 各资源 payload，offset 对齐到 alignment（4096）     |
+------------------+----------------------------------------------------+
```

路径约束（完整相对路径、禁止 `..` 穿越、`offset % alignment == 0`）与资源内容格式见「容器字节参考」。

| 字段 | 值 | 说明                                        |
|------|----|---------------------------------------------|
| magic | `2E 4D 53 4C`（".MSL"） | 按字节比较                        |
| version | `1` | 容器布局版本；未知 version 运行时拒绝        |
| kv_count | N | KV 元数据条数（普通包为 0，LoRA 包见「KV 键注册表」） |
| resource_count | M | 资源条数                                    |
| alignment | `4096` | payload 对齐粒度                            |
| reserved | `0` | 保留                                        |

> 容器 `version`（布局版本，值为 `1`）与 `manifest.json` 的 `format_version`（manifest 模式版本，值为 `"1.0"`）
> 是两个独立的版本号：前者描述字节布局，后者描述 JSON 字段模式。

`manifest.json` 是一个普通资源条目：

- 资源名固定为 `manifest.json`，必须恰好出现一次，`access = 1 (read)`。
- 内容为 UTF-8 JSON，payload 长度即 JSON 字节数。
- 目录形态（散包）用的是**同一份 JSON**，放在包根目录的 `manifest.json`，资源名即相对路径。
  加载入口：给文件路径按 `.msl` 打开，给目录路径读其下 `manifest.json`。

### manifest.json 结构

```json
{
  "format_version": "1.0",
  "model": {},
  "generation": {},
  "graphs": [ { "id": "<graph_id>", "dims": {}, "options": {}, "inputs": [], "outputs": [] } ],
  "pipelines": [ { "id": "<pipeline_id>", "request": {}, "stages": [], "bindings": [], "sharing": [] } ]
}
```

三层编排模型：

| 层 | 回答的问题 | 内容                                 |
|----|-----------|--------------------------------------|
| `graphs` | 有哪些图，每张图长什么样 | omc 文件、外置权重、档位表、逐张量 I/O |
| `pipelines[].stages` | 图按什么顺序跑 | 阶段序列，每个阶段选一张图和一个档位 |
| `pipelines[].bindings` | 图之间的数据怎么流 | 从某个阶段的输出到另一个阶段输入的绑定 |
| `pipelines[].sharing` | 相邻图的哪些输入共用同一块设备内存 | 成组零拷贝别名声明（可选，默认无） |

完整示例见 `docs/examples/qwen3_generation.json`（单图、prefill/decode 分档）和
`docs/examples/qwen3_vl_embedding.json`（双图、视觉散射）。

### model / generation

某张图固有的参数一律写在那张图上（见 `graphs`），顶层只放属于整个模型的字段。

| 段 | 字段 | 说明 |
|----|------|------|
| `model` | `name` `version` `task` | `task` 为 `generation` 或 `embedding` |
| `model` | `tokenizer` | tokenizer 资源名，可省 |
| `generation` | `stop_token_ids` `suppress_token_ids` | token id 数组，任务级策略；不得超出文本图的 `vocab_size` |

### graphs（图节点）

数组，每项以 `id` 字段标识（不使用 JSON 键，便于扩充多图）；一个节点对应一个 omc：

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | 全局唯一，`stages[].graph` 用它引用 |
| `kind` | 是 | 节点类型，决定用哪个 `GraphNode` 实现承载这张图；取值由节点注册表决定，内置 `llm`（文本图）、`vision`（视觉塔）、`dflash_target`（target + inject）、`dflash_predict`（draft prediction）；解析期只校验标识符语法，未注册的 `kind` 到 Compile 期节点工厂才报 `NOT_SUPPORTED` |
| `backend` | 是 | 加载期仅校验非空；注册表当前只内置 `nnrt`，未注册值到 Compile 期执行器工厂才报 `NOT_SUPPORTED`（与 `kind` 同理，exporter 须自查） |
| `dims` | 否 | 本图固有的「名字 → 正整数」表，自由格式。shape、`repeat.count`、档位值、binding 的 `expand.count` 用名字引用它，例如 `"hidden_size"`。值必须是正整数 |
| `options` | 否 | 节点选项，由 `kind` 的实现读取，与 `backend_options` 对称；出现本版本不认识的选项名加载期报错。`llm` 支持 `rope_type`（`default` / `mrope`，默认 `default`）、`mrope_section`（`[t, h, w]`，默认 `[24, 20, 20]`，只对 `mrope` 生效）。`mrope` 要求包里有带 `image` 几何的输入。`llm` 还支持 `embedding_format`（`fp16` / `w4a16` / `s16s4`，默认 `fp16`，主机侧 token embedding 表的编码）与 `embedding_activation_scale`（正数，`s16s4` 必填，其他格式不允许出现） |
| `backend_options` | 否 | backend 的编译选项，导出时固化，只有该 backend 的 executor 读取。`nnrt` 支持 `extreme_performance`（bool，默认 false，性能模式）、`extract_sibling_weights`（bool，默认 false，加载 `weights` 同目录下的全部 `SubGraph_*.weight`）；出现其他选项名加载期报错 |
| `file` | 是 | omc 资源名，资源表条目须为 `access = 0 (mmap)` |
| `weights` | 否 | 外置权重资源名（omg `--save_weights_as_external_data` 产出的 `SubGraph_0.weight`） |
| `gears` | 否 | 档位表；无动态维的静态图省略 |
| `inputs` | 是 | 输入张量声明，**数组顺序即图内输入顺序** |
| `outputs` | 是 | 输出张量声明，**数组顺序即图内输出顺序**；支持 `repeat` 展开——一个 `repeat` 组在 om 中打包为**一个**物理输出（位于其首个成员的位置），组内每个成员是它的一个平面，节点按声明顺序提供平面视图 |

DFlash 节点使用以下 `options`，示例见 [qwen3_dflash_generation.json](examples/qwen3_dflash_generation.json)。

| 选项 | 约束 | 含义 |
|------|------|------|
| `logical_context_length` | 正 int32，`seq > 1` 时必须提供 | 有效上下文长度。省略时取物理长度，每个档位还须预留至少 `seq - 1` 个位置用于尾块补齐 |
| `mask_token_id` | `dflash_predict` 必填，非负 int32 且小于词表大小 | predict 构造候选块时使用的 mask token |

张量声明：

| 字段 | 适用 | 说明 |
|------|------|------|
| `name` | 输入必填 | 图内张量名；运行时按名字校验和写入 |
| `role` | 全部必填 | 运行时数据来源或去向，取值见角色注册表 |
| `dtype` | 输入必填，输出声明 shape 时必填 | `int32` `fp16` `fp32` `uint8` `int8`；实际输出 dtype 从编译图读取，当前 executor 不与输出声明的 dtype 比对 |
| `inplace` | 仅输入，默认 false | 图会写入并跨调用保留的张量（KV cache），见下 |
| `shape` | 输入必填（或用 `image`），输出可选 | DFlash 按 gear 解析非空输出 shape，NNRT 设置描述符后分配张量，读回结果无法独立校验 OMC 各档输出，见 [GRAPH_PIPELINE.md](GRAPH_PIPELINE.md) 2.3 |
| `table` | 查表角色 | `rope_cos` `rope_sin` `attention_mask` `embedding_weight` `embedding_scale` 必填，值为包内资源名；`token_embeds` 可选（图内没有 lm_head、由节点在主机侧查表时必填）；其他角色不允许 |
| `image` | 仅 `role = pixels` 的输入 | 图片批的几何，代替 `shape`，见下 |

成组张量用 `repeat` 展开一次声明一族，展开后的顺序即 `tensors` 在每个 `layer` 上依次排列：

```json
{ "repeat": { "var": "layer", "count": "num_layers" },
  "tensors": [
    { "name": "past_key_{layer}", "role": "kv_cache", "inplace": true, "dtype": "fp16",
      "shape": [1, "num_kv_heads", "max_length", "head_dim"] },
    { "name": "past_val_{layer}", "role": "kv_cache", "inplace": true, "dtype": "fp16",
      "shape": [1, "num_kv_heads", "max_length", "head_dim"] }
  ] }
```

`name` 和 `shape` 里的 `{var}` 取当前循环变量的值。

**inplace（就地写入的输入）**：`kv_cache` 输入必须声明 `"inplace": true`，表示该张量由图写入、跨调用保留（设备 KV cache）。
运行时 executor 负责三件事：所有档位共用同一块内存；会话重置时清零；om 带回写输出时把该张量同时作为图的输出交给 `RunSync`。
`outputs` 里不再声明 KV 回写张量，只列节点要读取的结果（`logits` / `embedding` / `feature` / `token`）。
om 的输出顺序约定：先按物理输出顺序列出全部输出——`repeat` 组输出计为**一个**（取其首个成员的位置），
其余按声明顺序；其后（如果有）按 `inputs` 顺序列出各 inplace 输入；
Build 时 om 的输出个数必须等于「物理输出数」（`repeat` 组计为一）或「物理输出数 + inplace 输入数」，后者逐个比对 shape 与 dtype。

**shape 维度的写法**：

- 整数：字面量。
- 字符串：一个名字，取值顺序是「档位变量 → 本图的 `dims`」；两处都找不到则加载失败。
- 多个项用 ` * ` 连接：相乘，如 `"vocab_size * hidden_size"`。
- `repeat` 的循环变量只出现在 `name` 里，不能用在 `shape` 中。

**image（图片输入的几何）**：`role = pixels` 的输入可以用 `image` 代替 `shape`，shape 由几何推导，不再手写：

| 字段 | 默认 | 说明 |
|------|------|------|
| `height` | 必填 | 输入图片高度（像素） |
| `width` | 等于 `height` | 输入图片宽度（像素） |
| `patch_size` | 16 | patch 边长；`height` / `width` 必须能被它整除 |
| `temporal_patch_size` | 2 | 每个 patch 叠加的帧数 |
| `spatial_merge_size` | 2 | 合并的 patch 边长；`height / patch_size` 必须能被它整除 |
| `in_channels` | 3 | 图像通道数 |

推导结果：行数 `(height / patch_size) × (width / patch_size)`，列数 `in_channels × temporal_patch_size × patch_size²`。
例如 `{"height": 32}` 得到 `[4, 1536]`。合并后的网格高宽（MRoPE 和 `scatter_rows` 用）也从这里得出。
出现表外的字段加载期报错。

**gears（档位）**：omc 编译时用 `--dynamic_dims` 枚举了序列长度，一个档位对应一个枚举值；
设备在 RunSync 时按输入 shape 匹配档位，所以运行时必须按所选档位的 shape 创建输入张量。
档位表给每个档位名定义一组变量值，例如 prefill 和 decode 共用同一个 omc：

```json
"gears": { "prefill": { "seq": 32 }, "decode": { "seq": 1 } }
```

档位的值是整数或本图 `dims` 里的名字；变量名不能与 `dims` 重名。
校验：每个档位必须给本图 shape 里用到的全部变量赋值。

档位下标按档位名的字典序分配（`std::map` 遍历序）：如上例 `{"prefill": ..., "decode": ...}` 的实际下标是 `decode = 0`、`prefill = 1`。stage 只写档位名，由 Compile 期换算为下标，manifest 作者无需关心顺序；但调试日志与测试构造档位表时按下标。

**输出为什么按顺序绑定**：Kirin DDK 会重命名所有输出（如 `output_0_enum_shape_graph/case0_0`），
设备上无法按输出名匹配；运行时以 manifest 的 `outputs` 声明顺序为准（`repeat` 组成员经节点的平面视图映射到打包的物理输出），`name` 只用于 manifest 内部引用。
校验时输入按名字（NNRT 暴露名字时）和数量比对，输出只比对数量。
inplace 输入的回写输出排在声明输出之后，按 `inputs` 顺序对应，不依赖输出名。

### pipelines（阶段序列）

数组，每项以 `id` 字段标识（不使用 JSON 键，便于扩充多 pipeline）。入口 pipeline 是 `id == model.task` 的那一项。

pipeline 级字段（请求层属性）：

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | 全局唯一，等于 `model.task` 的是入口 |
| `request` | 是 | 请求协议子块——进入 pipeline 之前由引擎 / API 层消费的字段都收在这里；`stages` / `bindings` / `sharing` 之外只允许它，保证 pipeline 体只剩调度与数据流 |
| `request.instruction` | 否 | 请求没有自带 instruction 时使用的默认指令 |
| `request.image_tokens` | 有 `per_image` 阶段时必填 | `{"image": ..., "vision_start": ..., "vision_end": ...}` 三个 token id，用来在输入序列里定位图片 span；不得超出文本图的 `vocab_size`。旧扁平位置（pipeline 直接写 `instruction` / `image_tokens`）加载报错，须重新导出 |

阶段字段：

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | pipeline 内唯一，bindings 用它引用 |
| `graph` | 是 | `graphs` 数组中某项的 `id` |
| `gear` | 静态图可省 | 该图 `gears` 的档位名 |
| `iterate` | 是 | 迭代粒度，见下表 |
| `when` | 否 | 跳过条件，仅支持 `has_images`：请求没有图片时跳过该阶段 |

| `iterate` | 一次调用的语义 |
|-----------|----------------|
| `once` | 跑一次 |
| `per_image` | 请求里每张图跑一次，输出沿第 0 维按顺序累积 |
| `per_chunk` | 按阶段所选档位的序列长度分块跑完整个输入 |
| `per_step` | 跑一个解码步 |

decode 的循环（采样 → 喂回 → 直到 EOS）由 pipeline 代码驱动：manifest 只声明 decode 阶段用
哪个档位、每次调用跑一步，循环次数、停止条件都在 `pipeline/` 代码里。
DFlash 的一次 `RunStep` 依次运行 predict、verify 两个 `per_step` 阶段，输入一个 token，可返回多个已确认的 token。

### bindings（数据流绑定）

每个阶段的输入默认由其 `role` 对应的内置提供者填充；binding 在此之上声明「图到图」的数据流。
`bindings` 可省略，等价于空数组。binding 有两种模式：

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | pipeline 内唯一 |
| `from` | 是 | `{"stage": ..., "output": <outputs 里的 name>}` |
| `to` | 是 | `{"stage": ..., "input": <inputs 里的 name>}` |
| `mode` | 否 | `scatter_rows`（默认）或 `whole`，见下 |
| `expand` | 否 | 仅 `scatter_rows`：`{"var": ..., "count": ...}`，见下 |

**`scatter_rows`**（按图片 span 散射行），语义与现有 `PrepareRows` / `WriteDeepstack` 一致：

1. `from.stage` 的输出必须是特征源图的特征输出，每张图产出 `[rows_src, hidden]`；`rows_src` 为合并后的
   网格行数，即 `(image_size / patch_size / spatial_merge_size) × (image_width / patch_size / spatial_merge_size)`。
2. 多条绑定进入同一目标图时，每条绑定占特征块中一个槽位，各槽位按其源行数 `rows_src` 累计行偏移；
   喂 `token_embeds` 的槽是基准槽（没有 `token_embeds` 绑定时取第一条 `scatter_rows` 绑定），`rows` 即基准槽的源行数。
3. 请求里的每个 image span 是一段 token 位置 `[start, start + len)`，要求 `len == rows`（基准槽源行数）。
4. 目标输入中落在第 n 个 span 内第 i 个位置的行，取源的第 `n × rows + i` 行；span 之外的行保持 role 默认值
   （`token_embeds` 为查表结果，`zero_fill` 为 0）。
5. 目标输入的 `role` 必须是 `token_embeds` 或 `zero_fill`（`Feed::kScatter` 角色；`passthrough` 只能作
   `whole` 绑定的目标，不能接收散射）。不同视觉图可以各自作为源。
6. `expand` 把一条绑定**复制成 `count` 条普通边**：`from.output` 与 `to.input` 里的 `{var}` 用同一个下标
   同步替换（两端都必须含 `{var}`，加载期校验展开后的每个名字都存在），第 k 条边是
   「第 k 个声明输出 → 第 k 个展开输入」的普通 `scatter_rows` 绑定，各占自己的槽位。
   多平面源图用 `outputs` 的 `repeat` 组声明（om 把整组打包为一个物理输出，节点提供逐平面视图），
   因此 pipeline 只做纯文本替换，不知道「切片」的存在。`count` 是整数或目标图 `dims` 里的名字。

```json
{ "id": "vision_to_deepstack",
  "from": { "stage": "vision", "output": "deepstack_embeds_{k}" },
  "to": { "stage": "prefill", "input": "deepstack_embeds_{k}" },
  "mode": "scatter_rows",
  "expand": { "var": "k", "count": "num_deepstack" } }
```

**`whole`**（整张量直拷）：源阶段每次启动后，把输出张量整体拷贝到目标输入，不做任何按行重排。
语义上是 om 级联：上游图的输出直接充当下游图的一个输入，与 token / 图片 span 无关。

1. 目标输入的 `role` 必须是 `passthrough`（整块由 binding 填充，节点自身不写它）。
2. 源输出与目标输入必须同为 fp16 且元素个数相等；不支持 `expand`。
3. `from.stage` 与 `to.stage` 典型地按同一 `seq` 档位分块（`per_chunk`），逐 chunk 拷贝；
   文本级联的下游图用 `passthrough` 输入替代 `token_embeds`，无需 embedding 表、不做 token 查表。

```json
{ "id": "backbone_to_head",
  "from": { "stage": "backbone", "output": "hidden_states" },
  "to": { "stage": "head", "input": "hidden_in" },
  "mode": "whole" }
```

### sharing（图间输入共享）

`bindings` 回答「图之间哪些数据要流动」，`sharing` 回答「相邻阶段的图之间哪些输入可以共用同一块设备内存」。
两组输入只做**别名**，不发生任何拷贝：消费方（`to.stage`）的对应输入槽位不创建自己的设备张量，
而是在 Compile 期直接挂到提供方（`from.stage`）的那一份上。
典型场景：graph1 有 10 个输入，其中 5 个与 graph2 共用——graph1 执行后这 5 个输入不释放，graph2 直接读。
`sharing` 可省略，等价于空数组。

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | 是 | pipeline 内唯一 |
| `from` | 是 | `{"stage": ..., "inputs": [<inputs 里的 name>, ...]}`，提供方（先执行） |
| `to` | 是 | `{"stage": ..., "inputs": [...]}`，消费方；`inputs` 与 `from.inputs` 等长且按序配对 |

```json
"sharing": [
  { "id": "vision_request_and_tables",
    "from": { "stage": "vision", "inputs": ["pixel_values", "rope_cos", "rope_sin", "attention_mask", "grid"] },
    "to":   { "stage": "text",   "inputs": ["pixel_values", "rope_cos", "rope_sin", "attention_mask", "grid"] } }
]
```

语义与约束（全部在 Load / Compile 期强制）：

1. **零拷贝别名，不是拷贝**。消费方图不为自己那份共享输入分配设备内存，每次 RunSync 用的就是提供方
   的张量。共享常量表在初始化时写入，共享 KV 由图原地更新。其他输入的写者包括两端节点各自的 providers（每次 Launch 前写自己那份输入，第 3 条
   的配对规则保证两边写入的内容一致），以及挂在该槽位上的 `whole` binding（此时对应的 `passthrough`
   不被节点自身写入）。`scatter_rows` binding 的目标槽位不得出现在 sharing 的任何一侧（见第 6 条）。
2. **阶段顺序**。`to.stage` 必须严格排在 `from.stage` 之后：提供方先启动并写好 buffer，消费方后读；
   两个 stage 引用同一张图时拒绝——同图的多个 stages 本来就共用一份输入（KV 跨调用保留走 `inplace`）。
3. **逐对一致**。配对的两输入 `role` 必须相同，`dtype` 必须相同；两者若是查表角色（带 `table`），必须
   同源（同一个表资源名）。提供方与消费方各自 providers 的职责范围因此相同，填充结果一致。
4. **形状逐档一致**。共享输入在**双方所有档位**下解析出的 shape 必须完全一致——别名以提供方 gear 0 的
   一份张量服务所有档位，任何一档形状不齐则别名放不下。
5. **角色限制**。`lora` 输入不进 sharing（每图独立绑定，见规则 17）；其余均可共享，包括
   `kv_cache` / `inplace` 输入、常量表（`embedding_weight` / `embedding_scale`）、`pixels`、
   `passthrough` 与同源查表角色（`rope_cos` 等，双方 `table` 必须相同）。
6. **写者唯一**。出现在 sharing 任意一侧的槽位都不得是 `scatter_rows` binding 的 `to.input`，消费方槽位
   也不得是 `whole` binding 的 `to.input`——节点每次 Launch 会重写 `token_embeds` / `zero_fill`，共享后
   两张图会读到不同的内容。同一提供方输入可以出现在多条 `sharing` 中（一对多、链式共享：中间图接收后
   再转交）；同一消费方槽位只能被共享一次。槽位按图和输入识别，同图的其他 stage 也适用这些约束。
7. **RunSync 前必须挂载**。pipeline 在所有 executor Build 完成后、节点缓存输入指针之前，把提供方张量
   挂载到消费方 executor；挂载时校验字节大小与消费方声明一致，executor 在每次 RunSync 前校验全部输入
   张量已就绪（含共享槽位），缺失直接报错，不静默跑空数据。

`bindings` 与 `sharing` 的分工一句话：**数据流用 bindings（有拷贝语义），内存复用用 sharing（纯别名）**；
同一对图可以同时声明两种——拷贝的部分走 binding，复用的部分走 sharing；binding 的目标槽位不得出现在
sharing 的消费方一侧，`scatter_rows` 的目标槽位在 sharing 任意一侧都不得出现。

### 角色注册表

| role | 方向 | 默认提供者 / 去向 |
|------|------|-------------------|
| `seq_len` | 输入 | 当前 chunk 的有效长度，int32 |
| `lmhead_index` | 输入 | lm_head 取行下标。DFlash 可省略，提供时为长度 `seq` 的 int32 向量，选择全部行 |
| `skip_lmhead` | 输入 | int32 `[1]` 开关：量化图（`embedding_format` 为 `s16s4` / `w4a16`）在非尾部 prefill chunk 上跳过 lm_head；其他 `embedding_format` 不允许出现 |
| `rope_cos` `rope_sin` | 输入 | 从各自的 `table` 按位置取行。`options.rope_type = default` 时取 `[position, position + seq)` 的连续行；`mrope` 时每个 token 按 `options.mrope_section` 逐槽位从 t / h / w 三个位置取行，图片 token 的位置三元组由图片 span 与 `image` 几何推出的网格得出 |
| `attention_mask` | 输入 | 从 `table` 指定的表按窗口取行 |
| `token_embeds` | 输入 | 图内 token embedding 查表；带 `table` 时由节点在主机侧按 `options.embedding_format` 查表后写入，图内不再查表。两种情况下都可被 binding 覆盖部分行。级联的下游图可省略此角色，改用 `passthrough` |
| `zero_fill` | 输入 | 全零；可被 binding 覆盖部分行 |
| `kv_cache` | 输入（必带 `inplace: true`） | 设备 KV cache，图就地写入、跨调用保留 |
| `embedding_weight` `embedding_scale` | 输入 | `table` 指定的 embedding 表一次性上传 |
| `pixels` | 输入 | 请求载荷（如图像 `pixel_values`，按图切片）；可经 sharing 与其他图零拷贝共享 |
| `logits` | 输出 | 送给采样器 |
| `embedding` | 输出 | 任务输出 |
| `feature` | 输出 | 供 binding 消费的中间特征（如 `image_embeds`、`deepstack_embeds`） |
| `token` | 输出 | 图内采样选出的 token id（int32 标量）；声明了 `sample_*` 输入的图由 fused MsSample 算子在设备上完成采样，导出侧以它替代 `logits` |
| `passthrough` | 输入 | 整块由 `whole` binding 填充，节点自身不写；文本级联的下游图用它替代 `token_embeds`；也可经 sharing 与其他图零拷贝共享 |
| `lora` | 输入 | 可选的 LoRA 权重张量（导出侧合并后的扁平形状，运行时只按字节使用）；跨 gear 共享一份张量，加载后全零占位，由 `MSLLMSetLora` / `MSLLMResetLora` 写入或复位置零；每图至多一个，禁止 `inplace` 与 `table`，不参与 sharing |
| `sample_do_sample` `sample_temperature` `sample_top_k` `sample_top_p` `sample_repetition_penalty` `sample_presence_penalty` `sample_frequency_penalty` | 输入 | 图内 NPU 采样的采样参数，每次 Launch 前由节点按请求的 sampling 参数写入；均为标量 |
| `sample_generated_tokens` `sample_valid_len` `sample_bias_tokens` `sample_bias_values` `sample_bias_len` `sample_random` | 输入 | 图内采样的状态输入：已生成 token 序列与其有效长度、bias 表与长度、随机数。13 个 `sample_*` 输入必须全部声明或全部不声明，且与 `token` 输出成对出现（蕴涵规则 18） |

### 角色机制与校验

角色注册表回答「有哪些 role」；本节回答 role 在运行时如何被校验和分发。唯一事实源是静态端口规格表
[port_spec.h](../src/manifest/port_spec.h)：manifest 解析校验、运行时分发与 [manifest.schema.json](manifest.schema.json)
的 `role` 枚举都由它派生。

**身份与机制分离**。`role` 只是稳定的身份标签，用于定位输入输出槽位（`FindInput` / `FindOutput`）与 sharing 配对；
「怎么喂数、如何消费」由两个小枚举表达，解析时按 role 查表回填，执行期只按枚举分派，不再比较 role 字符串。

| 枚举 | 取值 | 含义 |
|------|------|------|
| `Feed`（输入喂数机制） | `kNone` `kRequest` `kTable` `kScatter` `kWhole` `kConstant` `kLora` | `kNone` 是 inplace 槽（`kv_cache`）的哨兵，不由 pipeline 喂数；`kRequest` 由节点按请求写入；`kTable` 从 `table` 按位置取行；`kScatter` 可被 `scatter_rows` binding 覆盖部分行；`kWhole` 由 `whole` binding 整块填充；`kConstant` 从 `table` 一次性上传；`kLora` 由 `MSLLMSetLora` 写入 |
| `Consume`（输出消费机制） | `kNone` `kLogits` `kEmbedding` `kFeature` `kToken` | 分别对应：无、送给采样器、任务输出、供 binding 消费的中间特征、图内采样选出的 token |

`Feed` / `Consume` 只存在于内存，不写入 manifest。

**规格表**。每个输入角色一行 `InputPortSpec`，每个输出角色一行 `OutputPortSpec`：

```cpp
struct InputPortSpec {
  const char *tag;         // 角色名（manifest 中的 role）
  Feed feed;               // 喂数机制
  bool table_is_optional;  // table 可选而非必须（仅 token_embeds）
  bool allows_image;       // 允许用 image 代替 shape 声明（仅 pixels）
};
struct OutputPortSpec {
  const char *tag;
  Consume consume;
};
```

`table` 与 `inplace` 的约束不单独存列，由 `feed` 推导，避免冗余字段各自漂移：

| 谓词 | 定义 | 覆盖角色 |
|------|------|---------|
| `IsInplace` | `feed == kNone` | `kv_cache` |
| `NeedsTable` | `feed == kTable` 或 `feed == kConstant` | `rope_cos` `rope_sin` `attention_mask` `embedding_weight` `embedding_scale` |
| `TableOptional` | `table_is_optional` 为真 | `token_embeds` |
| `TableAllowed` | `NeedsTable` 或 `TableOptional` | 以上全部 |

**解析期校验**（`ParseTensor`，失败即加载失败）：

1. `role` 必须是规格表内的 tag，没有默认值；未知值直接失败，已移除的 `kv_cache_out` 单独提示重新导出。
2. 按规格表校验单个张量：`table` 是否必须或允许，`inplace` 是否必须（`kv_cache`）或禁止（全部输出与 `lora` 输入），`image` 与 `shape` 是否互斥（仅 `pixels` 可用 `image`）。
3. 跨角色、依赖图类型的语义约束由节点在 Compile 期校验，不进规格表：必选角色（如 llm 图的 `seq_len` / `lmhead_index` / `attention_mask`）、配对（`rope_cos` 与 `rope_sin`、13 个 `sample_*` 与 `token`）、依赖（`embedding_scale` 需要 `embedding_weight`）、互斥（`token_embeds` 与 `passthrough`）、至少其一（`logits` / `embedding` / `token`）、`skip_lmhead` 的 dtype / shape 与 `embedding_format` 限制。对应规则见「蕴涵规则总表」。
4. 校验通过后把 `feed` / `consume` 回填进 `TensorDecl`；执行器的 `GearDesc` 以 `input_feeds` / `output_consumes` 按槽位顺序携带机制。

**执行期用法**：pipeline 用 `feed == kWhole` / `feed == kScatter` 区分两种 binding；`token_embeds` 的判定用 role 常量；节点用 `consume` 给输出分类、用 `FindInput` 定位输入；跨档位共享的输入由 `feed == kConstant` 或 `feed == kLora` 判定。

**扩展方式**。角色集合是封闭契约，不做运行时注册（schema 已把 `role` 固化为枚举，注册式扩展会与它矛盾）：

| 扩展诉求 | 做法 | 是否升 `format_version` |
|----------|------|------------------------|
| 新增可选字段 | tensor 与通用对象在 schema 中保持开放 | 否 |
| 新增角色，复用已有机制 | `kInputPorts` / `kOutputPorts` 加一行，schema 的 `role` 枚举加一值 | 是 |
| 新增喂数 / 消费机制 | `Feed` / `Consume` 加一值，pipeline 或节点加一个处理分支 | 是 |

### 扩展与容错规则

- **未知字段忽略**：对象里不认识的键直接跳过，加字段不升版本。
- **未知语义值拒绝**：`role` `mode` `iterate` `when` `dtype` 出现注册表以外的值，
  或 `graph` `gear` `stage` `output` `input` 引用了不存在的名字，加载期报错——编排无法正确生成时不能带病运行。
  `backend` 是例外：加载期仅要求非空，未注册值到 Compile 期执行器工厂报 `NOT_SUPPORTED`。
- **`backend_options` / `options` / `image` 的未知键拒绝**：`graphs.<id>.backend_options`、`graphs.<id>.options`、输入的 `image` 里出现本版本不认识的键，加载期报错，不静默忽略。
- **查表输入必须声明表**：`rope_cos` 等查表角色缺 `table`、其他角色带 `table`，加载期报错。
- **KV 回写不进 `outputs`**：`kv_cache` 输入必须带 `"inplace": true`；输出或 `lora` 输入带 `inplace`、`outputs` 里出现已移除的 `kv_cache_out`，加载期报错并提示新写法。
- **引用的资源必须存在**：`model.tokenizer` `file` `weights` 以及各输入的 `table` 都能在资源表里按完整路径找到。
- **改语义、改布局必须升版本**：已定义字段的含义只允许向后兼容地补充（如新增可选字段、新增注册表取值）。

### 导出者准则（exporter 契约）

exporter 生成 manifest 并打包 msl 时必须遵守以下五条准则；违反准则的包要么加载失败，要么带病运行。
准则的目标是把「能被运行时加载」从经验变成可机械判定的规则，使 1 到 N 的模型推广不依赖改运行时。

| # | 准则 | 内容 |
|---|------|------|
| R1 | 单一事实源 | 执行域字段（`inputs` / `outputs` 的 `name`·`shape`·`dtype`、`dims`、`gears`）禁止手写，从 om 离线 dump 与导出命令参数（如 `--dynamic_dims`）机械生成；人只写编排域的场景意图（`model.task`、`pipelines`）。与运行时「不写死原则」对称：运行时读不到就失败，exporter 写了没有依据的值同样不许出包 |
| R2 | 封闭枚举 | `role` `mode` `iterate` `when` `dtype` 只能取注册表值（加载期已强制拒绝，见「扩展与容错规则」）；`kind` 与 `backend` 目前是开放标识符——加载期仅做语法/非空校验，未注册值到 Compile 期工厂才报 `NOT_SUPPORTED`，exporter 必须自查白名单（`kind`：`llm` `vision` `dflash_target` `dflash_predict`；`backend`：`nnrt` 及注册表扩展） |
| R3 | 可静态判定 | 合法性只由「不执行 om 就能算的谓词」构成；蕴涵规则总表是 exporter 的自检清单，也是加载器的校验范围，两者同源 |
| R4 | 蕴涵规则显式化 | 跨字段耦合不允许靠约定，必须落在下表中并由对应阶段强制；新增耦合先加表再加代码 |
| R5 | 模板化编排 | `pipelines` 结构只能从已版本化的场景模板实例化，不允许自由拼装；当前模板：generation（`[per_chunk, per_step]`，示例 `qwen3_generation.json`）、DFlash generation（`[per_chunk, per_step, per_step]`，示例 `qwen3_dflash_generation.json`）、embedding+vision（`[per_image?, per_chunk]`，示例 `qwen3_vl_embedding.json`）、cascade（`[per_image?, whole 级联段]`，金样 `text_cascade.json` 尚未提供，语义见 `whole` / `passthrough` 相关规则）。推广新场景 = 增加模板并维护其金样包，不改解析器 |

#### 蕴涵规则总表

| # | 规则 | 强制点 | 时机 |
|---|------|--------|------|
| 1 | binding 的 `from.stage` 必须存在，`to.stage` 必须存在且排在 `from` 之后 | [ValidateBinding](../src/manifest/graph_manifest.cc) | Load |
| 2 | `from.output` / `to.input` 必须存在；带 `expand` 时两端都必须含 `{var}`，展开后的每个名字都要存在 | [ValidateBinding](../src/manifest/graph_manifest.cc) | Load |
| 3 | `expand.count` 为正；`mode=whole` 禁止 `expand` | [ValidateBinding](../src/manifest/graph_manifest.cc) + [PlanBindings](../src/pipeline/pipeline.cc) | Load + Compile |
| 4 | `mode=whole` ⇒ 目标输入 `role` 必须是 `passthrough` | [PlanBindings](../src/pipeline/pipeline.cc) | Compile |
| 5 | `mode=scatter_rows` ⇒ 源图必须是特征源（`FeatureSource`）且源输出 `role=feature` | [PlanBindings](../src/pipeline/pipeline.cc) | Compile |
| 6 | `stage.gear` 必须存在于所引图的 `gears`；图无 `gears` 时禁止写 `gear` | [CreateStages](../src/pipeline/pipeline.cc)（解析期前置 [ParseStage](../src/manifest/graph_manifest.cc)） | Load + Compile |
| 7 | 查表角色必须带 `table`，其他角色禁止带 | [ParseTensor](../src/manifest/graph_manifest.cc) | Load |
| 8 | `kv_cache` 输入必须 `"inplace": true`；`outputs` 禁止 `inplace` 与 `kv_cache_out` | [ParseTensor](../src/manifest/graph_manifest.cc) | Load |
| 9 | shape 引用的每个变量必须在档位变量或 `dims` 中可解析 | [ResolveInputShapes](../src/manifest/graph_manifest.cc) | Load |
| 10 | 文本图各档 `seq` 必须整除 `dims.max_length` | [LlmGraphNode::OnInit](../src/graph/llm_graph_node.cc) | Init（Compile 期） |
| 11 | `rope_type=mrope` ⇒ 必须有 vision 几何段与 `rope_cos` / `rope_sin` 表 | [ParseGraph](../src/manifest/graph_manifest.cc) + [ParseGraphManifest](../src/manifest/graph_manifest.cc) | Load |
| 12 | `per_step` 阶段位于 `stages` 末尾，普通 generation 至多一个，DFlash 依次使用 predict 和 verify | **约定未强制**（待确认 #17）：当前多个 `per_step` 会顺序进入 decode 段 | — |
| 13 | sharing 的 `from.stage` / `to.stage` 必须存在，`to` 严格排在 `from` 之后；两个 stage 不得引用同一张图 | [ValidateSharing](../src/manifest/graph_manifest.cc) | Load |
| 14 | sharing 配对的两个输入 `role` 与 `dtype` 相同；查表角色必须同源（同一 `table` 资源） | [ValidateSharedInputPair](../src/manifest/graph_manifest.cc) | Load |
| 15 | sharing 输入允许 `inplace`（kv_cache）与常量表（`embedding_weight` / `embedding_scale`）共享；仅 `lora` 禁止（见 17） | [ValidateSharedInputPair](../src/manifest/graph_manifest.cc) | Load |
| 16 | 共享输入在双方所有档位下解析出的 shape 一致；同一消费方槽位只能被共享一次；sharing 任意一侧的槽位不得是 `scatter_rows` binding 的目标，消费方槽位不得是 `whole` binding 的目标 | [PlanSharing](../src/pipeline/pipeline.cc) / [PlanBindings](../src/pipeline/pipeline.cc) | Compile |
| 17 | `lora` 输入禁止 `inplace`，不进 sharing；每图至多一个；带 LoRA 的图在 Compile 期要求所有目标字节大小一致 | [ParseTensor](../src/manifest/graph_manifest.cc) / [ValidateSharedInputPair](../src/manifest/graph_manifest.cc) / [ParseGraph](../src/manifest/graph_manifest.cc) / [Pipeline::Compile](../src/pipeline/pipeline.cc) | Load + Compile |
| 18 | 13 个 `sample_*` 输入必须全部声明或全部不声明，且与 `token` 输出成对出现；`token` 运行时必须为 int32 标量 | [LlmGraphNode::OnInit](../src/graph/llm_graph_node.cc) / [LlmGraphNode::OnBuild](../src/graph/llm_graph_node.cc) | Init + Build（Compile 期） |
| 19 | `skip_lmhead` 必须为 int32 `[1]`，且要求 `options.embedding_format` 为 `s16s4` / `w4a16` | [LlmGraphNode::OnInit](../src/graph/llm_graph_node.cc) | Init（Compile 期） |
| 20 | 容器 KV `lora.present = true` ⇒ 资源表含 `lora_meta.json` 且其 SHA-256 等于 `lora_id`（文件存在/非空由导出器强制）；`total_bytes`、`lora.input_name` 与 JCS 规范化由同一份 meta 单一来源生成，导出期不做独立比对 | 导出器 [`_validate_lora_meta`](../export/utils/msl_pack.py) | 导出 |

#### 导出门禁

1. **round-trip**：出包前强制 `LoadGraphManifest` + 固定断言（graph 数、档位数、binding 展开数、I/O 契约比对），失败拒绝出包。
2. **strict lint**：运行时对未知字段忽略（向前兼容，协议不变）；exporter 侧用同一份枚举与字段清单做 lint，未知键、错误枚举值直接报错——防止 typo 字段被静默丢弃成为死字段。
3. **金样包**：每个场景模板维护一个金样 msl 与加载断言，随仓库自动化回归。

### 加载流程

1. `Open`：mmap 整个文件，校验 magic / version / alignment，解析资源表。
2. 读取 `manifest.json`，按「未知字段忽略」解析。
3. 语义校验：引用、角色（按 `port_spec.h` 规格表校验并回填 `feed` / `consume`）、档位变量、binding 目标、资源存在性。
4. 逐个构建 `graphs`：mmap 指针零拷贝喂给 NNRT 编译，按 manifest 做 I/O 契约校验。
5. 用入口 pipeline 生成编排器：每个阶段绑定（图，档位，迭代粒度），每条 binding 编译成一份拷贝计划
   （`scatter_rows` 为按槽位行偏移的特征块拷贝，`whole` 为整张量直拷）；每条 sharing 校验通过后登记为
   别名对，所有 executor Build 完成后按消费方顺序把提供方的设备张量挂载到消费方 executor，之后节点才
   加载各自的表并缓存输入指针，运行时零拷贝。
6. 运行时由 pipeline 代码按阶段调用：generation 为 prefill → decode 循环，embedding 为 vision → prefill，
   级联为按声明顺序的多图链。

## 容器字节参考

> 运行时侧格式契约：`src/manifest/msl_format.h`（C++ 常量 / 键枚举 / static_assert）。
> 打包侧实现：`export/utils/msl_pack.py`（Python，无外部工具依赖）。
> 字节级锁定：`tests/data/golden.msl` + `tests/ut/test_msl_golden.cc`（C++）+
> `tests/py/test_msl_golden.py`（Python）——四侧必须同步，改布局即红。

容器头、KV 区与资源表的整体布局见上文「容器布局」。本节补充 KV 区的逐条编码、
资源表的路径 / access 规则，以及各资源的内容格式。

KV 区每条记录：`key_len u32 | key(UTF-8) | type u32 | value_len u32 | value(按 type 编码)`。
普通模型包把全部元数据写进 `manifest.json`，KV 区为空（`kv_count = 0`）。LoRA 基模包与
LoRA 适配器包例外：导出器把下文「KV 键注册表」中的 LoRA 契约键写入 KV 区，运行时经
`ReadLoraKv` 读取；适配器包不含 `manifest.json`。KV 编码如下表。

### KV Value Types（封闭集合）

| type | 名称 | 编码 |
|------|------|------|
| 0 | bool | 1 字节（0/1） |
| 1 | uint32 | 4B LE |
| 2 | uint64 | 8B LE |
| 3 | float32 | 4B IEEE-754 |
| 4 | string | UTF-8 原始字节 |
| 5 | string[] | `count u32` + count × (`len u32` + bytes) |

**扩展语义**：

- **未知 type** → 运行时**拒绝**（布局契约被破坏，必须升 version 才能加类型）。
- **未知 key** → 运行时**跳过**（容忍，不报错）——加键不升 version，
  新键只被理解它的新版本运行时消费，旧运行时照常加载。

### KV 键注册表（LoRA 契约）

只有 LoRA 导出路径写 KV（`export/mslite_llm_export.py` 的 `_base_lora_kv` 与
[`pack_lora_adapter_msl`](../export/utils/msl_pack.py)）。键名、类型与适用包如下，其它键一律不写：

| 键 | 类型 | 适用包 | 含义 |
|----|------|--------|------|
| `lora.present` | bool | LoRA 基模 | 文本图带 `role = lora` 输入；为 `true` 时蕴涵规则 20 |
| `lora.input_name` | string | LoRA 基模 | 文本图 `role = lora` 输入的图内名（当前 `lora_weights`） |
| `lora.rank` | uint | LoRA 基模 | 适配器 rank（取自 `lora_meta.json`，当前 16） |
| `lora.total_bytes` | uint | 基模 / 适配器 | 全部 LoRA 张量字节数；基模用它生成 `lora` 输入的 shape `[total_bytes]` |
| `lora_id` | string | 基模 / 适配器 | 布局指纹：`lora_meta.json` 规范化字节的 SHA-256 摘要；运行时用它匹配基模与适配器 |
| `package.kind` | string | 适配器 | 固定 `"lora"`，运行时据此走适配器装载分支 |
| `model.format_version` | string | 适配器 | 固定 `"1.0"` |

资源约束：基模包在 `lora.present = true` 时必须内嵌 `lora_meta.json`（导出门禁强制，见规则 20）；
适配器包只含 `lora_meta.json` 与 `lora_weights.bin` 两个资源，没有 `manifest.json`。
`lora_meta.json` 的字段、JCS 规范化与 32 字节对齐规则见 [DESIGN.md §5](DESIGN.md) 与
`export/lora/lora_layout.py`。

### Resource Table

- `name`：**完整相对路径**（如 `npu_offline/x.omc`、`vocab/vocab.bin`），
  64 字节 NUL 填充。禁止 `\`、`..` 穿越、控制字符；打包端与运行时统一按
  完整路径匹配（修复了旧 mspacker「打包存 basename、运行时查全路径」的不一致）。
- `offset`：payload 的绝对文件偏移，必须 `offset % alignment == 0`。
- `size`：payload 字节数。
- `access`：`0 = mmap`（`.omc`、embedding：运行时整文件 mmap 后返回内部指针，
  `.omc` 经 NNRT `Compilation_ConstructWithOfflineModelBuffer` 零拷贝喂入）；
  `1 = read`（vocab/rope/attention_mask：拷贝读出）。

### Binary Format Reference（资源内容格式）

- **embedding_quant.bin**（W4A16 `q4_0_nzf_compact_phase4`）：与 decoder 权重使用同一格式。
  逻辑权重为 `Q[N,K]`（embedding 中 `N = vocab_size`、`K = hidden_size`），
  N/K 必须为正数，分别为 16/32 的整数倍。cell 按 N64、K1024 划分，
  但尾 cell 只保存有效元素，不补齐 N 或 K。
  blob 先存全部 packed int4 cell，再存全部 fp16 scale cell，无 zero point；
  总容量严格为 `N * (K/32) * 18` 字节，其中 packed 区为 `N*K/2` 字节。
    - cell 按 `(nt,ks)` 排序；令 `n0=nt*64`、`k0=ks*1024`、
      `nc=min(64,N-n0)`、`kc=min(1024,K-k0)`。
      packed cell 起始字节为 `n0*K/2 + nc*k0/2`，
      scale cell 起始字节为 `N*K/2 + n0*K/16 + nc*k0/16`。
    - 每个 packed cell 含 `[kc/16,nc/16]` 个 16×16 分形，每个分形 128B。
      int4 为 signed 二补码（`-8..7`），相邻 K 元素占 low/high nibble。
      phase4 排列仍为 `dst[4*i+p] = src[32*p+i]`，`i=0..31`、`p=0..3`；
      compact 仅移除尾 cell padding，不改变分形内的编码。
    - 对逻辑坐标 `(n,k)`，取其所在 cell，令
      `fractal=((k-k0)//16)*(nc//16)+(n-n0)//16`、
      `j=((n%16)*16+k%16)//2`。
      packed 字节位于 `packed_cell_offset + fractal*128 + 4*(j%32) + j//32`；
      `k%2 == 0` 取 low nibble，否则取 high nibble，按 signed int4 解码。
    - scale 在每个 cell 内按 `[nc,kc/32]` 存储，为 little-endian fp16。
      `(n,k)` 的 scale 字节位于
      `scale_cell_offset + 2*((n-n0)*(kc/32)+(k-k0)//32)`。
      反量化值为 signed int4 × scale，CPU 按运行时 FP16 规则舍入。
    - 标准 GGUF Q4_0 block 为 2B scale + 16B split-half nibble。
      导入时逐位保留 scale（含符号及特殊位模式）和量化码值，仅将 unsigned nibble
      以 XOR 8 转为 signed wire 编码并重排；不重新量化。
    - CPU embedding 按需直接解码供 NPU 使用的同一 ION blob，不展开全量 fp16 embedding。
      字节数、维度合法性及容量计算溢出由运行时校验。
    - W4A16 的 embedding 由 `graphs.<id>.options.embedding_format = w4a16` 标识，
      固定使用 `q4_0_nzf_compact_phase4` 布局。旧 padded `q4_0_nzf_phase4`、相邻字节
      `q4_0_nzf`、planar 布局的量化包必须用匹配算子与当前导出器重新导出、编译整包。
      对齐 shape 的新旧容量可能相同，不能靠字节数识别布局。
      FP16 不受影响；本契约不覆盖 W4A8。

- **SubGraph_0.weight**：Qwen2.5 使用已有 external decoder weights 路径；
  “external” 指相对编译图的权重资源，仍打包在同一个 `.msl` 内，用户无需手工维护双文件。
- **rope_cos.bin / rope_sin.bin**：`[max_length, head_dim]` fp16，`max_length` 为文本图的 `max_length` dim。
- **attention_mask.bin**：`[max_length, max_length]` fp16 上三角 mask。
- **vocab.bin**：tokenizer 词表 + 内嵌 chat template（受限 IR 指令流，v1）
    - 嵌 stop/suppress token 策略段（`LoadSpecialTokenPolicy`）。

### 与 v0（KCAP）的差异备忘

| | v0（已删除） | 现行 .msl |
|--|--|--|
| magic | KCAP（16B header） | .MSL（24B header） |
| 元数据 | 外部 `manifest.json`（目录逻辑视图） | 包内 `manifest.json` 资源 + 可选 KV 区 |
| entry 名 | basename（打包端）vs 全路径（运行时）——不一致 | 统一完整相对路径 |
| 打包工具 | C++ `mspacker_tool` | Python `msl_pack.py` |
| 扩展性 | 改字段 = 改布局 | KV 加键不升版本 |

### Future Evolution（未实现，勿依赖）

- 动态 shape / 多 batch：当前 `max_batch_size=1`。
- 类型系统扩展（int32[]/int64[] 等）：需要升 version（未知 type 拒绝语义保证
  旧运行时会拒绝新类型文件）。
