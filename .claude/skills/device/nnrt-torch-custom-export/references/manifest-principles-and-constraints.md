# manifest 出包约束（exporter delta）

> 本文只收敛 **exporter**（`export/utils/msl_pack.py` 出包链路）必须满足的约束与自检方法。
>
> manifest 的字段 / role / bindings / sharing / options / 静默错误 / 报错的**单一来源** = [manifest-schema.md](../../lite-llm-msl-integration/references/manifest-schema.md)，本文不重复字段定义。
> 权威来源：字段规范 [PROTOCOL.md](../../../../../mindspore-lite/lite_llm/docs/PROTOCOL.md)、原则与运行期语义 [MSL_INTEGRATION.md](../../../../../mindspore-lite/lite_llm/docs/MSL_INTEGRATION.md)、exporter 端到端流水线 [EXPORTER-GUIDE.md](../../../../../mindspore-lite/lite_llm/docs/EXPORTER-GUIDE.md)。

## 1. 出包产物现状

- 格式只有一种：`.msl` 容器里装一个名为 `manifest.json` 的资源（`format_version "1.0"`，`graphs` / `pipelines`）。
- `export/utils/msl_pack.py` 产出这一格式：`build_manifest` 生成 manifest（`model.version "1.0.0"`），`build_single_file_msl` 打包 `manifest.json` 与全部资源；容器 header `version 1`、KV 区写空（`kv_count = 0`）——LoRA 基模与适配器例外见 §8。
- **容器 `version`（字节布局，`1`）与 manifest `format_version`（JSON 模式，`"1.0"`）是两个独立版本号**，不要混淆（容器字节布局细节见 manifest-schema.md §3）。
- 导出链路端到端可用；本文描述的就是 exporter 现有产物必须满足的契约。

## 2. 导出者准则 R1–R5（权威：PROTOCOL.md「导出者准则」）

| # | 准则 | exporter 落地 |
|---|---|---|
| R1 | 单一事实源 | 执行域字段（`file` `weights` `inputs` `outputs` `gears` `dims` `table`）只从 om dump 和导出参数机械生成；人只写 `model.task` 和 `pipelines` |
| R2 | 封闭枚举 | `role` `mode` `iterate` `when` `dtype` `backend` 加载期已拒绝；`kind` 到 Compile 才报错，exporter 自查白名单 |
| R3 | 可静态判定 | 合法性只由不执行 om 就能算的谓词构成，与加载器同源 |
| R4 | 蕴涵规则显式化 | 跨字段耦合先加表再加代码（PROTOCOL.md 蕴涵规则总表） |
| R5 | 模板化编排 | `pipelines` 只从已版本化模板实例化，不自由拼装 |

## 3. 场景模板（R5）

| 模板 | 结构 | 金样 |
|---|---|---|
| generation | `[per_chunk, per_step]` | `docs/examples/qwen3_generation.json` |
| embedding+vision | `[per_image?, per_chunk]` | `docs/examples/qwen3_vl_embedding.json` |
| cascade | `[per_image?, whole 级联段]` | `text_cascade.json` 尚未提供，语义见 `whole` / `passthrough`（manifest-schema.md §10） |

## 4. om dump 与导出参数 → 字段映射（机械生成，不手写）

| manifest 字段 | 来源 |
|---|---|
| `graphs[].file` | omg 产出的 `.omc` 相对路径 |
| `graphs[].weights` | 外置权重路径；om 内嵌权重时不写 |
| `inputs[].name` `role` `dtype` | wrapper 契约与 om 输入名；输入按名字和个数比对 |
| `outputs[].name` `role` | 声明顺序即绑定顺序；输出只比对个数 |
| `inputs[].shape` 中的变量 | om 动态维，变量名登记到 `gears` |
| `gears` | `--dynamic_dims`，名字典序即档位下标 |
| `dims` | 模型常量（层数、hidden、词表等），与 gear 变量名不重名 |
| `*.table` | 离线生成的 bin（rope、mask、embedding 量化表） |
| `options` `backend_options` | 导出参数；漏写不报错，见 manifest-schema.md §12 |
| `model.task` `pipelines` | 场景模板，不从 om 推导 |
| `request.image_tokens` | tokenizer 特殊 token id，存在 `per_image` 时必填 |

KV 是 `inplace` 输入，不进 `outputs`。repeat 组（`past_key_{layer}` 等）在 om 侧计为 1 个物理输出的配对回写，不按展开后的名字计数。

## 5. 出包三道门禁

1. **round-trip**：`LoadGraphManifest` 加固定断言（graph 数、档位数、binding 展开数、I/O 契约比对），失败拒绝出包。
2. **strict lint**：运行时忽略未知字段；exporter 用同一份枚举与字段清单 lint，未知键和错误枚举值直接报错，避免 typo 成为死字段。
3. **金样包**：每个模板一个金样 msl 加加载断言，进自动化回归。

## 6. 门禁落地状态

- round-trip（`LoadGraphManifest` + 固定断言）与金样包回归目前以 `tests/py/test_msl_golden.py`、`tests/ut/test_msl_golden.cc` 的形式存在，`build_single_file_msl` 本身不在出包时强制跑。
- strict lint（与运行时同源的枚举/字段清单，拦 typo 死字段）尚未落地。
- 新增模板或字段时按 §5 补齐对应门禁。

## 7. 出包前自检

- 静默错误清单见 [manifest-schema.md §12](../../lite-llm-msl-integration/references/manifest-schema.md)：`rope_type=mrope`、`per_step` 末尾、`backend_options`、`when: has_images`、`weights`、`suppress_token_ids`——exporter 生成时必须逐项覆盖。
- 蕴涵规则强制时机（哪些在 Load、哪些在 Compile/Init）见 PROTOCOL.md「蕴涵规则总表」，本文不复制。

## 8. LoRA 包例外（§1–§7 不适用处）

LoRA 走两条特殊出包路径，与常规生成/embedding 包的 R1–R5、场景模板、om 字段映射和门禁不同：

| 产物 | 容器 KV | 资源 | 适用约束 |
|---|---|---|---|
| LoRA 基模（`--input-lora-meta`） | `lora.present=true`、`lora.input_name=lora_weights`、`lora.rank`、`lora.total_bytes`、`lora_id` | 常规包资源 + `manifest.json` + 内嵌 `lora_meta.json`；`lora.present=true` 时强制内嵌并在打包前校验（存在、非空、`SHA-256==lora_id`），原生导出不携带，目录部署未内嵌时才回退旁挂 | manifest 仍为 model contract；LoRA 契约由运行时 `ReadLoraKv` 读 KV |
| LoRA 适配器（`--lora`，`pack_lora_adapter_msl`） | `model.format_version=1.0`、`package.kind=lora`、`lora_id`、`lora.total_bytes` | 仅 `lora_meta.json` + `lora_weights.bin`（均只读）；**无 `manifest.json`、无 `.omc` 图** | §3 模板、§4 字段映射、§5 门禁均不适用 |

- 适配器身份 = `lora_id`（JCS 规范化 `lora_meta.json` 原始字节的 SHA-256）；运行时比对基模 `lora_id`、基模 `lora_meta.json` 原始字节与权重长度。
- 布局契约（root 6 键 / tensor 5 键、rank=16、32 字节对齐、A/B 形状与 dtype）、三阶段 CLI 与失败语义见 [SKILL.md §7](../SKILL.md)；runtime 侧校验细节见 [lora-runtime.md](../../lite-llm-msl-integration/references/lora-runtime.md)，本文不重复。
