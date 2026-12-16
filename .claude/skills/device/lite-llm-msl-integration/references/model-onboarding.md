# 新模型接入 msl Runbook

> 前提：om 已导出（有动态维时用 `--dynamic_dims` 枚举序列长度）。设计背景见 [MSL_INTEGRATION.md](../../../../../mindspore-lite/lite_llm/docs/MSL_INTEGRATION.md) 第 4 节。
> manifest 字段、role、bindings/sharing、约束、静默错误与报错表统一见 [manifest-schema.md](manifest-schema.md)，本 runbook 只讲步骤，不再重复字段定义。

## Step 1 收集执行域事实（禁止手写，机械生成）

从 om 离线 dump 得到，作为 manifest 的唯一事实源（R1）：

- 输入/输出的**名字、个数、顺序、shape、dtype**；
- `--dynamic_dims` 枚举出的档位序列长度（每个档位一组 seq）；
- 外置权重文件名（`--save_weights_as_external_data` 产出）与表资源路径。

## Step 2 选场景模板

| 模板 | stages 形态 | 起步文件 |
|------|------------|---------|
| generation（单 llm） | `[per_chunk, per_step]`，两 stage 引用同一 graph id | `docs/examples/qwen3_generation.json` |
| embedding（纯文本） | `[per_chunk]`，输出 `embedding` | 上者删 decode stage 与 logits |
| embedding + vision（多模态） | `[per_image, per_chunk]` | `docs/examples/manifest_template.json`（全字段模板） |
| cascade（多 llm） | `[per_image?, whole 级联段]`，下游图 `passthrough` 输入 | 金样 `text_cascade.json` 尚未提供，按 PROTOCOL whole 语义拼装并加 Fake 测试 |

只允许从模板实例化（R5），不允许自由拼装后指望解析器放行。

## Step 3 编写 manifest（顺序固定）

按 [manifest-schema.md](manifest-schema.md) 的字段约束，顺序填写：

1. 顶层（§3）：`format_version`、`model.task`、`model.tokenizer`、`generation`。
2. 每张图一个 `graphs[]` 项（§4）：`id` `kind` `backend` `file` `weights` `dims` `gears` `options` `backend_options`，再 `inputs`/`outputs`（§5）。
3. inputs/outputs 逐张量（§5）：`role` 从封闭枚举取（27 输入 / 4 输出，单一来源 `port_spec.h`）；查表/inplace/sharing 要求按 §5 推导。
4. pipelines（§9）：入口 `id == model.task`；`request` 子块必填；含 `per_image` 阶段时 `request.image_tokens` 必填。
5. bindings（§10）/ sharing（§11）：按 schema 约束填写。

## Step 4 加载实测（先目录后打包）

1. 目录形态：`<pkg_root>/manifest.json` + 资源按相对路径摆放，直接喂 `LoadModelResources(dir, ...)`——不用打包就能验证解析与资源存在性。
2. 逐项核对解析结果：每个档位下各输入的 shape 求值、输出顺序、stage 档位下标（**按 gear 名字典序**）、binding 展开条数。
3. 出包门禁：round-trip `LoadGraphManifest` + 固定断言（graph 数、档位数、binding 展开数、I/O 契约比对）；strict lint 防 typo 字段被「未知字段忽略」吞掉。

## Step 5 行为回归

- Fake 层：仿照 tests 下 Fake 行为测试（vision→text 散射、多视觉源、whole 级联、generation）。
- 真机：`Reset` → `RunPrompt` → (`RunStep` → 采样 → 喂回)*；embedding 为 `Reset` → `RunPrompt`（`when: has_images` 的 stage 无图自动跳过）。

## 导出自检（R1–R5）

- [ ] 所有 shape/dtype/dims/gears 与 om dump 逐项一致，无手填值（R1）
- [ ] kind/role/mode/iterate/when/dtype/backend 全部在封闭枚举内（R2）
- [ ] `per_step` 至多一个且位于 stages 末尾（**解析器未强制，人工检查**）
- [ ] 静默错误项已逐条自查（见 manifest-schema.md §12：`mrope`、`per_step`、`backend_options`、`when`、`weights`、`suppress_token_ids`）
- [ ] kv_cache 全部 inplace；outputs 无回写张量
- [ ] sharing 配对满足七条约束（见 manifest-schema.md §11）