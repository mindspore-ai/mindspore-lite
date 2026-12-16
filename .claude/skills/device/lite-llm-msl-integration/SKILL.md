---
name: lite-llm-msl-integration
description: Onboarding models onto the msl format and adding hardware executor backends for lite_llm. Use when writing or debugging a manifest (manifest.json for .msl packages, graphs/pipelines/bindings/sharing), integrating a new model export into the lite_llm pipeline, implementing a new GraphExecutor hardware backend, adding a GraphNode kind, or debugging Load/Compile failures of .msl packages.
paths:
  - mindspore-lite/lite_llm/**
  - .claude/skills/device/lite-llm-msl-integration/**
---

# lite_llm msl 对接（模型接入 / 后端接入）

## 适用场景

| 用户意图 | 走哪条 runbook |
|---------|---------------|
| 新模型（om 已导出）接入 msl：写 manifest、打包、加载验证 | [references/model-onboarding.md](references/model-onboarding.md) |
| 新硬件后端：实现 GraphExecutor 并注册 | [references/backend-integration.md](references/backend-integration.md) |
| 新图节点类型（kind ≠ llm/vision） | backend-integration.md §5 |
| LoRA 运行时（SetLora/ResetLora、适配器包校验、基模 `lora.*` KV） | [references/lora-runtime.md](references/lora-runtime.md) |
| Load/Compile 报错定位（manifest 校验失败、NOT_SUPPORTED、Build 失败） | 对应 runbook 的「校验清单」与「常见报错」节 |

## 强制阅读顺序（动手前）

1. **设计总纲**：[lite_llm/docs/MSL_INTEGRATION.md](../../../../mindspore-lite/lite_llm/docs/MSL_INTEGRATION.md) —— 原则、架构、与代码同步的运行期语义、已知风险摘要（第 7 节，完整风险表在 `lite_llm/docs/GRAPH_PIPELINE.md` 第 12 节）；第 8 节为旧文档修订记录。
2. 按场景读 runbook（上方表格）。
3. 需要字节级格式或字段规范时：`lite_llm/docs/PROTOCOL.md`；字段逐项含义：`lite_llm/docs/examples/manifest_template_annotated.md`；执行架构细节：`lite_llm/docs/GRAPH_PIPELINE.md`。
4. **manifest 契约的 skill 侧单一副本**：[references/manifest-schema.md](references/manifest-schema.md) —— 字段/role/bindings/sharing/约束/静默错误/报错都收敛在这里，其它 skill 只引用不复制。

## 核心原则与代码事实速查

见 [references/manifest-schema.md](references/manifest-schema.md) §1（设计原则）与 §2（代码事实速查，与文档冲突时以那里/代码为准），本文件不重复。

## LoRA 运行时契约

见 [references/lora-runtime.md](references/lora-runtime.md)：基模 `lora.*` KV 类型约束、适配器包 11 步校验顺序、`lora_meta.json` 布局校验、严格 JSON 规则、两档读取（≤64 MiB staging / >64 MiB 4 MiB 分块）、状态机、测试入口与代码地图。

最低自检：改动 LoRA 接入或包校验代码后，必须跑该文 §8 测试入口表中的对应 UT/ST；导出侧规则（布局先行、基模内嵌 meta）不在本文，见 skill `nnrt-torch-custom-export` §7。

## 改动后强制流程

1. C++/CMake 改动：`bash scripts/pre_commit/githooks/pre-push`（10 项 lint）未过不得 commit；commit 前按 clean-code-check SKILL 做 PR 级 review。
2. manifest/编排改动：用真实 `LoadModelResources` 对目录形态的包做加载实测，再跑 Fake 行为回归。
3. 修改示例 JSON 或字段时：同步更新 `docs/examples/`（含 `manifest_template_annotated.md`）、`PROTOCOL.md`、`MSL_INTEGRATION.md`（三方同步，改一处红两处）。

## 常见报错速查

见 [references/manifest-schema.md](references/manifest-schema.md) §13（报错速查）与 §12（静默错误清单），本文件不重复。
