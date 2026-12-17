---
name: "nnrt-torch-custom-export"
description: "将 HuggingFace/GGUF 大模型导出为带 Ms* 自定义算子的 NNRT ONNX（麒麟 NPU），并生成 manifest.json 打包 .msl；也覆盖 LoRA 适配器与带 LoRA 布局的基模导出（三阶段 CLI）。当需要新增/迁移 LLM 导出、替换融合算子集、编写或校验 manifest/msl 打包、导出 LoRA/基模 LoRA 包，或排查导出图节点名/量化/GGUF 注入问题时调用。"
---

# NNRT 自定义算子 ONNX 导出

适用目录：`mindspore-lite/lite_llm/export/`。目标：把 HF 权重或 GGUF 权重的解码器网络导出为符合 NNRT（Kirin NPU）执行器 I/O 契约、内含 `Ms*` 自定义算子的 ONNX。

## 1. 架构总览（两条正交变化轴）

| 变化轴 | 承载者 | 位置 |
|---|---|---|
| 模型架构（Qwen2/Qwen3/MiniCPM/后续家族…） | `NnrtDecoderWrapper` 子类 + `attn_module` 类属性选 attention 适配器 | `export/models/_base/nnrt_decoder_wrapper.py` |
| 融合算子集（哪些 `mslite_llm_ops` 算子实现每个原语） | `NnrtOpSet` 子类，经 `wrapper(op_set=...)` 注入 | 同上 |

基类提供：`NnrtOpSet`（rope/kv_scatter/qk_matmul/pv_matmul/mask_softmax/rmsnorm 六原语）、`NnrtRmsNorm`、`NnrtAttention`（`apply_qk_norm` hook，默认 no-op）、`NnrtDecoderLayer`、`NnrtDecoderCore`、`NnrtDecoderWrapper`（`attn_module = NnrtAttention` 类属性，子类换适配器只需一行，如 `Qwen3NnrtWrapper.attn_module = Qwen3Attention`）。

**铁律 1 — 禁止 monkey-patch transformers**。旧 `*_patch.py` 方案已删除：它依赖 `modeling_qwen2.*` 内部 forward 签名，锁死 transformers 版本。wrapper 只在加载层经公开 API（`AutoConfig` / `AutoModelForCausalLM.from_pretrained` / `gguf_file=`）使用 transformers；forward 只读 HF 子模块的普通属性（`weight`/`variance_epsilon`/`q_proj`…），绝不调用其 `forward`。

**铁律 2 — wrapper 必须是镜像 `*ForCausalLM` 层级的真实 `nn.Module` 树**（`wrapper.model.layers.{i}.self_attn.q_proj`）。子模块经 `__call__` 调用才能产生 scope 链；若用普通方法/flat 持有，trace 出的节点名会退化为 `/q_proj/MatMul`，而 GGUF loader 按 `/model/layers.{i}/self_attn/q_proj/MatMul_quant` 这类**节点名硬编码映射**注入权重，会直接 KeyError。禁止把共享子模块塞进 `nn.ModuleList` 之外随意改名。

## 2. 新增模型五步（Step 0 每次前置）

### Step 0 检查算子适配 wheel（每次 export 前必做，不可跳过）

任何 export 任务（新模型对接、重导出、换算子集、排障）动手前，先检查当前 Python 环境：

1. **检查安装**：先执行导入检查；失败时安装与 DDK 中算子 `.run` 版本匹配的 wheel，再重新检查。

   ```bash
   # 检查当前 Python 环境
   python -c "import mslite_llm_ops; print(mslite_llm_ops.__file__)"

   # 仅在导入失败时执行，安装后重新运行上面的检查命令
   python -m pip install /path/to/mslite_llm_ops-*.whl
   ```

2. **检查顶层导出**：导出代码统一使用 `from mslite_llm_ops import Ms<Op>`。通过 `hasattr(mslite_llm_ops, "Ms<Op>")` 确认模型需要的类均存在，禁止回退到 `mslite_llm_ops.ms_<op>` 子模块路径。
3. **比对清单**：已安装 wheel 的包顶层导出 vs 本 skill §3 算子清单与 `EXPORTER-GUIDE.md` §4 算子表。wheel 有而文档无 → **先补文档再导出**；文档有而 wheel 无 → 检查 wheel 版本或同步清理文档与代码引用。
4. **新算子归位**：新算子并非都进 `NnrtOpSet`——接入路径有三：OpSet 原语（forward 链路调用，如 `MsAddSoftmax`）、图后融合 pass（`fuse_add_rmsnorm` 产出 `MsAddRmsNorm`）、quant pass 直接建节点（`MsFloatCastInt`）。按语义归位后才动 wrapper/后处理。
5. **编译侧边界**：wheel 提供 eager 参考实现与 ONNX symbolic，omg 编译还要求 DDK 侧 `libcustom_op.so` 有对应核实现——新算子过不了 omg 先查 DDK 支持，别改导出图迁就。仓内 `custom_ops/torch_custom/` 仅保留 demo，不作为完整算子支持清单。

清单确认最新后：新模型对接走 Step 1–5；重导出/换算子集/排障直接执行对应操作。

### Step 1 兼容性判定（先问四个问题）
1. 层属性名是否 `input_layernorm / self_attn.{q,k,v,o}_proj / mlp.{gate,up,down}_proj / norm / lm_head`？
2. 数学是否 RMSNorm + pre-norm 残差 + 标准 RoPE + GQA？
3. KV cache 是否逐层 K/V、BNSD `[1, num_kv_heads, max_len, head_dim]`？
4. **加载层前置检查（MiniCPM 演练实锤的卡点）**：目标 `model_type` 在受支持的 transformers 区间内有内置实现吗？用 `python -c "import transformers.models.<type>"` 或查源码树即可确认。无内置（如 `minicpm`：4.57 与 5.x 均已移除）→ HF/GGUF 加载都退化为 `trust_remote_code` 依赖模型仓库自带 modeling，且该 custom code 可能只兼容旧版（MiniCPM 4.x 在 5.x 下 KV-cache 崩溃）；GGUF `gguf_file=` 路径同样断（依赖内置 arch 映射）。此时要么锁旧版 transformers，要么换同族 native 架构后继（MiniCPM5 = native llama）。**此问不过，后面四步全白走。**

前 3 问 yes 且第 4 问（加载层）有解 → wrapper 为空子类（Qwen2.5 即如此）；"一行级"数值差异（MiniCPM 的 `scale_emb`、per-layer rotary 表位置）→ 薄子类/ exporter 局部适配。仅 per-head Q/K norm 差异 → 子类化 `NnrtAttention` 加 `q_norm/k_norm` 适配器（照抄 `qwen3_wrapper.py` 的 `Qwen3Attention`）。架构级不同（MLA/NeoX/ALiBi）→ 不硬塞，在 `_base` 旁另立 sibling 基类，复用 `NnrtOpSet` 与 I/O 契约。

### Step 2 建 `export/models/<name>/` 四件套
- `<name>_wrapper.py`：薄子类（见上）
- `<name>_exporter.py`：照抄 `qwen2_5_exporter.py` 结构 —— `load()`（HF 目录走 `AutoConfig`+`from_pretrained`；`.gguf` 走 `from_pretrained(dir, gguf_file=basename, dtype=fp16, attn_implementation="eager")`，transformers>=4.57）→ `export()`（构造 wrapper，`torch.onnx.export(..., opset_version=18, operator_export_type=ONNX_FALLTHROUGH, dynamo=False)`，**dynamo=False 必需**：legacy exporter 才走 `Ms*` 的 custom symbolic）→ `slim(skip_fusion_patterns=["FusionGemm"])` → `fuse_add_rmsnorm` → `duplicate_shared_initializers` → `apply_quant`（W4A16）或 `apply_shared_weight`（插入 `embedding_weight` 图输入到 index 6）→ `validate_contract`
- `<name>_gguf_loader.py`：节点名→GGUF tensor 名映射三张表（`QUANT_MATMUL_MAP` / `FP16_WEIGHT_MAP` / `MODEL_WEIGHT_MAP`），key 是量化后节点名（`MatMul_quant`），value 是 `blk.{i}.attn_q.weight` 等
- `__init__.py`

### Step 3 资产导出（exporter 内完成）
`embedding(.bin/_quant.bin)`、`rope_cos/sin.bin`（调 HF 模型自身 `rotary_emb` 预计算）、`attention_mask.bin`。这些 bin 在 manifest 里以 `table` 字段引用，见 §6。

### Step 4 注册入口
`export/mslite_llm_export.py`：`MODEL_TYPES["<name>"] = {exporter, gguf_loader, onnx_name, ...}` + `MODEL_TYPE_BY_ARCH["<config.model_type>"] = "<name>"`。

### Step 5 验证（不可跳过）
1. `cd mindspore-lite/lite_llm && python -m pytest tests/py/ -q`（golden fixture 由 `tests/py/conftest.py` 自动生成）
2. `validate_contract` 通过：输入按名字和个数，输出只按个数；KV 是 `inplace` 输入，不在输出列表里
3. fake 小模型对比法（迁移/重构时）：同一份随机权重分别跑参考实现与新 wrapper，断言 logits+KV `torch.equal` 逐位一致、ONNX 节点名集合一致、算子 multiset 一致、量化后 GGUF map key 全部可解析。已固化模式：`tests/py/test_minicpm_wrapper.py`（tiny LlamaForCausalLM 参考实现 + wrapper 数值/结构/量化/GGUF key 四层断言）。

## 3. 替换/扩展算子集（不同规格用不同融合算子）

子类化 `NnrtOpSet`，只覆写差异原语，注入 `Wrapper(model, config, op_set=MyOpSet())`：

```python
class UnfusedSpecOpSet(NnrtOpSet):
    def mask_softmax(self, weights, mask):
        return (weights + mask).softmax(dim=-1)
```

注意：`utils/onnx_postprocess.py` 的 `fuse_add_rmsnorm` 假设默认算子集的 `Add + MsRmsNorm` 模式；改 `rmsnorm`/matmul 原语时须同步导出侧融合 pass（跳过或扩展）。NNRT 图 I/O 契约（由 NPU 运行时固定）与算子集无关，换算子集不影响运行时契约。

现有 `mslite_llm_ops` 顶层算子（**快照，以 Step 0 检查已安装 wheel 为准**）：`MsRotaryPosEmb`、`MsScatterND`、`MsRmsNorm`、`MsGroupMatmul`、`MsAddSoftmax`、`MsAddRmsNorm`（图后融合）、`MsQuant4N0Group32`（q4_0 量化）、`MsQuant3N0Group32`（q3_0 量化，也是 LoRA 可挂接的目标节点）、`MsFloatCastInt`（W4A8 激活量化）、`MsTransRopeScatterNDUpdate`、`MsSample`（`--backend-sampling` 图内采样）和 `MsLoraA`/`MsLoraB`（LoRA，仅 kirin9030）。wheel 中的类同时提供 eager 参考实现与 ONNX symbolic。

## 4. 关键契约速查

- **图输入按张量声明，不按固定位置**。generation 模板（`qwen3_generation.json`）的输入是 `valid_seq_len, lmhead_idx, rope_cos, rope_sin, inputs_embeds, attention_mask, embedding_weight` 加 `past_key_{i}/past_val_{i}`，输出只有 `logits`。这是该模板的实例，不是所有图的契约。
- **I/O 校验契约**（输入按名字+个数、输出只按个数、KV `inplace` 不进 `outputs`）见 skill `lite-llm-msl-integration` 的 `manifest-schema.md` §5/§8，此处不重复。exporter 侧补充：embedding lookup 在 CPU 侧，`input_ids` 不是图输入。
- **图内 NPU 采样（可选）**：导出加 `--backend-sampling` 后，`append_sample_node` 在图尾注入 `custom::MsSample`——图追加 13 个 `sample_*` 输入（排在 KV 输入之后），`logits` 降为内部张量，唯一输出为 `token_id`（int32 标量），采样旋钮由主机每步写入。对应 manifest 角色（`sample_*` / `token`）与成对校验规则见 manifest-schema.md；不加该开关时采样在主机侧完成，图输出 `logits`。
- **KV scatter**：纯 `MsScatterND`，`past[:, :, pos:pos+seq, :] = state`，无 mask 输入，状态 cast fp16，layout 参数 `"BNSD"`。
- **版本约束**：`transformers>=4.57,<5`（GGUF `gguf_file=` 为下限来源）、`torch>=2.0`；导出前必须安装与算子 `.run` 版本匹配的 `mslite_llm_ops` wheel。
- **下游**：量化后的 ONNX 经 `omg` 编译为 `.omc`（`--framework=5 --target=omc`），再打包 `.msl`。`utils/msl_pack.py` 产出容器（`version 1` header、KV 区默认空而 LoRA 基模/适配器例外见 §7.2 / §7.4、`manifest.json` 作为包内资源），见 §6。

## 5. 常见坑

| 症状 | 根因 | 修法 |
|---|---|---|
| GGUF 注入 KeyError | wrapper 层级/命名偏离镜像结构，节点名丢 scope | 保持 `model.layers.{i}...` 属性名与 `__call__` 调用链 |
| 导出图无 `custom::` 节点 | 用了 dynamo exporter 或未设 `ONNX_FALLTHROUGH` | `dynamo=False` + `operator_export_type=ONNX_FALLTHROUGH` |
| transformers 升级后崩 | 某处调了 HF 模块 `forward` 或内部 API | 只读属性；GGUF 映射探测包 try/except 降级 |
| golden 测试 FileNotFoundError | fixture 被 gitignore | 已由 conftest/CMake 自动生成，无需手工跑 `gen_golden.py` |

manifest 侧的静默错误（`rope_type=mrope`、`per_step` 不在末尾、`when: has_images`、`weights`、`suppress_token_ids`、`max_length`/`chunk_size` 整除）统一见 [manifest-schema.md](../../lite-llm-msl-integration/references/manifest-schema.md) §12，不在此重复。

## 6. manifest 与 .msl 打包

`export/utils/msl_pack.py` 产出运行时接受的唯一格式（`.msl` 容器 + `manifest.json`）。出包产物、R1–R5 导出准则、场景模板、om dump→字段映射、三道门禁集中在 [references/manifest-principles-and-constraints.md](references/manifest-principles-and-constraints.md)（exporter delta）；manifest 字段 / role / 约束 / 静默错误 / 报错的 schema 单一来源是 skill `lite-llm-msl-integration` 的 `references/manifest-schema.md`，不在这里重复。

---

## 7. LoRA 导出（三阶段）

> 契约分层：可观测行为、状态机与错误码的 doc 单一来源为 [DESIGN.md](../../../../mindspore-lite/lite_llm/docs/DESIGN.md) §5 与 [LLM-API.md](../../../../mindspore-lite/lite_llm/docs/LLM-API.md)「LoRA 接口」；runtime 实现层精确约束（KV 类型、适配器包校验顺序、`lora_meta.json` 布局、严格 JSON、代码地图、测试入口）见 [lora-runtime.md](../lite-llm-msl-integration/references/lora-runtime.md)。CLI 逐项说明见 [export/README.md](../../../../mindspore-lite/lite_llm/export/README.md)「Qwen2.5 LoRA」。本节只提炼 exporter 侧三阶段流程与自检点，不重复定义。

LoRA 不是独立执行路径，而是基模图上的一个输入角色（manifest `role: "lora"`，运行时 `Feed::kLora`）。导出必须**布局先行**：先由适配器产出共享布局，再让基模按该布局编译，最后所有适配器复用同一布局。顺序颠倒或中途改布局都要重编基模。

### 7.1 前置条件（不满足先停）

| 条件 | 约束 |
|---|---|
| 架构 | `--input-lora-meta` 当前仅支持 **Qwen2.5**（`_snapshot_lora_meta` 硬校验，其它架构直接报错） |
| 目标芯片 | LoRA 算子 `MsLoraA/MsLoraB` 只在 **kirin9030** 可用，基模必须 `--target kirin9030` |
| 基模量化 | 只能是 **q4_0 或 q3_0**（Qwen2.5 `quant_types` 白名单；q3_0 的 embedding / LM head 仍走 q4_0） |
| chunk-size | 带 `--input-lora-meta` 的基模只能取 **1 / 64 / 128** |
| 算子包 | 安装含 9030 LoRA 内核的 `mslite_llm_ops` wheel，算子注册与 omg 编译用同一套 DDK |
| 投影覆盖 | 布局可只覆盖需要适配的投影（q/k/v/o/up/gate/down 子集）；布局中每个投影必须在基模图里唯一匹配 |

### 7.2 三阶段命令与产出

```bash
# ① 导出任务权重 + 布局（--lora 无 --model，提前返回，不受 target 约束）
python mslite_llm_export.py --lora ./task_a.gguf \
    --output ./task_a.msl --output-lora-meta ./lora_meta.json

# ② 用该布局编译基模（LoRA 算子要求 Kirin 9030，量化 q4_0 / q3_0）
python mslite_llm_export.py --model ./qwen2.5-0.5b-q3_0.gguf \
    --target kirin9030 --quant-type q3_0 --chunk-size 64 --max-length 1024 \
    --input-lora-meta ./lora_meta.json --output ./base.msl

# ③ 用同一布局导其它任务的适配器（任务权重可不同，布局必须逐字节相同）
python mslite_llm_export.py --lora ./task_b.gguf \
    --input-lora-meta ./lora_meta.json --output ./task_b.msl
```

| 阶段 | 产出 | 关键契约 |
|---|---|---|
| ① | `task_a.msl` + `lora_meta.json` | 适配器包 `package.kind=lora`；布局为 JCS 规范化字节；`lora_id = SHA-256(meta 原始字节)` |
| ② | `base.msl` | 基模 KV 写 `lora.present / lora.input_name=lora_weights / lora.rank / lora.total_bytes / lora_id`；`lora.present=true` 时导出侧强制内嵌阶段①的布局快照，打包前校验快照存在、非空且 `SHA-256==lora_id`，失败即 `MslPackError` 且不落产物；原生导出（缺省/false）不携带任何 LoRA 资源 |
| ③ | `task_b.msl` | 适配器独立推导的布局必须与 `--input-lora-meta` 逐字节一致，否则**出包前**报错 |

阶段 ① 可省略 `--output-lora-meta`，但后续基模/其它适配器没有参考布局；也可在阶段 ③ 重复给 `--output-lora-meta` 得到同一份布局。阶段 ③ 的 `--input-lora-meta` 只做比对，不写进适配器包。

> 交付时必须保证运行时能找到基模布局：阶段② 导出的 `base.msl` 在 `lora.present=true` 时已内嵌同一份 `lora_meta.json`；只有目录部署且容器未内嵌时，才需要把同源 `lora_meta.json` 放在 `base.msl` 同目录旁挂。原生导出不带布局，也没有旁挂回退。

### 7.3 `lora_meta.json` 布局硬约束

- 根对象**恰好 6 键**：`format_name`、`format_version`、`rank`、`num_tensors`、`total_bytes`、`tensors`。
- 每个张量**恰好 5 键**：`name`、`shape`、`dtype`、`offset`、`size`；张量非空、`name` 唯一、`shape` 为 2 维正数。
- 固定值：`format_name=mslite_lora`、`format_version=0.1`、`rank=16`（强制），`num_tensors == len(tensors)`。
- `dtype ∈ {int8, float16}`，且按后缀固定：`/lora_a/weight`→int8、`/lora_a/scale`→float16、`/lora_b/weight`→float16。
- `size = dtype 字节宽 × shape[0] × shape[1]`；`offset % 32 == 0`；`offset + size ≤ total_bytes`；区间不重叠。
- `total_bytes > 0`，必须等于 `lora_weights.bin` 实际字节数（含对齐填充）。
- 字节层面：JCS 规范化、无 BOM、无尾换行；禁止格式化/重排/加尾换行，非规范化输入在导出前报错而非自动重写。
- A/B 形状：A 为 `[K,16]` int8、scale 为 `[K/32,16]` fp16、B 为 `[16,N]` fp16；`K`、`N` 均须 128 整除且 `K % 32 == 0`。

### 7.4 权重来源与打包契约

- `--lora` 的 GGUF 必须同时含 `blk.<n>.<proj>.weight.lora_a`（**Q8_0**）与 `.lora_b`（**F16**）；alpha 取自 GGUF 元数据，`scale = alpha / r`（rsLoRA 为 `alpha / sqrt(r)`）折进 B。
- 支持 q/k/v/o/up/gate/down 投影；布局可只声明部分投影，但适配器必须为布局里**每个**投影提供 A/scale/B，缺一即报错，不补零；非 LoRA 张量跳过记日志，命名不合规的 `.lora_a/.lora_b` 与重复张量报错。
- 适配器包复用 `.msl` 容器：`model.format_version=1.0`、`package.kind=lora`、`lora_id`、`lora.total_bytes`；只带 `lora_meta.json` + `lora_weights.bin` 两个只读资源，**不含 `manifest.json` 和可执行图**。
- 同一基模的所有适配器必须布局完全一致；偏移 / 形状 / 目标投影任一变化都要重新编译基模。任务权重内容可不同，且不做摘要校验（加载时不检测权重被改）。

### 7.5 运行时绑定与失败语义

- 流程：`MSLLMBuildModel(base.msl)` → `MSLLMSetLora(adapter.msl)` → `MSLLMResetLora`；基模无 `lora.present` 时 Set/Reset 返回 `kMSLLM_ERROR_NOT_SUPPORTED`。
- 绑定双校验：适配器内嵌 `lora_meta.json` 原始字节算出 `lora_id`，与基模 KV 的 `lora_id` 比对；同时适配器 meta 原始字节须与基模 `lora_meta.json`（包内或旁挂）逐字节相等；权重长度须等于基模 `lora.total_bytes`。`lora_id` 不同 → `kMSLLM_ERROR_MISMATCHED_LORA`；meta 字节/长度不符或包损坏 → `kMSLLM_ERROR_MODEL_LOAD`；基模无 LoRA 契约 → `kMSLLM_ERROR_NOT_SUPPORTED`。
- 包校验失败原权重不变；权重写入失败句柄进入失败态，只有 `MSLLMResetLora` 清零全部目标后才能继续生成；Reset 失败可重试或销毁句柄。
- 同一句柄生成 / Set / Reset 互斥，冲突返回 `kMSLLM_ERROR_BUSY`；多图字节数必须一致，同一块原样写所有目标并跨 gear 共享。

### 7.6 常见报错速查

| 报错 | 根因 | 处理 |
|---|---|---|
| `--input-lora-meta requires kirin9030` | 基模 target 不是 9030 | 加 `--target kirin9030` |
| `--input-lora-meta is only supported for Qwen2.5` | 基模架构不支持 | 仅用 Qwen2.5 基模 |
| `LoRA --chunk-size must be 1, 64, or 128` | chunk-size 取值非法 | 改用 1/64/128 |
| `--input-lora-meta mismatch at ...` | 阶段 ③ 适配器布局与参考不一致 | 核对投影/形状/rank，或重编基模 |
| `lora.present=true requires lora_meta_path` | 基模声明了 LoRA 却未给布局快照 | 阶段 ② 必须传 `--input-lora-meta` |
| `lora_meta_path requires lora.present=true` | 原生导出误传了布局快照 | 去掉 `--input-lora-meta`，或按阶段 ② 重新导出 |
| `lora_meta.json not found` / `is empty` | 布局快照缺失或为空 | 用阶段 ① 产出的 `lora_meta.json` |
| `lora_meta.json hash ... does not match lora_id` | 快照在契约推导后又被改动 | 用同一份未改动的布局重新导出基模 |
| `paths refer to the same file: ...` | 输入布局 / 输出包 / 输出布局指向同一文件 | 换独立输出路径 |
| `LoRA meta rank must be 16` / `shape ... divisible by 128` | 适配器 rank / 维度不符合契约 | 用 r=16、K/N 128 整除的适配器 |
| `incomplete LoRA module ... missing [...]` | 某投影缺 A/scale/B | 补全 GGUF 或调整投影子集 |
| `LoRA GGUF is missing lora alpha ...` | GGUF 无 alpha 元数据 | 补 alpha 或换含 alpha 的适配器 |
| 运行时 `MISMATCHED_LORA` | 适配器为其它基模导出 | 用该基模的 `lora_meta.json` 重导适配器 |
| 运行时 `MODEL_LOAD` | meta 字节/长度不符或包损坏 | 保持 meta 原始字节，重导适配器 |
| 运行时 `NOT_SUPPORTED` | 基模未按布局编译 | 阶段 ② 补 `--input-lora-meta` 重编 |

