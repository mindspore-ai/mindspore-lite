# Exporter 模块技术赋能文档

> 适用范围：`mindspore-lite/lite_llm/export/`
> 读者：需要新增/迁移大模型导出的开发者、CI 维护者、NPU 部署联调人员
> 关联文档：[DESIGN.md](DESIGN.md)（架构与分层设计）、[PROTOCOL.md](PROTOCOL.md)（`.msl` 格式与 manifest 字段规范）、export/README.md（快速上手）

---

## 1. 模块定位与端到端流水线

Exporter 是 lite_llm 的**模型接入层**：把 HuggingFace bfloat16 权重或 GGUF Q4_0 权重的大语言模型，转换成麒麟 NPU（NNRT 执行器）可加载的单文件 `.msl` 推理产物。

唯一对外入口是 `export/mslite_llm_export.py`：

```bash
python mslite_llm_export.py \
    --target kirin9020 \
    --model  /path/to/model_dir_or_file.gguf \
    --output /path/to/out.msl \
    --max-length 1024 \
    --chunk-size 64
```

`run_pipeline` 内部四步（顺序固定）：

| 步骤 | 做什么 | 关键产物 |
|---|---|---|
| Step 1 skeleton export | HF/GGUF 加载 → trace ONNX → 后处理/量化 → 资产导出 | `*.onnx` + `embedding*.bin` + `rope_*.bin` + `attention_mask.bin` + `*_config.json` |
| Step 2 omg compile | DDK `omg` 把 ONNX 编译为离线模型 | `model/*.omc`（`--framework=5 --target=omc`） |
| Step 3 tokenizer | tokenizer → `vocab.bin` + chat template IR 编译 | `tokenizer/vocab.bin` |
| Step 4 package | `msl_pack.py` 打包为单文件 `.msl`（STORE-only，manifest.json 作为包内资源） | `out.msl` |

模型类型经 `config.model_type` 自动路由（`MODEL_TYPE_BY_ARCH`），无需手工指定。

---

## 2. 架构设计：两轴正交解耦

### 2.1 为什么这样设计

历史方案（monkey-patch transformers 的 `forward`）依赖 `modeling_qwen2.*` 内部签名，把整个导出链锁死在单一 transformers 版本上，CI 无法统一。现行方案把「模型长什么样」和「用什么融合核计算」拆成两条**正交变化轴**，transformers 只在加载层经公开 API 使用（`AutoConfig` / `AutoModelForCausalLM.from_pretrained` / `gguf_file=`），forward 逻辑零 transformers 依赖。

### 2.2 两条变化轴

| 变化轴 | 承载者 | 扩展方式 |
|---|---|---|
| **架构轴**（模型算什么） | `NnrtDecoderWrapper` 子类 + `attn_module` 类属性 | 子类覆写 hook |
| **算子轴**（用什么核实现） | `NnrtOpSet` 六原语，经 `wrapper(op_set=...)` 注入 | 策略对象覆写单个原语 |

两轴独立组合：N 个架构 × M 个算子集不需要 N×M 个类。

### 2.3 类分层（`models/_base/nnrt_decoder_wrapper.py`）

```text
NnrtOpSet                      # 算子集策略：rope / kv_scatter / qk_matmul /
                               #   pv_matmul / mask_softmax / rmsnorm 六原语，
                               #   默认实现 = 标准 Ms* 核（fp16 cast、BNSD 等契约细节封装在原语内）
├── NnrtRmsNorm                # norm 适配器：只读 HF 子模块 weight/variance_epsilon
├── NnrtAttention              # attention 适配器：apply_qk_norm hook（默认 no-op）
│                              #   GQA reshape、RoPE、KV scatter、softmax 全在此
├── NnrtDecoderLayer           # 单层：pre-norm 残差 + attn + mlp(SwiGLU)
├── NnrtDecoderCore            # 层循环容器（镜像 hf_model.model 层级）
└── NnrtDecoderWrapper         # 顶层：lm_head + NNRT 契约 forward 签名
                               #   （embed_tokens 刻意不持有：查表在 CPU 侧，
                               #    经 inputs_embeds 入图；lm_head 绑定权重
                               #    由后处理转为 embedding_weight 图输入）
```

### 2.4 两条铁律

1. **禁止 monkey-patch transformers**。wrapper 只读 HF 子模块的普通属性（`weight` / `variance_epsilon` / `q_proj`…），绝不调用其 `forward`。这是版本解耦的根基。
2. **wrapper 必须是镜像 `*ForCausalLM` 层级的真实 `nn.Module` 树**（`wrapper.model.layers.{i}.self_attn.q_proj`），子模块经 `__call__` 调用。若用 flat 方法持有，trace 出的节点名会退化为 `/q_proj/MatMul`，而 GGUF loader 按 `/model/layers.{i}/self_attn/q_proj/MatMul_quant` 这类**节点名硬编码映射**注入权重，会直接 KeyError。

---

## 3. NNRT 图契约

| | 名称 | 形状/类型 | 说明 |
|---|---|---|---|
| 输入 0 | `valid_seq_len` | `[1]` int32 | 当前有效序列长度 |
| 输入 1 | `lmhead_idx` | `[1]` int32 | logits 取出行索引 |
| 输入 2 | `rope_cos` | `[1, chunk, head_dim]` fp16 | RoPE 表（图外预计算） |
| 输入 3 | `rope_sin` | 同上 | |
| 输入 4 | `inputs_embeds` | `[1, chunk, hidden]` fp16 | embedding lookup 在 CPU 侧，`input_ids` 不是图输入 |
| 输入 5 | `attention_mask` | `[1,1,chunk,max_len]` fp16 | 面向**全量 KV cache** 的 causal mask |
| 输入 6 | `embedding_weight` | fp16 / uint8 / int8 | 共享 embedding 权重；类型取决于量化格式 |
| 输入 7 | `embedding_scale` | int8 | 仅 S16S4 格式 |
| 输入 7/8 | `skip_lmhead` | `[1]` int32 | `npu.skip_lmhead=true`（仅 S16S4/W4A16 量化格式）时存在，位于 embedding 输入之后（W4A16 在 7、S16S4 在 8）；非尾 chunk=1 跳过 lm_head，尾 chunk 与 decode=0 |
| KV 输入 | `past_key_{i}` / `past_val_{i}` | `[1, num_kv_heads, max_len, head_dim]` fp16 | 逐层交错；逻辑形状为 BNSD，Qwen2.5/Qwen3 的物理存储为 packed NZ |
| 输出 0 | `logits` | `[1, vocab]` | |
| 输出 1+ | `out_key_{i}` / `out_val_{i}` | 同 past | MiniCPM 的函数式 cache 输出；Qwen2.5/Qwen3 原地更新 `past_*`，仅输出 `logits` |

契约由 `utils/onnx_postprocess.py::validate_contract` 强制校验，任何后处理改动后必须过它。约束：`max_length` 必须是 `chunk_size` 的正整数倍（NPU chunked prefill 要求）。

**图内 NPU 采样（可选，`--backend-sampling`）**：`append_sample_node` 在图尾注入 `custom::MsSample`，图追加 13 个 `sample_*` 输入（排在 KV 输入之后），`logits` 降为内部张量，唯一输出为 `token_id`（int32 标量）；采样旋钮由主机每步写入，主机不再接触 logits。默认不加该开关时采样在主机侧完成，图输出 `logits`。对应的 manifest 角色（`sample_*` / `token`）与校验规则见 PROTOCOL.md 角色注册表。

**embedding 任务变体**（`task="embedding"`，Qwen3-VL-Embedding）：无图内 lm_head，故**无 `embedding_weight` 输入**；`attention_mask` 之后跟 K 个稠密 `deepstack_embeds_{k}` `[1,chunk,hidden]` fp16（K=`len(vision_config.deepstack_visual_indexes)`，第 k 个加在第 k 层 decoder 输出后，非图像行 host 填零）；输出 `logits` 换成 `embedding[1,hidden]`（`lmhead_idx` 复用为 pool 行索引，last-token pooling，L2 归一化 host 侧）。vision tower 是**第二个静态图**（`pixel_values [h*w, C*tp*P*P]` → `image_embeds + deepstack_embeds [K,n,hidden]`，固定 `--vision-image-size` grid，位置常量在 wrapper 构建期烘焙），omg 各自编译，`.msl` 经 `litert.vision.path` 引用 vision omc、`model.task` 标记任务。omg 动态分档只保留 prefill 档（embedding 无 decode）。
Qwen3-VL embedding 仅支持 `--quant-type q4_0`，文本图和视觉图中的线性层权重均使用 W4A16。
`MSLLMEmbed` 接受纯文本、图片或有序的图文内容，图片输入为文件编码字节。
命令行使用 `mslite-embed MODEL --input samples.json`，JSON 的 `image` 字段填写文件路径。
视觉图生成的特征会注入文本图的图像 token 行，MRoPE 为这些 token 提供空间位置。
模型包需包含 `arch.vision.*` 和 `arch.mrope_section`。
接口详情见 [LLM-API.md](LLM-API.md)。
导出 trace 的 `valid_seq_len` 从 0 开始，确保 `chunk_size == max_length` 时首个 chunk
仍完整落在 cache 内。自定义算子 shape inference 保留 Qwen3 逐头 RMSNorm 的 BSND
形状，并更新已有输出/中间张量注解而不追加重复 `value_info`；量化图重建保留这些
注解、原模型元数据及 opset imports，缺失时补充 `custom` opset。

---

## 4. 融合算子清单（`mslite_llm_ops`）

wheel 从包顶层导出各 `Ms<Op>` 适配类；forward 链路中的算子由
`torch.autograd.Function` + ONNX symbolic 经 `ONNX_FALLTHROUGH` 落为
`custom::Ms*` 节点，图后融合和量化 pass 也会直接生成相应节点。

| 算子 | OpSet 原语 | 语义 |
|---|---|---|
| `MsRotaryPosEmb` | `rope` | RoPE 旋转 |
| `MsScatterND` | `kv_scatter` | `past[:,:,pos:pos+seq,:] = state`，layout `"BNSD"`，状态 cast fp16 |
| `MsGroupMatmul` | `qk_matmul` / `pv_matmul` | GQA 分组 matmul（默认/未融合算子集，MiniCPM） |
| `MsAddSoftmax` | `mask_softmax` | `(w+mask).softmax()` 融合（默认/未融合算子集，MiniCPM） |
| `MsAttention` | `attention`（Qwen2.5/Qwen3） | 融合 GQA 打分 + mask + softmax + value，读取 packed NZ cache |
| `MsRmsNorm` | `rmsnorm` | RMSNorm |
| `MsTransRopeScatterNDUpdate` | `prepare_qkv`（Qwen2.5/Qwen3） | BSND→BNSD、RoPE 和 KV cache 更新；八输入/一输出，按 NZ 布局原地更新 cache |
| `MsAddRmsNorm` | —（图后融合） | `fuse_add_rmsnorm` pass 把 `Add+MsRmsNorm` 模式融合为单节点 |
| `MsQuant4N0Group32` | —（量化） | q4_0（旧名 W4A16）反量化核 |
| `MsQuant3N0Group32` | —（量化） | q3_0（旧名 W3A16）反量化核；LoRA 可挂接的目标节点之一 |
| `MsFloatCastInt` | —（量化） | W4A8 激活量化：FP16 截断饱和到 INT8 |
| `MsLoraA` / `MsLoraB` | —（LoRA） | 在量化 MatMul 上叠加低秩更新，`lora_weights` 输入按 `lora_meta.json` 布局切片；仅 kirin9030 |
| `MsSample` | —（图内采样） | `--backend-sampling` 时在图内完成采样，输出 `token_id` |

`kv_scatter(past, current_pos, current)` 按绝对位置把当前 BNSD K/V 写入完整 cache；
Q/K 在 BNSD 布局下通过 `rope(query, key, cos, sin)` 完成 RoPE。Qwen3 的逐头 Q/K
norm 在转置前的 BSND 投影上执行，随后由 `MsTransRopeScatterNDUpdate` 完成布局
转换、RoPE 和 KV cache 更新。

换算子集示例（同架构不同规格用不同融合粒度）：

```python
class UnfusedSpecOpSet(NnrtOpSet):
    def mask_softmax(self, weights, mask):
        return (weights + mask).softmax(dim=-1)

wrapper = Qwen2NnrtWrapper(model, config, op_set=UnfusedSpecOpSet())
```

注意：`fuse_add_rmsnorm` 假设默认算子集的 `Add + MsRmsNorm` 模式；改 `rmsnorm`/matmul 原语时须同步导出侧融合 pass（跳过或扩展）。图 I/O 契约由 NPU 运行时固定，与算子集无关——换算子集不影响运行时契约。

---

## 5. 模型迁移对接指南（五步）

### Step 1 兼容性判定（先问四个问题）

1. 层属性名是否 `input_layernorm / self_attn.{q,k,v,o}_proj / mlp.{gate,up,down}_proj / norm / lm_head`？
2. 数学是否 RMSNorm + pre-norm 残差 + 标准 RoPE + GQA？
3. KV cache 是否逐层 K/V、BNSD？
4. **加载层前置检查**：目标 `model_type` 在受支持的 transformers 区间内有内置实现吗？（`python -c "import transformers.models.<type>"`）无内置 → HF/GGUF 加载都退化为 `trust_remote_code`，且 custom code 可能只兼容旧版；GGUF `gguf_file=` 路径同样断（依赖内置 arch 映射）。**此问不过，后面四步全白走。**

判定分级：前 3 问 yes 且第 4 问有解 → 空子类；「一行级」数值差异（`scale_emb`、rotary 表位置）→ 薄子类/exporter 局部适配；仅 per-head Q/K norm → 子类化 `NnrtAttention` 覆写 `apply_qk_norm`；架构级不同（MLA/NeoX/ALiBi）→ 不硬塞，在 `_base` 旁另立 sibling 基类，复用 `NnrtOpSet` 与契约。

### Step 2 建 `export/models/<name>/` 四件套

```text
<name>_wrapper.py      # 薄子类（见 Step 1 分级）
<name>_exporter.py     # <Name>Onnx 类（load/export/资产方法）+ export_<name> 编排
<name>_gguf_loader.py  # 节点名→GGUF tensor 名映射三张表 + gguf_loader()
__init__.py
```

exporter 内部流程（照抄 `qwen2_5_exporter.py`）：

```text
load()   → AutoConfig / from_pretrained（GGUF: gguf_file=, dtype=fp16, attn_implementation="eager"）
export() → 构造 wrapper → torch.onnx.export(opset_version=18,
             operator_export_type=ONNX_FALLTHROUGH, dynamo=False)   # dynamo=False 必需：
                                                                    # legacy exporter 才走 Ms* symbolic
         → slim(skip_fusion_patterns=["FusionGemm"])
         → fuse_add_rmsnorm → duplicate_shared_initializers
         → apply_quant(q4_0，旧名 W4A16) 或 apply_shared_weight(插入 embedding_weight 到 index 6)   # 二选一，互斥
         → validate_contract
```

### Step 3 资产导出（exporter 内完成）

`embedding(.bin/_quant.bin)`、`rope_cos/sin.bin`（调 HF 模型自身 `rotary_emb` 预计算；注意 LLaMA≤4.4x/MiniCPM 系把 rotary 挂在每个 attention 上，需 `layers[0].self_attn.rotary_emb` fallback，旧式签名返回 `[S,D]`）、`attention_mask.bin`、`<name>_config.json`（architecture/generation/npu/sampling/assets）。

### Step 4 注册入口 `mslite_llm_export.py`

```python
MODEL_TYPE_BY_ARCH["<config.model_type>"] = "<name>"
MODEL_TYPES["<name>"] = {
    "exporter": export_<name>, "gguf_loader": <name>_gguf_loader,
    "layers": N, "onnx_name": ..., "quant_name": ..., "gguf_name": ...,
    "model_name": ...,
    "chat_template": ...,   # 仅当非 ChatML 时（如 MiniCPM 的 <用户>/<AI> 格式）
}
```

可选键 `layers: None` 表示不设层数白名单；`resolve_names`（签名 `resolve_names(model_path)`）按源元数据或路径名返回四键产物名覆盖默认值，取不到尺寸时返回中性名，`validate_source` 将层数与权重源交叉校验。`resolve_names` 必须返回恰好包含四个名称键、值为非空字符串的 dict；缺键、多余键、非 dict、空值或钩子抛异常都会在导出前以带模型族名的 ValueError 终止。

### 尺寸无关约定（Qwen2.5）

Qwen2.5 全链路不写死任何尺寸相关超参：层数、hidden、intermediate、heads、kv_heads、head_dim、vocab、tie_embeddings 全部从 `config.json`（HF 输入）或 GGUF 元数据（`<arch>.block_count` / `embedding_length` / `feed_forward_length` / `attention.head_count[_kv]` / `attention.key_length`）推导，同一份推导几何同时用于骨架搭建、GGUF 张量形状校验与产物命名。已验证 0.5B / 1.5B / 3B。

仅保留**算子能力约束**，全部是具名常量，报错会写明张量角色、实际 K/N 与要求的整除数：

| 常量 | 值 | 约束对象 |
|---|---|---|
| `ATTENTION_CACHE_ALIGNMENT` | 64 | `max_length` |
| `ATTENTION_TILE_ALIGNMENT` | 16 | `head_dim`、`chunk_size`（或 1） |
| `QUANT_GROUP_SIZE` | 32 | Q4_0/Q3_0 量化矩阵的 K |
| `QUANT_OUTPUT_ALIGNMENT` | 16 | 量化矩阵的 N |
| `S16S4_K_ALIGNMENT` | 512 | s16s4 的 K（Qwen2.5 的 intermediate 多不满足，会明确报错） |
| `mslite_llm_quant.q3_0.MAX_K` / `N_ALIGN` | 16384 / 16 | MsQuant3N0Group32 能力上限 |

chat template 被限制在 v1 IR 子集（消息循环 + `add_generation_prompt`），工具调用类 Jinja 不支持。

### Step 5 验证（不可跳过）

1. `python -m pytest tests/py/ -q` 全绿（golden fixture 由 conftest/CMake 自动生成）
2. `validate_contract` 通过
3. eager 数值对比：**无需真实权重**——用同构家族的 transformers 内置小模型当参考（MiniCPM→tiny `LlamaForCausalLM` + 手动施加差异项），断言 logits 相对误差（fp16 < 2e-2）+ top1 一致 + KV `allclose`；再 trace 验证节点名 scope、算子 multiset、量化后 GGUF map key 全可解析。已固化模式见 `tests/py/test_minicpm_wrapper.py`。

---

## 6. 量化链路（`utils/export_quant.py`）

- 配置类：`QuantizationConfig`（`QuantType.Q4_0` / `Q3_0` / `S16S4`，旧名 `W4A16` / `W3A16` 为兼容别名）、`ModelConfig`、`LiteTurboConfig`；CLI 预设与白名单见 `utils/quantization.py`（`QuantPreset` / `EXPORT_QUANT_TYPES`）
- embedding：W4A8 仍走 `quantize_weight_g128_4bit_nz`；W4A16 统一调用 `MsQuant4N0Group32.quantize_weight_g32_4bit`，输出 compact signed int4 phase4 NZF。CPU 按需解码 NPU 使用的同一 ION blob，不展开全量 fp16 embedding。
- decoder：`apply_quant` 图变换把 `MatMul` 换成 `MatMul_quant` + `MsQuant4N0Group32`；W4A16 与 embedding 使用同一个类的权重准备方法及 `q4_0_nzf_compact_phase4` 布局。
- **互斥规则**：quant 分支直接 `apply_quant`；`apply_shared_weight` 是 FP16 分支专属（先插共享权重再 quant 会 KeyError）
- **W4A16 二进制契约**：逻辑 `[N,K]`，N/K 为正且分别为 16/32 的整数倍。cell 按 N64/K1024 划分，但只保存有效尾部，不补齐；先存全部 signed int4，再存 cell 内 `[nc,kc/32]` little-endian fp16 scales。分形内 phase4 字节排列不变，总字节数严格为 `N*(K/32)*18`。精确偏移见 [PROTOCOL.md](PROTOCOL.md) 的 Binary Format Reference；OMG 的 `embedding_weight` 输入使用同一精确尺寸。
- **兼容边界**：量化包必须标记 `npu.q4_0_weight_layout = "q4_0_nzf_compact_phase4"`。旧 padded `q4_0_nzf_phase4`、`q4_0_nzf`、planar 和缺失当前标记的包均被拒绝，须重新导出、编译整包；不能只改元数据。旧字段 `npu.weight_layout` 不作为别名或回退，未知键仍按协议忽略。对齐 shape 的容量可能相同，禁止按大小猜测布局。FP16 不受影响；本契约不覆盖 W4A8。
- **Torch 权重 API**：通过 `from mslite_llm_ops import MsQuant4N0Group32` 从包顶层导入该类，并使用其静态方法 `weight_blob_size(K,N)`、`repack_q4_0_to_nzf(blocks,(K,N))`、`quantize_q4_0_blocks(weight)`、`quantize_weight_g32_4bit(weight)` 和 `dequantize_weight_g32_4bit(blob,(K,N))`。浮点矩阵输入为 `[K,N]`；原始 block 为 `[N,K/32,18]` 的 `bytes` 或 `uint8` 数组。重排逐位保留 scale 与码值，工作缓冲限于一个 cell；eager 路径消费同一 compact blob。旧模块级权重函数及 exporter 的重复 packer 已移除。
- **浮点量化规则**：采用 canonical Q4_0，首个带符号绝对最大值确定 `d=vmax/-8`，FP32 reciprocal/multiply/add 后截断并限制码值至 15，最后才将 scale 存为 FP16；不再使用旧 Torch helper 的 abs-max/7。已有 GGUF Q4_0 必须走无损 repack，不重新量化。
- **配置产物**：Qwen2.5、Qwen3、MiniCPM 的独立导出配置和统一 CLI 均声明 compact 布局；通用 packager 只保留声明，不猜测或升级旧数据。FP16 / W4A8 不产生该 Q4_0 标记。
- Qwen2.5 使用已有 external decoder weights 打包路径；`SubGraph_0.weight` 仍是单文件 `.msl` 内的资源，“external” 不要求用户手工维护第二个文件。

## 7. GGUF 权重注入（`*_gguf_loader.py`）

先导出图及占位量化权重，再按三张表注入 GGUF 原始 Q4_0 block；bias 和 norm 保留真实权重：
`QUANT_MATMUL_MAP`（量化 matmul）/ `FP16_WEIGHT_MAP`（bias+norm）/ `MODEL_WEIGHT_MAP`（最终 norm）。key 是**量化后节点名**，value 是 llama.cpp 标准命名（`blk.{i}.attn_q.weight`…）。同族模型 map 可直接复用（MiniCPM 即零改动复用 Qwen2.5 map，仅层数 40 不同）。无 bias 的模型靠 `None` 防护跳过可选条目。

GGUF Q4_0 的 unsigned split-half nibble 不能原样作为 NPU 权重：注入时经 `MsQuant4N0Group32.repack_q4_0_to_nzf` 转成 compact signed phase4 NZF，逐位保留各组 fp16 scale（包括其符号）；embedding 与 decoder 遵循同一契约。HF 下载的 GGUF 已完成量化，此处不执行 `max/-8` 或 `abs_max/7` 量化；浮点量化规则的差异不能直接用于推断这条原始 block 导入链路的数值差异。

## 8. 版本约束与环境

| 依赖 | 约束 | 来源 |
|---|---|---|
| transformers | `>=4.57,<5` | 下限=GGUF `gguf_file=` kwarg；上限=4.x→5.x 移除了多款内置模型（含 minicpm） |
| torch | `>=2.0` | |
| onnxslim / gguf / onnx | 见 `requirements.txt` | |

导出工具从独立安装的 `mslite_llm_ops` wheel 导入 Torch eager/ONNX 算子适配层。该 wheel 必须与 DDK 中安装的算子 `.run` 版本匹配。Lite LLM 导出工具 wheel 同时打包所有 CLI 导入的模型模块（含 `models.minicpm`）。**禁止**在 forward 逻辑里 import `transformers.models.*` 内部模块。

### Kirin 9020 W4A16 算子前置条件

Kirin 9020 W4A16 要求 DDK 中的 `MsQuant4N0Group32` 支持 `q4_0_nzf_compact_phase4` 布局，并与导出器、Torch 权重接口和 CPU embedding 解码保持一致。布局及兼容性要求见 [PROTOCOL.md](PROTOCOL.md)。

使用同一套 DDK 完成算子注册和 omg 编译，确保整网所需算子均已安装；不要用 Q4-only 安装包覆盖整网共享 host 库和注册配置。算子依赖见 [导出工具说明](../export/README.md#附录-a-ddk-自定义算子依赖)。

NNRT 在 `SetDevice` 后、`Compilation_Build` 前设置 `EXTREME=4`；缺少接口或设置失败时明确报错，不静默回退。该策略可能增加功耗和温度。

## 9. 已接入模型矩阵

| 模型 | 目录 | wrapper 改动量 | 特殊点 |
|---|---|---|---|
| Qwen2.5-0.5B | `models/qwen2_5/` | `Qwen2OpSet` | `MsTransRopeScatterNDUpdate` + `MsAttention` 融合；图输出仅 `logits` |
| MiniMind-3 (Qwen3 dense) | `models/qwen3/` | `Qwen3Attention` + `Qwen3OpSet` | per-head `q_norm/k_norm`；`MsTransRopeScatterNDUpdate` 融合布局转换、RoPE 和 KV cache 更新；GGUF head_dim 修复 |
| MiniCPM-2B | `models/minicpm/` | 薄子类（~15 行）+ exporter rotary fallback | `scale_emb=12` 图入口 Mul；rotary 挂 per-attention；**加载层卡点**：transformers 无内置 minicpm，需 `trust_remote_code` 且社区 custom code 在 5.x 下 KV-cache 崩溃（导出链路本身已验证全通：数值 rel_err 2.2e-4、GGUF key 14/14，回归固化于 `tests/py/test_minicpm_wrapper.py`） |
| Qwen3-VL-Embedding-2B | `models/qwen3_vl_embedding/` | 薄子类（经基类附加钩子 `inner_model`/`attach_lm_head=False`/`num_deepstack`）+ 独立 vision wrapper | **embedding 任务**（非生成）：双子图（text 契约变体 + 固定 grid vision 图）；输出 `embedding[1,hidden]`（last-token pooling，L2 归一化 host 侧）；MRoPE 逐 token 表沿用 `rope_cos/sin` 输入；GGUF 为 **LLM+mmproj 双文件**，transformers 不支持 `qwen3_vl` GGUF → 元数据驱动随机骨架 + 注入（`build_skeleton_from_gguf`）；deepstack 稠密输入 `deepstack_embeds_{k}`（第 k 层后 Add，`fuse_add_rmsnorm` 正常融合）；视觉图将线性层的 Gemm 拆为 MatMul 和偏置加法，使用 W4A16 量化 MatMul 权重，图的输入输出仍为 fp16；omg 只编 prefill 档；`.msl` 新增 `litert.vision.path`/`model.task` KV |

## 10. 常见坑速查

| 症状 | 根因 | 修法 |
|---|---|---|
| GGUF 注入 KeyError | wrapper 层级/命名偏离镜像结构，节点名丢 scope | 保持 `model.layers.{i}...` 属性名与 `__call__` 调用链 |
| 导出图无 `custom::` 节点 | dynamo exporter 或未设 FALLTHROUGH | `dynamo=False` + `operator_export_type=ONNX_FALLTHROUGH` |
| transformers 升级后崩 | 某处调了 HF forward/内部 API | 只读属性；映射探测包 try/except 降级 |
| MsAddSoftmax mask 维度不匹配 | eager 验证给了 `[1,1,S,S]` | mask 必须是 `[1,1,chunk,max_seq_len]` |
| apply_quant KeyError `embedding_weight_transpose` | 先 shared_weight 再 quant | 两路径互斥 |
| RoPE 取不到 `model.rotary_emb` | rotary 挂 per-attention | `layers[0].self_attn.rotary_emb` fallback，旧式签名返回 `[S,D]` |
| 新家族对话模板错乱 | 复用了 ChatML | MODEL_TYPES 加 per-model `chat_template` |
| Qwen3VL 骨架构建崩溃（`vision_config` 缺失） | transformers 4.57 的 `Qwen3VLConfig(text_config=...)` **只接受 dict**，传 config 实例被静默忽略 | 子配置一律传 dict |
| Qwen3VL rotary 构造 KeyError/NoneType | `text_config.rope_scaling` 必须显式给（含 `mrope_section`，2B 为 [24,20,20]，`rope_type` 用注册表内的 `default`） | 骨架/测试构造时带上 |
| GGUF 张量 shape 与 numpy 相反 | `ReaderTensor.shape` 是 ggml ne 倒序，`.data` 保持 numpy 序 | 一律以 `np.asarray(tensor.data).shape` 为准 |
| 从 GGUF 读数组字段只得单值 | 数组字段每元素占一个 part，`parts[-1]` 只是末元素 | 用 `[field.parts[i] for i in field.data]` 取全量 |
| golden 测试 FileNotFoundError | fixture gitignore | conftest/CMake 已自动生成，无需手工 |

## 11. LoRA 导出（三阶段）

> 完整契约见 [DESIGN.md](DESIGN.md) §5（设计决策与状态机）、[LLM-API.md](LLM-API.md)「LoRA 接口」（API 与错误码）、[PROTOCOL.md](PROTOCOL.md)（`lora` 角色与 feed 约束）；CLI 说明见 [export/README.md](../export/README.md)「Qwen2.5 LoRA」。本节只提炼 exporter 侧流程与硬约束。

LoRA 不是独立执行路径，而是基模图上的一个输入角色（manifest `role: "lora"`，运行时 `Feed::kLora`）。导出必须**布局先行**：适配器先产出共享布局，基模按该布局编译，其余适配器复用同一布局。顺序颠倒或中途改布局都要重编基模。

```bash
# ① 任务权重 + 布局（--lora 无 --model，提前返回）
python mslite_llm_export.py --lora ./task_a.gguf \
    --output ./task_a.msl --output-lora-meta ./lora_meta.json
# ② 用该布局编译基模
python mslite_llm_export.py --model ./qwen2.5-0.5b-q3_0.gguf \
    --target kirin9030 --quant-type q3_0 --chunk-size 64 --max-length 1024 \
    --input-lora-meta ./lora_meta.json --output ./base.msl
# ③ 用同一布局导其它任务
python mslite_llm_export.py --lora ./task_b.gguf \
    --input-lora-meta ./lora_meta.json --output ./task_b.msl
```

| 阶段 | 产出 | 关键契约 |
|---|---|---|
| ① | `task_a.msl` + `lora_meta.json` | 适配器包 `package.kind=lora`；JCS 规范化布局；`lora_id = SHA-256(meta 原始字节)` |
| ② | `base.msl` | 基模 KV 写 `lora.present / lora.input_name=lora_weights / lora.rank / lora.total_bytes / lora_id`；`lora.present=true` 时导出侧强制内嵌阶段①的布局快照，打包前 fail-fast 校验快照存在、非空且 `SHA-256==lora_id`；原生导出（`lora.present` 缺省/false）不携带任何 LoRA 资源 |
| ③ | `task_b.msl` | 独立推导布局须与 `--input-lora-meta` 逐字节一致，否则出包前 `--input-lora-meta mismatch` |

前置条件：`--input-lora-meta` 当前仅支持 **Qwen2.5**；LoRA 算子 `MsLoraA/MsLoraB` 仅 **kirin9030** 可用；基模量化只能 **q4_0 / q3_0**（q3_0 的 embedding / LM head 仍走 q4_0）；带布局的基模 `--chunk-size` 只能取 **1 / 64 / 128**。

布局硬约束（`lora_meta.json`）：根恰好 6 键（`format_name/format_version/rank/num_tensors/total_bytes/tensors`）、张量恰好 5 键（`name/shape/dtype/offset/size`）；`format_name=mslite_lora`、`format_version=0.1`、`rank=16`；`dtype ∈ {int8,float16}`；`offset % 32 == 0`；`size = dtype 字节宽 × shape[0] × shape[1]`；`total_bytes` 等于 `lora_weights.bin` 实际大小；JCS 规范化、无 BOM、无尾换行。A 为 `[K,16]` int8 + scale `[K/32,16]` fp16，B 为 `[16,N]` fp16，`K/N` 均 128 整除；GGUF 侧 A 必须 Q8_0、B 必须 F16。

包与运行时：适配器复用 `.msl` 容器（`model.format_version=1.0`、`package.kind=lora`、`lora_id`、`lora.total_bytes`），只带 `lora_meta.json` + `lora_weights.bin` 两个只读资源，不含 `manifest.json` 和图。`MSLLMBuildModel(base.msl)` → `MSLLMSetLora(adapter.msl)` → `MSLLMResetLora`；`lora_id` 不同 → `kMSLLM_ERROR_MISMATCHED_LORA`，meta/长度不符 → `kMSLLM_ERROR_MODEL_LOAD`，基模无契约 → `kMSLLM_ERROR_NOT_SUPPORTED`。同一基模的所有适配器布局必须完全一致，任务权重可不同且不做摘要校验。
