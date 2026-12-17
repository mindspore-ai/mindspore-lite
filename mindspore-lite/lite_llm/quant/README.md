# S16S4 与 S8S4K 离线量化和精度测评

## 统一命令：quantize、eval

在仓库的 `mindspore-lite/lite_llm` 目录下执行 `python -m quant.cli`，无需安装导出工具。
`quantize` 和 `eval` 的 `--model` 只接受本地 Hugging Face（HF）模型目录，不接受 GGUF 文件。
两种算子的量化产物都是权重目录，不是 GGUF。独立 GGUF 工具及其他导出路径的 GGUF 支持不受影响。
下例需要本地 Qwen3、PyTorch、Transformers、SafeTensors 和一张可见 CUDA 卡；S8S4K 另需 Triton。
`quantize` 使用校准样本逐层完成激活标定和权重量化，GPTQ 在当前投影内计算 Gram。
在线量化和 `eval` 请使用新的输出目录。`eval` 只读 `--quant-weights` 指向的权重目录，省略时测 FP16。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m quant.cli quantize --model ./Qwen3-4B --quant-type s8s4k --quant-algo gptq \
  --calib-dataset wikitext2 --dataset-dir "$WT2" --calib-samples 128 --calib-seqlen 2048 --seed 1234 \
  --output ./qwen3-s8s4k
python -m quant.cli eval --model ./Qwen3-4B --tasks ppl --ppl-dataset wikitext2 --dataset-dir "$WT2" --output ./baseline
python -m quant.cli eval --model ./Qwen3-4B --quant-weights ./qwen3-s8s4k --tasks ppl \
  --test-tokens ./windows.safetensors --output ./scores
python -m quant.cli eval --model ./Qwen3-4B --quant-weights ./qwen3-s8s4k --tasks arc_easy,arc_challenge \
  --task-manifest "$HARNESS/manifest.json" --batch-size 8 --limit 100 --output ./arc
```

- `--calib-dataset` 和 `--ppl-dataset` 各自配 `--dataset-dir`，只读取指定版本的本地数据并校验 SHA256。
  `wikitext2` 目录含 `train-00000-of-00001.parquet`、`test-00000-of-00001.parquet`（需 pyarrow），默认校准 128×2048。
  `coig` 目录含 `calibrate_coig_cqia.jsonl`，默认校准 256×1024，测试 128 个独立的 1024 窗口。
  预分词文件替代名称模式：`--calib-tokens` 读取二维 `cal`，`--test-tokens` 读取 `test`，支持整数 `.npy` 或 SafeTensors。
  两种算子的在线量化均从 `--calib-tokens` 或 `--calib-dataset` 配合 `--dataset-dir` 中选择一种数据来源。
- `eval` 根据清单重载 S16S4 schema 2 或 S8S4K。前者使用与源模型匹配的无偏置 Qwen3 投影。
  PPL 固定 batch=1；连续 token 使用 2048/1024 滑窗，二维数据按行独立评分，禁止跨样本预测。
- 六项 `arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande` 使用 lm-eval 0.4.13 与离线清单、Parquet；
  `--limit` 只限制这六项的每项题数。报告保存逐题结果、数据指纹与合并后的实际批量直方图。

### 两种算子共用 SmoothQuant

`quantize` 支持 `--smooth-quant`、`--no-smooth-quant` 和 `--smooth-alpha`（0 到 1）。
S8S4K 默认开启，S16S4 默认关闭；指定 α 会开启平滑，开启后默认 α=0.3。α=0 不等于关闭。
按输入通道计算 `s`，对同一组投影应用 `X/s` 与 `W*s`，推理从量化产物读取尺度，不再拟合。

```bash
python -m quant.cli quantize --model "$MODEL" --quant-type s16s4 --quant-algo gptq \
  --calib-tokens "$CAL" --smooth-quant --smooth-alpha 0.5 --output ./smooth-s16
```

开启或关闭平滑都使用同一套逐层量化流程。GPTQ 根据当前投影的实际输入计算 Gram，RTN 不需要 Gram。
S16S4 与 embedding 共享权重的输出头保留单位平滑尺度。

### 量化与推理的独立伪量化开关

`quantize` 和 `eval` 都可选 `--mode fakequant`，默认仍为 `simulate`。FakeQuant 需要单张 CUDA 卡和 Triton。
两个阶段分别指定 `--accum fp16` 或 `--accum fp32`，它控制矩阵乘法的累加精度，不改变原整数模拟内核。
`--fakequant` 接受 `input,weight,output` 的任意子集（默认全部），`none` 表示三项均关闭。
关闭权重 FakeQuant 时使用原模型权重，仍保留已启用的平滑变换。关闭所有开关不等同于原始 FP16 基线。

```bash
# 量化：三项都开启，FP32 累加，S16 保留 2 位，离线 per-channel 标定
python -m quant.cli quantize --model "$MODEL" --quant-type s8s4k --calib-tokens "$CAL" \
  --mode fakequant --fakequant input,weight,output --accum fp32 --output-bits 16 --reserve-bits 2 \
  --output-granularity per-channel --output ./fakequant-weights
# 推理：同一份权重改用 FP16 累加，关闭输入 FakeQuant，改用离线 per-tensor 标定
python -m quant.cli eval --model "$MODEL" --quant-weights ./fakequant-weights --test-tokens "$TEST" \
  --tasks ppl --mode fakequant --fakequant weight,output --accum fp16 --output-granularity per-tensor --output ./fakequant-ppl
```

两种算子在线量化时均按选定计算方式逐层传播，GPTQ 在当前层统计输入 Gram。
开关控制传播而非权重文件内容：即使关闭权重 FakeQuant，仍保存 S4 产物供推理切换。

离线标定统计各投影加 bias 前的正负峰值，保存在量化清单中。`per-tensor` 在整个投影上取峰值，
`per-channel` 按输出通道计算。物理位宽 B 和保留位 R 默认分别为 16、2，定标位宽为 B−R（至少 2 位）。
S16 保留 2 位使用 [-8192,8191] 定标，舍入后只在 [-32768,32767] 饱和，反量化后转 FP16 再加 bias。
输出量化在 FP32 网格上计算，较宽码域受 FP32 可表示精度限制。推理默认沿用保存的输出位宽、保留位和粒度，
可覆盖并按同一份离线峰值重新换算，不从测试数据取尺度。缺少离线峰值的旧权重仅支持不开启 `output` 的 FakeQuant。

### S8S4K 输入、平滑和输出标定

`quantize --quant-type s8s4k` 在校准时确定输入方案与平滑参数，推理从权重读取，不按序列位置查表。
`--smooth-quant` 默认开启，`--smooth-alpha` 默认 0.3，可取 [0,1]；关闭使用 `--no-smooth-quant`，不是把 α 设为 0。
Q/K/V 和 Gate/Up 分别共享平滑尺度。按校准样本依序传播，使用所选输入计算 Gram，GPTQ 求解分组 S4（K=128）。

| `--input-mode` | 输入 S8 | 算术模拟（组内 S32 点积） |
|---|---|---|
| `dynamic`（默认） | 动态 per-token 对称 | 组尺度 `sw/os`，S32 逐组饱和累加；首段 FP32 乘 `sx` 并 RNE 饱和到 S32 |
| `static-sym` | 静态 per-tensor 对称 | 组尺度 `sw*sx/os`，组贡献舍入饱和到 S16，S16 逐组饱和累加 |
| `static-asym` | 静态 per-tensor 非对称 | 组点积先减 `zp*sum(qw)`，后续与静态对称相同 |

两条静态路径均只乘一次输入尺度。模拟使用单组和有序前缀的正负峰值定标；`per-tensor` 在整个投影上共享尺度，
`per-channel` 每个输出通道独立。`--output-bits` 减 `--reserve-bits` 是标定位宽，默认 16−2=14，
不额外裁至 S14，也不改变累加器。推理可从已保存的模拟峰值重算尺度，不修改文件。早期动态产物没有峰值，不能重新定标。

```bash
python -m quant.cli quantize --quant-type s8s4k --model "$MODEL" --calib-tokens "$CAL" \
  --input-mode static-asym --no-smooth-quant --output-granularity per-tensor \
  --output-bits 16 --reserve-bits 2 --output ./static-weights
python -m quant.cli eval --model "$MODEL" --quant-weights ./static-weights --tasks ppl \
  --test-tokens "$TEST" --output-granularity per-channel --reserve-bits 3 --output ./static-ppl
```

`weights/` 保存每个 Linear（含 lm_head）的打包权重、组尺度、平滑尺度、输出尺度、偏置和两级记录。
`manifest.json` 记录源权重和产物摘要。回放校验摘要后使用 2048 上下文、1024 步幅，
首个 token 之后每个目标只计一次，在 `--output` 下输出 `ppl.json` 和 `top1.safetensors`。
该目录用于 CUDA 模拟和精度测评，不是部署模型。

## 模块职责

| 目录 | 模块与职责 |
|---|---|
| `quant/` | `cli.py` 分发 `quantize`、`eval`；`eval.py` 负责模型回放和精度测评。原有 `gguf_quant.py`、`q3_0.py` 是独立工具，不参与这两条命令。 |
| `algorithms/` | `gptq.py` 根据权重和 Gram 求解逻辑 S4 码及分组尺度，不决定算子打包布局。 |
| `operators/` | `s16s4.py`、`s8s4k.py` 实现各自的量化、打包和重载；`kernel.py` 提供浮点矩阵乘法与 S8S4K 算术模拟内核。 |
| `calibration/` | `calib.py` 加载样本并提供平滑、伪量化和逐层传播；`act_scale.py` 选择 S16 激活倍率；`x_scale_rules.py` 约束倍率格点并校验共享输入。 |
| `model/` | `model_weights.py` 加载本地 HF 模型并计算来源指纹；`quantized_weights.py` 读写 S16S4 权重目录并校验产物。 |

## S16S4 离线量化

量化权重目录（weight-dir）供 `eval --quant-weights` 重载。此流程不生成 ONNX 或 `.msl` 模型。

```bash
# 1) 从校准数据逐层选择 x_scale、计算 Gram 并量化。关闭平滑不影响标定流程。
python -m quant.cli quantize \
  --model ./Qwen3-0.6B \
  --quant-type s16s4 \
  --quant-algo gptq --no-smooth-quant \
  --calib-tokens ./calib-tokens/calibration_128.npy \
  --output ./qwen3-s16s4-weights

# 也可用命名数据集。RTN 仍需标定激活，但不计算 Gram。
python -m quant.cli quantize \
  --model ./Qwen3-0.6B \
  --quant-type s16s4 \
  --quant-algo rtn \
  --calib-dataset wikitext2 --dataset-dir "$WT2" \
  --output ./qwen3-s16s4-rtn-weights

# 2) 使用相同的 HF 原始模型加载量化权重，在独立测试集上评估 PPL。
python -m quant.cli eval --model ./Qwen3-0.6B --quant-weights ./qwen3-s16s4-weights \
  --tasks ppl --ppl-dataset wikitext2 --dataset-dir "$WT2" --output ./qwen3-s16s4-ppl
```

### 参数及产物约束

| 场景 | 行为 |
|---|---|
| 默认 `--quant-algo` | **gptq** |
| 在线 GPTQ / RTN | 必须指定校准数据源；GPTQ 内部统计 Gram，RTN 仅需激活标定 |
| 所有 `x_scale`（含 `lm_head`） | 逐层标定，一个共享输入一个值；没有内置缺省值（`materialize_*` / `gptq_group128` 的 `activation_scale` 是**必填**关键字参数，漏传是 TypeError） |
| 权重目录的 `x_scale_floor` < 32 | 拒绝加载 |
| `lm_head` 的 `x_scale` | 与 decoder 使用相同的候选网格及下限 32 |
| `eval --model` 与权重目录来源指纹不一致 | 拒绝回放 |
| S16S4 权重目录版本 | 只接受 schema 2，旧版本需要重新量化 |

## x_scale 从哪里来

`MsMatmulS16S4` 把 `x_scale` 作为每个算子一个 fp16 标量输入
（`op_host/ms_matmul_s16_s4.cpp:160`、`op_kernel/ms_matmul_s16_s4_l31x_impl.cce:18,103-104`），
`w_scale` 记录 `scale_g / x_scale`、`bias` 记录 `bias / x_scale`，因此 scale 必须在拟合权重
**之前**定下来，拟合之后不能替换。

- **生效候选集合**：`{32, 64, 128, 256, 512, 1024}`。量化时在该集合上选择倍率，
  并将候选集合和下限分别写入 `manifest.x_scale_candidates`、`manifest.x_scale_floor`。
- **倍率下限**：校准与回放使用相同的 `HARD_SCALE_FLOOR = 32`。
  量化权重目录自报的 `x_scale_floor` 只能**更严**，低于硬下限的 manifest 或低于硬下限的
  实际 scale 一律拒绝。
- **关于 32 的证据边界（如实说明）**：离线 MSE 表显示 floor 越低 MSE 越小
  （4B 原型 144 组中有 4 个 `down_proj` 组想要 8/16），选 32 的理由是溢出安全而非 MSE；
  而 `safe32` 复算显示**即使 scale=32，`layers.6.mlp.down_proj` 仍出现 1 个非有限值**
  （refit 之前）。因此 32 的含义是「比 8/16 稳得多」，**不等于溢出免疫**：
  仍需检查 `bias` 和 `w_scale` 的有限性。
  64/128 的对照与 PPL 证据尚未补齐。
- **分组**：q/k/v 共享一个输入、gate/up 共享一个输入，各自一个值；o、down 各自单独
- **选择准则**：按 stride 采样激活，逐候选累计 `((x*s).round().clamp(-32768,32767)/s - x)^2`，
  每组取 argmin，平局取较大的 scale
- **`lm_head` 同样校准**：将其激活倍率写入权重目录，回放时从该目录读取。

## 量化权重目录（weight-dir）契约

```text
<weight-dir>/
  manifest.json          # schema_version=2, quant_type=s16s4, algo=gptq|rtn, group_size=128,
                         # x_scale_mode, x_scales, x_scale_groups, x_scale_candidates,
                         # x_scale_floor, act_scale_plan, lm_head_x_scale_rule,
                         # source（来源模型指纹）, tensors{}
  tensors/<key>.npz      # w, w_scale, bias, x_scale（每个投影各自的 x_scale）
```

- `key`：HF 模型的投影权重名称
- 数组布局与 `as_legacy_dict()` 一致：`w` 为 `[N, K/2] int8` NZ 打包
- 材料化入口吃 **`weight_kn`，形状 `[K, N]`**
- `manifest.x_scales`：每个投影一个值，必须与 tensor 内的 `x_scale` 完全一致
- `manifest.x_scale_groups`：共享输入分组，组内必须同值
- `manifest.x_scale_candidates` / `x_scale_floor`：生成时的**生效**候选集合与下限（32）。
  加载时会独立检查下限，不能通过修改清单降低它。
- `manifest.act_scale_plan`：量化过程中生成的内部标定元数据，记录标定方法、采样步幅、样本数和校准 token 指纹，不是命令行输入
- `manifest.lm_head_x_scale_rule`：`calibrated`，即 lm_head 的 scale 来自校准
- `manifest.source`：本地 HF 来源模型指纹，回放时对 `--model` 重算后比对，不一致即报错
- `manifest.schema_version` 为 `2`；旧版本需要重新生成权重目录

## 功能范围

- 量化算法：`gptq`（默认，静态顺序 GPTQ）与 `rtn`
- 激活校准：由 `quantize` 内部逐层完成；`calibration/act_scale.py` 的选择逻辑是纯 NumPy，不依赖 torch
- 产物：量化权重目录，由 `eval --quant-weights` 加载

## 开发

在 `mindspore-lite/lite_llm` 目录下执行：

```bash
# 量化用例与其它 Python UT 一起放在 tests/py 下（tests/run_llm_ut.sh 一并执行）
python -m pytest tests/py/quant -q
```
