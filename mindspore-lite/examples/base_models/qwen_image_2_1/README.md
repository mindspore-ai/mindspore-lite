# Qwen-Image-2.1 文生图：2p（单卡双芯）ONNX 导出 → MindIR → MindSpore Lite 推理

本目录把 [Qwen/Qwen-Image-2.1](https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1) 的 **文生图（T2I）** 链路拆成三个模块，全部导出为 **TP=2（单卡双芯，HCCL AllReduce）** 的 ONNX，经 MindSpore Lite Converter（`--optimize=none`）转成 MindIR，并在 **Atlas 300I Duo** 上端到端出图。

| 模块 | 结构 | 并行方式 | 图 dtype | 运行时精度 |
| --- | --- | --- | --- | --- |
| 文本塔 | Qwen3-VL-8B 语言塔（36 层，hidden 4096，GQA 32/8） | TP=2（q/k/v 列并行、o_proj 行并行、MLP 列/行并行） | fp16 | `allow_mix_precision` |
| DiT | QwenImage21Transformer2DModel（32 层，32 头 ×128，in 64） | TP=2（同上，每 block 2 次 AllReduce） | fp32 | `allow_mix_precision` |
| VAE | AutoencoderKLQwenImage21 解码器（z_dim 64，16× 空间） | 1p（不切分；2p 链路中双芯各持一份） | fp32 | `force_fp16` |

默认链路**不依赖自定义算子**：注意力、RMSNorm/LayerNorm、RoPE、VAE 全部展开为 ONNX 标准算子，只有 TP 的 AllReduce 使用 `Custom(type=AllReduce)`；开启 `--pfa` / `--fused-resln` 可再启用两个自研融合算子（需先安装 vendor，见 §5 第 3 条），DiT 单步 1.73 s。

---

## 1. 环境

| 项 | 版本 |
| --- | --- |
| CANN | 9.0.1 |
| MindSpore Lite | 2.12.0（Python 包 `mindspore_lite`） |
| PyTorch / torch_npu | 2.9.0 / 2.9.0 |
| Diffusers | **0.43.0**（Qwen-Image-2.1 类从 0.43 提供） |
| Transformers | 5.14.1 |
| ONNX / onnxruntime / onnxsim | 1.22 / 1.24 / 0.7.3 |
| 硬件 | Atlas 300I Duo（单卡双芯，每芯 44 GB） |

隔离安装 diffusers 时**必须追加** `PYTHONPATH`（CANN 的 `tbe` 依赖它），不要覆盖：

```bash
mkdir -p /path/to/qimg21_pylibs
python -m pip install --target /path/to/qimg21_pylibs "diffusers==0.43.0" "huggingface_hub==1.33.0"
export PYTHONPATH=/path/to/qimg21_pylibs:$PYTHONPATH
```

推理阶段只需要 `mindspore_lite` + `numpy` + `Pillow` + `transformers` tokenizer。

### 权重

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen-Image-2.1", local_dir="./Qwen-Image-2.1")
```

目录至少包含 `processor/`、`scheduler/`、`text_encoder/`、`transformer/`、`vae/`，总大小约 33 GB。

---

## 2. 目录结构

```text
qwen_image_2_1/
├── export_qwen_image_2_1_onnx.py   # 导出/转换脚本（三个模块、2p 分片）
├── infer_qwen_image_2_1_mslite.py  # 推理脚本（2p 全链路出图，可分阶段运行）
├── configs/
│   ├── op_fp32.json                # allow_mix_precision 的 FP32 算子黑名单（参考副本）
│   └── vae_runtime.config          # VAE 的 GE 运行配置（force_fp16）
├── qwen_image_2_1_mindir_tp2/      # 产物：MindIR + 变量 + 运行配置（由 §3.2 生成）
├── README.md
└── Qwen-Image-2.1/                 # 权重（下载后约 33 GB）
```

`configs/` 只预置上面两份：`op_fp32.json` 是参考副本（推理脚本会在 `--work-dir/cfg/` 下再生成一份）；`vae_runtime.config` 是 VAE 必需的 `force_fp16` 运行配置，缺失会出图发白。

文本塔与 DiT 的 `.config` 不预置：它们由 `--stage convert` 按导出时的定长生成到 `<mindir-dir>/configs/`（文本塔 512、DiT 128），预置在示例目录会与导出参数不一致。T2I 只用 VAE 解码器，没有编码器侧配置，因此 VAE 只有一份运行配置。

`qwen_image_2_1_mindir_tp2/` 的布局（即 §3.2 的产物，推理时 `--mindir-dir` 指向它）：

```text
qwen_image_2_1_mindir_tp2/
├── qwen_image_2_1_text_encoder_rank{0,1}_graph.mindir (+ _variables/)
├── qwen_image_2_1_transformer_rank{0,1}_graph.mindir  (+ _variables/)
├── qwen_image_2_1_vae_decoder.mindir
├── export_meta.json                # 形状/dtype/PFA 档位/文本定长，推理侧据此自动跟随
└── configs/                        # op_fp32.json、text_encoder.config、transformer.config、
                                    # transformer_runtime.config、vae_runtime.config
```

运行期生成：`qwen_image_2_1_onnx_tp2/`（含 `rank0/`、`rank1/`）、`tp2_work*/`（GE 缓存与配置）、`*.log` / `*.png` / `*.npy`。

---

## 3. 快速开始

以下命令都在本目录（`mindspore-lite/examples/base_models/qwen_image_2_1`）下执行，参数中的路径均为相对路径。

### 3.1 导出 ONNX（2p）

```bash
export PYTHONPATH=/path/to/qimg21_pylibs:$PYTHONPATH

# 文本塔（fp16，2p；必须保持 512，见 §5 第 6 条）
python export_qwen_image_2_1_onnx.py --stage export --parts text_encoder \
  --tp 2 --dtype float16 --no-simplify --text-seq-len 512 \
  --model-dir ./Qwen-Image-2.1 --output-dir ./qwen_image_2_1_onnx_tp2
# DiT（fp32，2p；PFA ip4 + 文本定长 128 + 融合残差，需先装 vendor，见 §5 第 3 条）
python export_qwen_image_2_1_onnx.py --stage export --parts transformer \
  --tp 2 --dtype float32 --no-simplify --pfa --pfa-precise 4 --fused-resln \
  --text-seq-len 128 \
  --model-dir ./Qwen-Image-2.1 --output-dir ./qwen_image_2_1_onnx_tp2
# VAE（1p；--text-seq-len 只影响写进 export_meta.json 的 shape，需与 DiT 一致）
python export_qwen_image_2_1_onnx.py --stage export --parts vae \
  --text-seq-len 128 \
  --model-dir ./Qwen-Image-2.1 --output-dir ./qwen_image_2_1_onnx_tp2
```

导出参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--stage` | `all` | `export` 只导出 ONNX，`convert` 只转 MindIR，`all` 全做 |
| `--model-dir` | 必填 | 本地 Qwen-Image-2.1 权重目录 |
| `--output-dir` | `./qwen_image_2_1_onnx` | ONNX 输出目录（`export` 阶段） |
| `--mindir-dir` | `./qwen_image_2_1_mindir` | MindIR 输出目录（`convert` 阶段） |
| `--parts` | `text_encoder,transformer,vae` | 逗号分隔的模块子集 |
| `--height` / `--width` | `1024` | 固定出图分辨率，需为 32 的倍数；改形状要重新导出 |
| `--text-seq-len` | `512` | 固定文本定长；文本塔用 512、DiT 用 128 |
| `--tp` | `1` | TP 并行度；>1 时每 rank 一份图（`_rank0`/`_rank1`），中间插入 AllReduce |
| `--pfa` | 关 | 用 `Custom(InnerPromptFlashAttention)` 替换分解 attention，需装 vendor |
| `--pfa-precise` | `1` | `inner_precise`：`1` 高性能档、`4` 近似 softmax（本示例用 4）、`0` 高精度档（未实测） |
| `--fused-resln` | 关 | 把门控残差 + LayerNorm + 调制融合为 `Custom(FusedModulatedResidualLayerNorm)`，需装 vendor |
| `--fused-qk-rope` | 关 | q/k RMSNorm + RoPE + BSH→BNSD 融合；精度无损但图内慢 30–55 ms/步，不推荐 |
| `--dtype` | `float32` | 导出图权重 dtype：`float32` / `float16` |
| `--optimize` | `ascend_oriented` | 转换模式；8B/7B 大图用 `none`（GE 在线编译） |
| `--config-dir` | `<mindir-dir>/configs` | 转换与运行配置输出目录 |
| `--no-simplify` | 关 | 跳过 onnxsim 常量折叠（大图内存不足时使用） |

产物布局（**每个 rank 独立子目录**，原因见 §5 第 9 条）：

```text
qwen_image_2_1_onnx_tp2/
├── rank0/qwen_image_2_1_text_encoder_rank0.onnx   (+ 外部权重文件)
├── rank1/qwen_image_2_1_text_encoder_rank1.onnx
├── rank0/qwen_image_2_1_transformer_rank0.onnx
├── rank1/qwen_image_2_1_transformer_rank1.onnx
├── qwen_image_2_1_vae_decoder.onnx
└── export_meta.json
```

### 3.2 ONNX → MindIR（GE 在线，`--optimize=none`）

```bash
# 文本塔（定长 512，与 §3.1 的导出参数保持一致）
python export_qwen_image_2_1_onnx.py --stage convert --tp 2 --optimize none \
  --parts text_encoder --text-seq-len 512 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp2 \
  --mindir-dir ./qwen_image_2_1_mindir_tp2
# DiT（定长 128）+ VAE
python export_qwen_image_2_1_onnx.py --stage convert --tp 2 --optimize none \
  --parts transformer,vae --text-seq-len 128 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp2 \
  --mindir-dir ./qwen_image_2_1_mindir_tp2
```

分两条而不是一条，是因为 `--text-seq-len` 同时决定写进 `configs/*.config` 的 `input_shape`，而文本塔是 512、DiT 是 128，一条命令只能给一个值。

转换阶段的 stdout 节选（第二条命令）：

```text
[convert] transformer: optimize=none, config=transformer.config
[convert] vae: optimize=none, config=vae.config
[convert] done -> .../qwen_image_2_1_mindir_tp2
[convert] runtime configs -> .../qwen_image_2_1_mindir_tp2/configs
```

产物：`*_rank{0,1}_graph.mindir` + `*_variables/`、`vae_decoder.mindir`，以及 `<mindir-dir>/configs/`（`op_fp32.json`、`text_encoder.config`、`transformer.config`、`transformer_runtime.config`、`vae_runtime.config`）。

### 3.3 2p 推理出图

```bash
python infer_qwen_image_2_1_mslite.py --stage all \
  --mindir-dir ./qwen_image_2_1_mindir_tp2 --model-dir ./Qwen-Image-2.1 \
  --device-ids 0,1 \
  --vae-config ./configs/vae_runtime.config \
  --num-inference-steps 10 --seed 42 \
  --prompt 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement' \
  --output ./qwen_image_2_1_tp2.png --work-dir ./tp2_work
```

推理参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--mindir-dir` | 必填 | MindIR 目录（含 per-rank 文件） |
| `--model-dir` | 必填 | 本地权重目录（tokenizer / VAE 统计量） |
| `--prompt` | 示例提示词 | 出图 prompt |
| `--output` | `./qwen_image_2_1_output.png` | 输出 PNG |
| `--device-ids` | `0,1` | 两个芯片号，一个 rank 占一芯 |
| `--stage` | `all` | `all` 全链路，`text` 只跑文本塔，`dit` 只跑 DiT + VAE |
| `--text-precision` | `allow_mix_precision` | 文本塔 GE 精度；`force_fp32` 会明显降低 embedding 质量 |
| `--dit-precision` | `allow_mix_precision` | DiT GE 精度 |
| `--hccl-port-range` | `21500-21600` | 传给 worker 的 HCCL 端口范围 |
| `--work-dir` | `./tp2_work` | GE 缓存与 per-rank 配置，二次运行复用 |
| `--vae-config` | `<mindir-dir>/configs/vae_runtime.config` | VAE 的 GE 运行配置 |
| `--timeout` | `7200` | 等待各 rank worker 的秒数 |
| `--num-inference-steps` | `10` | 去噪步数 |
| `--seed` | `42` | 随机种子 |
| `--text-embeds-npy` | 无 | 复用文本 embedding，跳过文本塔 |
| `--save-embeds` | 无 | 保存文本塔 embedding，供 `--stage dit` 复用 |

一次运行的 stdout 节选：

```text
[text] rank0 vs rank1 cosine: 1.00000000
[dit] text tokens 128, steps 10, pfa_precise=4
[dit] rank0 vs rank1 first-step cosine: 1.00000000
[dit] per-step min 1732.7 ms, median 1763.3 ms
[vae] saved ./qwen_image_2_1_tp2.png
```

### 3.4 单模块测速（可选）

```bash
# 文本塔（保存 embedding 供 DiT 复用）
python infer_qwen_image_2_1_mslite.py --stage text \
  --mindir-dir ./qwen_image_2_1_mindir_tp2 --model-dir ./Qwen-Image-2.1 \
  --device-ids 0,1 --text-precision allow_mix_precision \
  --save-embeds ./text_embeds.npy

# DiT + VAE（复用 embedding，跑 3 步）
python infer_qwen_image_2_1_mslite.py --stage dit \
  --mindir-dir ./qwen_image_2_1_mindir_tp2 --model-dir ./Qwen-Image-2.1 \
  --device-ids 0,1 --text-embeds-npy ./text_embeds.npy \
  --vae-config ./configs/vae_runtime.config --num-inference-steps 3
```

---

## 4. 性能

Atlas 300I Duo 单卡双芯，CANN 9.0.1，MindSpore Lite 2.12.0；1024×1024（4096 图 token），10 步 FlowMatch Euler，seed 42；不含图构建与首推编译（首次运行见 §5 第 1 条）。

| 模块 | 分辨率 | 性能 |
| --- | --- | ---: |
| 文本塔 Qwen3-VL-8B（2p，fp16） | — | 0.17 s |
| DiT 7B（2p，fp32 图 + 混精） | 1024×1024 | 1.73 s/步（min / median 1732.7 / 1763.3 ms） |
| VAE 解码器（1p，`force_fp16`） | 1024×1024 | 1.3–1.6 s |
| 端到端（文本塔 + 10 步 DiT + VAE） | 1024×1024 | ≈25 s |

精度：两个 rank 逐位一致；DiT 与 torchNPU 单步 cosine 0.99993（image 行 0.99997），VAE cosine 0.99999，端到端 10 步出图 PSNR 42.41 dB。

---

## 5. 常见问题

1. **首次运行很慢**：第一次 `predict` 还要做设备侧 kernel JIT、HCCL 建链和外部权重装载，耗时是稳态的数十倍（分钟级）；复用同一个 `--work-dir` 之后即为 §4 的口径。
2. **换了图或换了算子 vendor，结果不对/仍然很慢**：必须使用**全新的** `--work-dir`。GE 会复用 `ge_cache_*` 里的旧 `.om`，可能命中另一档内核，甚至与当前图不一致；`model_build_cache_*` 同理。
3. **`--pfa` / `--fused-resln` 报找不到 Custom 算子**：这两个开关依赖自研 vendor。先 `bash tools/custom_kernels/ascend_ops/build_all_ops.sh <out_dir>` 构建，再 `bash tools/custom_kernels/ascend_ops/install.sh` 安装（或把 `ASCEND_CUSTOM_OPP_PATH` 指到 `<out_dir>/<soc>/mslite_custom_ops`）；不装时去掉开关，走纯 ONNX 标准算子的分解图。
4. **启动报 `EI0020 Bind_IP_Port`**：每芯 HCCL 固定端口 16666，同芯片已有任务时必失败，`HCCL_*_SOCKET_PORT_RANGE` 在本 CANN 上不生效。换一对空闲芯片，或 `pkill -f infer_qwen_image_2_1_mslite` 清掉被 kill 任务残留的 `multiprocessing` 子进程。
5. **`export_meta.json` 的文本定长被覆盖**：该文件由每次 export 合并写入，`shape.text_seq_len` 取**最后一次**调用的值；VAE 若用默认 512 会把它覆盖回 512，推理时 DiT 载荷就会超图。§3.1 的三条命令请按顺序、按给定参数执行。
6. **文本塔为什么必须保持 512**：该定长同时决定 tokenizer 长度与图输入长度。把文本塔也按 128 重导出会让真实 token 的 embedding 退化（cos 约 0.94），出图明显发糊；DiT 侧用 128 不受影响，推理脚本按 `export_meta.json` 分别取两者的长度。
7. **VAE 为什么不做 TP**：通道切分需要逐层 AllGather（1024² 单层约 300 MB），不划算；VAE 保持 1p 整图，2p 链路中两芯各持一份、各执行一次，rank0 写图。
8. **为什么转换要用 `--optimize=none`**：`ascend_oriented` 转 8B/7B 图时内存峰值与 ModelDef 会超限，`none` 把图交给 GE 在线编译。该模式可能额外产出 `air_weight/`（外部权重的散文件形式，与 `_variables/data_0` 重复，可删）。
9. **2p 结果整体偏差但两个 rank 逐位一致**：多半是两个 rank 写进了同一目录，PyTorch 导出器的外部权重文件同名覆盖，rank1 用了 rank0 的半权重。必须按 `output_dir/rank{r}/` 隔离（脚本已按此处理）。
10. **文本图输出 dtype 报错（`Output datatype error`）**：文本塔图必须显式输出 float32（脚本已处理）；混精黑名单会把 norm 的 RealDiv 提升为 fp32，图输出声明 fp16 就会不一致。
11. **共享机内存 85% 看门狗**：DiT fp32 导出峰值约 45 GB，启动前用 `free -g` 确认可用内存 ≥ 90 GB。
12. **为什么没有 bf16**：300iduo 不支持 bf16，本目录所有图均为 fp16/fp32（`--dtype` 只提供这两个选项）。

---

## 6. 参考

- Qwen-Image-2.1：<https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1>
- MindSpore Lite 文档：<https://www.mindspore.cn/lite>

---

## 7. 许可证

- 本目录脚本与 MindSpore Lite 仓库一致：[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。
- 模型权重与上游模型遵循 [Qwen Research License](https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1)。
