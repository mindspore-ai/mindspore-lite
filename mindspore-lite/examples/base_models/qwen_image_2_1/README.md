# Qwen-Image-2.1 文生图 MindSpore Lite 推理优化教程

本教程以 [Qwen/Qwen-Image-2.1](https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1) 的文生图（T2I）为对象，给出从 PyTorch 权重导出 ONNX、转换为 MindIR 到在 **Atlas 300I Duo** 上完成端到端推理的完整流程，同时支持 **2p（单卡双芯）** 与 **4p（双卡四芯）** 两种并行配置；同一套代码通过 `--tp 2` / `--tp 4` 切换，2p 与 4p 使用相同的默认融合算子路径。

- **2p**：使用 2 个芯片（推荐同一张卡上相邻的两个芯片，例如 `0,1` 或 `4,5`），文本塔 TP=2、DiT TP=2，VAE 四象限图由 2 个 rank 各顺序解码 2 个象限。
- **4p**：使用 4 个芯片（推荐同卡相邻顺序，例如 `0,1,2,3`），文本塔 TP=4、DiT TP=4，VAE 四象限图由 4 个 rank 各并行解码 1 个象限。
- 所有融合算子默认开启，无需额外开关；导出脚本会在 `export_meta.json` 中记录 `fused_ops` 清单。

| 模块 | 结构 | 2p 并行方式 | 4p 并行方式 | 图权重 dtype | 运行时精度 | 使用的手写融合算子 |
| --- | --- | --- | --- | --- | --- | --- |
| 文本塔 | Qwen3-VL-8B 语言塔（36 层，hidden 4096，GQA 32/8） | TP=2（每 rank 一芯） | TP=4（每 rank 一芯） | fp16 | `allow_mix_precision` + FP32 黑名单 | 无手写融合算子（CANN 内置算子 + Custom AllReduce） |
| DiT | QwenImage21Transformer2DModel（32 层，32 头 ×128，in 64） | TP=2（每 rank 一芯） | TP=4（每 rank 一芯） | fp32 权重，融合算子内部 fp16 | `allow_mix_precision` + FP32 黑名单 | InnerPromptFlashAttention、FusedModulatedResidualLayerNormNz、FusedQkProjNormRopeNdSplit、InnerBatchMatMul、InnerBatchMatMulSwiGLU |
| VAE 解码器 | AutoencoderKLQwenImage21 解码器（z_dim 64，16× 空间） | 4 个 2×2 象限图，每 rank 顺序解码 2 个象限 | 4 个 2×2 象限图，每 rank 并行解码 1 个象限 | fp32 权重 | `force_fp16` | FusedRmsNormSilu、FusedDuplicateUpsample（mode 0/1/2） |

默认推理链路的流水线固定为：文本塔对 chat 模板 prompt 编码得到 hidden states → DiT 执行 `--num-inference-steps` 步 FlowMatch Euler 去噪，每层通过 HCCL AllReduce 同步 TP 分片 → VAE 四个象限图解码（象限结果经 16 MiB 共享内存汇总到 rank0，由 rank0 写出最终 PNG）。推理阶段不依赖 PyTorch 与 Diffusers。

---

## 1. 环境依赖

| 项 | 版本 / 说明 |
| --- | --- |
| 硬件 | Atlas 300I Duo（单卡双芯，每芯 44 GB） |
| CANN | 9.0.1 |
| MindSpore Lite | 2.12.0（Python 包 `mindspore_lite`） |
| Python | 3.11（conda） |
| PyTorch / torch_npu | 2.9.0 / 2.9.0 |
| Diffusers | 0.43.0（Qwen-Image-2.1 类由该版本提供） |
| Transformers | 5.14.1 |
| ONNX / onnxruntime / onnxsim | 1.22 / 1.24 / 0.7.3 |
| NumPy / Pillow | 随 Python 环境安装，用于推理后的图像与 numpy 读写 |

导出与转换阶段需要 `torch`、`diffusers`、`transformers`、`onnx`、`mindspore_lite`；推理阶段只需要 `mindspore_lite`、`numpy`、`Pillow` 和 `transformers` 的 tokenizer。

隔离安装 Diffusers 时必须**追加** `PYTHONPATH`（CANN 的 `tbe` 依赖该路径），不要覆盖已有 `PYTHONPATH`：

```bash
mkdir -p /path/to/qimg21_pylibs
python -m pip install --target /path/to/qimg21_pylibs "diffusers==0.43.0" "huggingface_hub==1.33.0"
export PYTHONPATH=/path/to/qimg21_pylibs:$PYTHONPATH
```

### 1.1 权重下载

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen-Image-2.1", local_dir="./Qwen-Image-2.1")
```

权重目录至少包含 `processor/`、`scheduler/`、`text_encoder/`、`transformer/`、`vae/`，总大小约 33 GB。

### 1.2 MindSpore Lite 与 CANN 环境

先按 MindSpore Lite 源码编译流程构建并安装与 CANN 9.0.1 匹配的 `mindspore_lite` Python 包（本示例在 MindSpore Lite 2.12.0 上验证），然后在一个 shell 中加载 CANN 与 MindSpore Lite 环境，并加载自定义算子 vendor 环境。下面以占位路径说明每个变量的含义：

```bash
export ASCEND_HOME_PATH=/path/to/cann-9.0.1
source "${ASCEND_HOME_PATH}/set_env.sh"

# MindSpore Lite 构建产物（按实际安装位置替换）
export MSLITE_HOME_PATH=/path/to/mindspore-lite/build/package/mindspore_lite
export LD_LIBRARY_PATH="${MSLITE_HOME_PATH}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/path/to/qimg21_pylibs:${PYTHONPATH:-}"

# 自定义算子 vendor（构建/安装方法见第 3 节）
export VEN=/path/to/vendor_build/<soc>/mslite_custom_ops
export ASCEND_CUSTOM_OPP_PATH="${VEN}"
export MSLITE_OP_TILING="${VEN}/op_impl/ai_core/tbe/op_tiling"
export LD_LIBRARY_PATH="${VEN}/op_api/lib:${MSLITE_OP_TILING}/lib/linux/aarch64:${MSLITE_OP_TILING}:${LD_LIBRARY_PATH}"

# 大图转换时限制并行 TBE 编译线程，降低内存峰值
export TE_PARALLEL_COMPILER=8
```

说明：`ASCEND_CUSTOM_OPP_PATH` 让 converter 的 TBE custom op store 能找到自定义算子，`LD_LIBRARY_PATH` 中的 `op_api/lib` 供推理阶段加载 aclnn 算子库，`MSLITE_OP_TILING` 及其子目录供算子 tiling 库加载；三者必须指向同一个 vendor 目录。

---

## 2. 目录结构与产物

```text
qwen_image_2_1/
├── export_qwen_image_2_1_onnx.py   # ONNX 导出（含 VAE 2×2 象限导出）+ MindIR 转换（--tp 2/4）
├── infer_qwen_image_2_1_mslite.py  # 2p/4p 全链路推理（文本塔 + DiT + VAE 象限解码）
├── configs/
│   ├── op_fp32.json                # allow_mix_precision 的 FP32 算子黑名单参考副本
│   └── vae_runtime.config          # VAE 的 GE 运行时配置参考副本（force_fp16）
├── README.md
└── Qwen-Image-2.1/                 # 模型权重（下载后约 33 GB）
```

`configs/` 中的两个文件是参考副本，内容与转换阶段自动生成的同名文件一致；推理时默认读取 `<mindir-dir>/configs/vae_runtime.config`，也可以显式传入 `--vae-config`。

导出/转换产物布局（`--tp 2` 时 `world=2`，`--tp 4` 时 `world=4`；文本塔与 DiT 均为每 rank 一份图，VAE 固定为 4 个象限图）：

```text
qwen_image_2_1_onnx/
├── rank0/qwen_image_2_1_text_encoder_rank0.onnx          (+ .onnx.data 外部权重)
├── rank1/qwen_image_2_1_text_encoder_rank1.onnx          (+ .onnx.data)
├── ...（4p 时 rank2、rank3 同理）
├── rank0/qwen_image_2_1_transformer_rank0.onnx           (+ .onnx.data)
├── rank1/qwen_image_2_1_transformer_rank1.onnx           (+ .onnx.data)
├── ...（4p 时 rank2、rank3 同理）
├── vae_combined2d_r0.onnx ... vae_combined2d_r3.onnx     (+ .onnx.data)
└── export_meta.json

qwen_image_2_1_mindir/
├── qwen_image_2_1_text_encoder_rank{0..world-1}_graph.mindir (+ _variables/)
├── qwen_image_2_1_transformer_rank{0..world-1}_graph.mindir  (+ _variables/)
├── vae_combined2d_r0.mindir ... vae_combined2d_r3.mindir     (+ _variables/)
├── export_meta.json
└── configs/
    ├── op_fp32.json
    ├── text_encoder.config
    ├── transformer.config
    ├── vae.config
    ├── transformer_runtime.config
    └── vae_runtime.config
```

运行期还会生成 `--work-dir`（GE 缓存 `ge_cache_*`、per-rank 配置与运行目录），以及输出 PNG、可选 `--vae-save-npy` 的 fp32 数组。ONNX 与 MindIR 目录各约 30 GB（4p，每 rank 变量约 8 GB），验证完 MindIR 后可删除 ONNX 目录以节省磁盘。

---

## 3. 默认融合算子与 vendor 构建

### 3.1 默认启用的融合算子

以下 7 个自研融合算子在 2p 与 4p 导出中**默认全部启用**，不需要任何开关；2p 与 4p 使用同一套算子，DiT 与 VAE 每图节点数相同（仅 rank 数与张量切分不同），文本塔因 TP 分片不同每 rank 分别为 8020（2p）/ 8019（4p）个 ONNX 节点（Custom AllReduce 均为 72 个）。Text 模块除 TP 所需的 `Custom(AllReduce)` 外无手写融合算子。

| 模块 | 融合算子 | 每图数量（2p / 4p 每个 rank 相同） | 作用 |
| --- | --- | ---: | --- |
| DiT | `InnerPromptFlashAttention` | 64 | 注意力 QKᵀ + mask + softmax + V 融合；32 个 text 分支使用 `inner_precise=1`（短序列高性能档），32 个 image 分支使用 `inner_precise=4`（近似 softmax 档） |
| DiT | `FusedModulatedResidualLayerNormNz` | 63 | 门控调制残差 + LayerNorm 融合，输出 FRACTAL_NZ 排布供下游 NZ GEMM 直接消费，去掉 63 处 ND→NZ TransData；`x2_scale=1/16` 将 MLP AllReduce 的预缩放折叠进算子内部 |
| DiT | `FusedQkProjNormRopeNdSplit` | 32 | Q/K 投影 GEMM + 每头 RMSNorm + RoPE 融合，并按 `text_len` 拆出 text/image 分支 q 与 text 分支 k，去掉逐层 StridedSlice |
| DiT | `InnerBatchMatMul` | 64 | NZ 输入、ND 输出的批量 GEMM，用于 32 次 attention `to_out` 投影与 32 次 MLP 输出投影 |
| DiT | `InnerBatchMatMulSwiGLU` | 32 | MLP `gate_up` GEMM + SwiGLU 融合（输出 NZ），并在 `out_scale` 中折叠 1/16 缩放 |
| VAE | `FusedRmsNormSilu` | 12 / 象限图 | 解码器归一化 + SiLU 融合（NC1HWC0 布局，gamma 折叠到 fp16） |
| VAE | `FusedDuplicateUpsample` | 8 / 象限图（mode 0/1/2 = 6/1/1） | 统一 2× 最近邻上采样/通道折叠融合（带可选源裁剪窗口）：mode 0 为 2×2 空间上采样，mode 1 为奇数通道选择 `1::2` + 2×2 空间上采样，mode 2 为通道对行交错 + 宽度方向 2× 上采样 |
| Text | 无手写融合算子 | 0 | 使用 CANN 内置算子与 TP 所需的 `Custom(AllReduce)`（每 rank 72 个） |

除上表外，DiT 每个 rank 图还包含 TP 所需的 `Custom(AllReduce)`（64 个/rank）、内置 `BatchMatMul`（V 投影）、内置 `LayerNorm`（1 个）和 GE 自动图优化产物；VAE 每个象限图共 20 个 Custom 节点（`FusedRmsNormSilu` 12 + `FusedDuplicateUpsample` 8，其中 mode 0/1/2 = 6/1/1）。

融合算子针对 Atlas 300I Duo 实现，源码位于仓库 `tools/custom_kernels/ascend_ops/src/ascend_300iduo/`（各算子目录），导出脚本通过 `torch.autograd.Function` 的 symbolic 方式写入 ONNX 的 `Custom` 节点，转换阶段由 converter 匹配到 vendor 中的 aclnn 算子。

### 3.2 构建与使用 vendor

在仓库根目录执行：

```bash
# 构建当前主机 SoC（300I Duo -> <soc>）的全部自定义算子
bash tools/custom_kernels/ascend_ops/build_all_ops.sh /path/to/vendor_build

# 产物：/path/to/vendor_build/<soc>/mslite_custom_ops/
# 按第 1.2 节将 VEN 指向该目录并设置 ASCEND_CUSTOM_OPP_PATH / MSLITE_OP_TILING / LD_LIBRARY_PATH
```

也可以使用 `tools/custom_kernels/ascend_ops/install.sh` 将 vendor 安装到指定目录并生成 `bin/set_env.bash`（该脚本从仓库 `tools/custom_kernels/ascend_ops/<soc>/mslite_custom_ops` 拷贝，若使用自定义构建目录，直接将环境变量指向构建产物即可）：

```bash
bash tools/custom_kernels/ascend_ops/install.sh --install-path /path/to/mslite_ops
# 安装结果为 /path/to/mslite_ops/mslite_custom_ops/
source /path/to/mslite_ops/mslite_custom_ops/bin/set_env.bash
# 注意：set_env.bash 只设置 ASCEND_CUSTOM_OPP_PATH 与 LD_LIBRARY_PATH，仍需按 1.2 节补上 MSLITE_OP_TILING 及其 lib 路径
```

更新算子源码后必须清理旧编译缓存（详见第 7 节 FAQ 第 5 条）。

---

## 4. 模型导出（ONNX）

在本目录（`mindspore-lite/examples/base_models/qwen_image_2_1`）执行；所有路径可替换为绝对路径。下面先给出 2p 与 4p 的一键全流程（`--stage all` 同时完成 ONNX 导出与 MindIR 转换），也可以分两个阶段执行。

### 4.1 2p 导出与转换

```bash
# 2p：export + convert 一条命令
python export_qwen_image_2_1_onnx.py --stage all --tp 2 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp2 \
  --mindir-dir ./qwen_image_2_1_mindir_tp2
```

### 4.2 4p 导出与转换

```bash
# 4p：仅 --tp 从 2 改为 4，使用独立的输出目录
python export_qwen_image_2_1_onnx.py --stage all --tp 4 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp4 \
  --mindir-dir ./qwen_image_2_1_mindir_tp4
```

### 4.3 导出脚本参数列表

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--stage` | `all` | 执行阶段：`export` 仅导出 ONNX，`convert` 仅将 ONNX 转为 MindIR，`all` 依次执行两者 |
| `--model-dir` | 必填 | 本地 Qwen-Image-2.1 权重目录（含 `processor/`、`text_encoder/`、`transformer/`、`vae/`） |
| `--output-dir` | `./qwen_image_2_1_onnx` | ONNX 与 `export_meta.json` 输出目录（`export` 阶段读取/写入） |
| `--mindir-dir` | `./qwen_image_2_1_mindir` | MindIR 与 `export_meta.json` 输出目录（`convert` 阶段读取） |
| `--parts` | `text_encoder,transformer,vae` | 逗号分隔的模块子集；默认三个模块全部处理 |
| `--height` | `1024` | 固定出图高度，当前仅支持 1024 |
| `--width` | `1024` | 固定出图宽度，当前仅支持 1024 |
| `--text-seq-len` | `32` | DiT 文本前缀的定长（必须为 32 的倍数）；默认对应本教程 31 个有效 prompt token |
| `--text-encoder-seq-len` | `64` | 文本塔图输入序列长度（必须为 32 的倍数）；使用左 padding，默认能容纳本教程的 45 个模板+prompt token |
| `--tp` | `4` | 张量并行 world size：`2`（2p，文本塔/DiT 各 2 rank）或 `4`（4p，各 4 rank）；VAE 固定导出 4 个象限图 |
| `--config-dir` | `<mindir-dir>/configs` | 转换阶段生成的 ACL/运行时配置输出目录 |

说明：导出脚本按 `--parts` 分别生成 ONNX；VAE 导出 4 个重叠 512×512 象限图（带 12 latent-pixel halo），四个象限共用同一套解码器权重，每个象限输入均为 `latents: [1,64,1,64,64]`。`export_meta.json` 会记录 `tp`、形状、`fused_ops` 清单、文本塔 `seq_len`、各模块 `tp`、`drop_idx` 与 prompt 模板；转换与推理脚本都从该文件读取配置，请保持 ONNX 与 MindIR 目录下的 `export_meta.json` 与对应 `--tp` 一致。

---

## 5. 模型转换（MindIR）

若第 4 节使用 `--stage all` 已完成转换，可跳过本节；若已导出 ONNX 需单独转换，使用相同脚本的 `--stage convert`（`--tp` 与导出保持一致）：

```bash
# 2p 转换（读取 ./qwen_image_2_1_onnx_tp2/export_meta.json）
python export_qwen_image_2_1_onnx.py --stage convert --tp 2 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp2 \
  --mindir-dir ./qwen_image_2_1_mindir_tp2

# 4p 转换（读取 ./qwen_image_2_1_onnx_tp4/export_meta.json）
python export_qwen_image_2_1_onnx.py --stage convert --tp 4 \
  --model-dir ./Qwen-Image-2.1 \
  --output-dir ./qwen_image_2_1_onnx_tp4 \
  --mindir-dir ./qwen_image_2_1_mindir_tp4
```

转换阶段使用 `mslite.Converter()` 并设置 `optimize="none"`（大图交由 GE 在线编译），按 `export_meta.json` 中各模块的 `tp` 逐个 rank 转换文本塔与 DiT，并转换 4 个 VAE 象限图；同时在 `<mindir-dir>/configs/` 生成全部配置（`op_fp32.json`、`text_encoder.config`、`transformer.config`、`vae.config`、`transformer_runtime.config`、`vae_runtime.config`），其中 `mixprecision_list_path` 写入绝对路径，因此移动 MindIR 目录后建议重新执行 `--stage convert` 或重新生成配置。

转换成功的典型日志：

```text
[convert] text_encoder: config=text_encoder.config
[convert] text_encoder: 4.xx GB in xx.x s
[convert] transformer: config=transformer.config
[convert] transformer: 8.xx GB in xx.x s
[convert] vae: config=vae.config
[convert] vae: x.xx GB in xx.x s
[convert] done -> .../qwen_image_2_1_mindir_tp2
[convert] runtime configs -> .../qwen_image_2_1_mindir_tp2/configs
```

注意：`optimize="none"` 时 GE 可能在当前目录或 MindIR 目录产出 `air_weight/`、`fusion_result.json` 等中间文件，脚本已切换工作目录到 `--mindir-dir` 以保持仓库目录干净；`air_weight/` 与 `_variables/` 内容重复，可在验证后删除。

---

## 6. 模型推理

推理脚本 `infer_qwen_image_2_1_mslite.py` 根据 `--mindir-dir/export_meta.json` 自动判断 2p/4p，并按 `--device-ids` 数量校验并行规模；每个 rank 占用一个芯片，通过 HCCL 进行文本塔与 DiT 的 AllReduce 同步。

### 6.1 2p 推理

```bash
# 2p：使用 2 个芯片（同卡相邻为宜，可按 npu-smi 结果替换）
python infer_qwen_image_2_1_mslite.py \
  --mindir-dir ./qwen_image_2_1_mindir_tp2 \
  --model-dir ./Qwen-Image-2.1 \
  --device-ids 0,1 \
  --work-dir ./tp2_work \
  --num-inference-steps 10 --seed 42 \
  --prompt 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement' \
  --output ./qwen_image_2_1_tp2.png
```

### 6.2 4p 推理

```bash
# 4p：使用 4 个芯片（按同卡相邻顺序排列，例如 0,1 同卡、2,3 同卡）
python infer_qwen_image_2_1_mslite.py \
  --mindir-dir ./qwen_image_2_1_mindir_tp4 \
  --model-dir ./Qwen-Image-2.1 \
  --device-ids 0,1,2,3 \
  --work-dir ./tp4_work \
  --num-inference-steps 10 --seed 42 \
  --prompt 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement' \
  --output ./qwen_image_2_1_tp4.png
```

### 6.3 推理脚本参数列表

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--mindir-dir` | 必填 | 转换生成的 MindIR 目录（含 per-rank 图、`_variables/`、`configs/` 与 `export_meta.json`） |
| `--model-dir` | 必填 | 本地模型权重目录（仅使用 tokenizer / processor；权重本身已离线转为 MindIR 变量） |
| `--prompt` | `A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement` | 出图 prompt（脚本自动套用 chat 模板并按 `--text-encoder-seq-len` 左 padding / 截断） |
| `--output` | `<示例目录>/qwen_image_2_1_output.png` | 输出 PNG 路径 |
| `--device-ids` | `0,1` | 芯片号逗号列表，每 rank 一芯；数量必须为 2 或 4，且与 `export_meta.json` 记录的模块 `tp` 一致（2p 给 2 个，4p 给 4 个），否则启动即报错 |
| `--hccl-port-range` | `16666` | 传给 worker 的 `HCCL_NPU_SOCKET_PORT_RANGE`；每芯 HCCL 实际固定绑定 16666，运行前需保证对应芯片上无其他 HCCL 任务占用 |
| `--work-dir` | `<示例目录>/qwen_image_2_1_work` | GE 缓存、per-rank 配置和 `cfg/op_fp32.json` 的目录；同一图重复推理可复用，换图/换 vendor 必须使用全新目录 |
| `--vae-config` | `<mindir-dir>/configs/vae_runtime.config` | VAE 的 GE 运行时配置（必须为 `force_fp16`，缺失或误改会导致出图发白）；默认自动读取转换生成的文件 |
| `--timeout` | `7200` | 等待各 rank worker 的秒数上限；首次构建/首推在共享高负载机器上可能较慢，不建议调小 |
| `--steady-warmup` | 关 | 文本塔与 VAE 在计时 `predict` 前先执行一次 warmup predict，用于获得稳态耗时；DiT 每步循环前始终会执行一次 warmup predict |
| `--vae-save-npy` | 无 | 可选保存 rank0 合并后的 fp32 图像数组 `[1,4,1,1024,1024]`，便于做数值精度对比 |
| `--num-inference-steps` | `10` | DiT FlowMatch Euler 去噪步数 |
| `--seed` | `42` | 初始 latent 随机种子 |

一次完整运行的 stdout 节选（2p 实测，稳态 r1）：

```text
[tp] text TP=2, DiT TP=2, VAE tiles per rank=2, devices=[0, 1]
[text] prompt tokens used: 45
[text] rank0: build 76271.0 ms, run 64.9 ms
[text] rank1: build 67385.2 ms, run 64.5 ms
[text] rank0 vs rank1 cosine: 1.00000000
[text] kept 31 prompt tokens
[dit] text tokens 31, steps 10, tp=2
[dit] per-step min 1544.4 ms, median 1617.6 ms
[vae] rank0 tile0 decode total 283.6 ms
[vae] rank0 decode predict total 566.4 ms
[vae] rank1 decode predict total 570.0 ms
[vae] rank0 merged (1, 4, 1, 1024, 1024)
[vae] saved /path/to/qwen_image_2_1_tp2.png
[dit] rank0 vs rank1 first-step cosine: 1.00000000
```

其他行为说明：

- **文本塔**：tokenizer 按 `<mindir-dir>/export_meta.json` 中的 `text_encoder.seq_len`（默认 64）做左 padding，图输出 hidden states 后 rank0 取有效 token 对应的行，并按 `drop_idx` 去掉模板前缀，得到可送入 DiT 的文本 embedding；本教程 prompt 为 45 个 token（含模板），去前缀后为 31 个 token，刚好适配 DiT `--text-seq-len 32`。若 prompt 更长需要增大 `--text-seq-len` 与 `--text-encoder-seq-len`（均为 32 的倍数）重新导出。
- **DiT**：每个 rank 加载对应 rank 的 MindIR，输入 latent、文本 buffer、key_valid、timestep、RoPE cos/sin；每步由 rank0 广播最新 latent 给其他 rank，10 步结束后输出最终 latent。rank0 与其余 rank 的首步输出 cosine 应为 `1.00000000`。
- **VAE**：四个象限图为独立 MindIR；2p 时 rank0 顺序解码 tile0/tile1、rank1 顺序解码 tile2/tile3，4p 时每个 rank 解码一个象限；每个 rank 将结果写入共享内存的对应 512×512 象限，rank0 合并后保存 PNG（可选保存 npy）。
- 换图、换 vendor、换配置或修改导出脚本后，必须使用全新 `--work-dir`；复用旧 `--work-dir` 只在同一套图与 vendor 下用于加速二次运行。

---

## 7. 推理性能数据

测试环境：Atlas 300I Duo，CANN 9.0.1，MindSpore Lite 2.12.0；分辨率 1024×1024（4096 image tokens + 32 text prefix = 4128 joint tokens），FlowMatch Euler，seed 42，固定 prompt `A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement`。表中性能均为 warmup 之后的稳态推理时延（不含首次图构建与首次 warmup predict 的 JIT/HCCL/权重装载开销）；端到端按开源 diffusers `QwenImage21Pipeline` 默认 `num_inference_steps=40` 计算。2p 与 4p 数据均为全新导出、转换与推理全链路的实测值。

| 模型 / 阶段 | 并行配置（明确标注） | 2p 实测性能（稳态） | 4p 实测性能（稳态） |
| --- | --- | --- | --- |
| 文本塔 Qwen3-VL-8B（fp16，`allow_mix_precision`） | **2p：TP=2（2 芯，每 rank 1 芯）**；**4p：TP=4（4 芯，每 rank 1 芯）** | 约 66 ms（65.5–65.7 ms） | 约 44 ms（43.8–44.5 ms） |
| DiT Qwen-Image-2.1 7B（fp32 权重 + 默认融合算子，`allow_mix_precision`） | **2p：TP=2（2 芯，每 rank 1 芯）**；**4p：TP=4（4 芯，每 rank 1 芯）** | 约 1.65 s（1648 ms） | 约 0.89 s（885 ms） |
| VAE 解码器（fp32 权重，`force_fp16`，4 个 2×2 象限图） | **2p：2 个 rank 各顺序解码 2 象限（每象限 1 个 aclnn predict）**；**4p：4 个 rank 各并行解码 1 象限** | 约 0.57 s（565 ms） | 约 0.28 s（275 ms） |
| 端到端（文本塔 + 40 步 DiT + VAE，稳态） | **2p：全链路 TP=2（2 芯）**；**4p：全链路 TP=4（4 芯）** | 约 66.6 s | 约 35.7 s |

性能说明：

- 上表每一行都单独标明了模型并行度：**2p 时文本塔、DiT 均为 TP=2，VAE 为双 rank 顺序象限；4p 时文本塔、DiT 均为 TP=4，VAE 为四 rank 并行象限**。2p 与 4p 都使用全部可用芯片，不存在“4p 中文本塔或 VAE 仍复用 2p”的配置。
- DiT 的 4p 缩放约 1.8× 而非 2×：每层 2 次、每步 64 次 AllReduce（每次约 34.6 MB fp16），4p 跨 2 张卡后 AllReduce 走卡间 PCIe，而单 rank 列宽减半后 GEMM 仍受 MTE2 限制；设备按同卡相邻顺序排列（0,1 与 2,3）可减少跨卡 ring 边。
- 稳态 predict 耗时受运行环境与测量波动影响约 2%–6%；首次 build、warmup predict 受 CPU/IO 抢占影响明显，不代表稳态性能。
- 2p 与 4p 的端到端估算仅含文本塔单次 predict、DiT 40 步稳态单步 predict 与 VAE 解码 predict，不含首次图构建与 warmup。

### 7.1 验证范围说明

7 个模型融合算子均已完成 README 与覆盖模型全部场景的功能/精度单测，合计 707/707 通过。2p 与 4p 的导出、MindIR 转换及推理全链路均通过并正常出图，导出节点计数与第 3.1 节一致；文本塔与 DiT 各 rank 输出 cosine 均为 1.00000000。2p 与 4p 的 VAE 输出均与基线逐位一致（fp32 数组 `np.array_equal=True`，max_abs=0、nrmse=0、cosine=1.0；输出 PNG 的 md5 一致：2p `757f6164379ceea334c8e23f6fb267bf`，4p `e368904c1e0580c3269e1a0e04fbfa64`）。稳态性能与基线差异在测量波动范围内，未观察到精度或性能回归；最终性能以第 7 节表格为准。

---

## 8. 常见问题（FAQ）

1. **首次运行很慢，是否异常**：首次 build 与首次 `predict` 包含 GE 在线编译、设备侧 kernel JIT、HCCL 建链和外部权重装载，耗时远高于稳态（全链路实测首次文本塔 build 约 62–90 s/rank、DiT build 约 30–78 s/rank、VAE build 约 7–10 s/象限，warmup predict 文本塔约 188–353 s、DiT 约 160–176 s、VAE 约 10–19 s，稳态单步 2p 约 1.55–1.73 s、4p 约 0.88–0.90 s）。使用 `--steady-warmup` 可让文本塔/VAE 在计时前先 warmup，DiT 循环前始终有 warmup；性能请以稳态 step/predict 计时为准。`--timeout` 默认 7200 s，系统负载高时不要调小。
2. **更换图或 vendor 后结果不对 / 仍然很慢**：必须使用全新的 `--work-dir`。GE 会复用 `ge_cache_*` 中的旧 `.om`，`model_build_cache_*` 也可能命中旧图，导致精度错误或加载了旧算子；换图后请删除旧 work-dir 重建。
3. **报找不到 Custom 算子（如 EZ3003 / op not found）**：确认已按第 3.2 节构建 vendor，并且当前 shell 中 `ASCEND_CUSTOM_OPP_PATH`、`MSLITE_OP_TILING`、`LD_LIBRARY_PATH` 均指向同一个包含 7 个融合算子的 vendor 目录；转换与推理必须在同一 vendor 环境下执行。
4. **启动报 `EI0020 Bind_IP_Port` 或 HCCL 初始化失败**：每芯 HCCL 默认固定使用端口 16666，同一芯片上已有其他 HCCL 任务时必然冲突；确认 `--device-ids` 所选芯片空闲，并清理被中断任务残留的 `multiprocessing` worker 后再运行。`--hccl-port-range` 默认值 `16666` 传给 `HCCL_NPU_SOCKET_PORT_RANGE`，但该 CANN 版本上每芯端口仍固定为 16666，关键是从其他 HCCL 任务释放芯片。
5. **改了自定义算子源码但行为没变化**：CANN 会缓存已编译的算子内核。重新构建 vendor 后清理 `~/atc_data/kernel_cache/` 下对应算子缓存（含 SoC 子目录中的 `te_<op>*`），并删除旧 `--work-dir` 与 `model_build_cache_*`，再重新执行转换与推理。
6. **2p / 4p 的 `--device-ids` 应如何选**：2p 需要 2 个芯片（建议同卡相邻：`0,1`、`2,3` 或 `4,5`）；4p 需要 4 个芯片，按同卡相邻顺序排列（如 `0,1,2,3`），减少跨卡 HCCL ring 边数。`--device-ids` 数量必须等于 `export_meta.json` 中各模块的 `tp`（2 或 4），否则脚本会直接报错退出。若某块芯片被其他任务占用或故障，请换成健康芯片；4p 必须四个芯片均可用。
7. **为什么 4p 约 1.8× 而不是 2×**：DiT 每层 2 次、每步 64 次 AllReduce，单次数据约 34.6 MB fp16；4p 跨两卡后 AllReduce 从同卡 HCCS 变为跨卡 PCIe，单次约 4.9 ms，占单步约 26%，同时单 rank GEMM 列宽减半但仍受 MTE2 带宽限制；文本塔仅占端到端约 0.04–0.07 s，VAE 四象限并行后约 0.27–0.28 s。
8. **导出/转换失败或内存不足**：4p 导出/转换前确认可用内存充足（DiT fp32 导出峰值约 45 GB，4 个 rank 并行转换时建议设置 `TE_PARALLEL_COMPILER=8` 限制编译线程数）；ONNX 与 MindIR 目录各约 30 GB，磁盘需预留至少 70 GB。运行前建议先 `free -g` 确认真实可用内存。
9. **VAE 输出发白或整体偏灰**：检查 VAE 运行时配置是否使用了 `force_fp16`（即 `<mindir-dir>/configs/vae_runtime.config` 或 `--vae-config` 指定文件），不要用文本塔/DiT 的 `allow_mix_precision` 配置替代；运行配置缺失时脚本默认读取转换生成的 `vae_runtime.config`。
10. **2p 结果整体偏差但两个 rank 输出一致**：通常是导出时不同 rank 写入了同一目录导致外部权重文件互相覆盖；本导出脚本按 `output_dir/rank{r}/` 隔离每个 rank 的 ONNX 与权重，若手动改动目录结构请保持该隔离。
11. **prompt 变长出图异常或报错**：文本塔图按 `--text-encoder-seq-len`（默认 64）定长左 padding 并截断，DiT 图按 `--text-seq-len`（默认 32）接收去掉模板前缀后的 embedding；当前 prompt 模板+文本共 45 token，去前缀后 31 token。更长 prompt 请同时增大这两个参数（32 的倍数）并重新导出/转换，或缩短 prompt。
12. **为什么没有 bf16**：Atlas 300I Duo 不支持 bf16，本示例所有图仅使用 fp16/fp32；`allow_mix_precision` 配合 `op_fp32.json` 黑名单将 norm/sqrt/div 等统计相关算子保持在 fp32。
13. **2p 与 4p 能否共用同一份 MindIR**：不能。文本塔与 DiT 的图按 `--tp` 切分且 `export_meta.json` 记录每模块 `tp`，推理脚本要求 `--device-ids` 数量与 meta 中 `tp` 一致；2p 与 4p 请分别导出到不同目录并分别执行转换。VAE 象限图虽固定为 4 个，但随对应 MindIR 目录一起由同一次导出/转换生成，直接使用各自目录即可。
14. **输出 PNG 之外如何做数值精度对比**：推理时加 `--vae-save-npy ./out.npy` 保存 rank0 合并后的 fp32 `[1,4,1,1024,1024]` 数组，可计算 rel_l2/cosine/max_abs/PSNR/SSIM；PNG 对比需固定 `--seed`、prompt 和推理步数，并在同一配置下先用 md5 检查确定性。

---

## 9. 参考

- Qwen-Image-2.1 模型：<https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1>
- MindSpore Lite 文档：<https://www.mindspore.cn/lite>
- MindSpore Lite 自定义算子示例：仓库 `tools/custom_kernels/ascend_ops/`

---

## 10. 许可证

- 本目录脚本与 MindSpore Lite 仓库一致：<https://www.apache.org/licenses/LICENSE-2.0>（Apache License 2.0）。
- 模型权重与上游模型遵循 Qwen Research License：<https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1>。
