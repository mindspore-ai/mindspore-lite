# Qwen3-VL-8B-Instruct ONNX 导出与 MindSpore Lite TP=2 推理

本目录提供 Qwen3-VL-8B-Instruct 导出为 ONNX、转换为 MindSpore Lite MindIR，
并在昇腾 Ascend 上以 **TP=2（单卡双芯）** 方式完成端到端推理的示例。

模型为指令微调的多模态大模型（图像理解 / 视觉问答 / 图文描述），
视觉编码后直接生成回答，无 thinking 阶段。

## 模型架构参数

### 文本模型

| 参数 | 值 |
|---|---|
| `hidden_size` | 4096 |
| `num_hidden_layers` | 36 |
| `num_attention_heads` | 32 |
| `num_key_value_heads` | 8 (GQA) |
| `head_dim` | 128 |
| `intermediate_size` | 12288 |
| `vocab_size` | 151936 |
| `max_position_embeddings` | 262144 |
| `rope_scaling` | mrope_interleaved，`mrope_section=[24,20,20]` |

### 视觉编码器

| 参数 | 值 |
|---|---|
| `depth` | 27 |
| `hidden_size` | 1152 |
| `intermediate_size` | 4304 |
| `patch_size` | 16 |
| `spatial_merge_size` | 2 |
| `deepstack_visual_indexes` | `[8, 16, 24]`（3 路 deepstack 特征） |

## 架构拆分

模型拆为三段，每段独立导出/转换：

1. **Vision Tower**：编码图像，输出 `image_embeds` 与 3 路 `deepstack_embeds`；
2. **LLM Prefill**：一次处理完整 prompt（文本 + 图像 token），输出最后 token 的 logits 与 KV cache；
3. **LLM Decode**：基于 KV cache 做自回归增量生成。

## 示例文件

| 文件 | 作用 |
|------|------|
| `export_qwen3_vl_8b_tp_onnx.py` | TP=2 导出（Vision 512px + Prefill 动态 seq + Decode 静态 KV） |
| `infer_qwen3_vl_8b_tp_mslite.py` | TP=2 推理（双进程 HCCL，动态分档 + KV 分档） |
| `configs/config.ini` | Vision 转换配置（`allow_fp32_to_fp16`） |
| `configs/prefill_gears.json` | Prefill 动态档（`ge.dynamicDims`），默认 `[128, 256, 512, 1024, 2048]` |

## TP=2 并行推理

### 为什么用 TP=2

300I Duo 单芯 44GB 放不下 Vision(1.1GB) + Prefill(17.6GB) + Decode(16.5GB) 三段；
TP=2 把 LLM 权重按 head 切分后，每芯仅需约 9GB（Prefill）/ 9GB（Decode），
同一张卡的两个芯即可承载全部三段（Vision 在 rank0 芯执行后释放）。

### 切分方式

- 全注意力：q/k/v **列并行**（每 rank 16 q head / 4 kv head），`o_proj` **行并行 + AllReduce**；
- MLP：`gate/up` 列并行，`down` 行并行 + AllReduce；
- `embedding` / `q_norm` / `k_norm` / 各 layernorm / `lm_head` / Vision：复制；
- 两个 rank 都产出相同 logits，token 由 rank0 计算后广播给 rank1。

### 模型产物

| 子模型 | 文件 | 形态 |
|---|---|---|
| Prefill | `rank{0,1}/qwen3_vl_llm_prefill_rank{0,1}_graph.mindir` | 单图，**动态 seq**（GE `ge.dynamicDims`，档位来自 `configs/prefill_gears.json`） |
| Decode | `rank{0,1}/qwen3_vl_llm_decode_rank{0,1}_kv4608_graph.mindir` | **单图**，KV 容量固定 4608，统一服务所有长度 |
| Vision | `vision/qwen3_vl_vision_512_graph.mindir` | **单图**，512px（256 image tokens） |

要点：

- Prefill 图内只计算**最后一个真实 token** 的 logits（`last_index` 输入 + 图内 Gather），
  避免 seq=4096 时约 1.2GB 的 logits 主机拷贝；prompt 右补齐到动态档，pad 位置在 mask 中屏蔽。
- Prefill 的 `image_embeds` 固定 1024 行（补 0），因此一张图同时支持文本与 512px 图像输入。
- Prefill 的档位表在 `configs/prefill_gears.json`（默认 `[128, 256, 512, 1024, 2048]`），
  脚本把它写进各 rank 的 GE 配置（`ge.dynamicDims`）；运行时按 prompt 长度自动选最小可容纳档。
  若 prompt 超过表中的最大档，脚本会自动追加一个 512 对齐的档并提示（会增加该档的编译时间）。
- Decode 单图模式为了统一接口；图内 `attention_mask` + `cache_pos` 控制有效长度。
  若更看重 decode 延迟，可用 `--max-seq-lens 512,1024,2048,4608` 导出多档，
  推理时自动选最小可容纳档（实测 cap512 为 82.6ms/token，cap4608 为 330.9ms/token）。

### 环境依赖

| 软件包 | 版本 |
|---|---|
| Python | 3.11 |
| torch | 2.9（CPU 导出） |
| transformers | 5.14.1 |
| onnx / numpy / pillow | - |
| CANN | 9.0.1 |
| MindSpore Lite | 2.11.0（源码构建） |
| 硬件 | Atlas 300I Duo（单卡双芯） |

运行前需准备以下环境变量（路径按实际环境调整）：

| 变量 | 说明 |
|---|---|
| `ASCEND_HOME` | CANN 安装目录，需 `source ${ASCEND_HOME}/set_env.sh` |
| `MSLITE_HOME_PATH` | MindSpore Lite 编译产物目录（`build/package/mindspore_lite`） |
| `CONV` | `converter_lite` 可执行文件路径 |
| `ASCEND_CUSTOM_OPP_PATH` | `${ASCEND_OPP_PATH}/vendors/mslite_custom_ops`（`InnerBatchMatMul` 等算子） |
| `LD_LIBRARY_PATH` | 需包含 `${MSLITE_HOME_PATH}/lib`、converter 目录、vendor 的 `op_api/lib` 与 `op_tiling` |
| `HCCL_NPU_SOCKET_PORT_RANGE` | TP 通信端口段，如 `21500-21600`（同机多组 TP 任务需错开） |
| `OMP_NUM_THREADS` | 导出/转换线程数（建议 16） |

### 权重获取

```bash
git clone https://www.modelscope.cn/Qwen/Qwen3-VL-8B-Instruct.git ./Qwen3-VL-8B-Instruct
```

### 导出 + 转换

```bash
mkdir -p ./qwen3_vl_8b_tp2_mindir/rank0 ./qwen3_vl_8b_tp2_mindir/rank1 \
         ./qwen3_vl_8b_tp2_mindir/vision

# 1) 导出：Vision(512px) + Prefill(动态 seq) + Decode(KV=4608)
python3 export_qwen3_vl_8b_tp_onnx.py --model-id ./Qwen3-VL-8B-Instruct \
  --output-dir ./qwen3_vl_8b_tp2_onnx --component all \
  --vision-image-size 512 --image-tokens 1024 --max-seq-lens 4608

# 2) 转换：TP 图用 optimize=none（运行时由 provider=ge 在线编译）
for r in 0 1; do
  $CONV --fmk=ONNX --modelFile=./qwen3_vl_8b_tp2_onnx/rank$r/prefill/qwen3_vl_llm_prefill_rank$r.onnx \
    --outputFile=./qwen3_vl_8b_tp2_mindir/rank$r/qwen3_vl_llm_prefill_rank$r \
    --optimize=none --saveType=MINDIR
  $CONV --fmk=ONNX --modelFile=./qwen3_vl_8b_tp2_onnx/rank$r/decode/qwen3_vl_llm_decode_rank$r.onnx \
    --outputFile=./qwen3_vl_8b_tp2_mindir/rank$r/qwen3_vl_llm_decode_rank${r}_kv4608 \
    --optimize=none --saveType=MINDIR
done

# 3) Vision：ascend_oriented
$CONV --fmk=ONNX --modelFile=./qwen3_vl_8b_tp2_onnx/vision/qwen3_vl_vision_512.onnx \
  --outputFile=./qwen3_vl_8b_tp2_mindir/vision/qwen3_vl_vision_512 \
  --optimize=ascend_oriented --configFile=./configs/config.ini --saveType=MINDIR
```

> 冒烟：加 `--num-layers 2` 可只导出前 2 层，用于快速验证链路。

### 推理

```bash
# 文本
python3 infer_qwen3_vl_8b_tp_mslite.py \
  --prefill-dir ./qwen3_vl_8b_tp2_mindir --decode-dir ./qwen3_vl_8b_tp2_mindir \
  --no-image --prompt "你好，请用一句话介绍你自己。" --max-new-tokens 16 \
  --device-ids 2,3

# 图像（512px，prompt 约 270 token，需要档位表含 512 档）
python3 infer_qwen3_vl_8b_tp_mslite.py \
  --prefill-dir ./qwen3_vl_8b_tp2_mindir --decode-dir ./qwen3_vl_8b_tp2_mindir \
  --vision-model ./qwen3_vl_8b_tp2_mindir/vision/qwen3_vl_vision_512_graph.mindir \
  --image https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg \
  --image-size 512 --prompt "Describe this image." \
  --max-new-tokens 8 --device-ids 2,3 --prefill-image-tokens 1024
```

## 性能结果

测试环境：Atlas 300I Duo（单卡双芯），MindSpore Lite 2.11.0，TP=2。

### Vision（单芯）

| 分辨率 | image tokens | 时延 |
|---|---|---|
| 512px | 256 | **203.8 ms** |

### Prefill（TP=2，动态 seq）

| 序列长度 | 时延 |
|---|---|
| 128 | **79.2 ms** |
| 256 | **102.1 ms** |
| 512（512px 图像 prompt，270 token） | **177.4 ms** |

### Decode（TP=2，KV cache 容量 4608）

| 场景 | 时延 |
|---|---|
| 文本 prompt | **330.9 ms/token** |
| 512px 图像 prompt | **297.6 ms/token** |

### 端到端（512px 图像，生成 8 token）

| 阶段 | 时延 |
|---|---|
| Vision | 203.8 ms |
| Prefill | 177.4 ms |
| Decode | 297.6 ms/token × 8 |

结论：Prefill 时延随序列长度近似线性增长；Decode 单步时延主要受 KV cache 读取带宽影响，
缩短 KV 容量（或多档选档）可显著降低 Decode 时延。

## 关键实现说明

1. **RMSNorm 不用 ReduceSum**：GE 在线编译下隐藏轴 `ReduceSum` 对个别行会漏写
   （实测第 7 层首个 token 归一化尺度错误，导致该 token 的 v 投影放大 22.5×，
   k 因 RMSNorm 的尺度不变性看不出异常）。本示例把平方和改为
   **cube MatMul(ones)** 分块累加，绕开该内核。
2. **Prefill 只输出最后一个 token 的 logits**：图内 `Gather(axis=1)` + Host 传 `last_index`；
   不能用 `index_select` 的 squeeze 形态（会导出成 ONNX `If`，MindIR 加载失败），
   也不能用动态 `Slice`（GE 动态档拒绝符号维），导出后需固定输出 shape。
3. **GE 配置必须列全图输入**：`ge.inputShape` 漏项会报 `FuncGraph input size N != M`。
4. **Worker 用绝对路径**：两个 rank 会 chdir 到各自目录隔离 TBE `kernel_meta`。
5. **失败要回收两个 rank**：否则对端卡在 HCCL barrier 并占住端口，导致后续
   `Communication_Error_Bind_IP_Port`。
6. **Decode 图每次重新编译**：从 GE cache 恢复会使 HcomAllReduce 任务加载失败。
7. **大图转换前需把 `Constant` 节点提升为 initializer**：torch 把 InnerBatchMatMul 的
   转置权重导成 `Constant` 属性张量，mslite 解析器会反复整读外部数据（实测 1.2TB、>15 分钟）；
   提升后单图 44 秒完成（脚本内 `_constants_to_initializers` 自动处理）。
8. **同名/重名产物**：prefill 与 decode 的外部数据文件必须分目录，否则互相覆盖。

## 已知限制

- 单图 KV=4608 的 decode 延迟较高（每步读约 340MB KV）；需要低延迟时请导出多档。
- `RmsNorm` / `SwiGlu` / `RotaryMul` 的 Custom 融合节点在当前 `provider=ge` 在线编译路径下
  不可用；`InnerBatchMatMul`、`PromptFlashAttention`（`--prefill-pfa`）、`Scatter`、
  `IncreFlashAttention` 可用。
- 同机多组 TP 任务需使用不同的 `HCCL_NPU_SOCKET_PORT_RANGE`（默认 21500-21600，
  第二组可用 22500-22600），且不能共用同一组设备。
- 共享机器上运行前请确认所有任务内存合计 < 80%（本机 250GB → 200GB）。

## 参考链接

- [MindSpore Lite Ascend 推理](https://www.mindspore.cn/lite/)
- [Qwen3-VL GitHub](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3-VL-8B-Instruct ModelScope](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)

## 许可证

本工具遵循 Qwen3-VL 模型的许可证要求，详见 [Qwen3-VL license](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。
