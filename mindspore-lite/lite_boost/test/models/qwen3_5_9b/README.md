# Qwen3.5-9B LiteBoost 端到端用例

本目录是 Qwen3.5-9B 适配器的 pytest 用例：精度用例把加速路径（pooled
prefill + 32 步 greedy decode）与离线参考数据比对；性能用例跑
128/256/512/1024/2048 的 prefill + decode sweep 并把时延打印到 stdout。
两类用例由 `--mode` 分开，不会为同一个 checkpoint 付两次加载代价。

## 目录布局

| 文件 | 作用 |
|------|------|
| `test_qwen3_5_9b.py` | pytest 用例：`--mode accuracy` 比参考数据，`--mode perf` 跑时延 sweep |
| `accuracy_runner.py` | torchrun 入口：`--mode reference` 生成参考数据，`--mode fused` 跑加速路径 |
| `perf_runner.py` | torchrun 入口：prefill/decode sweep，也可单独当 benchmark 用 |
| `presets.py` | 精度、性能两个 runner 共用的 `--opts` 预设，保证融合路径逐键一致 |
| `accuracy_reference.npz` | 参考数据（文本 + 图片两套键，由 `accuracy_runner.py --mode reference` 生成） |

fixture（`--model-dir` / `--reference` / `--tp` / `--parallel-mode` 等）由
上层的共享插件 `test/liteboost_ci.py` 提供，本目录没有 `conftest.py`。
精度用例的并行形态按用例固定（L0 为 1P 文本，使用 `--opts 1p` / `fuse_ffn`；
下一轮 L1 计划枚举文本 TP-2 / CP-2、图片 1P，图片 TP-2 / CP-2 保留为手动
用例），`--tp` / `--parallel-mode` 只对性能用例生效。

## 下载样例图片（仅重新生成参考数据时需要）

仓库不附带图片。参考数据里固化的是**视觉塔输出**（`image_embeds`，float32）
加占位符 `image_input_ids` / `image_attention_mask` / `image_grid_thw` /
`image_mm_token_type_ids`：参考侧与加速侧都直接把这些 embedding 拼进语言塔，
视觉塔只在离线生成参考时跑一次，精度用例运行时不读图片文件、也不跑视觉塔。
这样 processor 或视觉权重的版本变化不会影响用例（两侧都不优化视觉塔）。
只有 `accuracy_runner.py --mode reference` 需要图片文件，并由 `--image` 显式给出。样例图来自
[cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) 的
`dataset/carrots.jpeg`（Apache-2.0），下载到任意路径（下例是 `/tmp`，换成你
自己的路径）后把该路径传给 `--image`：

```bash
curl -L -o /tmp/carrots.jpeg \
    https://raw.gitcode.com/cann/cann-recipes-infer/raw/master/dataset/carrots.jpeg
```

参考数据默认标定的就是内置文本 prompt + 这张 carrots 图；其它本地标定过的
输入见“用自己的输入做 A/B”，没有特殊需求时优先用默认两个，避免在边界样本上
折腾。

## 前置条件

- 昇腾 NPU，**CANN 9.2.0**（8.5.2 缺少 decode 路径用到的
  `aclnnRecurrentGatedDeltaRule` 参数，第一个 decode step 会报
  `gk parameter is not supported`）。
- Qwen3.5-9B bf16 权重目录，通过 `--model-dir` 指定；或设置
  `LITEBOOST_MODEL_ROOT`，用例按 `<root>/qwen3_5_9b/weights` 拼出路径。
- 参考数据 `accuracy_reference.npz`：默认输入（文本 + 图片）的参考，放到
  `<root>/qwen3_5_9b/accuracy_reference.npz`，或用 `--reference` 指定。要用
  自己的输入做 A/B，按“用自己的输入做 A/B”生成一份即可。
- 图片用例的输入（占位符张量与视觉 embedding）已经存在参考数据里，运行时不读
  图片文件、不跑视觉塔。

## 运行方式

在 `mindspore-lite/lite_boost` 目录下执行：

```bash
# L0：1P 文本（--opts 1p，含 fuse_ffn；参考数据显式给出）
python -m pytest test/models/qwen3_5_9b --mode accuracy -s \
    -m "L0 and ascend_a2 and not perf" \
    --model-dir /path/to/Qwen3.5-9B \
    --reference /path/to/accuracy_reference.npz

# 下一轮 L1：文本 TP-2 / CP-2、图片 1P（本 PR 尚未启用 L1 标记）
python -m pytest test/models/qwen3_5_9b --mode accuracy -s \
    -m "(L0 or L1) and ascend_a2 and not perf" \
    --model-dir /path/to/Qwen3.5-9B \
    --reference /path/to/accuracy_reference.npz --device-ids 0,1

# 性能：1P（默认），一次 sweep 覆盖 5 个文本 bucket + 3 个图片分辨率，只打印时延
python -m pytest test/models/qwen3_5_9b --mode perf -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B

# 性能：TP-2 / CP-2（一次运行只测一种并行配置，换配置要重跑）
python -m pytest test/models/qwen3_5_9b --mode perf -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B \
    --tp 2 --parallel-mode tp --device-ids 0,1
python -m pytest test/models/qwen3_5_9b --mode perf -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B \
    --tp 2 --parallel-mode cp --device-ids 2,3
```

CI 只需要一个数据根目录：

```text
<root>/
└── qwen3_5_9b/
    ├── weights/                  # HF bf16 权重
    └── accuracy_reference.npz    # 参考数据
```

```bash
export LITEBOOST_MODEL_ROOT=/path/to/models
python -m pytest test/models/qwen3_5_9b --mode accuracy -m ascend_a2 -s
```

这种 CI 布局下 `--reference` 可省略：用例只在 checkpoint 同级的
`accuracy_reference.npz` 里找，不会回落到仓库内的任何路径。手工跑时用
`--reference` 显式指定。

缺少权重、参考数据或卡数不够时用例默认**失败**；手跑没有数据时可加
`--allow-input-skip` 改为 skip。

## 生成参考数据

文本半程用内置 prompt（代码里的固定文本），不需要输入文件；图片半程必须用
`--image` 显式指定图片，并占一张空闲卡：

```bash
python test/models/qwen3_5_9b/accuracy_runner.py --mode reference \
    --model-dir /path/to/Qwen3.5-9B \
    --image /path/to/carrots.jpeg \
    --out /path/to/accuracy_reference.npz
```

参考数据来自未加速的 transformers 前向：文本在 host 上 float32，图片在 NPU 上
bf16（视觉塔的 bf16 舍入远大于文本塔，float32 不能当图片真值）。图片半程的
视觉塔只在这里跑一次，其输出转 float32 存进 npz（bf16→float32 无损），之后
两侧都重放这份 embedding。不给 `--image` 时只生成文本键，图片用例会报缺少
`image_logits`。换 checkpoint、换图或文本塔/框架版本变化后需重新生成；仅
processor 或视觉权重的版本变化不再影响图片半程。

## 用自己的输入做 A/B

默认用例就是内置文本 prompt + carrots 图，不需要额外操作。换输入时，A 侧
（未加速 transformers）按“生成参考数据”生成一份新 npz，两边的输入就由这份
参考固定下来：

```bash
# 自定义文本：只算文本半程，纯 CPU，不占卡
python test/models/qwen3_5_9b/accuracy_runner.py --mode reference \
    --model-dir /path/to/Qwen3.5-9B \
    --text-file /path/to/prompt.txt --out /tmp/ab_ref.npz

# 自定义图片：需要一张空闲卡，同时生成默认文本 + 该图片两套键
python test/models/qwen3_5_9b/accuracy_runner.py --mode reference \
    --model-dir /path/to/Qwen3.5-9B \
    --image /path/to/image.jpg --out /tmp/ab_ref.npz
```

生成时要求首个 decode token 的 top1-top2 margin >= 1.0，否则拒绝——首 token
不决定性时后续 greedy 序列没有可比性。文本按内容原样 tokenize，不截断、不加
chat template，长度不超过最大 bucket 2048。

B 侧用 `--reference` 指到这份 npz，`-k` 只跑对应半程。精度用例的并行形态由
用例参数固定，`--tp` / `--parallel-mode` 不会改变精度用例；下面按用例名和参数化
id 只选 1P（TP-2 / CP-2 用对应 id 过滤，例如
`-k "test_text_logits_match_reference_parallel and tp2"` 或
`-k "test_image_logits_match_reference and cp2"`）：

```bash
# 文本 1P
python -m pytest test/models/qwen3_5_9b --mode accuracy -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B --reference /tmp/ab_ref.npz \
    -k "test_text_logits_match_reference and not parallel"

# 图片 1P
python -m pytest test/models/qwen3_5_9b --mode accuracy -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B --reference /tmp/ab_ref.npz \
    -k "test_image_logits_match_reference and not tp2 and not cp2"
```

`--max-new-tokens` 两侧必须一致（默认 32），`--opts` 默认 `mid`，1P 可用 `1p`。
换新输入仍可能踩到 decisive 边界，建议先完整跑一遍 B 侧确认。

## 判据

| 指标 | 阈值 |
|------|------|
| 4 个采样位置 cosine 均值 | >= 0.99 |
| 采样位置中参考 margin >= 1.0 的 top-1 | 全部一致 |
| 全部位置 top-1 一致率 | >= 0.90 |
| decode 32 步 greedy 序列 | 逐步比对；首个分歧步参考 margin < 1.0 记 near-tie 通过 |

图片参考的视觉 embedding、占位符 token 与 image grid 都固存在
`accuracy_reference.npz` 里，vision token 数与视觉塔数值都不会随 processor /
transformers 版本变化；换图后重新生成参考即重新标定。

## 性能用例

`perf_runner.py` 一次启动完成所有 bucket 的图捕获，然后逐档发请求（prefill +
32 个 decode token），打印 `prefill_ms`、TTFT 和 `decode_ms_per_tok`。同一次
运行先跑文本 128/256/512/1024/2048，再跑 256/512/1024 三张合成图：

```bash
# 文本 + 图片，由 pytest 包装；多卡直接加 --tp 2 --parallel-mode tp|cp
python -m pytest test/models/qwen3_5_9b --mode perf -m ascend_a2 -s \
    --model-dir /path/to/Qwen3.5-9B

# 只想看一半时直接跑 runner（--kind text / --kind image）
python test/models/qwen3_5_9b/perf_runner.py \
    --model-dir /path/to/Qwen3.5-9B --kind image
```

文本和图片共用一个进程：五张 prefill 图和 decode 图捕获一次就够两边用，图片
只多几次请求（几秒），不必为它再付一次 9B 加载。图片用合成图，内容不影响
vision 塔时延，精度用例仍用 carrots；图片行额外报告 vision 的 `prep_ms`，
分辨率由 `--image-sizes` 指定（默认 `256,512,1024`）。多卡和文本走同一条
pytest 命令，`--tp 2 --parallel-mode tp|cp` 对图片同样生效。

**时延只打印、不设阈值**，由执行任务的机器按自己的上限比对；基准数据见
[python/model/qwen3_5_9b/README.md 第 5 节](../../../python/model/qwen3_5_9b/README.md)。
用例只检查测量完整、各 bucket 自洽（prefill 随长度单调、decode 各桶
max/min <= 1.5、图捕获记录齐全、上报的 `parallel_mode` 与参数一致、
每个分辨率的图片行都在且各段时延非零）。

图片请求的时延跟着精度用例一起打印：`accuracy_runner.py --mode fused` 在
rank 0 输出一行 `fused timing`（prefill / TTFT / decode）。文本请求与
`perf_runner.py` 同口径；图片请求的 TTFT 还包含 `prep` 段的 vision 塔，不能
和同 bucket 的文本数字直接比。需要和未加速侧对比时，`--mode reference` 的
`reference: image prefill ...` 日志给出 stock bf16 前向耗时；两侧不是同一次
运行，只能作数量级参考。

## 实测结果

Ascend A2 280T、CANN 9.2.0、bf16、默认 `--opts mid`：

| 场景 | cosine 均值 | decisive top-1 | 全位置 top-1 | decode |
|------|------------:|---------------:|-------------:|-------:|
| 1P 文本（64 token） | 0.999924 | 3/3 | 62/64 | 32/32 |
| 1P 文本 + `fuse_ffn`（`--opts 1p`） | 0.999967 | 3/3 | 62/64 | 32/32 |
| 1P 图片（727 token） | 0.999551 | 4/4 | 670/727 | 32/32 |
| TP-2 文本 | 0.999957 | 3/3 | 62/64 | 32/32 |
| CP-2 文本 | 0.999926 | 3/3 | 63/64 | 32/32 |
| TP-2 图片 | 0.999564 | 4/4 | 684/727 | 32/32 |
| CP-2 图片 | 0.999549 | 4/4 | 679/727 | 32/32 |

单卡精度耗时约 64 s（文本 + 图片）；TP-2 约 70 s，CP-2 约 72 s。

## 常见问题

**所有用例失败，提示输入缺失**
未传 `--model-dir` 且 `LITEBOOST_MODEL_ROOT/<模型>/weights` 不存在，或
`--device-ids` 的卡数少于 `--tp`。这是默认语义，按报错补齐即可；只有明确
不跑模型用例时才用 `--allow-input-skip`。

**图片用例报缺少 `image_logits`**
参考数据是旧的纯文本版本，按“生成参考数据”重跑一次。

**`--parallel-mode cp` 但数字和 TP 一样**
`test_graph_capture_completes` 会断言 benchmark 上报的 `parallel_mode` 与参数
一致；不一致说明 runner 没收到该参数。
