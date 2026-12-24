# lite_boost 测试树

`test/` 下有两类用例。CI 入口 `run.sh` 跑组件用例（`ops/`、`parallel/`）、
共享 harness 的 NPU-free 单测（`test_liteboost_ci.py`）、模型测试布局守护
（`models/test_layout.py`）以及 Qwen3.5-9B 的 L0 精度用例：

- **组件用例**（`ops/`、`parallel/`）：算子与并行原语的单元测试，不依赖
  模型权重，PR 门禁的主力。
- **模型用例**（`models/qwen3_5_9b/`）：端到端精度用例，boosted 流水线的
  输出与未加速流水线生成的参考数据比较。单元测试不加载模型，只启动
  `accuracy_runner.py` 并比较它写出的 npz。

模型目录布局由 `liteboost_ci.py`（共享 pytest 插件）提供选项、fixture 和
torchrun 封装，`models/test_layout.py` 守着这套布局：

```text
models/<model>/
├── test_<model>.py        pytest 用例（标记、阈值、断言）
├── accuracy_runner.py     torchrun 入口：--mode reference / fused
├── perf_runner.py         性能采集入口（可选，不进任何门禁）
└── README.md              运行命令、数据布局、判据、实测值
```

模型在 `liteboost_ci.SUITES` 里登记一次（卡数、并行形态表），模型目录里
不再放 `conftest.py`——两个目录的同名 `conftest.py` 会在 `sys.modules`
里互相覆盖。尚未迁移到共享 harness 的旧套件列在 `test_layout.py` 的
`LEGACY_DIRS` 中。

## 环境

- 昇腾 NPU（`ascend_a2`，本机为 A2 32 GiB/卡），**CANN 9.2.0**，
  先 `source <cann>/set_env.sh`。
- CI 统一环境为 Python 3.10。版本敏感包（torch / torch_npu / diffusers /
  transformers）决定参考数据是否可比，升级后必须重生成参考：
  torch 2.13.0、torch_npu 2.13.0、torchvision 0.28.0、numpy 1.25.2、
  diffusers 0.39.0、transformers 5.17.0、tokenizers 0.23.3、
  PyYAML 6.0.2、easydict 1.13、pillow 12.3.0、accelerate 1.15.0、
  safetensors 0.8.0、pytest 9.2.0。
- torch 2.13 的 `broadcast_object_list` 需要
  `TORCH_NPU_DEVICE_CAPABILITY=8.0`（harness 已在子进程环境里默认设置）。
- 门禁 smoke 段的组件用例跑在另一套 env（Python 3.11 + pytest 6.2.5）：
  pytest 6 的 item 只有 `fspath`、没有 `path`，`liteboost_ci.py` 两种属性都
  兼容，改插件里取 item 路径的代码时不要只按新 pytest 写。`test/conftest.py`
  显式把 `test/` 加入 `sys.path`，不依赖 pytest 7+ 的 `pythonpath` 配置项。

## 数据布局

CI 机器上一棵数据树，`LITEBOOST_MODEL_ROOT` 指向它：

```text
<root>/
└── qwen3_5_9b/
    ├── weights/                # Qwen3.5-9B bf16 权重
    └── accuracy_reference.npz  # 文本 + 图片参考数据（约 20 MB）
```

`--model-dir` / `--reference` 可覆盖单模型的路径；两者都是全局单值，只在
选中一个模型时允许使用。缺少权重、参考数据或卡数不够时用例**失败**而不是
skip（一个全 skip 的绿色构建等于没有门禁）；手跑无数据时加
`--allow-input-skip` 才退回 skip。

## 运行

```bash
cd mindspore-lite/lite_boost

# CI 入口：组件用例 + test_layout + qwen3_5_9b L0 用例
sh test/run.sh -r /path/to/lite_boost-*.whl -l level0 -m /path/to/models

# 模型用例手跑（权重、参考 npz 与卡数就绪）
export LITEBOOST_MODEL_ROOT=/path/to/models
python -m pytest test/models/qwen3_5_9b --mode accuracy -s \
    -m "L0 and ascend_a2 and not perf"
```

`run.sh` 的 `-m` 指定模型数据树根目录，未传时回退到环境变量
`LITEBOOST_MODEL_ROOT`。`--device-ids` 写入 `ASCEND_RT_VISIBLE_DEVICES`。

## L0 / L1 矩阵

本 PR 只启用 Qwen3.5-9B 的 L0 精度用例；L1 用例下一轮再开启。其他模型目录
保留原状，不在 CI 收集范围内。

| 模型 | L0 | 下一轮 L1（本 PR 未启用） | 单条耗时（A2 32 GiB） |
|------|----|--------------------------|--------------------------|
| qwen3_5_9b | text `tp`@1（`--opts 1p`，含 `fuse_ffn`） | text `tp`@2、`cp`@2、image `tp`@1；image TP-2/CP-2 保留为手动用例 | 约 35 s |

## 参考数据与判据

参考数据在 CI 机器上由 `accuracy_runner.py --mode reference` 生成（单卡、
未加速流水线）：文本请求在 host 上跑 float32，图片请求在 NPU 上跑 bf16 并
把视觉塔输出固化成 `image_embeds`（float32）。参考数据只生成一份，1P /
TP-2 / CP-2 的所有 fused 运行都对比同一份 npz，不需要按并行形态额外生成。

```bash
python test/models/qwen3_5_9b/accuracy_runner.py --mode reference \
    --model-dir /path/to/Qwen3.5-9B \
    --image /path/to/carrots.jpeg \
    --out <root>/qwen3_5_9b/accuracy_reference.npz
```

Qwen3.5-9B 比 logits（采样位置 cosine、decisive top-1、全部位置 top-1 一致
率）和 32 步 greedy decode；具体阈值与实测值见
[models/qwen3_5_9b/README.md](models/qwen3_5_9b/README.md)。

性能不是门禁：`perf_runner.py` 和 `@pytest.mark.perf` 用例只打印时延，由
专门跑基准的作业对照 README 表格判断。CI 的 `-m` 表达式固定带 `not perf`。

为了让精度日志也能直接看出时延，每个精度用例在判据输出之后额外打印一行
`PERF` 日志（`liteboost_ci_runtime.log_latency`）：

```text
PERF qwen3_5_9b tp@1 text latency_ms=1080.0 input_tokens=64 decode_tokens=32
```

`latency_ms` 是这次请求的端到端推理时间，**不含**权重加载、图捕获和预热。
这行只用于观察，不参与判定，grep `PERF` 即可从 CI 日志里取出。
