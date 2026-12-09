# Qwen3.5-35B-A3B 端到端用例

本目录是 `python/model/qwen3_5_35b_a3b` 的 pytest 用例：`--mode accuracy` 比对加速路径（TP-2 fp16、融合算子、NZ 权重、MTP 图）和未加速参考，`--mode perf` 扫 128/256/512/1024/2048/3072 的 prefill + decode。两种模式分开，同一份 67 GiB 权重不会在一个进程里加载两次。

结构对齐 `test/models/qwen3_5_9b`；公共选项和 CI 目录约定见 `test/conftest.py`、`test/pytest.ini`。

## 目录布局

| 文件 | 作用 |
|------|------|
| `test_qwen3_5_35b_a3b.py` | pytest 用例：精度判据和性能完整性检查 |
| `conftest.py` | 输入解析、torchrun 封装 |
| `accuracy_runner.py` | `--mode reference` 生成参考数据（A），`--mode fused` 跑加速路径（B） |
| `perf_runner.py` | 性能 runner：一次加载扫全部长度，输出 JSON |
| `presets.py` | 两个 runner 共用的优化选项 |

## 前置条件

- 2 颗 Atlas 300I Duo（300IDUO）die，由 `--device-ids` 指定；`--tp 1` 放不下。
- CANN 9.2.0。
- fp16 权重目录，14 个 safetensors 分片，约 67 GiB。
- `accuracy_reference.npz`（可选）：有则精度用例只跑 B；没有则先自动生成 A，再跑 B，见“精度测试”。
- `wikitext2_train.txt`：性能用例的 prompt 文本，也可以用 `--text-file` 指定。

精度 fixture 固定 128 token：WikiText-2 的一段自然文本截到部署的 batch 形状。

## 运行方式

CI 目录约定：

```text
<root>/qwen3_5_35b_a3b/weights/                  # fp16 权重
<root>/qwen3_5_35b_a3b/accuracy_reference.npz    # 可选；有则只跑 B
<root>/qwen3_5_35b_a3b/wikitext2_train.txt       # 性能用例的 prompt 文本
```

```bash
# 精度
python -m pytest test/models/qwen3_5_35b_a3b --mode accuracy -m ascend_300iduo -s \
    --model-dir /path/to/Qwen3.5-35B-A3B \
    --tp 2 --parallel-mode tp --device-ids 0,1

# 性能
python -m pytest test/models/qwen3_5_35b_a3b --mode perf -m ascend_300iduo -s \
    --model-dir /path/to/Qwen3.5-35B-A3B \
    --tp 2 --parallel-mode tp --device-ids 0,1
```

- 必须带 `-m ascend_300iduo`；`test/run.sh` 的默认标记是 `ascend_a2`。
- `--tp` 固定 2，`--parallel-mode` 只有 `tp`。
- 精度用例没有 `accuracy_reference.npz` 时会自动先生成 A；checkpoint 或 prompt 文本缺失仍然直接失败。手工跑可加 `--allow-input-skip`。

## 精度测试

### 有参考数据：只跑 B

`accuracy_reference.npz` 放在权重目录同级（或用 `--reference` 指向）时，用例只启动一次 `accuracy_runner.py --mode fused`，用现成参考判定加速路径。

### 无参考数据：先 A 后 B

用例先用未加速前向生成 A，再跑加速路径 B。两次是独立的 torchrun 进程，不会在一个进程里同时装两份模型：

```bash
# A：未加速 eager 参考，一次 prefill + 32 步 greedy
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
    test/models/qwen3_5_35b_a3b/accuracy_runner.py --mode reference \
    --device npu --model-dir /path/to/Qwen3.5-35B-A3B \
    --out /path/to/accuracy_reference.npz

# B：加速路径，用 A 的 prompt 和判据
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
    test/models/qwen3_5_35b_a3b/accuracy_runner.py --mode fused \
    --model-dir /path/to/Qwen3.5-35B-A3B \
    --input-ids /path/to/accuracy_reference.npz --out /tmp/fused.npz
```

A 用部署同一套 TP-2 loader 切权重，只装 all-reduce：不装 PFA/IFA、GDN / MoE 自定义算子、NZ 和捕获图。它和被测路径共享的只有权重切分，被测 kernel 不在参考里。A 在 NPU 上只有一次 prefill 和 32 步 greedy，约几十秒（不含权重加载），不需要 CPU 长跑；`--device cpu` 仍保留为完全独立的第三方基线（原始 transformers、不切分），CI 不用。

fixture 内容：128 token 的 `input_ids`、4 个采样位置（31/63/95/127）的 logits、每个位置的 top-1，以及 32 步 greedy decode 的 id 和每步 top1-top2 margin。

换自己的 prompt：A 加 `--text-file my_prompt.txt`，生成的 npz 通过 `--reference` 传给 pytest。

换 checkpoint 或 transformers 后想复核旧 id：用已有 npz 的 `decode_tokens` 拼成一次前向，不必逐 token 重跑。

```bash
torchrun --nproc_per_node=2 test/models/qwen3_5_35b_a3b/accuracy_runner.py \
    --mode reference --device npu --model-dir /path/to/Qwen3.5-35B-A3B \
    --input-ids old.npz --decode-ids old.npz --out /tmp/new_reference.npz
```

固定下来的 id 会用 top1-top2 margin 复核：margin ≥ 1.0 仍分叉就报错；首次生成或换 prompt 时，第一个 decode token 的 margin < 1.0 会要求换 prompt。

## 判据

| 检查项 | 阈值 |
|--------|------|
| 4 个采样位置 logits cosine（均值） | ≥ 0.99 |
| decisive top-1（参考 margin ≥ 1.0） | 全部一致 |
| 全 prompt 位置 top-1 一致率 | ≥ 0.90 |
| 32 步 greedy decode | 逐步比对；首个分歧步 margin < 1.0 放行 |
| batch 3 补到 bucket 4 | 首行同上；3 行结果一致 |
| 同一 bucket 第二次请求 | 与第一次逐 id 相同 |
| 前缀缓存续写 | 与不缓存逐步比对，规则同上 |
| 96 / 112 / 128 三行混批 | 末 token cosine ≥ 0.99、top-1 一致；前 8 个 id 与单行请求相同 |
| 混批的缓存前缀续写 / plain 图 decode | 前 8 个 id 与对应不缓存请求相同 |

batch 桶复用、前缀缓存和变长混批是这个适配器新增的行为，上面几行专门覆盖。前 8 个 id 的比对用于确认每行的 KV / GDN / conv 状态停在各自真实末 token；不同形状的 fp16 kernel 不要求 32 步全等。

## 性能用例

`perf_runner.py` 一次加载权重，每个长度测两条路径：

- **plain**：一次 prefill + 静态 KV cache + 每长度捕获一次的 `DecodeGraph`（模型 README 第 5 节）。
- **MTP**：prefill + 4 个 draft，verify/draft 图均捕获（模型 README 第 5.4 节）。

prompt 取 `--text-file` 的前 N 个 token，各档互为前缀、内部不重复。文本用 WikiText-2 raw 的 train split：<https://huggingface.co/datasets/Salesforce/wikitext-2-raw-v1>；放到权重目录同级，或用 `--text-file` 指向下载的文件。用短文重复拼到目标长度会让模型接着复读，接受率偏高，因此不用重复文本。

输出 `prefill_ms`、`decode_ms_per_tok`、`spec_prefill_ms`、`spec_decode_ms_per_tok`、`spec_accept_rate`；捕获成本记在 startup，不算进被测请求。用例只检查测量完整、配置符合请求，不设时延阈值。第一个 token 由 prefill 产生，不计入每 token 时延。

## 实测结果

环境：Atlas 300I Duo（300IDUO）×2，CANN 9.2.0，fp16，TP-2，`--device-ids 4,5`。

精度（`--mode accuracy`，128-token fixture，32 步 decode）：

| 检查项 | 实测 |
|--------|------|
| cosine（位置 31/63/95/127） | 0.999941 / 0.999804 / 0.999150 / 0.998312，均值 0.999302 |
| 采样位置 top-1 | 4/4 |
| decisive top-1 | 2/2（参考 margin 0.547 / 4.266 / 0.812 / 6.953，后两个位置 decisive） |
| 全 prompt 位置 top-1 一致率 | 127/128 = 99.22% |
| 单行 32 步 greedy decode | 22/32 与参考逐 id 一致，第 22 步翻转（参考 margin 0.156，近似平局） |
| batch 3 补到 bucket 4 | 首行 22/32 与参考一致（同上一步翻转），3 行结果一致 |
| 同一 bucket 第二次请求 | 32/32 逐 id 复现第一次 |
| 前缀缓存续写（缓存 64-token 前半段） | 单行 19/32（第 19 步翻转，margin 0.203）、bucket 4 请求 28/32（第 22 步翻转，margin 0.156），均为近平局 |
| 96 / 112 / 128 三行混批（内容不同） | 末 token cosine 最小 0.9986，top-1 3/3；decode 与前 8 个 id 全等，完整一致 32/17/32；补到 bucket 4 的行与第 0 行一致 |
| 混批的缓存前缀续写 | 前 8 个 id 全等，完整一致 32/17/22 |
| 混批的 plain 图 decode（逐行 position） | 前 8 个 id 全等，完整一致 32/17/32 |

性能（`--mode perf`，batch 1，每档取 2 次中位数；prompt 是 WikiText-2 连续文本的前 N 个 token，128→3072 各档互为前缀）：

| prefill tokens | plain prefill (ms) | plain decode (ms/tok) | MTP prefill (ms) | MTP decode (ms/tok) | accept |
|---------------:|-------------------:|----------------------:|-----------------:|--------------------:|-------:|
| 128 | 185.93 | 30.28 | 217.75 | 31.66 | 41.67% |
| 256 | 236.61 | 30.45 | 273.09 | 26.57 | 55.00% |
| 512 | 316.94 | 30.62 | 363.77 | 40.10 | 31.67% |
| 1024 | 466.06 | 30.86 | 540.74 | 40.62 | 30.00% |
| 2048 | 738.99 | 31.46 | 856.50 | 37.48 | 35.71% |
| 3072 | 1029.06 | 31.89 | 1194.93 | 23.79 | 69.44% |

图捕获成本（不计入上表）：plain 每档 0.39–0.57 s；MTP 首请求 0.28–1.21 s（第一档还包含一次性捕获）。

接受率随被续写的内容变化，不随长度单调变化：256 档 55.0% 时 MTP 为 plain 的 1.15×，3072 档 69.4% 时 1.34×；512/1024/2048 档只有 30%–36%，MTP 反而慢 1.2–1.3×。

## 常见问题

**输入缺失。** 缺 checkpoint 或 prompt 文本直接失败；参考数据缺失会自动生成 A。手工跑可加 `--allow-input-skip`。

**非 128 对齐的长度可以吗？** 可以。prefill 前置补零到 128 对齐并加 mask，runner 接受任意长度。

**不同长度能同批吗？** 可以。用 `decoder.prefill(token_ids, lengths=[...])` 逐行声明真实 token 数，pad 尾部不参与。

**前缀缓存不生效。** 只做精确最长前缀匹配：开头逐 token 相同且至少多一个 token。

**`--parallel-mode cp` 报错。** 这个适配器只实现了 tp。

**显存不足。** 必须 TP-2；`batch_buckets` 每多一个桶约 +0.5 GB 静态 cache，精度用例只用 `(1, 4)`。
