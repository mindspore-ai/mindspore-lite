# Lite LLM ST 入口

`run_llm_st.sh` 检查门禁准备好的 DDK、自定义算子和 Python 依赖，随后执行当前节点平台对应的 ST 用例。

## 参数

| 参数 | 必填 / 默认值 | 填写内容 |
| --- | --- | --- |
| `--package FILE` | 必填 | 本次构建的 Lite LLM NNRT `.tar.gz` 发布包。 |
| `--model-dir DIR` | 必填 | ST 模型根目录。各用例按 `conftest.py` 中登记的相对路径读取自己的模型。 |
| `--device ID` | 必填 | 当前门禁节点分配的设备 SN。 |
| `--platform PLATFORM` | 必填 | 当前设备的平台标签，只能填写 `kirin9020` 或 `kirin9030`。 |
| `--br-port PORT` | 可选 / `8888` | 当前设备已有的 BinRunner 本地转发端口，范围为 `1`–`65535`。 |
| `--output-dir DIR` | 可选 / `./st_results` | 结果父目录；每次执行创建新的 `run_*` 子目录。路径仅使用英文字母、数字、`/`、`_`、`-`。 |
| `-h`、`--help` | 可选 | 显示调用格式。 |

模型目录当前至少包含：

```text
<model-dir>/
├── qwen2.5-0.5b-instruct-q4_0.gguf  # kirin9020 和 kirin9030 LoRA
├── qwen2.5-0.5b-lora-a.gguf        # kirin9030 LoRA 任务 A
├── qwen2.5-0.5b-lora-b.gguf        # kirin9030 LoRA 任务 B
└── qwen3-0.6b-q4_0.gguf             # kirin9030
```

当前用例与平台对应关系：

| 用例 | `model_id` | 平台 |
| --- | --- | --- |
| `test_qwen2_5_0b5_full_chain` | `qwen2.5-0.5b` | `kirin9020` |
| `test_qwen3_0b6_full_chain` | `qwen3-0.6b` | `kirin9030` |
| `test_qwen2_5_0b5_lora_full_chain` | `qwen2.5-0.5b-q3-lora`、`qwen2.5-0.5b-q4-lora`、`qwen2.5-0.5b-q3-lora-m128` | `kirin9030` |

后续增加模型时，将模型放入同一根目录，在 `conftest.py` 的 `MODELS` 中登记相对路径和导出参数，并在测试函数上声明 `model_id` 及平台 marker。入口脚本无需增加模型参数。

每个 ST 必须声明运行平台。只支持一个平台时添加对应 marker；两个平台都支持时叠加两个：

```python
@pytest.mark.kirin9020
@pytest.mark.kirin9030
def test_full_chain(...):
    ...
```

9020 和 9030 节点分别调用一次脚本。脚本只收集与 `--platform` 相同的 marker；当前平台没有用例时正常退出。一个用例同时声明两个 marker 时，会由两个节点各执行一次。

## 职责

门禁在调用脚本前负责：

1. 激活固定的 Python 环境并安装导出依赖。
2. 在容器内配置 GCC C++ 头文件，安装并激活 DDK 6.1.1.0。导出中的 omg/ccec 禁止在宿主机执行。
3. 安装版本匹配的统一算子 `.run` 和 `mslite_llm_ops` wheel。9030 LoRA 用例还要求 `MsQuant3N0Group32`、`MsLoraA`、`MsLoraB` 的适配器和内核。
4. 准备模型目录、BinRunner 和真机连接。
5. 发布包必须包含与引擎同次交叉编译的测试程序 `tests/st/lora-st-runner`。ST 节点无需安装 OHOS NDK。

脚本负责：

1. 校验设备、平台、DDK、自定义算子和 Python 依赖。
2. 根据 `--platform` 选择 pytest marker，并配置对应的 DDK Python 和动态库路径。
3. 在当前节点分配的设备上执行用例，生成 `results.xml`。
4. 当前平台没有用例时正常退出；已选中的用例发生失败、异常、跳过或零执行时返回非零退出码。
5. 真机执行失败时，将脱敏后的 BinRunner、NNRT 和 CANN 诊断摘要打印到门禁控制台。

脚本不安装或修改 Python、GCC、DDK、算子及其动态库环境。

## 执行

```bash
# 查看设备 SN
br devices

# 9020 节点
bash /path/to/lite_llm/tests/st/run_llm_st.sh \
  --package /artifacts/mindspore-lite-llm-linux-x64-0.1.0.tar.gz \
  --model-dir /models/lite_llm \
  --device DEVICE_9020_SN \
  --platform kirin9020 \
  --br-port 8888 \
  --output-dir /artifacts/llm-st

# 9030 节点，在已激活 DDK 的容器内执行
bash /path/to/lite_llm/tests/st/run_llm_st.sh \
  --package /artifacts/mindspore-lite-llm-linux-x64-0.1.0.tar.gz \
  --model-dir /models/lite_llm \
  --device DEVICE_9030_SN \
  --platform kirin9030 \
  --br-port 8888 \
  --output-dir /artifacts/llm-st
```

门禁使用脚本退出码判断结果，并归档 `run_*/results.xml` 和 `run_*/pytest/`。每次调用都会创建唯一的 `run_*` 目录，两个节点不会覆盖结果。pytest 输出直接打印到门禁控制台；失败诊断不打印设备 SN、绝对路径、提示词或生成内容。

## Qwen2.5 Q3/Q4 LoRA 用例

此用例分别用 Q3_0 和 Q4_0 基模，每次使用发布包中的 wheel，依次导出任务 A、任务 B、完整基模。直接执行安装目录中的 `mslite_llm_export.py`，避免当前目录遮蔽 wheel。A 导出 canonical `lora_meta.json`，B 和基模都使用该文件的原始字节。基模使用对应的 `--quant-type`、`--max-length 1024 --chunk-size 64 --keep-artifacts`。不使用预编译缓存，不接受 `--msl`，不以小图替代完整模型。缺发布包、模型、runner、设备声明或算子时必须失败。

用例检查实际供 OMG 编译的 `*_gguf.onnx`，而非 `*_quant.onnx` 骨架。完整 24 层的 7 个 decoder 投影均须为对应量化格式的算子，lm_head 须为 Q4。全部 168 组 LoRA 分支须按 metadata 的输入、形状和偏移连接到生成输出；布局须包含 504 段。

A/B 必须与基模兼容，使用相同的投影、rank 和布局，权重非零且任务效果不同。针对固定提示词 `请只回答一个颜色名称。`，贪心生成前 16 个 token 内，A 必须包含 `红色`，B 必须包含 `蓝色`，不要求匹配完整训练回答。两者必须各自不同于 baseline，并且彼此不同。仅能加载或数值不同但生成文本不变的适配器不能通过 ST。

LoRA 用例从 `--model-dir` 根目录读取 `qwen2.5-0.5b-instruct-q4_0.gguf`、`qwen2.5-0.5b-lora-a.gguf` 和 `qwen2.5-0.5b-lora-b.gguf`。门禁人员须提前从 ModelScope 手动下载 A/B 适配器并放入模型目录。门禁不会自动下载或训练适配器。用例使用发布 wheel 的 `mslite_llm_quant` 二次有损量化生成 Q3_0 基模，写入 pytest 的 `st_lora_inputs` 临时目录，不写入模型目录。量化超时为 1800 秒；量化失败、超时、输出缺失或 GGUF 头无效，以及适配器缺失、为空或 GGUF 头无效都会使测试失败。其他损坏由后续导出报错。

导出前，用例在本次导出临时目录中分别扩展 A/B：保留原始第 23 层 `ffn_down` 的两个张量及元数据，为其余投影生成 rank 16 的 Q8_0 A 和 FP16 B。新增 A 的每组 scale 为 $2^{-12}$、量化值为 1，新增 B 值为 $2^{-12}$，两份适配器使用相同的确定性小值。原模型目录只读，不训练，也不保存生成的适配器。扩展布局的权重区为 13,910,016 字节；GGUF 和导出工具还需要额外磁盘与内存。小值不保证每个投影都能独立改变生成文本，颜色与切换断言仍由保留的任务投影提供，最终结果须由真机验证。

Q4 用例直接读取同一份 Q4 GGUF，不调用量化器，也不删除外部模型。

用例结束时，无论通过、失败或资源准备失败，都会删除生成的 Q3 基模、MSL 模型及导出中间目录。外部提供的模型文件不受影响；日志和测试结果保留。

量化的 stdout 和 stderr 分别保存在 `run_*/pytest/st_lora_inputs*/quantization.stdout.log` 和 `quantization.stderr.log`，超时时也保留已输出内容。控制台只显示阶段和失败状态，不输出子进程日志。这些日志可能包含路径，应按测试数据权限保存。没有训练阶段或训练日志。

这些预生成适配器只用于测试任务切换，不用于模型质量评估。资源存在不代表它们与量化后的基模能满足设备推理断言，仍须执行完整链路。

OHOS 构建使用与 `mslite-chat` 相同的静态引擎和链接方式编译测试专用 runner，并将其放入发布包的 `tests/st/`。用例直接使用该 runner，不在 ST 环境中编译，也不改变生产 CLI。

BinRunner 1.4.1 和 1.5 的所有上传目标均使用本次唯一的相对目录 `lora_st_<随机值>/`，不添加 `bin/` 前缀。用例先上传 runner，再执行 `br ls lora_st_<随机值>` 探测执行路径。命令返回零时使用 `@/lora_st_<随机值>/`，返回非零时使用 `@/bin/lora_st_<随机值>/`。随后上传 base、A、B，并使用探测到的路径执行 runner：

```text
@/[bin/]lora_st_<随机值>/lora-runner @/[bin/]lora_st_<随机值>/base.msl @/[bin/]lora_st_<随机值>/task_a.msl @/[bin/]lora_st_<随机值>/task_b.msl 请只回答一个颜色名称。 16
```

用例显式设置 `br run --timeout 1800`，Python 超时为 1860 秒。不重启 BinRunner 或设备上的其他任务，不复用旧上传文件。

同一句柄依次运行 baseline、A、B、A、Reset、Reset。独立新句柄分别运行 A、B、默认全零 LoRA 基模作为参考。每次生成必须成功、文本非空且 token 数大于 1；切换结果必须匹配独立参考，两次 Reset 和独立零权重参考必须匹配 baseline。此 ST 验证 Set/Reset 后的生成结果，不证明 API 调用边界上的 KV 失效，因为 `Generate` 自身会重置状态。API 边界行为由现有 UT 覆盖。

设备上也检查将 adapter 当作基模构建、将基模当作 adapter 设置、空路径、截断的基模和 adapter、错误的 adapter ID 和损坏的 adapter metadata。设置失败后在原句柄上再次生成，并与失败前的 A 输出比较。runner 在本次设备目录内创建损坏文件并在退出时删除。

边界用例使用基模包中的真实 tokenizer 计算渲染后输入的 token 数，分别构造长度为 63、64、65 的输入。每个输入依次生成基模、A 和 Reset 结果，并比较 Reset 与基模。无法构造精确长度时用例失败，不以字符数替代 token 数。公开生成接口不返回 logits，门禁中也没有独立精度参考，因此这些用例不验证 logits 精度。

runner 输出带 `LORA_ST_RESULT` 加空格前缀的一行 JSON，包含每阶段状态、生成文本和相等性检查。Python 重新比较文本和任务颜色，不只相信检查标志。设备标准输出、标准错误先按原始字节归档到 `run_*/pytest/st_lora_runner*/device_stdout.log` 和 `device_stderr.log`，再解码检查，非法 UTF-8 会失败。上传和路径探测日志同目录保存；路径探测超时、启动失败或输出为非法 UTF-8 时测试失败，不回退路径。成功结果写入 `result.json`。成功或失败后均尝试使用 `br rm lora_st_<随机值>` 删除本次 UUID 设备目录，清理失败不覆盖原始失败原因。失败只输出简短原因，不展开含设备 ID 的子进程对象。这些归档可能包含设备 ID 和生成文本，应按测试数据权限保存。

仅运行此用例时，在同一容器环境中执行：

```bash
export MSLITE_LLM_ST_DEVICE=1 BR_UDID=DEVICE_9030_SN
mkdir -p /artifacts/lora_st
run_dir=$(mktemp -d /artifacts/lora_st/run_XXXXXXXX)
python -m pytest -v -s /path/to/lite_llm/tests/st/test_lora_full_chain.py \
  --package=/artifacts/mindspore-lite-llm-linux-x64-0.1.0.tar.gz \
  --model-dir=/models/lite_llm --platform=kirin9030 --br-port=8888 \
  --basetemp="$run_dir/pytest" --junitxml="$run_dir/results.xml"
```

单独调用 pytest 前，保留 DDK 的 `PYTHONPATH`、`LD_LIBRARY_PATH`，将 `kirin9030` 对应目录放在首位，并设置 `TE_PARALLEL_COMPILER=1`。完整门禁仍使用 `run_llm_st.sh`，同时执行原有 Qwen3 ST 和此 LoRA ST。
