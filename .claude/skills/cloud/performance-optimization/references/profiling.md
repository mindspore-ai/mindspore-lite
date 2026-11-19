# Profiling 采集：`mslite.Profiler`（Ascend）

本文只回答一件事：**怎么在 Python 里划一段采集窗口，把 Ascend profiling 数据采下来**，供性能优化的「先量后改」环节使用。

阅读边界：

- 参数细节（每个开关的语义、异常文案、返回值）以 `mindspore-lite/python/api/profiler.py` 的 docstring 与 API 文档为准，本文不重复抄写；
- `msprof` 包裹二进制的采集法、summary 导出与排错，见 [get_profiling_data.md](../../open-source-model-migration/references/get_profiling_data.md)；
- 采到数据之后怎么定位热点、怎么改一处再验证，见 [other_opt_methods.md](other_opt_methods.md) 与 [../SKILL.md](../SKILL.md)。

## 1. 三种采集方式怎么选

| 场景 | 用什么 | 理由 |
|---|---|---|
| 只采某一段业务（如只采 decode）、多模型共用一个窗口、按轮次反复开关 | **`mslite.Profiler`** | 窗口由 Python 显式控制，不绑模型生命周期 |
| 完全不想改代码、整进程采集、或要采多进程 | `msprof` 包裹 `$Benchmark` / 推理脚本 | 外部工具，零侵入 |
| 只能改 Context、希望框架按模型 `Load → Finalize` 自动启停 | `[ascend_context] profiling_config_file` | 框架老路径，窗口等于模型生命周期 |

> ⚠️ 三者最终都落在**同一个进程级 CANN 采集会话**上，**不能并用**：
>
> - `Profiler` 活跃时再让模型带上 `profiling_config_file`，框架侧 `aclprofInit` 失败，`build_from_file` 直接报 `Profiling init failed`；
> - 反过来先配了 JSON 再 `Profiler.start()`，会抛 `RuntimeError: ... aclprofInit failed with ret ...`，文案里会点名 `profiling_config_file` 与外部 `msprof`。

## 2. 最小用法

一个窗口覆盖多个模型（JSON 配置做不到的形态）：

```python
import mindspore_lite as mslite

profiler = mslite.Profiler(output="./prof_decode", aic_metrics="PipeUtilization")
profiler.set_device_ids([0])          # 跑在几号卡就写几号；默认取 ASCEND_RT_VISIBLE_DEVICES，未设为 [0]
profiler.start()
try:
    encoder.predict(encoder_inputs)
    decoder.predict(decoder_inputs)
finally:
    profiler.stop()                   # 内部已 finalize，返回即落盘
```

上下文管理器 + 每轮一个新目录（示例脚本实际使用的形态）：

```python
for round_index in range(3):
    with mslite.Profiler(output="./prof_round_%d" % round_index, profiler_level=0, hccl=True) as profiler:
        profiler.set_mask(acl_api=False, aicore_metrics=True, task_time_l0=True)   # 可选，不调就用 level 默认值
        profiler.set_device_ids([0])
        model.predict(inputs)
```

要点：

- `output` 在构造时创建并校验；**一个对象的输出目录固定**，每轮想换目录就新建对象（对象关闭后 `atexit` 钩子会注销，不会滞留）；
- `stop()` 内部已做 `aclprofStop → aclprofDestroyConfig → aclprofFinalize`，**返回即数据可解析**，不需要手动再 finalize；
- 同一对象可反复 `start()/stop()`；嵌套 `start()` 只计数，最外层 `stop()` 才真正收尾，`close()` 一次折叠所有嵌套窗口；
- 需要「采集失败不影响业务」时，只捕获 `RuntimeError`（库缺失、会话冲突），**参数写错（`TypeError`/`ValueError`）要让它抛**，否则会静默产出空目录。

## 3. 参数与掩码（只给映射）

构造签名：`Profiler(output, aic_metrics="PipeUtilization", profiler_level=1, hccl=False, l2=False)`

`profiler_level` 是掩码简写，默认 `1`：

| level | mask | 含义 |
|---|---|---|
| 0 | `0x003` | ACL_API + task_time |
| 1 | `0x007` | 上者 + AICORE_METRICS（**默认**） |
| 2 | `0x107` | 上者 + runtime_api（与框架 JSON 默认组合一致） |
| 3 | `0x19F` | 上者 + L2 + AICPU + msprofTx |

`hccl=True` 再叠 `0x020`，`l2=True` 再叠 `0x010`。

`set_mask` 可精确控制以下 10 个开关（也可用 `profiler.mask` 读回当前值）：

| 开关名 | 位 | 开关名 | 位 |
|---|---|---|---|
| `acl_api` | `0x0001` | `hccl` | `0x0020` |
| `task_time` | `0x0002` | `training_trace` | `0x0040` |
| `aicore_metrics` | `0x0004` | `msproftx` | `0x0080` |
| `aicpu` | `0x0008` | `runtime_api` | `0x0100` |
| `l2` | `0x0010` | `task_time_l0` | `0x0800` |

三条规则：**可选**（不调用就用 `profiler_level` 的默认值）、**原子**（一个开关名写错，整次调用都不生效）、**必须在 `start()` 之前**调用（窗口创建时掩码已固定，窗口内改只影响下一轮）。

`aic_metrics` 取值：`ArithmeticUtilization` / `PipeUtilization`（默认）/ `Memory` / `MemoryL0` / `ResourceConflictRatio` / `MemoryUB` / `None`，拼错直接 `ValueError`，不会静默回落。

## 4. 窗口与设备语义

- **进程级唯一会话**：同进程第二个活跃 `Profiler` 会直接报 `another profiling session is already running in this process`，不要试图并行开两个对象。
- **设备号语义**：`set_device_ids` 支持 `int` / `list[int]` / `tuple[int]`（单个 `int` 等价于单元素列表，重复 id 会去重）。默认取 `ASCEND_RT_VISIBLE_DEVICES` 的**原值**——CANN 允许非连续取值（`2,3` 就是 2、3 号卡，不做 `0..N-1` 重编号）；该变量未设置时为 `[0]`。
- **CI / 多卡机器**：`conftest.py` 会把 `--device_id` 注入到 `ASCEND_DEVICE_ID`，而 `ASCEND_RT_VISIBLE_DEVICES` 可能未设置。模型跑在几号卡，就 `set_device_ids([几])`，否则窗口采不到该设备的 task 数据。
- **多 rank（TP/CP）/ 多进程**：**每个进程各建一个对象**，不跨进程共享；输出目录带上 rank（如 `prefill_r0`）。
- **数据布局**：`<output>/<时间戳>/device_<id>/` 与 `<output>/<时间戳>/host/`，一个窗口对应一个时间戳目录。

## 5. 五个高频坑

| 现象 | 原因 | 处置 |
|---|---|---|
| 目录里只有 `host/`，没有 `device_<id>/` | 设备号与业务实际运行的卡不一致 | 显式 `set_device_ids([device_id])`；`stop()` 时若只产出 host 会打 WARNING 提示 |
| `RuntimeError: ... aclprofInit failed with ret ...` | 同进程已有采集会话（框架的 `profiling_config_file`、外部 `msprof`、或另一个 `Profiler`） | 只保留一种采集方式；确认上一个对象已 `stop()`/`close()` |
| 采集目录为空或没有时间戳子目录 | 窗口没走到 `stop()`（异常退出/进程被 kill），或误以为 `start()` 就落盘 | 用 `try/finally` 或 `with`；`stop()` 返回后数据才完整 |
| GE 模型采不到「GE 自己的」图级信息 | `Profiler` 只开进程级 `aclprof` 会话，**不设置** `ge.exec.profilingMode` | 设备侧 task 数据能采到（真机已验证）；要 GE 原生 profiling 选项请走 `profiling_config_file`，二者不要同时开 |
| `set_mask` / `set_device_ids` 调了但当前窗口没变化 | 在窗口打开期间调用的，只对下一轮生效 | 把这两步放在 `start()` 之前 |

补充：GE 模型 + `[ascend_context] profiling_config_file` 这条组合在 A2 真机上**不产出任何数据**（GE 把 `profiler` 节点原样透传给 `ge.exec.profilingOptions`，与 ACL 的 schema 不同，且不像 `aclprofInit` 会创建输出目录），需要 GE 侧配置时先用 `msprof` 包裹验证，不要默认它能工作。

## 6. 取数与解析

```bash
ls ./prof_decode                       # 一个窗口一个时间戳目录
ls ./prof_decode/<时间戳>              # device_0  host
```

导出与解析沿用 `msprof`，对时间戳目录执行（`--model-id` 报 invalid 时按报错里给出的候选值填，详见 [get_profiling_data.md](../../open-source-model-migration/references/get_profiling_data.md) §4 / §6.1）：

```bash
msprof export summary -dir ./prof_decode/<时间戳> --model-id=<id> --iteration-id=<N>
ls ./prof_decode/<时间戳>/mindstudio_profiler_output
```

优先看三个文件：`op_statistic_*.csv`（算子耗时占比，先找大头）、`op_summary_*.csv`（单算子明细、shape 与耗时）、`task_time_*.csv`（时间片，判断是否被 TransData / 同步等待占据）。

## 7. 与示例脚本的对应

`mindspore-lite/examples/base_models/qwen3_8b/infer_qwen3_8b_mslite_tp_prof.py` 是完整参考实现：

- `_make_profiler(prof_dir, phase, rank_id)`：prefill 与 decode 各一个对象，输出 `<prof_dir>/prefill_r{rank}` 与 `<prof_dir>/decode_r{rank}`；
- 掩码：`profiler_level=0` + `hccl=True` 再 `set_mask(acl_api=False, task_time=True, aicore_metrics=True, task_time_l0=True)`，得到历史掩码 `0x826`（TASK_TIME、AICORE_METRICS、HCCL_TRACE、TASK_TIME_L0）；
- 窗口只包住计时的那一次 prefill 与 decode 循环，build / warmup 在窗口外；
- `_start_profiler` / `_stop_profiler` 捕获 `RuntimeError` 降级为「不采集」，`finally` 保证窗口一定收尾。

## 8. 自检清单

- [ ] 窗口只覆盖要解释的那段业务，build / warmup 不在窗口内
- [ ] 业务跑在几号卡，`set_device_ids` 就写几号（CI 上尤其容易漏）
- [ ] 没有同时配置 `profiling_config_file` 或外层 `msprof`
- [ ] `stop()` / `close()` 一定被执行（`with` 或 `try/finally`）
- [ ] 落盘目录里既有 `device_<id>/` 又有 `host/`，且时间戳目录数量等于窗口轮数
- [ ] 采集失败只降级、不中断推理；参数错误则应当直接报错
