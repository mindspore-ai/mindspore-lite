---
name: ascend-custom-op-unittest
description: 为 Ascend 自定义算子（tools/custom_kernels/ascend_ops/src/ascend_300iduo/）新增 CI 单算子用例（test/st/ascend_custom_ops/）。含完整步骤、可抄模板、场景覆盖检查表与踩坑实录（参数顺序陷阱、NaN 契约、软门限过拟合、pylint 门禁细则）。新增/适配算子用例前必读。
---

# Ascend 自定义算子单算子用例开发（Atlas 300I Duo）

## 目标与架构

为 `tools/custom_kernels/ascend_ops/src/ascend_300iduo/<op>/` 下的 AscendC 自定义算子补齐 **功能/精度/性能** 三种类型的 CI 用例。纯 numpy + ctypes 直调 CANN aclnn 接口，不依赖 MindSpore / MindSpore Lite / torch。

```
CI: run_benchmark_nets.sh
  → ascend_custom_ops/run_ascend_custom_ops.sh        # 安装 vendor、环境、入口
      → common/run.py --case-dir ascend_300iduo/      # 发现并执行 test_*.py
          ├── common/aclnn_runtime.py                 # AclnnRuntime + BaseCase（设备/流/张量/执行/计时/确定性）
          ├── common/test_utils.py                    # gen() 19 种数据模式 + ABNORMAL + 精度指标 + salted_rng
          └── ascend_300iduo/test_<op>.py             # ← 你要写的：每算子一个模块
```

**CI 零接入成本**：`run.py` 自动发现 `test_*.py`（导出 `OP` 和 `cases(runtime)`），文件放进去推上去即生效，无需改任何 shell/配置。Atlas 800I A2 等新 SoC 接入才需要在 `run_ascend_custom_ops.sh` 的 `soc_dir_of` 加一行映射。

## 前置条件

1. **内核已在 master**：`tools/custom_kernels/ascend_ops/src/ascend_300iduo/<op>/` 存在且 `build_all_ops.sh` 能构建出该算子（内核只在 ops 等分支的先等合入）。
2. 本地验证环境：`source $CANN/set_env.sh` 后
   `bash tools/custom_kernels/ascend_ops/build_all_ops.sh /tmp/vendor`（约 10 分钟），vendor 在 `/tmp/vendor/<soc_ver>/mslite_custom_ops`（`<soc_ver>` 为 Atlas 300I Duo 对应的 SoC 芯片版本目录）。

## 完整步骤（七步）

### ① 核对算子注册名与参数顺序（最高优先级）

- `OP` 必须与 vendor 的 `op_impl/ai_core/tbe/kernel/config/<soc_ver>/binary_info_config.json` 的 key 一致（即 `aclnn<Op>` 函数名）；
- **参数顺序以 vendor 包内 `op_api/include/aclnn_<op>.h` 的 GetWorkspaceSize 形参表为准，逐位数**——不要按"业界标准签名"想当然。实例：本仓库 PFA 的顺序是 `numKeyValueHeads → sparseMode → innerPrecise`（sparseMode 在前），与常见 PFA 相反，想当然对调会引入真 bug。

### ② 写 `test_<op>.py`（模板四要素）

参照同目录已有用例（`test_fused_gelu_tanh_nz.py` 最简）。骨架：

```python
import numpy as np
from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, gen, rel_err_metric, salted_rng, smoke_metrics

OP = "<OpName>"                      # ①核对过的注册名
TOL = ...                             # 门限常量，命名自释

def _make(runtime, name, <shape/option params>, pattern="normal", seed=0):
    """Build one case: device tensors, golden and accuracy gates."""  # ≥10行函数必须有docstring
    x1 = gen(shape, pattern, seed)                    # 一次生成
    t_x1 = runtime.tensor(x1, ACL_FORMAT_ND, "x1")   # 同一对象上设备
    t_y = runtime.out(out_shape, np.float16, ACL_FORMAT_ND, "y")
    ref = <numpy golden>(x1)                         # 同一对象做 golden
    def check(outs):
        if pattern in ABNORMAL:                       # inf/nan → 只验完成不验数值
            return smoke_metrics(outs)
        return {"<metric>": (value, bool(ok)), ...}   # (值, ok) / (值, (lo,hi,ok)) / (值, ok, "tol串")
    return BaseCase(name, OP, [t_x1, t_y], [t_y], shape_str, check,
                    decode={"y": np.float16},          # 非默认dtype/NZ才需要
                    seed=seed, refs={"y": ref})        # 失败dump需要，务必传

def cases(runtime):
    """<矩阵一句话描述>。"""
    return [_make(runtime, spec..., seed=BASE + i) for i, spec in enumerate(_SPECS)]
```

runtime 张量 API：`tensor`（ND 输入）/ `out`（输出）/ `tensor_nz`/`out_nz`（FRACTAL_NZ，自动打包）；
BaseCase 特殊标志按需：`expect_error=True`（tiling 应拒绝）、`repeat_check=False`（in-place 算子）、
`stress_fn`（soak 前复位钩子）、`decode`（NZ 反解/特殊读回）。

### ③ 场景矩阵设计（对照算子 README 的支持范围 + 检查表）

扫「支持范围」逐维建 spec；「不支持的场景」写成 `expect_error` 契约守卫（而非跳过）。
必查检查表（防遗漏，详见文末）：shape 边界 / 组合开关 / 19 种数据模式 / 确定性 / 拒绝 / 变长多 batch。

### ④ golden 与判据

- **一份数据两条路**：host 数组生成一次，同一对象既上设备又做 golden（杜绝二次 RNG 分叉）；
- 精度层级按算子语义选：矩阵乘类用 **fp64 累加** cast 回输出 dtype；复刻内核数值链的（量化类）**逐级复刻每个舍入点**（fp32 中间量 + 与内核同位的 fp16/int8 舍入）；
- **退化输入（NaN/inf/溢出行）必须显式定义契约**：numpy 的 `.max()` 传播 NaN，设备归约多为 fmax 且可能顺序依赖（实测 1 个 NaN/2048 → 0、半行 NaN → NaN，无法用 numpy 复刻）——这类行要么进 ABNORMAL 走 smoke，要么像 `test_fused_add_rms_norm_smooth_quant.py` 的 `degenerate_rows` 那样显式排除并加信息指标；
- 量化类（int8+token_scale）标准门限：**硬门禁 int8 ±1 LSB**、失配占比 ≤5%、token_scale 相对误差 ≤5e-3；fp16 输出类 nrmse ≤5e-3 / cosine ≥0.999；
- NaN→int8 的 `astype` 是 UB：golden 里显式 `np.where(np.isnan(prod), 0, prod)`。

### ⑤ 本地验证（不可跳过，顺序执行）

```bash
cd mindspore-lite/test/st/ascend_custom_ops
python3 common/run.py --case-dir ascend_300iduo --vendor /tmp/vendor/<soc_ver>/mslite_custom_ops \
    --device 0 --only <OpName>            # 单算子调通
python3 common/run.py --case-dir ... --list               # 确认模块被发现
# 随机看护至少 5 次全绿再收工（抓软门限过拟合/偶发）：
for i in 1 2 3 4 5; do python3 common/run.py ... --seed-mode random; done
```

失败时自动获得：算子全量日志回放 + npz dump（输入/输出/golden）+ `[DUMP-DATA]` 前 10 值 + `[DUMP] seed= seed_salt=`。
**用 `--seed-salt <盐>` 精确重放失败现场**（同 seed-salt 两次运行位级一致）；定位设备侧行为用一次性探针脚本
（构造小 BaseCase 直接 execute 后读回，别靠猜）。

### ⑥ lint 门禁（会被 CI 卡的细则）

- **≥10 行的函数必须有 docstring**（`docstring-min-length=10`，C0116 不在 filter 豁免内）；
- 禁行内 `pylint disable`——改代码或注册 `.jenkins/check/config/filter_pylint.txt`（路径带 `mindspore-lite/mindspore-lite/` 双前缀）；
- 尽可能单字母变量名（领域标准记号 q/k/v/x1/x2/y/s1/s2 可保留）；前导下划线参数名（`_outs`）也会被pylint规则卡；
- 仓库规范：全英文注释、不引用不存在的文件（如各算子 README 章节——内容转述）、不体现模型信息（部署 shape 泛化为"large-M long-K"类描述）、dict() → 字面量、用例名要编码形态差异（如 `_s0/_s1` 标 smooth，避免同名）、**代码不留 TODO**（用 "Excluded (kernel limitation): ..." 事实注释）。

### ⑦ 提交

改完跑 `bash scripts/pre_commit/githooks/pre-push`（AGENTS.md 强制流程）。

## 踩坑实录（全部实际发生过的）

| # | 坑 | 规避/判别 |
|---|---|---|
| 1 | aclnn 参数顺序想当然（PFA sparseMode/innerPrecise） | 以 autogen 头文件逐位数参 |
| 2 | spec 死键静默失效（`use_g=True` 无人消费，宣称的组合实际没测） | 只用已知键；不确定时 grep 消费点；跑完看 case tag 是否真的带上该维度 |
| 3 | numpy NaN 传播 vs 设备 fmax/顺序依赖归约 | 探针实测定契约，退化行显式排除或归 ABNORMAL |
| 4 | 软门限种子过拟合：常数类模式整列共享舍入边界，±1LSB 失配占比随抽签波动（实测 5.08%>5% 假失败） | 常数类模式（zeros/tiny/constant/ones/neg_zero）失配占比仅上报不门禁（`RATIO_EXEMPT_PATTERNS` 先例） |
| 5 | in-place stateRef 二次发射从脏 state 起步 → 确定性误报 | `repeat_check=False` + check 前 H2D 复位干净复跑（见 recurrent 的 `_fresh_result`） |
| 6 | inf/nan smoke 用例被逐字节复跑判死（NaN payload 位不稳定） | `repeat_check=pattern not in ABNORMAL` |
| 7 | `expect_error` 吞掉运行时故障（任何异常都算"拒绝成功"） | 只认 GetWorkspaceSize 阶段拒绝（已内置）；"意外被接受"要 FAIL |
| 8 | CANN kernel cache 不感知源码变化：改了内核重建仍装旧件，出现诡异 FAIL | 清 `~/atc_data/kernel_cache/<SoC>/` 后重建；怀疑时先比对时间戳 |
| 9 | aclOpExecutor 不可复用（二次复用 MTE DDR 越界） | 框架已每次重建+销毁；自己写探针时同样别复用 |
| 10 | NZ 端口：需逻辑形状+分形存储形状双注册，不足 16 要零填充 | 用 `tensor_nz/out_nz`，勿手拼 |
| 11 | 多 batch 全等长 → 内核读错每批长度检不出 | 至少 1 个变长 lengths 用例（如 `[1,3]`），accepted-token 用 distinct_slots 与首槽配对 |
| 12 | spike 模式 3D 形状下按 shape[-2] 分行把尖峰打乱 | 通用模式按最后一维划分；attention 类按量化布局 `[M,H*D]` 每 token 一尖峰再转回 |
| 13 | `gen` 的 fp16 clip 会把 inf 压成 60000、fp16_max 压掉饱和角 | 已修（inf/fp16_max 绕过 clip）；新模式要注意与收尾处理的交互 |
| 14 | vendor 布局：老包 `tbe/config`（无 binary_info_config.json）必现 EZ1009 | 用本仓库重新构建的 vendor；EZ1009 先查 vendor 布局/ASCEND_CUSTOM_OPP_PATH |

## 场景覆盖检查表（每算子逐项打勾）

- [ ] **shape**：最小合法边、对齐边界（16/32/64/128 的倍数与非倍数）、chunk/桶位/瓦片边界、超上限 clamp、大 shape、3D 前导维、rank 上限、部署真实投影 shape（泛化命名）
- [ ] **组合开关**：可选输入有/无（bias/smooth/mask/g/gk…）、layout/GQA-MHA 头数关系、双向/多批量广播、scale 变体
- [ ] **数据模式**：12 常规（normal/zeros/tiny/small/large/huge/constant/alt/mixed/ones/negative/normal1）+ 7 极端（fp16_max/denorm/neg_zero/spike/row_zero/inf/nan，后两个走 smoke）
- [ ] **确定性**：默认双次逐位比对（in-place 除外）；偶发疑虑加 `--stress N`
- [ ] **拒绝（expect_error）**：文档化的非法形状/dtype，断言 tiling 拒绝
- [ ] **变长/多 batch**：不等长 actual_seq_lengths、状态槽同/独立、accepted-token 组合
- [ ] **用例名唯一且自释**（编码 shape/开关/模式，避免同名与检索困难）

## 输出契约（写 check 时对齐）

- 成功：全静默——每算子一行 `Op: N/N pass`、`Time(s)` 通过情况表、`Time(us)` 性能表（每 case 的 median 发射耗时）；
- 失败：该算子全量日志（fd 级捕获，CANN C 库报错在内）+ dump 三件套；
- `[PERF]` 只报告不断言（权威内核计时是 msprof Task Duration）；`--iters` 下界 1、`--stress` 下界 0 由框架校验。

## 环境速查

- 本机 300I Duo + CANN：`/home/<cann-path>/cann-9.2.0`；测试 vendor 备份：`/tmp/vendor_master`（失效就重建）；
- `run.py` 全参数：`--case-dir --vendor --device --iters --warmup --stress --only --case-filter --list --log-dir --env --seed-mode {fixed,random} --seed-salt`；
- CI 入口 seed 默认 random（`CUSTOM_OPS_SEED_MODE=fixed` 可切回），seed值打印在日志头。
