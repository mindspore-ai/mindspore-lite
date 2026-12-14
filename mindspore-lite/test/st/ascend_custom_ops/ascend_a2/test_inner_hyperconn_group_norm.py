#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""InnerHyperconnGroupNorm single-operator case matrix (Atlas 800I A2).

Per-stream RMS normalization of the last dimension. ``cols = ns * group_size``
is split into ``ns`` contiguous ``group_size``-lane streams, each normalized
with its own gamma slice:

    sq_s   = f32(x_s) * f32(x_s)
    sum_s  = tree-reduce(sq_s)                    # halving-interval Add, 64-lane
    rstd_s = 1 / sqrt(sum_s * (1/group_size) + eps)   # Sqrt then Div, not Rsqrt
    out_s  = bf16(f32(x_s) * rstd_s * f32(gamma_s))   # single final rounding

The golden mirrors that chain: bf16 inputs upcast exactly, the squares folded
with the kernel's halving-interval Add order (tail fold first, then Add down to
a 64-lane window), the fp32 avg-factor / eps / Sqrt / Div chain, the
``(x * rstd) * gamma`` apply order and one bf16 RNE rounding at the end. The
inner 64-lane ``WholeReduceSum`` order is emulated with a balanced halving tree;
its residual is far below the bf16 output quantum, so nrmse is the gate.

The matrix covers:

  A. deployment shapes: prefill [1,4608,8192], decode [1,64,8192], the odd
     37-row shape, and the ns=8 (group_size=1024) variant.
  B. boundaries: group_size 64 / 192 / 320 / 4096, numStreams 1 / 16, rows
     1 / 8 / 9, the largest cols that fits the 192 KiB UB with one stream,
     a rank-1 and a rank-4 input.
  C. tiling rejections: group size below 64, not 64-aligned, cols not a
     multiple of the group, numStreams above 16, gamma rank/length, UB
     overflow and a non-bf16 input dtype.
  D. data patterns: zeros, constant, zero rows, tiny / small (eps-dominated),
     denormal, large / huge, mixed, spike, alternating, negative gamma,
     denormal-scale gamma, eps=0 / large eps, plus inf/nan (ABNORMAL:
     completion only).

cosine is gated only when the reference RMS clears the shared 1e-6 floor; on
subnormal-scale output nrmse is authoritative.
"""
from dataclasses import dataclass
from typing import Optional

import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, smoke_metrics

OP = "InnerHyperconnGroupNorm"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 1e-2
COSINE_TOL = 0.999
COSINE_FLOOR = 1e-6
DEFAULT_EPS = 1e-6
RED_LANES = 64
# The harness keeps every case's device buffers alive until the runtime closes,
# so each case is capped and the suite stays inside one card.
MAX_DEVICE_BYTES = 96 * 1024 * 1024


@dataclass(frozen=True)
class MakeParams:
    """Optional knobs for one accuracy case (keeps ``_make`` under max-args)."""

    eps: float = DEFAULT_EPS
    x_pattern: str = "normal"
    gamma_pattern: str = "normal"
    seed: int = 0


@dataclass(frozen=True)
class RejectParams:
    """Optional knobs for one rejection case (keeps ``_reject`` under max-args)."""

    gamma_shape: Optional[tuple] = None
    x_dtype: object = BF16
    seed: int = 0


def _window_reduce64(window):
    """Balanced halving tree over the 64-lane fold-down window.

    The kernel hands that window to ``WholeReduceSum``; its internal tree is
    not observable from the sources, but any summation order of 64 positive
    fp32 squares stays within a few 1e-7 relative of this one -- far below the
    bf16 output quantum the case gates on.
    """
    lane = window.shape[-1]
    while lane > 1:
        half = lane // 2
        window = window[..., :half] + window[..., half:lane]
        lane = half
    return window[..., 0]


def _stream_sum(x_f, base, group_size):
    """fp32 sum of squares of one stream in the kernel's reduce order."""
    x_s = x_f[:, base:base + group_size]
    sq = x_s * x_s
    if group_size > RED_LANES:
        body = 1 << (int(group_size).bit_length() - 1)
        tail = group_size - body
        if tail:
            # ReduceSumHalfInterval: fold the non-power-of-two tail first.
            sq[:, :tail] = sq[:, :tail] + sq[:, body:body + tail]
        while body > RED_LANES:
            body //= 2
            sq[:, :body] = sq[:, :body] + sq[:, body:2 * body]
    return _window_reduce64(sq[:, :RED_LANES])


def _golden(x, gamma, group_size, eps):
    """fp32 reference following the kernel's arithmetic chain, bf16 output."""
    shape = x.shape
    cols = shape[-1]
    rows = int(np.prod(shape[:-1]))
    x_f = np.ascontiguousarray(x.astype(np.float32)).reshape(rows, cols)
    gamma_f = gamma.astype(np.float32)
    out_f = np.empty((rows, cols), dtype=np.float32)
    avg = np.float32(1.0) / np.float32(group_size)
    for stream in range(cols // group_size):
        base = stream * group_size
        sums = _stream_sum(x_f, base, group_size)
        means = sums * avg
        rstd = np.float32(1.0) / np.sqrt(means + np.float32(eps))
        rstd = rstd.astype(np.float32)
        x_s = x_f[:, base:base + group_size]
        out_f[:, base:base + group_size] = \
            (x_s * rstd[:, None]) * gamma_f[base:base + group_size]
    return out_f.reshape(shape).astype(BF16)


def _make(runtime, name, shape, group_size, params=None):
    """Build one accuracy case: device tensors, golden and nrmse/cosine gates."""
    params = MakeParams() if params is None else params
    shape = tuple(shape)
    cols = shape[-1]
    if cols % group_size:
        raise ValueError(f"case {name}: cols {cols} not divisible by {group_size}")
    if int(np.prod(shape)) * 2 > MAX_DEVICE_BYTES:
        raise ValueError(f"case {name} exceeds the per-case device budget")
    x = gen(shape, params.x_pattern, params.seed, BF16)
    gamma = gen((cols,), params.gamma_pattern, params.seed + 1, BF16)
    abnormal = any(pat in ABNORMAL for pat in (params.x_pattern, params.gamma_pattern))
    ref = None if abnormal else _golden(x, gamma, group_size, params.eps)

    t_x = runtime.tensor(x, ACL_FORMAT_ND, "hyper_input")
    t_gamma = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_out = runtime.out(shape, BF16, ACL_FORMAT_ND, "normed")

    def check(outs):
        if abnormal:
            return smoke_metrics(outs)
        out = outs["normed"].astype(np.float32)
        ref_f = ref.astype(np.float32)
        err = nrmse(out, ref_f)
        metrics = {"nrmse": (err, err <= NRMSE_TOL)}
        # cosine() floors its denominator, so it says nothing once the
        # reference energy is below the floor; nrmse carries those cases.
        if float(np.sqrt(np.mean(ref_f * ref_f))) >= COSINE_FLOOR:
            sim = cosine(out, ref_f)
            metrics["cosine"] = (sim, sim >= COSINE_TOL)
        return metrics

    return BaseCase(name, OP, [t_x, t_gamma, group_size, params.eps, t_out], [t_out],
                    f"shape={shape}_g{group_size}_eps={params.eps:g}", check,
                    decode={"normed": BF16}, repeat_check=not abnormal,
                    seed=params.seed, refs=None if ref is None else {"normed": ref})


def _no_metrics(outs):
    """Rejection cases are asserted by the harness; no metric can be checked."""
    del outs
    return {}


def _reject(runtime, name, shape, group_size, params=None):
    """Build one tiling-rejection case from explicit, possibly illegal inputs."""
    params = RejectParams() if params is None else params
    shape = tuple(shape)
    cols = shape[-1]
    gamma_len = tuple(params.gamma_shape) if params.gamma_shape is not None else (cols,)
    t_x = runtime.tensor(gen(shape, "normal", params.seed, params.x_dtype),
                         ACL_FORMAT_ND, "hyper_input")
    t_gamma = runtime.tensor(gen(gamma_len, "normal", params.seed + 1, BF16),
                             ACL_FORMAT_ND, "gamma")
    t_out = runtime.out(shape, BF16, ACL_FORMAT_ND, "normed")
    return BaseCase(name, OP, [t_x, t_gamma, group_size, DEFAULT_EPS, t_out], [t_out],
                    f"reject_shape={shape}_g{group_size}", _no_metrics,
                    decode={"normed": BF16}, expect_error=True, seed=params.seed)


def _accuracy_cases(runtime):
    """Deployment shapes, tiling boundaries and the data-pattern sweep."""
    return [
        # ------------------------------------------------ A. deployment shapes
        _make(runtime, "a01_prefill_4608x8192_g2048", (1, 4608, 8192), 2048,
              params=MakeParams(seed=701)),
        _make(runtime, "a02_decode_64x8192_g2048", (1, 64, 8192), 2048,
              params=MakeParams(seed=702)),
        _make(runtime, "a03_odd_37x8192_g2048", (37, 8192), 2048,
              params=MakeParams(seed=703)),
        _make(runtime, "a04_ns8_64x8192_g1024", (1, 64, 8192), 1024,
              params=MakeParams(gamma_pattern="ones", seed=704)),

        # ------------------------------------------------------ B. boundaries
        _make(runtime, "b01_gs64_ns1_min", (8, 64), 64,
              params=MakeParams(seed=705)),
        _make(runtime, "b02_gs64_ns16_max", (8, 1024), 64,
              params=MakeParams(seed=706)),
        _make(runtime, "b03_gs192_tail_fold", (8, 384), 192,
              params=MakeParams(seed=707)),
        _make(runtime, "b04_gs320_tail_fold", (5, 640), 320,
              params=MakeParams(seed=708)),
        _make(runtime, "b05_rank1_rows1", (2048,), 2048,
              params=MakeParams(seed=709)),
        _make(runtime, "b06_rows8_block_cap", (8, 2048), 2048,
              params=MakeParams(seed=710)),
        _make(runtime, "b07_rows9_partial_block", (9, 2048), 2048,
              params=MakeParams(seed=711)),
        _make(runtime, "b08_cols12160_max_ub", (12160,), 12160,
              params=MakeParams(seed=712)),
        _make(runtime, "b09_gs4096_ns2", (4, 8192), 4096,
              params=MakeParams(seed=713)),
        _make(runtime, "b10_rank4_flat_rows", (2, 3, 5, 256), 64,
              params=MakeParams(seed=714)),

        # -------------------------------------------------- C. data patterns
        _make(runtime, "c01_zeros", (16, 2048), 2048,
              params=MakeParams(x_pattern="zeros", seed=720)),
        _make(runtime, "c02_constant", (8, 2048), 2048,
              params=MakeParams(x_pattern="constant", gamma_pattern="ones",
                                seed=721)),
        _make(runtime, "c03_row_zero", (8, 2048), 2048,
              params=MakeParams(x_pattern="row_zero", seed=722)),
        _make(runtime, "c04_tiny_eps", (8, 2048), 2048,
              params=MakeParams(x_pattern="tiny", seed=723)),
        _make(runtime, "c05_small_eps_balance", (8, 2048), 2048,
              params=MakeParams(x_pattern="small", seed=724)),
        _make(runtime, "c06_denorm", (8, 2048), 2048,
              params=MakeParams(x_pattern="denorm", seed=725)),
        _make(runtime, "c07_large", (8, 2048), 2048,
              params=MakeParams(x_pattern="large", seed=726)),
        _make(runtime, "c08_huge", (8, 2048), 2048,
              params=MakeParams(x_pattern="huge", gamma_pattern="large",
                                seed=727)),
        _make(runtime, "c09_mixed", (8, 2048), 2048,
              params=MakeParams(x_pattern="mixed", gamma_pattern="mixed",
                                seed=728)),
        _make(runtime, "c10_spike", (8, 2048), 2048,
              params=MakeParams(x_pattern="spike", seed=729)),
        _make(runtime, "c11_alt", (8, 2048), 2048,
              params=MakeParams(x_pattern="alt", gamma_pattern="alt", seed=730)),
        _make(runtime, "c12_negative_gamma", (8, 2048), 2048,
              params=MakeParams(gamma_pattern="negative", seed=731)),
        _make(runtime, "c13_denorm_gamma", (8, 64), 64,
              params=MakeParams(gamma_pattern="denorm", seed=732)),
        _make(runtime, "c14_eps_zero", (8, 2048), 2048,
              params=MakeParams(eps=0.0, seed=733)),
        _make(runtime, "c15_eps_large", (8, 2048), 2048,
              params=MakeParams(eps=1e-2, x_pattern="tiny", seed=734)),
        _make(runtime, "c16_inf", (8, 2048), 2048,
              params=MakeParams(x_pattern="inf", seed=735)),
        _make(runtime, "c17_nan", (8, 2048), 2048,
              params=MakeParams(x_pattern="nan", seed=736)),
    ]


def _reject_cases(runtime):
    """Tiling-rejection contracts: illegal extents, attrs and input shapes."""
    return [
        _reject(runtime, "r01_gs32_below_min", (4, 2048), 32),
        _reject(runtime, "r02_gs96_not_64_aligned", (4, 192), 96),
        _reject(runtime, "r03_cols_not_multiple_gs", (4, 2048), 192),
        _reject(runtime, "r04_ns17_over_cap", (4, 1088), 64),
        _reject(runtime, "r05_gamma_rank2", (4, 2048), 2048,
                params=RejectParams(gamma_shape=(1, 2048))),
        _reject(runtime, "r06_gamma_len_mismatch", (4, 2048), 2048,
                params=RejectParams(gamma_shape=(2112,))),
        _reject(runtime, "r07_ub_overflow_cols32768", (1, 32768), 32768),
        _reject(runtime, "r08_input_fp16_dtype", (4, 2048), 2048,
                params=RejectParams(x_dtype=np.float16)),
        # Just past the true UB boundary (b08 is the accepted edge): the fixed
        # buffers include gammaB and an ns*64-fp32 Brcb fill, so 13888 does not
        # fit even with one 13888-wide row per core.
        _reject(runtime, "r09_ub_overflow_cols13888", (13888,), 13888),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    return _accuracy_cases(runtime) + _reject_cases(runtime)
