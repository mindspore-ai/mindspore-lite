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
"""FusedCausalConvUpdate single-operator case matrix (Atlas 800I A2).

Short-block causal depthwise conv update for linear-attention decode.  With
``x [B, C, T]``, ``weight [C, K]``, ``bias [C]`` and a running
``state [B, C, K]`` (K taps, oldest first), the operator rebuilds the window

    window   = concat(state[..., 1:], x)              # K-1 + T entries
    y[t]     = silu( (window[t : t+K] * weight).sum(-1) + bias )
    state_out = window[T-1 : T+K-1]                   # last K entries

The K taps of a channel are the contiguous axis of ``weight``/``state``; the
kernel tiles channels by 128 (so C must be a non-zero multiple of 128), K must
be 4 and T is capped at 8.  ``state`` is read-only: the new ring-buffer content
is returned in a separate ``state_out`` tensor whose values are an exact copy of
the corresponding window entries (bf16 in, bf16 out, no arithmetic).

Numeric chain reproduced by the golden, round point by round point:

  * each tap product is rounded to bf16 (the eager bf16 Mul),
  * the four bf16 products are accumulated in fp32, the sum is rounded to
    bf16 (torch ``sum`` returns bf16),
  * the bias add is an fp32 add of two bf16 values rounded to bf16,
  * SiLU is fp32 ``x * (1 / (1 + exp(-x)))`` rounded to bf16 at the output.

The matrix covers:

  A. deployment shapes: 2048/4096-channel one-token decode and the 4/8-token
     short blocks, plus a multi-batch decode.
  B. boundaries: C at the 128 single-tile minimum, three tiles, a wide 8192
     channel count (64 units), T over its [1, 8] range, and 64 batches so the
     unit count exceeds the AIV core count.
  C. state content variants: all-zero (fresh history), denormal, signed zero,
     spike, constant and large history, including a T=4 case where the whole
     state is overwritten by the new tokens.
  D. data patterns: zeros in x/weight/bias, tiny, large, huge, mixed, spike,
     alternating, negative, constant and zero-row inputs, plus inf/nan
     (ABNORMAL: completion only).
  E. tiling rejections: T out of range, K other than 4, C not a multiple of
     128, mismatched weight/state vectors, and an fp16 input.

``y`` is gated by nrmse (cosine only above the shared 1e-6 RMS floor);
``state_out`` is additionally required to match the golden bit for bit, since
it is a pure copy of bf16 window entries.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, smoke_metrics

OP = "FusedCausalConvUpdate"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 2e-2
COSINE_TOL = 0.999
COSINE_FLOOR = 1e-6
# The harness keeps every case's device buffers alive until the runtime closes,
# so each case is capped and the suite stays inside one card.
MAX_DEVICE_BYTES = 96 * 1024 * 1024


def _round_bf16(values):
    """Round an fp32 array to bf16 and upcast back to fp32 (one RNE point)."""
    return np.asarray(values, dtype=np.float32).astype(BF16).astype(np.float32)


def _golden(x, weight, bias, state):
    """fp32 reference replicating the kernel's per-tap bf16 rounding chain."""
    taps = weight.shape[-1]
    win = np.empty(state.shape[:2] + (taps - 1 + x.shape[-1],),
                   dtype=np.float32)
    win[..., :taps - 1] = state.astype(np.float32)[..., 1:]
    win[..., taps - 1:] = x.astype(np.float32)
    w_f = weight.astype(np.float32)
    bias_f = bias.astype(np.float32)
    conv = np.empty(x.shape, dtype=np.float32)
    for t in range(x.shape[-1]):
        acc = None
        for k in range(taps):
            prod = _round_bf16(win[..., t + k] * w_f[..., k])
            acc = prod if acc is None else acc + prod
        # The eager sum is a bf16 tensor, so the bias add sees a bf16 value.
        acc = _round_bf16(acc) + bias_f
        conv[..., t] = _round_bf16(acc)
    # SiLU in fp32; the overflow corner (very negative conv) must not warn.
    with np.errstate(over="ignore", invalid="ignore"):
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-conv))
    y = (conv * sig).astype(BF16)
    token = x.shape[-1]
    state_out = win[..., token - 1:token - 1 + taps].astype(BF16)
    return y, state_out


def _raw_bits(values):
    """Raw 16-bit patterns of a bf16 array, for a bit-exact compare."""
    return np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.uint16)


def _make_check(ref_y, ref_state):
    """Accuracy gate: nrmse on both outputs, bit-exact state ring-buffer copy."""
    def check(outs):
        metrics = {}
        for name, ref in (("y", ref_y), ("state_out", ref_state)):
            got = outs[name].astype(np.float32)
            ref_f = ref.astype(np.float32)
            err = nrmse(got, ref_f)
            metrics[f"{name}_nrmse"] = (err, err <= NRMSE_TOL)
            # cosine() floors its denominator, so it says nothing once the
            # reference energy is below the floor; nrmse carries those cases.
            if float(np.sqrt(np.mean(ref_f * ref_f))) >= COSINE_FLOOR:
                sim = cosine(got, ref_f)
                metrics[f"{name}_cosine"] = (sim, sim >= COSINE_TOL)
        match = float(np.mean(_raw_bits(outs["state_out"])
                              == _raw_bits(ref_state)))
        metrics["state_out_bit_exact"] = (match, match == 1.0)
        return metrics
    return check


def _make(runtime, name, b, c, t, x_pattern="normal", w_pattern="normal",
          b_pattern="normal", s_pattern="normal", seed=0):
    """Build one accuracy case: device tensors, golden and accuracy gates."""
    x_shape = (b, c, t)
    w_shape = (c, 4)
    b_shape = (c,)
    s_shape = (b, c, 4)
    elems = (int(np.prod(x_shape)) + int(np.prod(w_shape)) + c
             + int(np.prod(s_shape)))
    # y mirrors x and state_out mirrors state, so the device footprint is 2x.
    nbytes = 2 * elems * 2
    if nbytes > MAX_DEVICE_BYTES:
        raise ValueError(f"case {name} needs {nbytes} bytes, over the budget")
    x = gen(x_shape, x_pattern, seed, BF16)
    w = gen(w_shape, w_pattern, seed + 1, BF16)
    bias = gen(b_shape, b_pattern, seed + 2, BF16)
    state = gen(s_shape, s_pattern, seed + 3, BF16)
    abnormal = any(pat in ABNORMAL
                   for pat in (x_pattern, w_pattern, b_pattern, s_pattern))
    refs = None
    if not abnormal:
        ref_y, ref_state = _golden(x, w, bias, state)
        refs = {"y": ref_y, "state_out": ref_state}
    t_x = runtime.tensor(x, ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(w, ACL_FORMAT_ND, "weight")
    t_b = runtime.tensor(bias, ACL_FORMAT_ND, "bias")
    t_s = runtime.tensor(state, ACL_FORMAT_ND, "state")
    t_y = runtime.out(x_shape, BF16, ACL_FORMAT_ND, "y")
    t_so = runtime.out(s_shape, BF16, ACL_FORMAT_ND, "state_out")
    check = smoke_metrics if abnormal else _make_check(
        refs["y"], refs["state_out"])
    tag = f"{name}__B{b}_C{c}_T{t}"
    if abnormal:
        tag += f"_{x_pattern}_{w_pattern}_{b_pattern}_{s_pattern}"
    return BaseCase(tag, OP, [t_x, t_w, t_b, t_s, t_y, t_so], [t_y, t_so],
                    f"B{b}_C{c}_T{t}", check,
                    decode={"y": BF16, "state_out": BF16},
                    repeat_check=not abnormal, seed=seed, refs=refs)


def _no_metrics(outs):
    """Rejection cases are judged by ``expect_error`` and never reach accuracy."""
    del outs
    return {}


def _reject(runtime, name, x_shape, w_shape, b_len, s_shape, seed=0):
    """Build one tiling-rejection case from explicit, possibly illegal shapes."""
    x_shape = tuple(x_shape)
    s_shape = tuple(s_shape)
    t_x = runtime.tensor(gen(x_shape, "normal", seed, BF16),
                         ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(gen(tuple(w_shape), "normal", seed + 1, BF16),
                         ACL_FORMAT_ND, "weight")
    t_b = runtime.tensor(gen((b_len,), "normal", seed + 2, BF16),
                         ACL_FORMAT_ND, "bias")
    t_s = runtime.tensor(gen(s_shape, "normal", seed + 3, BF16),
                         ACL_FORMAT_ND, "state")
    t_y = runtime.out(x_shape, BF16, ACL_FORMAT_ND, "y")
    t_so = runtime.out(s_shape, BF16, ACL_FORMAT_ND, "state_out")
    tag = f"{name}__x{'x'.join(str(d) for d in x_shape)}"
    return BaseCase(tag, OP, [t_x, t_w, t_b, t_s, t_y, t_so], [t_y, t_so],
                    "reject", _no_metrics,
                    decode={"y": BF16, "state_out": BF16},
                    expect_error=True, seed=seed)


def _reject_dtype(runtime, name, seed=0):
    """An fp16 x: the op def registers bf16 only, so the launch is refused."""
    c, t = 256, 1
    t_x = runtime.tensor(gen((1, c, t), "normal", seed, np.float16),
                         ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(gen((c, 4), "normal", seed + 1, BF16),
                         ACL_FORMAT_ND, "weight")
    t_b = runtime.tensor(gen((c,), "normal", seed + 2, BF16),
                         ACL_FORMAT_ND, "bias")
    t_s = runtime.tensor(gen((1, c, 4), "normal", seed + 3, BF16),
                         ACL_FORMAT_ND, "state")
    t_y = runtime.out((1, c, t), BF16, ACL_FORMAT_ND, "y")
    t_so = runtime.out((1, c, 4), BF16, ACL_FORMAT_ND, "state_out")
    return BaseCase(f"{name}__x_fp16", OP,
                    [t_x, t_w, t_b, t_s, t_y, t_so], [t_y, t_so],
                    "reject_x_fp16", _no_metrics,
                    decode={"y": BF16, "state_out": BF16},
                    expect_error=True, seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------------ A. deployment shapes
        {"name": "a01_decode_c2048_t1", "b": 1, "c": 2048, "t": 1},
        {"name": "a02_decode_c4096_t1", "b": 1, "c": 4096, "t": 1},
        {"name": "a03_block_c2048_t4", "b": 1, "c": 2048, "t": 4},
        {"name": "a04_block_c1024_t8", "b": 1, "c": 1024, "t": 8},
        {"name": "a05_batch4_c512_t2", "b": 4, "c": 512, "t": 2},

        # ------------------------------------------------ B. boundaries
        # C = 128 is the single-tile minimum; 384 spans three tiles; 8192 is
        # a wide channel count (64 units).  T sweeps its [1, 8] range, T = 8
        # builds the longest window (11 entries) and T = 4 replaces the whole
        # state from x.  B = 64 gives more units than there are AIV cores.
        {"name": "b01_c128_min_t1", "b": 1, "c": 128, "t": 1},
        {"name": "b02_c384_three_tiles_t3", "b": 1, "c": 384, "t": 3},
        {"name": "b03_c128_t8_max_window", "b": 2, "c": 128, "t": 8},
        {"name": "b04_many_units_b64_c128", "b": 64, "c": 128, "t": 1},
        {"name": "b05_c8192_wide_t5", "b": 1, "c": 8192, "t": 5},
        {"name": "b06_c256_t7", "b": 1, "c": 256, "t": 7},

        # ------------------------------------ C. state content variants
        {"name": "c01_state_zeros", "b": 1, "c": 2048, "t": 1,
         "s_pattern": "zeros"},
        {"name": "c02_state_denorm", "b": 1, "c": 1024, "t": 1,
         "s_pattern": "denorm"},
        {"name": "c03_state_neg_zero", "b": 1, "c": 1024, "t": 1,
         "s_pattern": "neg_zero"},
        {"name": "c04_state_spike", "b": 1, "c": 1024, "t": 1,
         "s_pattern": "spike"},
        {"name": "c05_state_constant", "b": 1, "c": 1024, "t": 1,
         "s_pattern": "constant"},
        {"name": "c06_state_large_t4", "b": 1, "c": 1024, "t": 4,
         "s_pattern": "large"},

        # -------------------------------------------- D. data patterns
        {"name": "d01_x_zeros", "b": 1, "c": 256, "t": 2,
         "x_pattern": "zeros"},
        {"name": "d02_weight_zeros", "b": 1, "c": 256, "t": 2,
         "w_pattern": "zeros"},
        {"name": "d03_bias_zeros", "b": 1, "c": 256, "t": 2,
         "b_pattern": "zeros"},
        {"name": "d04_tiny_x_weight", "b": 1, "c": 256, "t": 1,
         "x_pattern": "tiny", "w_pattern": "tiny"},
        {"name": "d05_large_x", "b": 1, "c": 256, "t": 2,
         "x_pattern": "large"},
        {"name": "d06_huge_x_weight", "b": 1, "c": 256, "t": 1,
         "x_pattern": "huge", "w_pattern": "large"},
        {"name": "d07_mixed_x_weight", "b": 1, "c": 256, "t": 2,
         "x_pattern": "mixed", "w_pattern": "mixed"},
        {"name": "d08_spike_x", "b": 1, "c": 256, "t": 2,
         "x_pattern": "spike"},
        {"name": "d09_alt_x_weight", "b": 1, "c": 256, "t": 2,
         "x_pattern": "alt", "w_pattern": "alt"},
        {"name": "d10_negative_x_bias", "b": 1, "c": 256, "t": 2,
         "x_pattern": "negative", "b_pattern": "negative"},
        {"name": "d11_constant_all", "b": 1, "c": 256, "t": 2,
         "x_pattern": "constant", "w_pattern": "constant",
         "b_pattern": "constant", "s_pattern": "constant"},
        {"name": "d12_row_zero_x", "b": 1, "c": 256, "t": 2,
         "x_pattern": "row_zero"},
        {"name": "d13_inf_x", "b": 1, "c": 256, "t": 2,
         "x_pattern": "inf"},
        {"name": "d14_nan_weight", "b": 1, "c": 256, "t": 2,
         "w_pattern": "nan"},
    ]


def _rejects(runtime):
    """Tiling-rejection contracts: illegal extents, shapes and dtypes."""
    return [
        # T is capped at 8.
        _reject(runtime, "r01_t9_over_max", (1, 128, 9), (128, 4), 128,
                (1, 128, 4)),
        # T must be positive.
        _reject(runtime, "r02_t0_empty", (1, 128, 0), (128, 4), 128,
                (1, 128, 4)),
        # The tap count is fixed at K = 4.
        _reject(runtime, "r03_k3_not_four", (1, 128, 2), (128, 3), 128,
                (1, 128, 3)),
        _reject(runtime, "r04_k5_not_four", (1, 128, 2), (128, 5), 128,
                (1, 128, 5)),
        # C must be a non-zero multiple of the 128-channel tile (192 is a
        # multiple of 16 but only 1.5 tiles).
        _reject(runtime, "r05_c192_not_128_multiple", (1, 192, 2), (192, 4),
                192, (1, 192, 4)),
        # weight rows must equal C.
        _reject(runtime, "r06_weight_rows_mismatch", (1, 256, 2), (128, 4),
                256, (1, 256, 4)),
        # state batch must match x batch.
        _reject(runtime, "r07_state_batch_mismatch", (2, 256, 2), (256, 4),
                256, (3, 256, 4)),
        _reject_dtype(runtime, "r08_x_fp16_dtype"),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_make(runtime, seed=900 + i, **spec)
             for i, spec in enumerate(_specs())]
    return built + _rejects(runtime)
