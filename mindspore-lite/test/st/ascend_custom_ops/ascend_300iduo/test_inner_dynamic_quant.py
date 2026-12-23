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
"""InnerDynamicQuant single-operator case matrix (Atlas 300I Duo).

Per-token symmetric dynamic quantization on ND inputs:
    scale[r] = max(abs(x[r])) / 127      fp32, flat [RoundUp8(rows)], zero padded
    y[r]     = round(x[r] * 127 / max)   int8, same shape as x

x is fp16 or fp32 with rank >= 2 and H = shape[-1] a multiple of 32.
smooth_scales and group_index are optional and reserved (ignored by the
kernel); dst_type is fixed to 2 (DT_INT8). Three kernel paths are selected by
the tiling key: align (whole row fits the UB), unalign (ragged row tail and/or
small row counts), and large (whole row no longer fits eight rows in the UB,
column chunked).

The golden reproduces the kernel numeric chain rather than an ideal formula:
row absmax is reduced in fp32, scale is raw_max * fp32(1/127), and the
multiplier is fp32(127) / raw_max. For fp16 x the kernel multiplies in fp16, so
tiny / denorm rows overflow the multiplier to inf; CAST_ROUND on this target
saturates +/-inf to the int8 bounds and casts 0 * inf (NaN) to 0, which the
golden mirrors explicitly. For fp32 x the multiply is fp32, followed by the
fp16 staging cast and the int8 CAST_ROUND. Gates follow the quantisation
contract: y within +-1 LSB, mismatch ratio <= 5% (reported only for constant
row patterns whose values share a rounding boundary), scale relative error
<= 5e-3, and zero padding beyond the row count.

Matrix: align / ragged-tail / large-path shape grid including the whole-row fit
boundaries (H 5472 -> 5504 fp16, H 3200 -> 3232 fp32), 3D/4D leading dims,
reserved optional input on/off combinations, all data patterns on align and
tail paths plus edge patterns on the large path, and GetWorkspaceSize
contract rejections (H not a multiple of 32, H == 0, rank 1, dst_type != 2,
unsupported x dtype / NZ format).
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, PATTERNS, gen, rel_err_metric, smoke_metrics

OP = "InnerDynamicQuant"

Y_MAX_DIFF = 1
Y_MISMATCH_RATIO = 0.05
RATIO_EXEMPT_PATTERNS = ("zeros", "tiny", "constant", "ones", "neg_zero")
SCALE_REL_ERR = 5e-3
SCALE_ROW_ALIGN = 8
QUANT_EPSINON = 1e-12
MAX_QUANT = np.float32(127.0)
INV_MAX_QUANT = np.float32(1.0) / MAX_QUANT
DTYPE_TAG = {np.float16: "fp16", np.float32: "fp32"}

LARGE_PATTERNS = ("normal", "zeros", "tiny", "large", "mixed", "spike",
                  "row_zero", "fp16_max", "inf", "nan")

FP16_SHAPES = (
    ("align", (1024, 512)),
    ("align_minh", (192, 32)),
    ("tail_rows", (13, 512)),
    ("tail_single", (1, 896)),
    ("tail_wide", (1000, 64)),
    ("three_d", (2, 16, 512)),
    ("four_d", (2, 3, 5, 128)),
    ("fit_max", (32, 5472)),
    ("large_edge", (32, 5504)),
    ("large_rows", (13, 6144)),
    ("large_even", (32, 8192)),
    ("large_3d", (2, 5, 5504)),
    ("large_wide", (4, 11008)),
)

FP32_SHAPES = (
    ("align", (960, 512)),
    ("align_minh", (192, 32)),
    ("tail_rows", (13, 512)),
    ("tail_single", (1, 896)),
    ("tail_wide", (1000, 64)),
    ("three_d", (2, 16, 512)),
    ("four_d", (2, 3, 5, 128)),
    ("fit_max", (32, 3200)),
    ("large_edge", (32, 3232)),
    ("large_rows", (13, 5120)),
    ("large_even", (32, 4096)),
    ("large_3d", (2, 5, 4096)),
    ("large_wide", (4, 8192)),
)


def _golden(x, dtype):
    """Replicate the kernel chain: fp32 row absmax, scale and cast rounding."""
    x_shape = x.shape
    width = x_shape[-1]
    rows = int(np.prod(x_shape[:-1]))
    xf = x.astype(np.float32).reshape(rows, width)
    row_max = np.abs(xf).max(axis=-1).astype(np.float32)
    scale_ref = (row_max * INV_MAX_QUANT).astype(np.float32)
    safe = np.where(row_max > QUANT_EPSINON, row_max, np.float32(1.0))
    mult = np.where(row_max > QUANT_EPSINON,
                    MAX_QUANT / safe, np.float32(0.0)).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        if dtype == np.float16:
            xf = xf.astype(np.float16).astype(np.float32)
            mh = mult.astype(np.float16).astype(np.float32)
            prod = (xf * mh[:, None]).astype(np.float16).astype(np.float32)
        else:
            prod = (xf * mult[:, None]).astype(np.float16).astype(np.float32)
        y_ref = np.clip(np.rint(prod), -128.0, 127.0)
        y_ref = np.nan_to_num(y_ref, nan=0.0).astype(np.int8).reshape(x_shape)
    return y_ref, scale_ref


def _make(runtime, name, x_shape, dtype, pattern="normal", smooth=False,
          group=False, seed=0):
    """Build one case: device tensors, kernel-chain golden and accuracy gates."""
    x_shape = tuple(x_shape)
    x = gen(x_shape, pattern, seed, dtype)
    rows = int(np.prod(x_shape[:-1]))
    scale_len = (rows + SCALE_ROW_ALIGN - 1) // SCALE_ROW_ALIGN * SCALE_ROW_ALIGN

    t_x = runtime.tensor(x, ACL_FORMAT_ND, "x")
    t_smooth = None
    t_group = None
    if smooth:
        t_smooth = runtime.tensor(np.ones(x_shape[-1], dtype=dtype),
                                  ACL_FORMAT_ND, "smooth_scales")
    if group:
        t_group = runtime.tensor(np.arange(rows, dtype=np.int32),
                                 ACL_FORMAT_ND, "group_index")
    t_y = runtime.out(x_shape, np.int8, ACL_FORMAT_ND, "y")
    t_scale = runtime.out((scale_len,), np.float32, ACL_FORMAT_ND, "scale")

    y_ref, scale_ref = _golden(x, dtype)

    def check(outs):
        """Compare decoded int8 y and fp32 scale against the golden gates."""
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        y = outs["y"]
        diff = np.abs(y.astype(np.int32) - y_ref.astype(np.int32))
        ratio = float(np.count_nonzero(diff)) / diff.size
        scale_out = outs["scale"].reshape(-1)
        rel, rel_ok, bad = rel_err_metric(scale_out[:rows], scale_ref,
                                          SCALE_REL_ERR)
        pad = scale_out[rows:]
        pad_err = float(np.abs(pad).max()) if pad.size else 0.0
        return {
            "y_max_lsb_diff": (int(diff.max()), int(diff.max()) <= Y_MAX_DIFF),
            "y_mismatch_ratio": (ratio,
                                 ratio <= Y_MISMATCH_RATIO
                                 or pattern in RATIO_EXEMPT_PATTERNS,
                                 f"<= {Y_MISMATCH_RATIO}"),
            "scale_max_rel_err": (rel, rel_ok, f"<= {SCALE_REL_ERR}"),
            "scale_nonfinite_mismatch": (bad, bad == 0),
            "scale_padding_zero": (pad_err, pad_err == 0.0),
        }

    opts = ("_s1" if smooth else "") + ("_g1" if group else "")
    shape = "x".join(str(dim) for dim in x_shape)
    case_name = f"{name}__{shape}_{DTYPE_TAG[dtype]}_{pattern}{opts}"
    return BaseCase(case_name, OP,
                    [t_x, t_smooth, t_group, 2, t_y, t_scale],
                    [t_y, t_scale], f"{shape}_{DTYPE_TAG[dtype]}", check,
                    decode={"y": np.int8, "scale": np.float32},
                    seed=seed, refs={"y": y_ref, "scale": scale_ref},
                    repeat_check=pattern not in ABNORMAL)


def cases(runtime):
    """Matrix: path shape grid, reserved optionals, data patterns, rejections."""
    specs = []

    def add(name, shape, dtype, **kwargs):
        specs.append({"name": name, "x_shape": shape, "dtype": dtype,
                      "seed": 1000 + len(specs), **kwargs})

    # A. Shape / alignment grid for both dtypes and all three kernel paths.
    for dtype, entries in ((np.float16, FP16_SHAPES), (np.float32, FP32_SHAPES)):
        for label, shape in entries:
            add(f"grid_{label}", shape, dtype)

    # B. Reserved optional inputs present/absent on tail, align and large paths.
    for dtype in (np.float16, np.float32):
        large_shape = (8, 5504) if dtype == np.float16 else (8, 4096)
        add("opt_smooth_tail", (13, 512), dtype, smooth=True)
        add("opt_group_align", (192, 32), dtype, group=True)
        add("opt_both_large", large_shape, dtype, smooth=True, group=True)

    # C. Full data-pattern sweep on the align and tail paths, edge patterns on
    #    the large path (column-chunk reduction and row padding coverage).
    for dtype, align_shape, large_shape in (
            (np.float16, (272, 256), (8, 5504)),
            (np.float32, (96, 512), (8, 4096))):
        for pattern in PATTERNS:
            add("pat_align", align_shape, dtype, pattern=pattern)
            add("pat_tail", (13, 512), dtype, pattern=pattern)
        for pattern in LARGE_PATTERNS:
            add("pat_large", large_shape, dtype, pattern=pattern)

    out = [_make(runtime, seed=spec.pop("seed"), **spec) for spec in specs]
    # D. Contract rejections observed at GetWorkspaceSize.
    out.extend([
        _rejected(runtime, "reject_h48_fp16", (32, 48), np.float16, seed=9000),
        _rejected(runtime, "reject_h48_fp32", (32, 48), np.float32, seed=9001),
        _rejected(runtime, "reject_h0_fp16", (32, 0), np.float16, seed=9002),
        _rejected(runtime, "reject_rank1", (512,), np.float16, seed=9003),
        _rejected(runtime, "reject_dst_type1", (32, 512), np.float16,
                  dst_type=1, seed=9004),
        _rejected(runtime, "reject_x_int8", (32, 512), np.int8, seed=9005),
        _rejected(runtime, "reject_x_nz", (32, 512), np.float16,
                  x_nz=True, seed=9006),
    ])
    return out


def _rejected(runtime, name, x_shape, dtype, dst_type=2, x_nz=False, seed=0):
    """Build a contract violation whose GetWorkspaceSize must return an error."""
    x_shape = tuple(x_shape)
    rows = int(np.prod(x_shape[:-1])) if len(x_shape) >= 2 else 1
    scale_len = (rows + SCALE_ROW_ALIGN - 1) // SCALE_ROW_ALIGN * SCALE_ROW_ALIGN
    if dtype == np.int8:
        x = np.ones(x_shape, np.int8)
    else:
        x = gen(x_shape, "normal", seed, dtype)
    t_x = runtime.tensor_nz(x, 16, "x") if x_nz \
        else runtime.tensor(x, ACL_FORMAT_ND, "x")
    t_y = runtime.out(x_shape, np.int8, ACL_FORMAT_ND, "y")
    t_scale = runtime.out((scale_len,), np.float32, ACL_FORMAT_ND, "scale")
    shape = "x".join(str(dim) for dim in x_shape)
    return BaseCase(name, OP, [t_x, None, None, dst_type, t_y, t_scale], [],
                    shape, lambda unused_outs: {}, expect_error=True, seed=seed)
