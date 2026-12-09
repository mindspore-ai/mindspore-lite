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
"""FusedAttnOutTransposeQuant single-operator case matrix (Atlas 300I Duo,
pure Vector path).

Operator semantics:
    a[m, h*128+d]  = attn[h, m, d] * smooth_scale[h*128+d]   # bit-equivalent
                     # when smooth is absent
    absmax[m]      = max_j |a[m, j]|
    token_scale[m] = absmax[m] / 127
    y[m, j]        = round_int8(a[m, j] * 127 / absmax[m])   # absmax <= 1e-12
                     # quantises the whole row to 0

Covered forms:
  1. H=1  (n=128) without smooth
  2. H=8  (n=1024) with smooth
  3. H=32 (n=4096) with smooth
  4. H=1, M=8193: beyond the fold2d uint16 srcGap limit, taking the plain
     per-head copy-back fallback path
  5. H=2  (n=256) without smooth (small-n boundary)
  6. H=8, M=21: M not a multiple of 8 (scalar flush-out branch of a ragged
     final row group)

Accuracy contract: int8 max +-1 LSB, mismatch ratio <= 5%, token_scale
relative error <= 5e-3. The golden replicates the kernel's numeric chain:
act = fp16(attn * smooth) (fp32 multiply, one fp16 rounding), absmax taken
over the fp16 act then divided by 127 in fp32; the quantisation multiplier is
half(127/absmax), multiplied with the fp16 act with a single rounding, then
rounded to int8.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, gen, rel_err_metric, salted_rng, smoke_metrics

OP = "FusedAttnOutTransposeQuant"

HEAD_DIM = 128       # D is fixed at 128 (tiling hard check)
Y_MAX_DIFF = 1       # int8 max +-1 LSB
# Constant-row patterns (all-identical rows) put whole columns on the SAME
# rounding boundary, so the +-1 LSB mismatch fraction is smooth-draw-dependent
# and can sit a few percent either side of the threshold; for those patterns
# the +-1 LSB hard gate is the contract and the ratio is reported only.
Y_MISMATCH_RATIO = 0.05
RATIO_EXEMPT_PATTERNS = ("zeros", "tiny", "constant", "ones", "neg_zero")
SCALE_REL_ERR = 5e-3
# The same epsilon the kernel's DynamicQuant uses: with absmax <= 1e-12 the
# quantisation multiplier becomes 0 (whole output row 0).
QUANT_EPS = 1e-12


def _golden(attn, smooth):
    """Produce y / token_scale references along the kernel's numeric path."""
    heads = int(np.prod(attn.shape[:-2]))
    m, d = attn.shape[-2], attn.shape[-1]
    # [H, M, D] -> [M, H, D]: rows are tokens, columns folded head-first
    # into h*D+d.
    act = attn.reshape(heads, m, d).transpose(1, 0, 2)
    if smooth is not None:
        # fp16 vector Mul: fp32 internal precision + one fp16 rounding
        act = (act.astype(np.float32) *
               smooth.astype(np.float32).reshape(1, heads, d)).astype(np.float16)
    act = np.ascontiguousarray(act.reshape(m, heads * d))

    act32 = act.astype(np.float32)
    absmax = np.abs(act32).max(axis=-1)                       # per token across heads/lanes
    ts_ref = (absmax / 127.0).astype(np.float32)
    # kernel: quantMul = fp32(127/absmax) (0 when absmax <= eps), the Muls
    # scalar demoted to fp16
    qmul = np.where(absmax > QUANT_EPS, 127.0 / np.maximum(absmax, QUANT_EPS), 0.0)
    qmul = qmul.astype(np.float16).astype(np.float32)
    prod = (act32 * qmul[:, None]).astype(np.float16)         # one fp16 rounding
    # Overflow lanes (fp16_max x smooth): absmax is inf, the multiplier is 0
    # and inf * 0 = NaN; the device zeroes those lanes, so pin the golden to
    # 0 explicitly instead of relying on the undefined NaN -> int8 cast.
    prod = np.where(np.isnan(prod), np.float16(0.0), prod)
    y_ref = np.clip(np.rint(prod.astype(np.float32)), -128, 127).astype(np.int8)
    return y_ref, ts_ref


def _make(runtime, name, heads, m, use_smooth, pattern="normal", seed=0):
    """Build one case: device tensors, golden chain and accuracy gates."""
    rng = salted_rng(seed)
    if pattern == "spike":
        # One spike per TOKEN (the quantisation row), not per (head, token):
        # build in the [M, H*D] layout then fold back to [H, M, D].
        token_major = gen((m, heads * HEAD_DIM), pattern, seed)
        attn = token_major.reshape(m, heads, HEAD_DIM).transpose(1, 0, 2).copy()
    else:
        attn = gen((heads, m, HEAD_DIM), pattern, seed)
    n = heads * HEAD_DIM
    smooth = (rng.uniform(0.5, 1.5, n).astype(np.float16) if use_smooth else None)

    t_attn = runtime.tensor(attn, ACL_FORMAT_ND, "attn")
    t_smooth = runtime.tensor(smooth, ACL_FORMAT_ND, "smooth_scale") if use_smooth else None
    t_y = runtime.out((m, n), np.int8, ACL_FORMAT_ND, "y")
    t_ts = runtime.out((m,), np.float32, ACL_FORMAT_ND, "token_scale")

    # aclnn positional args: attn, smoothScaleOptional, yOut, tokenScaleOut
    args = [t_attn, t_smooth, t_y, t_ts]

    y_ref, ts_ref = _golden(attn, smooth)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        y = outs["y"]
        ts = outs["token_scale"]
        diff = np.abs(y.astype(np.int32) - y_ref.astype(np.int32))
        ratio = float(np.count_nonzero(diff)) / diff.size
        ts_rel, ts_ok, ts_nan = rel_err_metric(ts, ts_ref, SCALE_REL_ERR)
        return {
            "y_max_lsb_diff": (int(diff.max()), int(diff.max()) <= Y_MAX_DIFF),
            "y_mismatch_ratio": (ratio, ratio <= Y_MISMATCH_RATIO
                                         or pattern in RATIO_EXEMPT_PATTERNS),
            "token_scale_max_rel_err": (ts_rel, ts_ok, f"<= {SCALE_REL_ERR}"),
            "token_scale_nonfinite_mismatch": (ts_nan, ts_nan == 0),
        }

    shape = f"attn({heads},{m},{HEAD_DIM})n={n}smooth={int(use_smooth)}"
    # inf/nan smoke cases only assert completion: NaN payload bits need not
    # be stable across launches, so skip the bit-exact re-launch gate.
    return BaseCase(name, OP, args, [t_y, t_ts], shape, check,
                decode={"y": np.int8, "token_scale": np.float32},
                seed=seed, refs={"y": y_ref, "token_scale": ts_ref},
                repeat_check=pattern not in ABNORMAL)


PATTERNS = ["normal", "zeros", "tiny", "large", "huge", "constant", "alt",
            "mixed", "negative", "ones"]


def cases(runtime):
    """Matrix: H sweep x smooth, M sweep, data patterns, boundary edges
    plus one tiling-rejection case."""
    specs = []

    def add(name, heads, m, smooth, pattern="normal"):
        specs.append({"name": name, "heads": heads, "m": m, "use_smooth": smooth,
                      "pattern": pattern, "seed": 400 + len(specs)})

    # A. H sweep at M=64 (n = 128..4096; n>2048 needs n % 256 == 0)
    for heads in (1, 2, 4, 8, 16, 32):
        for smooth in (False, True):
            add(f"h{heads}_m64_s{int(smooth)}", heads, 64, smooth)
    # B. M sweep at H=8 (incl. M>8192 plain fallback and ragged 8-row groups)
    for m in (1, 7, 8, 9, 21, 128, 1024, 4096, 8192, 8193):
        add(f"h8_m{m}", 8, m, True)
    # C. Data patterns at the nominal shape
    for pat in PATTERNS:
        add(f"h8_pat_{pat}", 8, 64, True, pat)
    # D. Data patterns on the M>8192 plain fallback path
    for pat in ("zeros", "tiny", "large", "mixed"):
        add(f"h1_m8193_{pat}", 1, 8193, False, pat)
    # E. Ragged 8-row group x H (smooth off; _s0 keeps the name clear of
    # B's smooth-on h8_m21)
    for heads in (1, 2, 8, 32):
        add(f"h{heads}_m21_s0", heads, 21, False)
    # E2. Extreme / abnormal inputs (inf/nan -> smoke only)
    for pat in ("fp16_max", "denorm", "neg_zero", "spike", "row_zero",
                "inf", "nan"):
        add(f"h8_x_{pat}", 8, 64, True, pat)
        add(f"h1_m8193_{pat}", 1, 8193, False, pat)
    # E3. Common shapes x smooth (H x M grid)
    for (heads, m) in ((4, 8), (4, 512), (8, 512), (16, 128), (16, 512),
                       (32, 128), (32, 1024), (2, 4096)):
        for smooth in (False, True):
            add(f"grid_h{heads}_m{m}_s{int(smooth)}", heads, m, smooth)
    # E4. Additional (H, M) combinations x smooth
    for (heads, m) in ((2, 1024), (4, 4096), (8, 2048), (16, 2048), (32, 2048),
                       (4, 8192), (8, 8192), (2, 8193)):
        add(f"grid2_h{heads}_m{m}", heads, m, True)
    for (heads, m, smooth) in ((1, 1, True), (2, 9, True), (4, 21, True),
                               (8, 129, False), (16, 1023, True),
                               (32, 4095, True), (1, 8192, True)):
        add(f"grid2b_h{heads}_m{m}", heads, m, smooth)
    # F0. Boundary: M=8192 (fold2d) vs 8193 (plain), n=2048 vs 2304
    for (heads, m, smooth) in ((16, 8192, True), (16, 8193, True),
                               (18, 64, False), (16, 64, True)):
        add(f"h{heads}_m{m}_edge", heads, m, smooth)
    # F. M sweep at H=32 (largest n, two-stage vcgmax reduction)
    for m in (1, 8, 21, 512, 8193):
        add(f"h32_m{m}", 32, m, True)
    # G. Data patterns at H=32 (n = 4096)
    for pat in ("zeros", "tiny", "large", "constant", "mixed"):
        add(f"h32_pat_{pat}", 32, 64, False, pat)
    out = [_make(runtime, seed=spec.pop("seed"), **spec) for spec in specs]
    # H. Documented rejection: n = 2176 > 2048 and n % 256 != 0
    out.append(_rejected(runtime, "reject_h17_n2176", heads=17, m=64, seed=690))
    return out


def _rejected(runtime, name, heads, m, seed):
    attn = gen((heads, m, HEAD_DIM), "normal", seed)
    t_attn = runtime.tensor(attn, ACL_FORMAT_ND, "attn")
    t_y = runtime.out((m, heads * HEAD_DIM), np.int8, ACL_FORMAT_ND, "y")
    t_ts = runtime.out((m,), np.float32, ACL_FORMAT_ND, "token_scale")
    args = [t_attn, None, t_y, t_ts]
    return BaseCase(name, OP, args, [], f"attn({heads},{m},{HEAD_DIM})",
                lambda unused_outs: {}, expect_error=True, seed=seed)
