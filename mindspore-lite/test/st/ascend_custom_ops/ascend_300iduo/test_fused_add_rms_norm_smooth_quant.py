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
"""FusedAddRmsNormSmoothQuant case matrix (Atlas 300I Duo).

Matrix: M sweep x smooth, H sweep, 3D leading dims, and the
``test_utils`` data patterns (zeros / tiny / huge / constant / mixed ...)
that drive the absmax, RMS and int8 quantisation edge paths. All shapes are
ND ports with H % 32 == 0 and row groups of 8 with ragged tails.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, gen, rel_err_metric, salted_rng, smoke_metrics

OP = "FusedAddRmsNormSmoothQuant"

Y_MAX_DIFF = 1
# Constant-magnitude patterns (every element of a row has the same |value|,
# either one sign or alternating) put whole columns on the SAME rounding
# boundary, so the +-1 LSB mismatch fraction is gamma-draw dependent and can
# legitimately pass a few percent either side of the threshold. Fully
# degenerate edge patterns (all-zero / near-zero / sign-of-zero) only report
# the ratio; for the alternating-sign pattern a loose bound is kept: Monte
# Carlo over 20k seed salts peaks at ~6.5% on this hardware chain while a
# broken rounding mode jumps to ~50%. Rounding-mode regressions affect every
# pattern, so the non-degenerate 5% gate still catches them.
Y_MISMATCH_RATIO = 0.05
PATTERN_RATIO_THRESHOLDS = {"alt": 0.10}
RATIO_EXEMPT_PATTERNS = ("zeros", "tiny", "constant", "ones", "neg_zero")
SCALE_REL_ERR = 5e-3


def _make(runtime, name, x_shape, hidden, use_smooth, pattern="normal", seed=0):
    """Build one case: device tensors, golden chain and accuracy gates."""
    x1 = gen(x_shape, pattern, seed)
    x2 = gen(x_shape, pattern, seed + 1)
    rng = salted_rng(seed + 2)
    gamma = rng.uniform(0.5, 1.5, hidden).astype(np.float16)
    smooth = rng.uniform(0.5, 1.5, hidden).astype(np.float16) if use_smooth else None
    eps = 1e-6

    t_x1 = runtime.tensor(x1, ACL_FORMAT_ND, "x1")
    t_x2 = runtime.tensor(x2, ACL_FORMAT_ND, "x2")
    t_g = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_s = runtime.tensor(smooth, ACL_FORMAT_ND, "smooth") if use_smooth else None
    t_res = runtime.out(x_shape, np.float16, ACL_FORMAT_ND, "res_out")
    t_y = runtime.out(x_shape, np.int8, ACL_FORMAT_ND, "y")
    t_ts = runtime.out(x_shape[:-1], np.float32, ACL_FORMAT_ND, "token_scale")
    args = [t_x1, t_x2, t_g, t_s, float(eps), t_res, t_y, t_ts]

    # golden follows the kernel chain: r in fp16, activation in fp16
    rows = int(np.prod(x_shape[:-1]))
    r16 = (x1.astype(np.float32) + x2.astype(np.float32)).astype(np.float16)
    r2 = r16.reshape(rows, hidden)
    rms = np.sqrt(np.mean(r2.astype(np.float32) ** 2, axis=-1, keepdims=True) + eps)
    n16 = (r2.astype(np.float32) / rms).astype(np.float16)
    n16 = (n16.astype(np.float32) * gamma.astype(np.float32)).astype(np.float16)
    if use_smooth:
        n16 = (n16.astype(np.float32) * smooth.astype(np.float32)).astype(np.float16)
    absmax = np.abs(n16).max(axis=-1, keepdims=True).astype(np.float32)
    ts_ref = (absmax / 127.0).reshape(x_shape[:-1])
    safe = np.where(absmax <= 1e-12, 1.0, absmax)
    prod = n16.astype(np.float32) * 127.0 / safe
    # NaN positions (fp16-overflow corners) quantise to 0 on the epsilon
    # path, same as the device; casting NaN straight to int8 is undefined.
    prod = np.where(np.isnan(prod), 0.0, prod)
    y_ref = np.clip(np.rint(prod), -128, 127)
    y_ref = y_ref.astype(np.int8).reshape(x_shape)
    res_ref = r16.reshape(x_shape)
    # Rows whose residual overflowed fp16 (huge / fp16_max patterns) have an
    # undefined device token_scale: the absmax reduction's behaviour on the
    # NaN entries is order-dependent (measured: 1 NaN among 2048 -> 0, half
    # the row NaN -> NaN). token_scale carries no numeric contract on those
    # rows, so the check compares only clean rows; y and res_out keep their
    # contracts (the multiplier path zeroes y, the residual non-finite masks
    # match).
    degenerate_rows = np.any(~np.isfinite(r2), axis=-1)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        res, y, ts = outs["res_out"], outs["y"], outs["token_scale"]
        # fp16 max + fp16 max legitimately overflows to inf; compare the finite
        # subset and require the same non-finite mask.
        fin = np.isfinite(res) & np.isfinite(res_ref)
        nan_mismatch = int(np.count_nonzero(np.isfinite(res) != np.isfinite(res_ref)))
        # |diff| cannot distinguish -0.0 from +0.0; gate the sign of zeros
        # explicitly (the neg_zero pattern depends on it).
        sign_mismatch = int(np.count_nonzero(np.signbit(res) != np.signbit(res_ref)))
        diff = np.abs(res.astype(np.float32)[fin]
                      - res_ref.astype(np.float32)[fin]) \
            if fin.any() else np.zeros(1, np.float32)
        yd = np.abs(y.astype(np.int32) - y_ref.astype(np.int32))
        # Fraction of mismatched elements: matches the metric name and the
        # 5% threshold semantics (equals mean() while every diff is 0/1).
        y_ratio = float(np.count_nonzero(yd)) / yd.size
        ts_clean = ts.reshape(-1)[~degenerate_rows]
        ts_ref_clean = ts_ref.reshape(-1)[~degenerate_rows]
        ts_rel, ts_ok, ts_nan = rel_err_metric(ts_clean, ts_ref_clean, SCALE_REL_ERR)
        return {
            "res_out_max_abs_err": (float(diff.max()),
                                    float(diff.max()) <= 0.0 and nan_mismatch == 0),
            "y_max_lsb_diff": (int(yd.max()), int(yd.max()) <= Y_MAX_DIFF),
            "y_mismatch_ratio": (
                y_ratio, y_ratio <= PATTERN_RATIO_THRESHOLDS.get(pattern, Y_MISMATCH_RATIO)
                or pattern in RATIO_EXEMPT_PATTERNS),
            "token_scale_max_rel_err": (ts_rel, ts_ok, f"<= {SCALE_REL_ERR}"),
            "token_scale_nonfinite_mismatch": (ts_nan, ts_nan == 0),
            # informational: overflow rows excluded from the token_scale gates
            "token_scale_degenerate_rows": (int(degenerate_rows.sum()), True),
            "res_out_sign_mismatch": (sign_mismatch, sign_mismatch == 0),
        }

    shape = "x" + "x".join(str(dim) for dim in x_shape)
    case = f"{name}__{shape}_s{int(use_smooth)}_{pattern}"
    # inf/nan smoke cases only assert completion: NaN payload bits need not
    # be stable across launches, so skip the bit-exact re-launch gate.
    return BaseCase(case, OP, args, [t_res, t_y, t_ts], shape, check,
                decode={"y": np.int8, "res_out": np.float16,
                        "token_scale": np.float32},
                seed=seed,
                refs={"res_out": res_ref, "y": y_ref, "token_scale": ts_ref},
                repeat_check=pattern not in ABNORMAL)


def cases(runtime):
    """Return the FusedAddRmsNormSmoothQuant case list."""
    specs = []
    # A. M sweep (row-group tails, small-M paths) x smooth
    for i, m_rows in enumerate((1, 2, 7, 8, 9, 13, 16, 32, 64, 127, 128, 256, 512)):
        for smooth in (False, True):
            specs.append({"name": f"m{m_rows}", "x_shape": (m_rows, 2048),
                          "hidden": 2048, "use_smooth": smooth, "seed": 100 + i})
    # B. H sweep (rowBlock 8/4/1 buckets)
    for i, hidden in enumerate((32, 64, 256, 512, 1024, 4096, 8192)):
        specs.append({"name": f"h{hidden}", "x_shape": (32, hidden), "hidden": hidden,
                      "use_smooth": True, "seed": 200 + i})
    # C. 3D leading dims
    for i, shape in enumerate(((2, 16, 1024), (3, 7, 512), (1, 1, 4096), (4, 8, 256))):
        for smooth in (False, True):
            specs.append({"name": "3d" + "x".join(map(str, shape)), "x_shape": shape,
                          "hidden": shape[-1], "use_smooth": smooth, "seed": 300 + i})
    # D. Data-pattern stress at a mid size
    for i, pat in enumerate(("zeros", "tiny", "large", "huge", "constant", "alt",
                             "mixed", "negative", "ones")):
        specs.append({"name": f"pat_{pat}", "x_shape": (32, 2048), "hidden": 2048,
                      "use_smooth": True, "pattern": pat, "seed": 400 + i})
    # E. Pattern stress on the ragged row-group path
    for i, pat in enumerate(("zeros", "tiny", "mixed")):
        specs.append({"name": f"tail_{pat}", "x_shape": (13, 1024), "hidden": 1024,
                      "use_smooth": False, "pattern": pat, "seed": 500 + i})
    # G. Common-shape sweep x smooth (row-group / H-bucket combinations)
    for i, (m_rows, hd) in enumerate(((255, 512), (257, 512), (1023, 256), (1024, 1024),
                                      (2048, 256), (4096, 32))):
        for smooth in (False, True):
            specs.append({"name": f"grid_m{m_rows}_h{hd}", "x_shape": (m_rows, hd),
                          "hidden": hd, "use_smooth": smooth, "seed": 700 + i})
    # H. Full data-pattern sweep on two shapes, incl. fp16 extremes and
    #    abnormal (inf/nan -> smoke only), with and without smooth.
    full_pats = ["zeros", "tiny", "small", "large", "huge", "constant", "alt",
                 "mixed", "ones", "negative", "fp16_max", "denorm", "neg_zero",
                 "spike", "row_zero", "inf", "nan"]
    for i, pat in enumerate(full_pats):
        specs.append({"name": f"pat2_{pat}", "x_shape": (32, 2048), "hidden": 2048,
                      "use_smooth": True, "pattern": pat, "seed": 800 + i})
        specs.append({"name": f"tail2_{pat}", "x_shape": (13, 1024), "hidden": 1024,
                      "use_smooth": False, "pattern": pat, "seed": 900 + i})
    out = [_make(runtime, seed=spec.pop("seed"), **spec) for spec in specs]
    # F. Documented rejection: H not a multiple of 32.
    out.append(_rejected(runtime, "reject_h48", (32, 48), 48, seed=600))
    return out


def _rejected(runtime, name, x_shape, hidden, seed):
    """A shape the tiling must refuse (GetWorkspaceSize != 0)."""
    x = gen(x_shape, "normal", seed)
    gamma = np.ones(hidden, np.float16)
    t_x1 = runtime.tensor(x, ACL_FORMAT_ND, "x1")
    t_x2 = runtime.tensor(x, ACL_FORMAT_ND, "x2")
    t_g = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_res = runtime.out(x_shape, np.float16, ACL_FORMAT_ND, "res_out")
    t_y = runtime.out(x_shape, np.int8, ACL_FORMAT_ND, "y")
    t_ts = runtime.out(x_shape[:-1], np.float32, ACL_FORMAT_ND, "token_scale")
    args = [t_x1, t_x2, t_g, None, 1e-6, t_res, t_y, t_ts]
    shape = "x".join(str(dim) for dim in x_shape)
    return BaseCase(name, OP, args, [], shape, lambda unused_outs: {},
                expect_error=True, seed=seed)
