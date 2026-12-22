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
"""FusedRmsNormSilu single-operator case matrix (Atlas 300I Duo Vector).

Fused RMSNorm + SiLU on fp16 NC1HWC0 tensors:
    denom16 = fp16(max(sqrt_fp32(sum_c x16^2), 1e-12))
    div16   = fp16(x16 / denom16)
    t16     = fp16(div16 * gamma16)          # gamma = pre-folded -(scale*gamma)
    e       = exp_fp32(float(t16))
    sig16   = fp16(-1 / (1 + e))             # kernel onesF = -1.0f
    y16     = fp16(t16 * sig16)

Coverage: exact Qwen-Image-2.1 VAE decoder scenarios (C=288 H=W=266/520,
C=144 H=W=520), 4D descriptor fallback, channel/spatial/tail sweep, UB
double->single-buffer fallback, gamma polarity/magnitude semantics, 19 input
patterns, determinism soak, and the documented rejection matrix.  Golden
reproduces the exact fp16 chain in fp32-exact numpy steps; accuracy is gated by
nrmse / cosine.
"""
import math

import numpy as np

from aclnn_runtime import (ACL_FORMAT_NC1HWC0, ACL_FORMAT_ND, BaseCase,
                           pack_nc1hwc0, unpack_nc1hwc0)
from test_utils import ABNORMAL, gen, smoke_metrics

OP = "FusedRmsNormSilu"
NRMSE_TOL = 2e-3
COSINE_TOL = 0.9999
MAX_DEVICE_BYTES = 512 * 1024 * 1024


def _golden(x, gamma, chunk_pixels=4096):
    """Exact fp16 RMSNorm+SiLU chain on logical NCHW fp16 input."""
    x = np.asarray(x, dtype=np.float16)
    n, c, h, w = x.shape
    if n != 1:
        raise ValueError("golden supports N=1")
    gamma = np.asarray(gamma, dtype=np.float16).reshape(c, 1)
    pix = h * w
    x2 = x[0].reshape(c, pix)
    out = np.empty_like(x2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for start in range(0, pix, chunk_pixels):
            end = min(pix, start + chunk_pixels)
            xc = x2[:, start:end]
            xf = xc.astype(np.float32)
            sumsq = np.sum(xf * xf, axis=0, dtype=np.float32)
            denom32 = np.maximum(np.sqrt(sumsq, dtype=np.float32),
                                 np.float32(1e-12))
            denom16 = denom32.astype(np.float16)
            # fp16 divide, fp16 multiply gamma, fp32 exp, fp16 sigmoid/multiply
            div16 = (xc.astype(np.float32)
                     / denom16.astype(np.float32)).astype(np.float16)
            t16 = (div16.astype(np.float32)
                   * gamma.astype(np.float32)).astype(np.float16)
            e32 = np.exp(t16.astype(np.float32))
            sig32 = np.float32(-1.0) / (np.float32(1.0) + e32)
            sig16 = sig32.astype(np.float16)
            y16 = (t16.astype(np.float32)
                   * sig16.astype(np.float32)).astype(np.float16)
            out[:, start:end] = y16
    return out.reshape((n, c, h, w))


def _chunked_metrics(got, ref, chunk=4 * 1024 * 1024):
    """Compute nrmse/cosine/bit-exact metrics over a chunked fp16 output."""
    g = np.ascontiguousarray(got).ravel()
    r = np.ascontiguousarray(ref).ravel()
    if g.shape != r.shape:
        return {"shape_match": (0, False)}
    total = g.size
    se = sr = sg = dot = 0.0
    max_abs = 0.0
    bad = 0
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        gf = g[start:end].astype(np.float64)
        rf = r[start:end].astype(np.float64)
        if not (np.isfinite(gf).all() and np.isfinite(rf).all()):
            bad += int(np.count_nonzero(~np.isfinite(gf)
                                        | ~np.isfinite(rf)))
            continue
        diff = gf - rf
        se += float(diff @ diff)
        sr += float(rf @ rf)
        sg += float(gf @ gf)
        dot += float(gf @ rf)
        max_abs = max(max_abs, float(np.abs(diff).max()) if diff.size else 0.0)
    if bad:
        return {
            "finite_match": (float(total - bad) / max(1, total), False),
            "y_nrmse": (float("inf"), False),
        }
    nrmse = math.sqrt(se / total) / (math.sqrt(sr / total) + 1e-12)
    cos = 1.0 if (sg == 0.0 and sr == 0.0) else \
        dot / math.sqrt(sg * sr)
    exact = float(np.count_nonzero(g.view(np.uint16)
                                   == r.view(np.uint16))) / max(1, total)
    return {
        "shape_match": (1, True),
        "y_nrmse": (nrmse, nrmse <= NRMSE_TOL),
        "y_cosine": (cos, cos >= COSINE_TOL),
        "y_max_abs": (max_abs, True),
        "y_bit_exact_frac": (exact, True),
    }


def _dims(shape):
    return "x".join(str(int(d)) for d in shape)


def _make(runtime, name, shape, gamma_pattern="negative", gamma_amp=8.0,
          x_pattern="normal", x_amp=1.0, seed=0, fallback4d=False,
          stress=0):
    """Build one FusedRmsNormSilu accuracy case with the exact fp16 golden."""
    shape = tuple(int(d) for d in shape)
    n, c, h, w = shape
    if c % 16:
        raise ValueError("C must be multiple of 16")
    x = gen(shape, x_pattern, seed, np.float16, x_amp)
    gamma = gen((c,), gamma_pattern, seed + 1, np.float16, gamma_amp)
    out_shape = shape
    elems = int(np.prod(shape))
    if elems * 4 > MAX_DEVICE_BYTES:
        raise ValueError("case exceeds 512MB device budget")

    if fallback4d:
        # 4D descriptor fallback: bytes stay packed NC1HWC0, descriptor rank-4.
        packed = pack_nc1hwc0(x).reshape(n, c, h, w)
        t_x = runtime.tensor(packed, ACL_FORMAT_NC1HWC0, "x",
                             view_shape=shape, storage_shape=shape)
        t_y = runtime.out(out_shape, np.float16, ACL_FORMAT_NC1HWC0, "y",
                          storage_shape=out_shape)

        def decode(raw):
            raw5 = raw.reshape(n, c // 16, h, w, 16)
            return unpack_nc1hwc0(raw5, channels=c)
    else:
        t_x = runtime.tensor_nc1hwc0(x, "x")
        t_y = runtime.out_nc1hwc0(out_shape, np.float16, "y")

        def decode(raw):
            return unpack_nc1hwc0(raw, channels=c)

    t_gamma = runtime.tensor(np.ascontiguousarray(gamma), ACL_FORMAT_ND,
                             "gamma")
    args = [t_x, t_gamma, t_y]
    is_smoke = x_pattern in ABNORMAL or gamma_pattern in ABNORMAL or \
        x_pattern in ("zeros", "row_zero", "neg_zero")
    ref = None if is_smoke else _golden(x, gamma)

    def check(outs):
        if is_smoke:
            return smoke_metrics(outs)
        return _chunked_metrics(outs["y"], ref)

    tag = (f"x{_dims(shape)}_xp{x_pattern}_{x_amp:g}"
           f"_gp{gamma_pattern}_{gamma_amp:g}"
           f"{'_4d' if fallback4d else ''}")
    return BaseCase(f"{name}__{tag}", OP, args, [t_y], _dims(shape), check,
                    decode={"y": (np.float16, decode)}, seed=seed,
                    refs=None if ref is None else {"y": ref},
                    repeat_check=not is_smoke, stress=stress)


def _rejected(runtime, name, x_shape, x_storage, gamma_shape, y_shape=None,
              x_dtype=np.float16, gamma_dtype=np.float16, y_dtype=np.float16,
              seed=0):
    """Build one metadata-only rejection case."""
    x_shape = tuple(int(d) for d in x_shape)
    x_storage = tuple(int(d) for d in x_storage)
    y_shape = x_shape if y_shape is None else tuple(int(d) for d in y_shape)
    t_x = runtime.tensor_meta(x_shape, x_dtype, ACL_FORMAT_NC1HWC0, "x",
                              storage_shape=x_storage)
    t_gamma = runtime.tensor_meta(tuple(int(d) for d in gamma_shape),
                                  gamma_dtype, ACL_FORMAT_ND, "gamma")
    t_y = runtime.tensor_meta(y_shape, y_dtype, ACL_FORMAT_NC1HWC0, "y",
                              storage_shape=y_shape)
    args = [t_x, t_gamma, t_y]
    return BaseCase(name, OP, args, [], "reject",
                    lambda unused_outs: {}, expect_error=True, query_only=True,
                    seed=seed)


def _rejections(runtime):
    """Build the shape/dtype rejection matrix."""
    out = []

    def add(name, **kwargs):
        out.append(_rejected(runtime, name, seed=96000 + len(out), **kwargs))

    good5d = (1, 18, 4, 4, 16)   # C=288
    add("reject_5d_lastdim8", x_shape=(1, 18, 4, 4, 8),
        x_storage=(1, 18, 4, 4, 8), gamma_shape=(288,),
        y_shape=(1, 18, 4, 4, 8))
    add("reject_4d_c24", x_shape=(1, 24, 4, 4),
        x_storage=(1, 24, 4, 4), gamma_shape=(24,))
    add("reject_5d_n2", x_shape=(2, 18, 4, 4, 16),
        x_storage=(2, 18, 4, 4, 16), gamma_shape=(288,),
        y_shape=(2, 18, 4, 4, 16))
    # Keep the output descriptor non-empty so the aclnn query still enters tiling.
    add("reject_5d_h0", x_shape=(1, 18, 0, 4, 16),
        x_storage=(1, 18, 0, 4, 16), gamma_shape=(288,),
        y_shape=good5d)
    add("reject_5d_w0", x_shape=(1, 18, 4, 0, 16),
        x_storage=(1, 18, 4, 0, 16), gamma_shape=(288,),
        y_shape=good5d)
    add("reject_gamma_rank2", x_shape=good5d, x_storage=good5d,
        gamma_shape=(1, 288), y_shape=good5d)
    add("reject_gamma_len", x_shape=good5d, x_storage=good5d,
        gamma_shape=(272,), y_shape=good5d)
    add("reject_x_rank3", x_shape=(288, 4, 4), x_storage=(288, 4, 4),
        gamma_shape=(288,), y_shape=(288, 4, 4))
    add("reject_x_rank6", x_shape=(1, 18, 4, 4, 16, 1),
        x_storage=(1, 18, 4, 4, 16, 1), gamma_shape=(288,),
        y_shape=(1, 18, 4, 4, 16, 1))
    add("reject_x_fp32", x_shape=good5d, x_storage=good5d,
        gamma_shape=(288,), y_shape=good5d, x_dtype=np.float32)
    add("reject_gamma_fp32", x_shape=good5d, x_storage=good5d,
        gamma_shape=(288,), y_shape=good5d, gamma_dtype=np.float32)
    add("reject_y_fp32", x_shape=good5d, x_storage=good5d,
        gamma_shape=(288,), y_shape=good5d, y_dtype=np.float32)
    add("reject_ub_too_large", x_shape=(1, 300, 4, 4, 16),
        x_storage=(1, 300, 4, 4, 16), gamma_shape=(4800,),
        y_shape=(1, 300, 4, 4, 16))
    add("reject_pixels_overflow", x_shape=(1, 1, 65536, 65536, 16),
        x_storage=(1, 1, 65536, 65536, 16), gamma_shape=(16,),
        y_shape=(1, 1, 65536, 65536, 16))
    return out


def _specs():
    return [
        # ---------------- A. Exact Qwen-Image-2.1 VAE decoder scenarios
        {"name": "model_c288_h266", "shape": (1, 288, 266, 266),
         "gamma_pattern": "negative", "gamma_amp": 8.0,
         "x_pattern": "normal", "seed": 77001},
        {"name": "model_c288_h520", "shape": (1, 288, 520, 520),
         "gamma_pattern": "negative", "gamma_amp": 8.0,
         "x_pattern": "normal", "seed": 77002},
        {"name": "model_c144_h520", "shape": (1, 144, 520, 520),
         "gamma_pattern": "negative", "gamma_amp": 8.0,
         "x_pattern": "normal", "seed": 77003},

        # ---------------- B. Channel/spatial/tail sweep and UB fallback
        {"name": "b01_c16_1x1", "shape": (1, 16, 1, 1), "seed": 77101},
        {"name": "b02_c16_1x2", "shape": (1, 16, 1, 2), "seed": 77102},
        {"name": "b03_c32_2x3", "shape": (1, 32, 2, 3), "seed": 77103},
        {"name": "b04_c64_7x9", "shape": (1, 64, 7, 9), "seed": 77104},
        {"name": "b05_c144_17x33", "shape": (1, 144, 17, 33), "seed": 77105},
        {"name": "b06_c288_1x511", "shape": (1, 288, 1, 511), "seed": 77106},
        {"name": "b07_c288_511x1", "shape": (1, 288, 511, 1), "seed": 77107},
        {"name": "b08_c576_13x19", "shape": (1, 576, 13, 19), "seed": 77108},
        {"name": "b09_c1152_8x8", "shape": (1, 1152, 8, 8), "seed": 77109},
        {"name": "b10_c3600_4x4_singlebuf", "shape": (1, 3600, 4, 4),
         "seed": 77110},
        {"name": "b11_c3600_1x1_tail", "shape": (1, 3600, 1, 1),
         "seed": 77111},
        {"name": "b12_c288_3x5_small", "shape": (1, 288, 3, 5),
         "seed": 77112},
        {"name": "b13_c288_2x256_chunks", "shape": (1, 288, 2, 256),
         "seed": 77113},
        {"name": "b14_c512_3x4", "shape": (1, 512, 3, 4), "seed": 77114},

        # ---------------- C. 4D descriptor fallback path
        {"name": "fb4d_model_c288_h266", "shape": (1, 288, 266, 266),
         "seed": 77201, "fallback4d": True},
        {"name": "fb4d_c16_2x3", "shape": (1, 16, 2, 3), "seed": 77202,
         "fallback4d": True},
        {"name": "fb4d_c144_17x33", "shape": (1, 144, 17, 33), "seed": 77203,
         "fallback4d": True},
        {"name": "fb4d_c3600_4x4", "shape": (1, 3600, 4, 4), "seed": 77204,
         "fallback4d": True},

        # ---------------- D. Input patterns (19 patterns at C=64, 5x7)
        {"name": "d_pat_normal", "shape": (1, 64, 5, 7),
         "x_pattern": "normal", "x_amp": 1.0, "seed": 77301},
        {"name": "d_pat_normal1", "shape": (1, 64, 5, 7),
         "x_pattern": "normal1", "x_amp": 1.0, "seed": 77302},
        {"name": "d_pat_tiny", "shape": (1, 64, 5, 7),
         "x_pattern": "tiny", "x_amp": 1e4, "seed": 77303},
        {"name": "d_pat_small", "shape": (1, 64, 5, 7),
         "x_pattern": "small", "x_amp": 100.0, "seed": 77304},
        {"name": "d_pat_large", "shape": (1, 64, 5, 7),
         "x_pattern": "large", "x_amp": 1e-2, "seed": 77305},
        {"name": "d_pat_huge", "shape": (1, 64, 5, 7),
         "x_pattern": "huge", "x_amp": 1e-4, "seed": 77306},
        {"name": "d_pat_constant", "shape": (1, 64, 5, 7),
         "x_pattern": "constant", "x_amp": 0.5, "seed": 77307},
        {"name": "d_pat_alt", "shape": (1, 64, 5, 7),
         "x_pattern": "alt", "x_amp": 0.5, "seed": 77308},
        {"name": "d_pat_mixed", "shape": (1, 64, 5, 7),
         "x_pattern": "mixed", "x_amp": 1e-2, "seed": 77309},
        {"name": "d_pat_ones", "shape": (1, 64, 5, 7),
         "x_pattern": "ones", "x_amp": 0.5, "seed": 77310},
        {"name": "d_pat_negative", "shape": (1, 64, 5, 7),
         "x_pattern": "negative", "x_amp": 0.5, "seed": 77311},
        {"name": "d_pat_spike", "shape": (1, 64, 5, 7),
         "x_pattern": "spike", "x_amp": 1e-4, "seed": 77312},
        {"name": "d_pat_fp16_max", "shape": (1, 64, 5, 7),
         "x_pattern": "fp16_max", "x_amp": 1e-4, "seed": 77313},
        {"name": "d_pat_denorm", "shape": (1, 64, 5, 7),
         "x_pattern": "denorm", "x_amp": 1.0, "seed": 77314},
        {"name": "d_pat_zeros_smoke", "shape": (1, 64, 5, 7),
         "x_pattern": "zeros", "seed": 77315},
        {"name": "d_pat_row_zero_smoke", "shape": (1, 64, 5, 7),
         "x_pattern": "row_zero", "seed": 77316},
        {"name": "d_pat_neg_zero_smoke", "shape": (1, 64, 5, 7),
         "x_pattern": "neg_zero", "seed": 77317},
        {"name": "d_pat_inf_smoke", "shape": (1, 64, 5, 7),
         "x_pattern": "inf", "seed": 77318},
        {"name": "d_pat_nan_smoke", "shape": (1, 64, 5, 7),
         "x_pattern": "nan", "seed": 77319},

        # ---------------- E. Gamma polarity/magnitude semantics
        {"name": "g_pat_zeros", "shape": (1, 64, 5, 7),
         "gamma_pattern": "zeros", "gamma_amp": 1.0, "seed": 77401},
        {"name": "g_pat_constant", "shape": (1, 64, 5, 7),
         "gamma_pattern": "constant", "gamma_amp": 2.0, "seed": 77402},
        {"name": "g_pat_ones", "shape": (1, 64, 5, 7),
         "gamma_pattern": "ones", "gamma_amp": 2.0, "seed": 77403},
        {"name": "g_pat_alt", "shape": (1, 64, 5, 7),
         "gamma_pattern": "alt", "gamma_amp": 4.0, "seed": 77404},
        {"name": "g_pat_tiny", "shape": (1, 64, 5, 7),
         "gamma_pattern": "tiny", "gamma_amp": 1.0, "seed": 77405},
        {"name": "g_pat_large", "shape": (1, 64, 5, 7),
         "gamma_pattern": "large", "gamma_amp": 1e-2, "seed": 77406},
        {"name": "g_pat_mixed", "shape": (1, 64, 5, 7),
         "gamma_pattern": "mixed", "gamma_amp": 1e-2, "seed": 77407},
        {"name": "g_pat_normal_amp1", "shape": (1, 64, 5, 7),
         "gamma_pattern": "normal", "gamma_amp": 8.0, "seed": 77408},

        # ---------------- F. Determinism soak
        {"name": "stress_soak", "shape": (1, 64, 17, 33),
         "seed": 77501, "stress": 3},
    ]


def cases(runtime):
    out = []
    for spec in _specs():
        out.append(_make(runtime, **spec))
    out.extend(_rejections(runtime))
    return out
