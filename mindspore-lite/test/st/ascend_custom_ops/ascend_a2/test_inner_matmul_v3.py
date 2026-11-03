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
"""InnerMatmulV3 single-operator case matrix (Atlas 800I A2).

The operator is a Cube-only dense GEMM with the F.linear layout:

    y = x1 @ x2^T + bias
    x1: [..., M, K] ND   activation (leading dims fold into M)
    x2: [N, K]      ND   weight, bytes fractal-NZ when weight_nz=true
    bias: [N]       fp32 optional
    y: [..., M, N]  ND   same dtype as x1

Semantics covered by the matrix:

1. Both low dtypes (BF16 and FP16), ND and NZ weights on the same shapes,
   with and without fp32 bias.
2. M/N/K boundaries and shapes: minimum legal dims, non-16-aligned ND
   dims, single-core and multi-core tilings on both split axes (M split,
   N split, tie, decode M=1, odd last-tile remainder), and long K.
3. Arbitrary leading dimensions of x1 (rank 2/3/4) with y mirroring them.
4. Bias forms (zero, negative, constant) and all 19 data patterns on x1
   (plus a BF16 subset and x2 patterns); inf/nan use smoke metrics.
5. Contract rejections: bad ranks, K mismatch, bias shape/dtype, mixed or
   unsupported dtypes, and NZ alignment violations.

Golden semantics: FP64 accumulation, optional fp32 bias addition, then one
cast to the low dtype (matching L0C fp32 accumulation + fixpipe conversion).
Gates: FP16 nrmse <= 5e-3 / cosine >= 0.999; BF16 nrmse <= 1e-2 / cosine
>= 0.999; matching non-finite masks required; max_abs_err is reported only
(fails only on non-finite) with a tiny-magnitude absolute floor.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase, nd2nz
from test_utils import ABNORMAL, PATTERNS, cosine, gen, salted_rng, smoke_metrics

OP = "InnerMatmulV3"
BF16 = ml_dtypes.bfloat16
FP16_NRMSE_TOL = 5e-3
FP16_COSINE_TOL = 0.999
BF16_NRMSE_TOL = 1e-2
BF16_COSINE_TOL = 0.999
FRACTAL = 16


def _dtype_name(dtype):
    """Short label for one low-precision dtype."""
    if np.dtype(dtype) == np.dtype(BF16):
        return "bf16"
    return "fp16"


def _tols(dtype):
    """Return (nrmse_tol, cosine_tol) for one low-precision dtype."""
    if np.dtype(dtype) == np.dtype(np.float16):
        return FP16_NRMSE_TOL, FP16_COSINE_TOL
    return BF16_NRMSE_TOL, BF16_COSINE_TOL


def _reference(x1, x2, bias, dtype):
    """FP64 golden matmul (logical ND x2), optional fp32 bias, one low cast."""
    k = x1.shape[-1]
    out_shape = x1.shape[:-1] + (x2.shape[0],)
    a64 = np.asarray(x1, dtype=np.float64).reshape(-1, k)
    b64 = np.asarray(x2, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        y = a64 @ b64.T
        if bias is not None:
            y = y + np.asarray(bias, dtype=np.float64)[None, :]
        return y.reshape(out_shape).astype(dtype)


def _metric_dict(actual, ref, dtype):
    """Check-style result over finite values plus non-finite mask matching."""
    nrmse_tol, cosine_tol = _tols(dtype)
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    bad_mask = ((np.isfinite(a) != np.isfinite(r)) |
                (np.isnan(a) != np.isnan(r)) |
                (~np.isfinite(a) & ~np.isfinite(r) &
                 ~np.isnan(a) & ~np.isnan(r) & (a != r)))
    mismatch = int(np.count_nonzero(bad_mask))
    fin = np.isfinite(a) & np.isfinite(r)
    af = a[fin]
    rf = r[fin]
    diff = af - rf
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms_ref = float(np.sqrt(np.mean(rf * rf))) if rf.size else 0.0
    nrmse = (float(np.sqrt(np.mean(diff * diff)) / max(rms_ref, 1e-12))
             if diff.size else 0.0)
    cosine_val = cosine(af, rf) if af.size else 1.0
    ref_scale = float(np.max(np.abs(rf))) if rf.size else 0.0
    tiny = ref_scale < 1e-4
    ok = mismatch == 0 and (
        (nrmse <= nrmse_tol and cosine_val >= cosine_tol) or
        (tiny and max_abs <= 1e-5))
    return {
        "max_abs_err": (max_abs, (0.0, float("inf"),
                                  bool(np.isfinite(max_abs)))),
        "nrmse": (nrmse, (0.0, nrmse_tol, bool(ok))),
        "cosine": (cosine_val, (cosine_tol, 1.0, bool(ok))),
        "nonfinite_mismatch": (mismatch, bool(mismatch == 0)),
    }


def _weight_payload(x2, weight_nz):
    """Return the host bytes for x2: ND rows or fractal-NZ packed."""
    if not weight_nz:
        return x2
    return nd2nz(x2, FRACTAL).reshape(x2.shape)


def _make(runtime, name, *, x1_shape, n, dtype=BF16, weight_nz=False,
          has_bias=False, pattern="normal", x2_pattern="normal",
          bias_pattern="normal", x1_scale=1.0, x2_scale=1.0, seed=0):
    """Build one case: low-dtype I/O, optional fp32 bias, fp64 golden."""
    k = x1_shape[-1]
    out_shape = x1_shape[:-1] + (n,)
    x1 = gen(x1_shape, pattern, seed, dtype, scale=x1_scale)
    x2 = gen((n, k), x2_pattern, seed + 1, dtype, scale=x2_scale)
    bias = None
    if has_bias:
        bias = gen((n,), bias_pattern, seed + 2, np.float32)
    abnormal = (pattern in ABNORMAL or x2_pattern in ABNORMAL or
                (has_bias and bias_pattern in ABNORMAL))
    ref_y = _reference(x1, x2, bias, dtype)

    t_x1 = runtime.tensor(x1, ACL_FORMAT_ND, "x1")
    t_x2 = runtime.tensor(_weight_payload(x2, weight_nz), ACL_FORMAT_ND, "x2")
    t_bias = (runtime.tensor(bias, ACL_FORMAT_ND, "bias")
              if has_bias else None)
    t_y = runtime.out(out_shape, dtype, ACL_FORMAT_ND, "y")
    args = [t_x1, t_x2, t_bias, int(weight_nz), t_y]

    def check(outs):
        """Gate y against the fp64 golden, or smoke-check abnormal inputs."""
        if abnormal:
            return smoke_metrics(outs)
        return _metric_dict(outs["y"], ref_y, dtype)

    dt = _dtype_name(dtype)
    shape_str = "x".join(str(v) for v in x1_shape)
    tag = (f"{dt}_x1{shape_str}_n{n}_nz{int(weight_nz)}_b{int(has_bias)}"
           f"_{pattern}_{x2_pattern}_{bias_pattern}")
    shape = f"x1{x1_shape}+x2{(n, k)}+y{out_shape}"
    return BaseCase(f"{name}__{tag}", OP, args, [t_y], shape, check,
                    decode={"y": dtype}, seed=seed,
                    refs={"y": ref_y}, repeat_check=not abnormal)


def _no_metrics(outs):
    """No-op gate: expect_error cases are judged by the harness."""
    del outs
    return {}


def _rejected(runtime, name, *, x1_shape=(2, 16), x2_shape=(16, 16),
              dtype=BF16, x2_dtype=None, out_dtype=None, bias_shape=None,
              bias_dtype=np.float32, weight_nz=False, seed=0):
    """A contract violation: GetWorkspaceSize must refuse it."""
    rng = salted_rng(seed)
    x2_dtype = dtype if x2_dtype is None else x2_dtype
    out_dtype = dtype if out_dtype is None else out_dtype
    x1 = rng.uniform(-1.0, 1.0, x1_shape).astype(dtype)
    x2 = rng.uniform(-1.0, 1.0, x2_shape).astype(x2_dtype)
    bias = None
    if bias_shape is not None:
        bias = rng.uniform(-1.0, 1.0, bias_shape).astype(bias_dtype)
    n_out = x2_shape[0] if x2_shape else 1
    out_lead = x1_shape[:-1] if len(x1_shape) >= 2 else ()
    out_shape = out_lead + (n_out,)
    x2_payload = x2
    if (weight_nz and len(x2_shape) == 2 and
            x2_shape[0] % FRACTAL == 0 and x2_shape[1] % FRACTAL == 0):
        x2_payload = _weight_payload(x2, True)
    t_x1 = runtime.tensor(x1, ACL_FORMAT_ND, "x1")
    t_x2 = runtime.tensor(x2_payload, ACL_FORMAT_ND, "x2")
    t_bias = (runtime.tensor(bias, ACL_FORMAT_ND, "bias")
              if bias is not None else None)
    t_y = runtime.out(out_shape, out_dtype, ACL_FORMAT_ND, "y")
    args = [t_x1, t_x2, t_bias, int(weight_nz), t_y]
    return BaseCase(name, OP, args, [], "reject", _no_metrics,
                    expect_error=True, seed=seed)


def _rejects(runtime):
    """Contract-rejection cases over the A2 tiling and op-def guards."""
    cases_out = [
        _rejected(runtime, "r01_x1_rank1", x1_shape=(16,), seed=8400),
        _rejected(runtime, "r02_x2_rank3", x1_shape=(2, 16),
                  x2_shape=(16, 16, 1), seed=8401),
        _rejected(runtime, "r03_x2_rank1", x1_shape=(2, 16),
                  x2_shape=(16,), seed=8402),
        _rejected(runtime, "r04_k_mismatch", x1_shape=(2, 16),
                  x2_shape=(16, 32), seed=8403),
        _rejected(runtime, "r05_bias_len_mismatch", bias_shape=(17,),
                  seed=8404),
        _rejected(runtime, "r06_bias_rank2", bias_shape=(1, 16), seed=8405),
        _rejected(runtime, "r07_bias_fp16", bias_shape=(16,),
                  bias_dtype=np.float16, seed=8406),
        _rejected(runtime, "r08_mixed_low_dtype", dtype=BF16,
                  x2_dtype=np.float16, seed=8407),
        _rejected(runtime, "r09_out_dtype_mismatch", dtype=BF16,
                  out_dtype=np.float16, seed=8408),
        _rejected(runtime, "r10_fp32_unsupported", dtype=np.float32,
                  x2_dtype=np.float32, out_dtype=np.float32, seed=8409),
        _rejected(runtime, "r11_nz_n_not_mult16", x1_shape=(2, 16),
                  x2_shape=(24, 16), weight_nz=True, seed=8410),
        _rejected(runtime, "r12_nz_k_not_mult16", x1_shape=(2, 24),
                  x2_shape=(16, 24), weight_nz=True, seed=8411),
    ]
    return cases_out


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    specs = [
        # A. basic dtype / NZ / bias combinations and small-shape edges
        {"name": "a01_decode_bf16_nd", "x1_shape": (1, 128), "n": 64,
         "dtype": BF16},
        {"name": "a02_decode_bf16_nz_bias", "x1_shape": (1, 128), "n": 64,
         "dtype": BF16, "weight_nz": True, "has_bias": True},
        {"name": "a03_decode_fp16_nz_bias", "x1_shape": (1, 128), "n": 64,
         "dtype": np.float16, "weight_nz": True, "has_bias": True},
        {"name": "a04_small_fp16_nd_bias", "x1_shape": (16, 16), "n": 16,
         "dtype": np.float16, "has_bias": True},
        {"name": "a05_small_bf16_nz_bias", "x1_shape": (16, 16), "n": 16,
         "dtype": BF16, "weight_nz": True, "has_bias": True},
        {"name": "a06_min_m1_n1_k1_nd", "x1_shape": (1, 1), "n": 1,
         "dtype": BF16},
        {"name": "a07_nonaligned_nd", "x1_shape": (17, 33), "n": 25,
         "dtype": np.float16, "has_bias": True},
        {"name": "a08_fp16_nd_no_bias", "x1_shape": (32, 64), "n": 48,
         "dtype": np.float16},
        {"name": "a09_bf16_nd_bias", "x1_shape": (32, 64), "n": 48,
         "dtype": BF16, "has_bias": True},
        {"name": "a10_decode_bf16_nd_bias", "x1_shape": (1, 128),
         "n": 64, "dtype": BF16, "has_bias": True},

        # B. axis split, core grid, leading dims, long K
        {"name": "b01_nsplit_decode_n2048_nd", "x1_shape": (1, 1024),
         "n": 2048, "dtype": BF16},
        {"name": "b02_nsplit_decode_n2048_nz_bias", "x1_shape": (1, 1024),
         "n": 2048, "dtype": BF16, "weight_nz": True, "has_bias": True},
        {"name": "b03_decode_n2048_k2048_fp16_nz", "x1_shape": (1, 2048),
         "n": 2048, "dtype": np.float16, "weight_nz": True,
         "has_bias": True},
        {"name": "b04_tie_m128_n128_nd", "x1_shape": (128, 128), "n": 128,
         "dtype": BF16},
        {"name": "b05_msplit_m999_n64_nd", "x1_shape": (999, 128), "n": 64,
         "dtype": BF16, "has_bias": True},
        {"name": "b06_msplit_m1000_n64_nz", "x1_shape": (1000, 128), "n": 64,
         "dtype": BF16, "weight_nz": True},
        {"name": "b07_nsplit_n999_fp16_nd_bias", "x1_shape": (3, 64),
         "n": 999, "dtype": np.float16, "has_bias": True},
        {"name": "b08_midsize_bf16_nz_bias", "x1_shape": (64, 512),
         "n": 768, "dtype": BF16, "weight_nz": True, "has_bias": True},
        {"name": "b09_single_core_m16_n8_nd", "x1_shape": (16, 16), "n": 8,
         "dtype": BF16},
        {"name": "b10_longk_n32_k4096_nz", "x1_shape": (1, 4096), "n": 32,
         "dtype": BF16, "weight_nz": True},
        {"name": "b11_longk_fp16_nd_bias", "x1_shape": (4, 2560), "n": 128,
         "dtype": np.float16, "has_bias": True},
        {"name": "b12_rank3_bf16_nd", "x1_shape": (2, 3, 128), "n": 64,
         "dtype": BF16},
        {"name": "b13_rank4_fp16_nz_bias", "x1_shape": (2, 1, 4, 64),
         "n": 32, "dtype": np.float16, "weight_nz": True,
         "has_bias": True},
        {"name": "b14_decode_n512_k2048_fp16_nd_bias",
         "x1_shape": (1, 2048), "n": 512, "dtype": np.float16,
         "has_bias": True},
        {"name": "b15_rank5_bf16_nd", "x1_shape": (2, 1, 3, 1, 64),
         "n": 32, "dtype": BF16},
        {"name": "b16_large_tie_m512_n512_k1024_nz",
         "x1_shape": (512, 1024), "n": 512, "dtype": BF16,
         "weight_nz": True},

        # C. bias value forms
        {"name": "c01_bias_zeros", "x1_shape": (4, 64), "n": 32,
         "dtype": np.float16, "has_bias": True,
         "bias_pattern": "zeros"},
        {"name": "c02_bias_negative", "x1_shape": (4, 64), "n": 32,
         "dtype": BF16, "has_bias": True,
         "bias_pattern": "negative"},
        {"name": "c03_bias_constant_nz", "x1_shape": (4, 64), "n": 32,
         "dtype": np.float16, "weight_nz": True, "has_bias": True,
         "bias_pattern": "constant"},
    ]
    for pat in PATTERNS:
        specs.append({"name": f"pat_x1_{pat}", "x1_shape": (8, 64),
                      "n": 32, "dtype": np.float16, "pattern": pat,
                      "x2_pattern": "small"})
    for pat in PATTERNS:
        specs.append({"name": f"pat_x2_{pat}", "x1_shape": (8, 64),
                      "n": 32, "dtype": np.float16, "pattern": "small",
                      "x2_pattern": pat})
    for pat in ("zeros", "ones", "huge", "spike", "constant", "alt",
                "mixed", "inf", "nan"):
        specs.append({"name": f"bf16_pat_x1_{pat}", "x1_shape": (8, 64),
                      "n": 32, "dtype": BF16, "pattern": pat,
                      "x2_pattern": "small"})
    for pat in ("zeros", "huge", "spike", "constant", "inf", "nan"):
        specs.append({"name": f"bf16_pat_x2_{pat}", "x1_shape": (8, 64),
                      "n": 32, "dtype": BF16, "pattern": "small",
                      "x2_pattern": pat})
    return specs


def cases(runtime):
    """Return the InnerMatmulV3 A2 case list."""
    built = [_make(runtime, seed=8100 + idx, **spec)
             for idx, spec in enumerate(_specs())]
    return built + _rejects(runtime)
