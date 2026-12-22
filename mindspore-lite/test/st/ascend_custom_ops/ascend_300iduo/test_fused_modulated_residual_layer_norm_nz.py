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
"""FusedModulatedResidualLayerNormNz single-operator case matrix (Atlas 300I Duo).

Semantics (x1/x2/r ND fp16 [P..., M, N], gate/scale fp16 ND [2, N],
y FRACTAL_NZ fp16 logical [P..., M, N], attrs epsilon, split_row, x2_scale):
    sel(m)      = 1 if m < split_row else 0             # row 1 = text
    r[m, j]     = fp16( x1[m, j] + x2_scale * tanh(gate[sel(m), j]) * x2[m, j] )
    mean[m]     = mean_j r[m, j]                        # fp32
    var[m]      = mean_j (r[m, j] - mean[m])^2           # biased, fp32
    rstd[m]     = 1 / sqrt(var[m] + epsilon)
    y[m, j]     = fp16( fp16((r[m, j] - mean[m]) * rstd[m])
                        * fp16(1 + scale[sel(m), j]) )

The golden reproduces the fp16 double-rounding contract; gates are nrmse /
cosine. M must be a multiple of 16, N a multiple of 16 (and of 256 above
256), and N <= 4096. y is decoded from FRACTAL_NZ back to ND.

The matrix has 68 cases, including the exact Qwen-Image-2.1 DiT residual
scenarios shared by TP=2 and TP=4: attention residual (x1/x2 [1,4128,4096],
split_row=32, x2_scale=1.0, eps=1e-6) and MLP residual (same shape,
split_row=32, x2_scale=16.0, eps=1e-6).
"""
import zlib

import numpy as np

from aclnn_runtime import ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND, BaseCase, nz2nd
from test_utils import ABNORMAL, gen, nrmse, cosine, salted_rng, smoke_metrics

OP = "FusedModulatedResidualLayerNormNz"
FRACTAL = 16
DEFAULT_EPS = 1e-5
NRMSE_TOL = 2e-3
COSINE_TOL = 0.9999
SMOKE_PATTERNS = tuple(ABNORMAL) + ("fp16_max",)


def _reference(x1, x2, gate, scale, eps, split_row, x2_scale):
    """fp32 golden with the op's documented fp16 double-rounding contract."""
    shape = x1.shape
    rows, cols = shape[-2], shape[-1]
    total_rows = int(np.prod(shape[:-1])) if len(shape) > 2 else rows
    x1f = x1.reshape(total_rows, cols).astype(np.float32)
    x2f = x2.reshape(total_rows, cols).astype(np.float32)
    sel = np.clip((np.arange(total_rows) < split_row).astype(np.int64), 0, 1)
    g = gate[sel].astype(np.float32)
    s = scale[sel].astype(np.float32)
    eg = np.tanh(g) * np.float32(x2_scale)
    r = (x1f + eg * x2f).astype(np.float16)
    rq = r.astype(np.float32)
    mean = rq.mean(axis=-1, keepdims=True)
    var = ((rq - mean) ** 2).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(var + np.float32(eps))).astype(np.float32)
    ln = ((rq - mean) * inv).astype(np.float16)
    es = (np.float32(1.0) + s).astype(np.float16)
    y = (ln.astype(np.float32) * es.astype(np.float32)).astype(np.float16)
    return r.reshape(shape), y.reshape(shape)


def _make(runtime, name, x_shape, split_row, x2_scale=1.0,
          epsilon=DEFAULT_EPS, pattern="normal", stress=0, seed=0):
    """Build one case: ND inputs, NZ y output, fp32 golden, accuracy gates."""
    x_shape = tuple(int(dim) for dim in x_shape)
    cols = x_shape[-1]
    total_rows = int(np.prod(x_shape[:-1]))
    x1 = gen(x_shape, pattern, seed)
    x2 = gen(x_shape, pattern, seed + 1)
    rng = salted_rng(seed + 2)
    gate = (rng.standard_normal((2, cols)) * 0.5).astype(np.float16)
    scale = (rng.standard_normal((2, cols)) * 0.25).astype(np.float16)
    split_row = min(split_row, total_rows)
    ref_r, ref_y = _reference(x1, x2, gate, scale, epsilon, split_row, x2_scale)

    t_x1 = runtime.tensor(x1, ACL_FORMAT_ND, "x1")
    t_x2 = runtime.tensor(x2, ACL_FORMAT_ND, "x2")
    t_gate = runtime.tensor(gate, ACL_FORMAT_ND, "gate")
    t_scale = runtime.tensor(scale, ACL_FORMAT_ND, "scale")
    t_r = runtime.out(x_shape, np.float16, ACL_FORMAT_ND, "r")
    t_y = runtime.out_nz(x_shape, np.float16, FRACTAL, "y")
    args = [t_x1, t_x2, t_gate, t_scale, float(epsilon), int(split_row),
            float(x2_scale), t_r, t_y]

    def check(outs):
        if pattern in SMOKE_PATTERNS:
            return smoke_metrics(outs)
        res = {}
        for tag, got, ref in (("r", outs["r"], ref_r), ("y", outs["y"], ref_y)):
            res[f"{tag}_nrmse"] = (nrmse(got, ref),
                                   nrmse(got, ref) <= NRMSE_TOL)
            res[f"{tag}_cosine"] = (cosine(got, ref),
                                    cosine(got, ref) >= COSINE_TOL)
            diff = np.abs(got.astype(np.float32) - ref.astype(np.float32))
            res[f"{tag}_max_abs_err"] = (float(diff.max()), True)
        return res

    shape_tag = "x" + "x".join(str(d) for d in x_shape)
    case = f"{name}__{shape_tag}_sr{split_row}_s{x2_scale:g}_{pattern}"
    decode_y = (np.float16, lambda raw: nz2nd(raw, total_rows, cols, FRACTAL,
                                               np.float16).reshape(x_shape))
    return BaseCase(case, OP, args, [t_r, t_y], shape_tag, check,
                    decode={"y": decode_y}, seed=seed,
                    refs={"r": ref_r, "y": ref_y},
                    repeat_check=pattern not in SMOKE_PATTERNS, stress=stress)


def _rejected(runtime, name, x1_shape, x2_shape, gate_shape, scale_shape,
              split_row=0, x2_scale=1.0, seed=0):
    """A shape outside the supported contract: tiling must refuse it."""
    t_x1 = runtime.tensor_meta(x1_shape, np.float16, name="x1")
    t_x2 = runtime.tensor_meta(x2_shape, np.float16, name="x2")
    t_gate = runtime.tensor_meta(gate_shape, np.float16, name="gate")
    t_scale = runtime.tensor_meta(scale_shape, np.float16, name="scale")
    t_r = runtime.tensor_meta(x1_shape, np.float16, name="r")
    t_y = runtime.tensor_meta(x1_shape, np.float16, fmt=ACL_FORMAT_FRACTAL_NZ,
                              name="y", fractal_cols=FRACTAL)
    args = [t_x1, t_x2, t_gate, t_scale, float(DEFAULT_EPS), int(split_row),
            float(x2_scale), t_r, t_y]
    return BaseCase(name, OP, args, [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def cases(runtime):
    """Matrix: ND shape grid, prefixes, attrs, patterns, reject."""
    specs = []

    def add(name, x_shape, split_row, x2_scale=1.0, epsilon=DEFAULT_EPS,
            pattern="normal", stress=0):
        specs.append({"name": name, "x_shape": x_shape,
                      "split_row": split_row, "x2_scale": x2_scale,
                      "epsilon": epsilon, "pattern": pattern,
                      "stress": stress,
                      "seed": 5000 + zlib.crc32(name.encode()) % 10000})

    # A. Deployment shapes and N/M sweep (row-block / chunk boundaries).
    # Exact Qwen-Image-2.1 DiT scenarios (TP=2 and TP=4 both run S=4128,
    # N=4096 with text_len=32; eps=1e-6): attention residual uses
    # x2_scale=1.0 (deferred AllReduce raw sum), MLP residual uses
    # x2_scale=16.0 (undoes the 1/16 pre-scale).
    add("model_attn_res4128", (1, 4128, 4096), 32, 1.0, epsilon=1e-6)
    add("model_mlp_res4128", (1, 4128, 4096), 32, 16.0, epsilon=1e-6)
    add("deploy_4128", (1, 4128, 4096), 32, 16.0)
    add("deploy_4224", (1, 4224, 4096), 128, 16.0)
    for cols in (16, 32, 64, 128, 256, 512, 768, 2048, 4096):
        add(f"n{cols}", (128, cols), 32)
    for rows in (16, 32, 48, 64, 112, 128, 256, 1024):
        add(f"m{rows}", (rows, 512), 0)
    # B. Leading prefixes.
    for shape in ((2, 32, 128), (3, 16, 64), (2, 3, 16, 256)):
        total = int(np.prod(shape[:-1]))
        add("lead" + "x".join(map(str, shape)), shape, total // 2)
    # C. split_row boundary: 0, mid, end, out of range (clamped).
    for sr in (0, 1, 15, 16, 31, 32, 64, 1000):
        add(f"sr{sr}", (64, 512), sr)
    # D. x2_scale: unit, AllReduce 1/16-inverse (16.0), zero, negative.
    for sc in (1.0, 16.0, 0.0, -1.0):
        add(f"sc{sc:g}", (32, 512), 10, x2_scale=sc)
    # E. Epsilon variants.
    for eps in (DEFAULT_EPS, 1e-3, 0.0):
        add(f"eps{eps:g}", (64, 512), 32, epsilon=eps)
    # F. Data patterns at a nominal shape.
    for pat in ("normal", "normal1", "zeros", "tiny", "small", "large",
                "huge", "constant", "alt", "mixed", "negative", "ones",
                "denorm", "neg_zero", "spike", "row_zero"):
        add(f"pat_{pat}", (64, 512), 32, pattern=pat)
    # G. Numeric-abnormal inputs: completion smoke only.
    for pat in SMOKE_PATTERNS:
        add(f"ext_{pat}", (32, 512), 16, pattern=pat)

    # G2. Determinism soak.
    add("stress_soak", (64, 512), 32, stress=3)

    out = [_make(runtime, **spec) for spec in specs]

    # H. Documented rejections.
    out.append(_rejected(runtime, "reject_n40", (32, 40), (32, 40),
                         (2, 40), (2, 40), seed=5900))
    out.append(_rejected(runtime, "reject_n8", (32, 8), (32, 8),
                         (2, 8), (2, 8), seed=5901))
    out.append(_rejected(runtime, "reject_n400", (32, 400), (32, 400),
                         (2, 400), (2, 400), seed=5902))
    out.append(_rejected(runtime, "reject_n7152", (16, 7152), (16, 7152),
                         (2, 7152), (2, 7152), seed=5903))
    out.append(_rejected(runtime, "reject_m17", (17, 128), (17, 128),
                         (2, 128), (2, 128), seed=5904))
    out.append(_rejected(runtime, "reject_x2_rows", (32, 128), (16, 128),
                         (2, 128), (2, 128), seed=5905))
    out.append(_rejected(runtime, "reject_gate_shape", (32, 128), (32, 128),
                         (3, 128), (2, 128), seed=5906))
    out.append(_rejected(runtime, "reject_gate_n", (32, 128), (32, 128),
                         (2, 128), (2, 64), seed=5907))
    out.append(_rejected(runtime, "reject_scale_n", (32, 128), (32, 128),
                         (2, 128), (2, 256), seed=5908))
    return out
