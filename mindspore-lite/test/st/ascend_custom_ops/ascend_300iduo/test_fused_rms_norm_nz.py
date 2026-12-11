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
"""FusedRmsNormNZ single-operator case matrix (Atlas 300I Duo).

Semantics (x fp16 [M..., N] NZ, gamma fp16 ND [N], epsilon attr):
    y = fp16( (x * rsqrt(mean_d(x^2) + epsilon)) * gamma )
Statistics and the normalization multiply stay fp32; ONE fp16 rounding at
the exit (the chain's rounding count).

NZ registration note: the tiling detects FRACTAL_NZ from the storage-shape
suffix [.., n1, m1t, 16, 16]. Under aclnn the front end collapses a tensor's
StorageShape onto its view, so a [M, N] view hides the suffix and the kernel
falls back to reading packed fractal bytes as row-major (probe-verified: a
4-row statistic grouping appears exactly at that seam). These cases
therefore register the fractal shape ITSELF as the view -- the same shape GE
passes as the storage shape. The logical contract is preserved: N comes from
gamma's length, m from m1t (pad rows are garbage-in-garbage-out within the
allocation, as the operator documents).
"""
import numpy as np

from aclnn_runtime import (ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND, BaseCase,
                           nd2nz, nz2nd)
from test_utils import ABNORMAL, gen, salted_rng, smoke_metrics

OP = "FusedRmsNormNZ"

NRMSE_TOL = 1e-3
COSINE_TOL = 0.9999
DEFAULT_EPS = 1e-6
FRACTAL = 16


def _fractal_shape(shape):
    """[..., rows, cols] -> [..., cols/16, ceil(rows/16), 16, 16]."""
    *lead, rows, cols = shape
    return tuple(lead) + (cols // FRACTAL, (rows + FRACTAL - 1) // FRACTAL,
                          FRACTAL, FRACTAL)


def _nz_view_tensor(runtime, arr, logical_shape, name):
    """Register a FRACTAL_NZ input with the fractal shape as the view."""
    packed = nd2nz(arr, FRACTAL).reshape(_fractal_shape(logical_shape))
    return runtime.tensor(packed, ACL_FORMAT_FRACTAL_NZ, name, view_shape=packed.shape,
                          storage_shape=packed.shape)


def _nz_view_out(runtime, logical_shape, name):
    """Register a FRACTAL_NZ fp16 output (fractal view, storage allocated)."""
    shape = _fractal_shape(logical_shape)
    return runtime.out(shape, np.float16, ACL_FORMAT_FRACTAL_NZ, name,
                       storage_shape=shape)


def _nz_decode(raw, logical_shape):
    """Unpack a fractal-view output buffer back to the logical ND array."""
    shape = tuple(logical_shape)
    rows, cols = shape[-2], shape[-1]
    blocks = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
    flat = np.asarray(raw).reshape(blocks, -1)
    out = np.stack([nz2nd(flat[i], rows, cols, FRACTAL, np.float16)
                    for i in range(blocks)])
    return out.reshape(shape)


def _reference(x, gamma, epsilon):
    """fp32 statistics + fp32 (x * invRms) * gamma, one fp16 rounding."""
    x32 = np.asarray(x, dtype=np.float32)
    gamma32 = np.asarray(gamma, dtype=np.float32)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(mean_sq + np.float32(epsilon))
    return ((x32 * inv) * gamma32).astype(np.float16)


def _make(runtime, name, x_shape, pattern="normal", epsilon=DEFAULT_EPS, seed=0):
    """Build one case: fractal-view tensors, fp32 golden, accuracy gates."""
    x_shape = tuple(int(dim) for dim in x_shape)
    x = gen(x_shape, pattern, seed)
    cols = x_shape[-1]
    rng = salted_rng(seed + 1)
    gamma = rng.uniform(0.5, 1.5, cols).astype(np.float16)

    t_x = _nz_view_tensor(runtime, x, x_shape, "x")
    t_g = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_y = _nz_view_out(runtime, x_shape, "out")

    ref = _reference(x, gamma, epsilon)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        y = _nz_decode(outs["out"], x_shape)
        y64 = y.astype(np.float64).ravel()
        r64 = ref.astype(np.float64).ravel()
        diff = y64 - r64
        nrmse = float(np.sqrt(np.mean(diff * diff))
                      / (np.sqrt(np.mean(r64 * r64)) + 1e-12))
        norm_y = float(np.linalg.norm(y64))
        norm_r = float(np.linalg.norm(r64))
        cos = 1.0 if norm_y == 0.0 and norm_r == 0.0 else \
            float(y64 @ r64 / (norm_y * norm_r + 1e-12))
        return {
            "max_abs_err": (float(np.abs(diff).max()), True),
            "nrmse": (nrmse, nrmse <= NRMSE_TOL),
            "cosine": (cos, cos >= COSINE_TOL),
        }

    shape_tag = "x" + "x".join(str(dim) for dim in x_shape)
    return BaseCase(f"{name}__{shape_tag}_{pattern}_eps{epsilon:g}", OP,
                    [t_x, t_g, float(epsilon), t_y], [t_y],
                    f"{shape_tag}_eps{epsilon:g}", check,
                    decode={"out": np.float16}, seed=seed, refs={"out": ref},
                    repeat_check=pattern not in ABNORMAL)


def cases(runtime):
    """Matrix: shape grid, pad rows, leading dims, epsilon, patterns, reject."""
    specs = []

    def add(name, x_shape, pattern="normal", epsilon=DEFAULT_EPS):
        specs.append({"name": name, "x_shape": x_shape, "pattern": pattern,
                      "epsilon": epsilon, "seed": 6000 + len(specs)})

    # A. Shape grid: N sweep x M sweep (row block / pad-row boundaries)
    for cols in (32, 64, 128, 512, 2048, 4096):
        add(f"n{cols}", (128, cols))
    for rows in (17, 31, 32, 33, 64, 127, 128, 255, 256, 1024):
        add(f"m{rows}", (rows, 2048))
    # B. Largest supported column count and a near-limit shape
    add("n_max_11104", (16, 11104))
    # C. Leading dims (flattened rows keep the per-row contract)
    for shape in ((2, 32, 128), (3, 7, 64), (2, 3, 17, 256)):
        add("lead" + "x".join(map(str, shape)), shape)
    # D. Epsilon variants (attr path: default, small, zero)
    for eps in (DEFAULT_EPS, 1e-3, 0.0):
        add(f"eps{eps:g}", (64, 512), epsilon=eps)
    # E. Data patterns on a nominal shape
    for pat in ("zeros", "tiny", "small", "large", "huge", "constant", "alt",
                "mixed", "negative", "ones"):
        add(f"pat_{pat}", (128, 2048), pattern=pat)
    # F. Extreme / abnormal inputs (inf/nan -> smoke only)
    for pat in ("fp16_max", "denorm", "neg_zero", "spike", "row_zero",
                "inf", "nan"):
        add(f"ext_{pat}", (64, 512), pattern=pat)
    out = [_make(runtime, **spec) for spec in specs]
    # G. Documented rejections: N alignment floor / ceiling and a gamma
    #    mismatch (x tail != gamma length).
    out.append(_rejected(runtime, "reject_n48", (32, 48), 48, seed=6900))
    out.append(_rejected(runtime, "reject_n16", (32, 16), 16, seed=6901))
    out.append(_rejected(runtime, "reject_n11200", (16, 11200), 11200, seed=6902))
    out.append(_rejected(runtime, "reject_tail_mismatch", (32, 128), 64, seed=6903))
    # uint16 DataCopyParams stride guard: m1t*16-1 must fit uint16, i.e.
    # M <= 65536 rows for the NZ scatter.
    out.append(_rejected(runtime, "reject_m65537", (65537, 32), 32, seed=6904))
    return out


def _rejected(runtime, name, x_shape, gamma_len, seed):
    """A shape outside the supported contract: tiling must refuse it."""
    pattern = "normal"
    x = gen(x_shape, pattern, seed)
    gamma = np.ones(gamma_len, np.float16)
    t_x = _nz_view_tensor(runtime, x, x_shape, "x")
    t_g = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_y = _nz_view_out(runtime, x_shape, "out")
    return BaseCase(name, OP, [t_x, t_g, float(DEFAULT_EPS), t_y], [],
                    "reject", lambda unused_outs: {}, expect_error=True,
                    seed=seed)
