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
"""Shared data-pattern helpers for the boundary/stability case matrices.

Every operator's case module sweeps shapes x build options x DATA PATTERNS:
the extrema of the fp16/int8 domains are where a kernel's reduction,
quantisation and clamping paths diverge, so each matrix deliberately includes
all-zero / tiny / huge / constant / alternating / mixed-magnitude inputs.
"""
import numpy as np

PATTERNS = [
    "normal",     # N(0, 0.5)        -- the nominal operating point
    "normal1",    # N(0, 1.0)
    "zeros",      # all-zero         -- absmax == 0 / quant-by-zero path
    "tiny",       # N(0, 1e-6)       -- near the 1e-12 quant epsilon
    "small",      # N(0, 1e-3)
    "large",      # N(0, 100)
    "huge",       # N(0, 1e4)        -- fp16 saturation region
    "constant",   # all 0.7          -- zero variance across the reduce axis
    "alt",        # +-1 alternating  -- sign flips across the reduce axis
    "mixed",      # row-wise scales  -- 1e-3 .. 1e2 in one tensor
    "ones",       # all 1.0
    "negative",   # -|N(0, 0.5)|     -- one-sided negative
]


def gen(shape, pattern, seed=0, dtype=np.float16, scale=1.0):
    """Generate an input of ``shape`` following ``pattern``."""
    rng = np.random.default_rng(seed)
    shape = tuple(shape)
    if pattern == "normal":
        data = rng.standard_normal(shape) * 0.5
    elif pattern == "normal1":
        data = rng.standard_normal(shape)
    elif pattern == "zeros":
        data = np.zeros(shape)
    elif pattern == "tiny":
        data = rng.standard_normal(shape) * 1e-6
    elif pattern == "small":
        data = rng.standard_normal(shape) * 1e-3
    elif pattern == "large":
        data = rng.standard_normal(shape) * 100.0
    elif pattern == "huge":
        data = rng.standard_normal(shape) * 1e4
    elif pattern == "constant":
        data = np.full(shape, 0.7)
    elif pattern == "alt":
        data = np.ones(shape)
        data.reshape(-1, shape[-1])[:, 1::2] = -1.0
    elif pattern == "mixed":
        # Row-wise magnitudes spanning 1e-3..1e2 in ONE tensor: exercises the
        # per-row reductions with data ~1e5 dynamic range across rows.
        if len(shape) >= 2:
            rows = shape[-2]
            # 1e-3..1e2 keeps data ~1e5 dynamic range across rows while the
            # quantisation multiplier 127/absmax stays inside fp16 (data 1e-6
            # row would push 127/absmax to inf and make the case untestable).
            row_scale = np.geomspace(1e-3, 1e2, rows)
            scale_grid = row_scale.reshape((1,) * (len(shape) - 2) + (rows, 1))
            data = rng.standard_normal(shape) * scale_grid
        else:
            data = rng.standard_normal(shape) * 1e3
    elif pattern == "ones":
        data = np.ones(shape)
    elif pattern == "negative":
        data = -np.abs(rng.standard_normal(shape) * 0.5)
    else:
        raise ValueError(f"unknown pattern {pattern}")
    data = data * scale
    if dtype == np.float16:
        data = np.clip(data, -60000.0, 60000.0)
    return data.astype(dtype)


def cosine(a, b):
    """Cosine similarity with the degenerate all-zero case defined as 1.0."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(a @ b / (na * nb + 1e-12))


def nrmse(a, b):
    """Normalized root-mean-square error of ``a`` relative to ``b``."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((b ** 2).mean()) + 1e-12))


def rel_err_metric(value, ref, tol):
    """Relative error that tolerates matching non-finite entries.

    Extreme fp16 inputs legitimately overflow along the kernel chain, so the
    device and the golden may both produce inf/nan at the SAME positions. Those
    entries are excluded from the relative error; a position where only one side
    is non-finite counts as a mismatch and forces the metric to fail.
    """
    value = np.asarray(value, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    fin = np.isfinite(value) & np.isfinite(ref)
    # A position only counts as matching non-finite when the KIND matches too:
    # nan on one side and inf on the other is a mismatch, not a pass.
    both_bad_mismatch = int(np.count_nonzero((np.isfinite(value) != np.isfinite(ref))
                                             | (np.isnan(value) != np.isnan(ref))))
    if fin.any():
        rel = np.abs(value[fin] - ref[fin]) / np.maximum(np.abs(ref[fin]), 1e-12)
        worst = float(rel.max())
    else:
        worst = 0.0
    ok = worst <= tol and both_bad_mismatch == 0
    return worst, ok, both_bad_mismatch


def sweep(*axes):
    """Cartesian product of the given axes, as dicts."""
    out = [{}]
    for k, vals in axes:
        out = [dict(d, **{k: v}) for d in out for v in vals]
    return out
