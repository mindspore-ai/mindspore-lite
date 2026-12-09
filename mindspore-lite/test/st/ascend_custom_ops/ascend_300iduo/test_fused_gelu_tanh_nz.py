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
"""FusedGeluTanhNZ single-operator case matrix (Atlas 300I Duo).

Coverage: fp16 FRACTAL_NZ in/out, totalElems % 256 == 0, single-chunk
(<= 12288 elements) and multi-chunk striped paths, minimal and
non-64-aligned-column shapes (as long as M/N stay 16-aligned for NZ).
"""
import numpy as np

from aclnn_runtime import BaseCase, nz2nd
from test_utils import ABNORMAL, cosine, gen, nrmse, smoke_metrics

OP = "FusedGeluTanhNZ"

# fp16 output + mixed f16/f32 chain: absolute error tracks |x| (ulp at |x|~8 is
# 8e-3), so gate on relative L2 and cosine; max_abs_err is reported only.
NRMSE_TOL = 3e-3
COSINE_TOL = 0.9999


def _gelu_ref(x):
    """y = x / (1 + exp(-sqrt(8/pi) * (x + 0.044715 x^3))), fp32."""
    xf = x.astype(np.float32)
    return xf / (1.0 + np.exp(-1.5957691216057308 * (xf + 0.044715 * xf ** 3)))


def _make(runtime, name, m_rows, n_cols, pattern="normal", seed=0):
    """Build one GELU-tanh case: NZ input, golden and accuracy gates."""
    assert (m_rows * n_cols) % 256 == 0 and m_rows % 16 == 0 and n_cols % 16 == 0
    x = gen((m_rows, n_cols), pattern, seed, np.float16, 3.0)
    t_x = runtime.tensor_nz(x, 16, "x")
    t_y = runtime.out_nz((m_rows, n_cols), np.float16, 16, "y")
    args = [t_x, t_y]

    ref = _gelu_ref(x).astype(np.float16)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        y = outs["y"]
        # fp16 saturation is a legitimate outcome of the huge/tiny patterns:
        # both sides must overflow (or not) at the same positions, and the
        # metrics run on the finite subset.
        fin = np.isfinite(y) & np.isfinite(ref)
        nan_mismatch = int(np.count_nonzero(np.isfinite(y) != np.isfinite(ref)))
        if fin.any():
            yf, rf = y[fin].astype(np.float32), ref[fin].astype(np.float32)
            max_err = float(np.abs(yf.astype(np.float64)
                                   - rf.astype(np.float64)).max())
            nr = nrmse(yf, rf)
            cs = cosine(yf, rf)
        else:
            max_err, nr, cs = 0.0, 0.0, 1.0
        # The tiny/zeros patterns have no relative signal; for them the
        # sub-ULP absolute floor is the gate. max_abs_err is otherwise only
        # reported (at |x| ~ 1e4 one fp16 ULP is 32).
        tiny = float(np.abs(rf).max()) < 1e-3 if fin.any() else True
        return {
            "nan_mismatch": (nan_mismatch, nan_mismatch == 0),
            "max_abs_err": (max_err, bool(np.isfinite(max_err))),
            "nrmse": (nr, (nr <= NRMSE_TOL) or (tiny and max_err <= 1e-6)),
            "cosine": (cs, (cs >= COSINE_TOL) or (tiny and max_err <= 1e-6)),
        }

    # inf/nan smoke cases only assert completion: NaN payload bits need not
    # be stable across launches, so skip the bit-exact re-launch gate.
    return BaseCase(f"{name}__x{m_rows}x{n_cols}_{pattern}", OP, args, [t_y],
                f"x{m_rows}x{n_cols}", check,
                decode={"y": (np.float16,
                             lambda raw: nz2nd(raw, m_rows, n_cols, 16, np.float16))},
                seed=seed, refs={"y": ref},
                repeat_check=pattern not in ABNORMAL)


SHAPES = [
    (16, 16),      # one fractal
    (64, 48),      # N not a 64-multiple
    (64, 128),     # one chunk
    (256, 256),    # multi-chunk stripes
    (1024, 4096),  # 342 chunks over 8 cores
    (16, 768),     # exactly 12288 elems = one full chunk
    (32, 400),     # 12800 elems = chunk + 512 tail
    (64, 192),     # 12288 elems via a different decomposition
    (2048, 2048),  # large multi-chunk
]

PATTERNS = ["normal", "large", "huge", "tiny", "zeros", "alt", "constant",
            "mixed", "negative"]


EXTREME = ["fp16_max", "denorm", "neg_zero", "spike", "row_zero", "inf", "nan"]


def cases(runtime):
    """Return the FusedGeluTanhNZ case list."""
    out = []
    i = 0
    for (m_rows, n_cols) in SHAPES:
        for pat in PATTERNS:
            out.append(_make(runtime, "gelu", m_rows, n_cols, pat, seed=500 + i))
            i += 1
    # Extreme / abnormal inputs on three shapes (inf/nan -> smoke only).
    for (m_rows, n_cols) in ((64, 128), (256, 256), (1024, 4096)):
        for pat in EXTREME:
            out.append(_make(runtime, "gelu", m_rows, n_cols, pat, seed=1100 + i))
            i += 1
    return out
