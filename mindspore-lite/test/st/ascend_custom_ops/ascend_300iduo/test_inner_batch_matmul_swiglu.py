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
"""InnerBatchMatMulSwiGLU single-operator case matrix (Atlas 300I Duo Cube).

Fused GEMM + SwiGLU epilogue on fp16 FRACTAL_NZ tensors:
    gu   = fp16(x1 @ x2)                       # fp32 Cube accumulate
    x2   columns are interleaved in 128-wide gate/up blocks:
         output col j -> block b=j//128, r=j%128,
         gate = gu[..., b*256+r], up = gu[..., b*256+128+r]
    g32  = float(gate); sig32 = onesValue/(1+exp(-g32)); sig16 = fp16(sig32)
    y16  = fp16(up * fp16(gate * sig16))       # optional fp16 Muls(out_scale)
    onesValue = fp16(out_scale) when out_scale != 1 is a positive finite
    power-of-two fp16 value (folded path, model uses 0.0625); otherwise 1.0
    with a final fp16 Muls(fp16(out_scale)).

Output logical shape [..., M, N/2], physical FRACTAL_NZ.

Coverage: exact Qwen-Image-2.1 TP=2/TP=4 production shapes, legal shape and
alignment boundaries, out_scale folded/non-folded paths, data patterns,
determinism soak, and the documented rejection matrix.  Golden accumulates the
GEMM in fp64 in row chunks, casts once to fp16, then reproduces the exact fp16
SwiGLU chain.  Accuracy is gated by nrmse / cosine against that golden.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_FRACTAL_NZ, BaseCase, nz2nd
from test_utils import ABNORMAL, gen, nrmse, smoke_metrics

OP = "InnerBatchMatMulSwiGLU"
FRACTAL = 16
NRMSE_TOL = 5e-3
COSINE_TOL = 0.9999
# Per-case device memory budget (inputs + output + NZ copies); the exact TP=2
# model case is ~185MB raw, so the cap is 1GB.
MAX_DEVICE_BYTES = 1024 * 1024 * 1024


def _cosine(actual, ref):
    """Cosine similarity without the epsilon inflation for tiny outputs."""
    a = np.asarray(actual, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    na, nr = np.linalg.norm(a), np.linalg.norm(r)
    if na == 0.0 and nr == 0.0:
        return 1.0
    return float(a @ r / (na * nr))


def _scale_mode(out_scale):
    """Return ('none'|'fold'|'mul', fp16(out_scale)) matching kernel Init."""
    if float(out_scale) == 1.0:
        return "none", np.float16(1.0)
    s16 = np.float16(out_scale)
    s32 = np.float32(s16)
    bits = int(np.asarray(s32, dtype=np.float32).view(np.uint32))
    if (np.isfinite(s32) and 0 < s32 <= 65504.0
            and (bits & 0x7FFFFF) == 0):
        return "fold", s16
    return "mul", s16


def _golden(x1, x2, out_scale):
    """fp64 GEMM (row-chunked) + exact fp16 SwiGLU chain."""
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    lead = x1.shape[:-2]
    m, k = x1.shape[-2], x1.shape[-1]
    n = x2.shape[-1]
    if k != x2.shape[0] or n % 256 != 0:
        raise ValueError("bad shape for golden")
    mode, s16 = _scale_mode(out_scale)
    s32 = np.float32(s16)
    x1_2d = x1.reshape(-1, k)
    x2_64 = x2.astype(np.float64)
    out_rows = np.empty((x1_2d.shape[0], n // 2), dtype=np.float16)
    chunk = 256
    for start in range(0, x1_2d.shape[0], chunk):
        end = min(x1_2d.shape[0], start + chunk)
        gu = (x1_2d[start:end].astype(np.float64) @ x2_64).astype(np.float16)
        blocks = gu.reshape(end - start, n // 256, 2, 128)
        gate = blocks[:, :, 0, :].reshape(end - start, n // 2)
        up = blocks[:, :, 1, :].reshape(end - start, n // 2)
        g32 = gate.astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            e = np.exp(-g32)
            if mode == "fold":
                sig16 = (s32 / (np.float32(1.0) + e)).astype(np.float16)
            else:
                sig16 = (np.float32(1.0) / (np.float32(1.0) + e)).astype(
                    np.float16)
            silu16 = (gate.astype(np.float32) * sig16.astype(np.float32)
                      ).astype(np.float16)
            y16 = (up.astype(np.float32) * silu16.astype(np.float32)
                   ).astype(np.float16)
            if mode == "mul":
                y16 = (y16.astype(np.float32) * s32).astype(np.float16)
        out_rows[start:end] = y16
    return out_rows.reshape(lead + (m, n // 2))


def _nz_roundtrip_max_err(host, rows, cols, ref):
    """Max abs error after NZ->ND roundtrip of the raw output bytes."""
    ref = np.asarray(ref)
    blocks = int(np.prod(ref.shape[:-2])) if ref.ndim > 2 else 1
    flat = np.asarray(host).reshape(blocks, -1)
    ref3 = ref.reshape(blocks, rows, cols)
    worst = 0.0
    for blk in range(blocks):
        back = nz2nd(flat[blk], rows, cols, FRACTAL, ref.dtype)
        if np.array_equal(back, ref3[blk]):
            continue
        diff = np.abs(back.astype(np.float32) - ref3[blk].astype(np.float32))
        if diff.size:
            worst = max(worst, float(diff.max()))
    return worst


def _dims(shape):
    return "x".join(str(int(d)) for d in shape)


def _build(runtime, name, x1_shape, x2_shape, out_scale=1.0, base_m=0,
           base_n=0, adj_x1=0, adj_x2=0, x1_pattern="normal",
           x2_pattern="normal", amp1=0.2, amp2=0.2, seed=0, stress=0):
    """Build one InnerBatchMatMulSwiGLU accuracy case with fp64 GEMM golden."""
    x1_shape = tuple(int(d) for d in x1_shape)
    x2_shape = tuple(int(d) for d in x2_shape)
    if x1_shape[-1] != x2_shape[-2]:
        raise ValueError("K mismatch")
    m, k = x1_shape[-2], x1_shape[-1]
    n = x2_shape[-1]
    if m % FRACTAL or k % FRACTAL or n % FRACTAL:
        raise ValueError("dimension not 16-aligned")
    if x2_shape[:-2] != ():
        raise ValueError("golden helper expects rank-2 x2")

    x1 = gen(x1_shape, x1_pattern, seed, np.float16, amp1)
    x2 = gen(x2_shape, x2_pattern, seed + 1, np.float16, amp2)
    out_shape = x1_shape[:-2] + (m, n // 2)

    t_x1 = runtime.tensor_nz(x1, FRACTAL, "x1")
    t_x2 = runtime.tensor_nz(x2, FRACTAL, "x2")
    nz_err = max(_nz_roundtrip_max_err(t_x1.host, m, k, x1),
                 _nz_roundtrip_max_err(t_x2.host, k, n, x2))
    t_y = runtime.out_nz(out_shape, np.float16, FRACTAL, "y")

    elems = (int(np.prod(x1_shape)) + int(np.prod(x2_shape))
             + int(np.prod(out_shape)))
    if elems * 2 * 3 > MAX_DEVICE_BYTES:
        raise ValueError("case exceeds 1024MB device budget")

    ref = _golden(x1, x2, out_scale)
    args = [t_x1, t_x2, None, int(adj_x1), int(adj_x2), int(base_m),
            int(base_n), float(out_scale), t_y]

    def decode(raw):
        return nz2nd(raw, m, n // 2, FRACTAL, np.float16).reshape(out_shape)

    def check(outs):
        if x1_pattern in ABNORMAL or x2_pattern in ABNORMAL:
            return smoke_metrics(outs)
        got = outs["y"]
        err = nrmse(got, ref)
        cos = _cosine(got, ref)
        return {
            "y_nrmse": (err, err <= NRMSE_TOL),
            "y_cosine": (cos, cos >= COSINE_TOL),
            "nz_pack_max_abs_err": (nz_err, nz_err <= 0.0),
        }

    tag = f"{_dims(x1_shape)}__{_dims(x2_shape)}__os{out_scale:g}"
    if (x1_pattern, x2_pattern) != ("normal", "normal"):
        tag += f"__{x1_pattern}_{x2_pattern}"
    shape = f"x1{_dims(x1_shape)}@x2{_dims(x2_shape)}"
    return BaseCase(
        f"{name}__{tag}", OP, args, [t_y], shape, check,
        decode={"y": (np.float16, decode)}, seed=seed, refs={"y": ref},
        repeat_check=not (x1_pattern in ABNORMAL or x2_pattern in ABNORMAL),
        stress=stress)


def _rejected(runtime, name, x1_shape, x2_shape, out_shape=None, adj_x1=0,
              adj_x2=0, base_m=0, base_n=0, out_scale=1.0,
              x1_dtype=np.float16, x2_dtype=np.float16, y_dtype=np.float16,
              bias_shape=None, x1_storage=None, x2_storage=None,
              y_storage=None, seed=0):
    """Metadata-only contract violation: tiling/adapter must refuse it."""
    x1_shape = tuple(int(d) for d in x1_shape)
    x2_shape = tuple(int(d) for d in x2_shape)
    if out_shape is None:
        m = x1_shape[-2] if len(x1_shape) >= 2 else 16
        n = x2_shape[-1] if len(x2_shape) >= 2 else 16
        out_shape = tuple(x1_shape[:-2]) + (m, max(1, n // 2))
    else:
        out_shape = tuple(int(d) for d in out_shape)

    def meta(shape, dtype, fname, storage=None):
        if storage is not None:
            return runtime.tensor_meta(shape, dtype, ACL_FORMAT_FRACTAL_NZ,
                                       fname, storage_shape=storage)
        return runtime.tensor_meta(shape, dtype, ACL_FORMAT_FRACTAL_NZ, fname,
                                   fractal_cols=FRACTAL)

    t_x1 = meta(x1_shape, x1_dtype, "x1", x1_storage)
    t_x2 = meta(x2_shape, x2_dtype, "x2", x2_storage)
    t_bias = None
    if bias_shape is not None:
        t_bias = meta(tuple(int(d) for d in bias_shape), np.float16, "bias")
    t_y = meta(out_shape, y_dtype, "y", y_storage)
    args = [t_x1, t_x2, t_bias, int(adj_x1), int(adj_x2), int(base_m),
            int(base_n), float(out_scale), t_y]
    return BaseCase(name, OP, args, [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def _rejections(runtime):
    """Build the shape/attribute rejection matrix."""
    out = []

    def add(name, **kwargs):
        out.append(_rejected(runtime, name, seed=90000 + len(out), **kwargs))

    good_x1, good_x2 = (1, 512, 4096), (4096, 1024)
    # Optional bias present: the fused SwiGLU contract rejects bias.
    add("reject_bias_row", x1_shape=good_x1, x2_shape=good_x2,
        bias_shape=(1, 1024))
    add("reject_bias_full", x1_shape=good_x1, x2_shape=good_x2,
        bias_shape=(512, 1024))
    # Attributes.
    add("reject_adj_x1", x1_shape=good_x1, x2_shape=good_x2, adj_x1=1)
    add("reject_adj_x2", x1_shape=good_x1, x2_shape=good_x2, adj_x2=1)
    add("reject_base_m64", x1_shape=good_x1, x2_shape=good_x2, base_m=64)
    add("reject_base_n256", x1_shape=good_x1, x2_shape=good_x2, base_n=256)
    # Shape/alignment contract.
    add("reject_n128", x1_shape=good_x1, x2_shape=(4096, 128))
    add("reject_n384", x1_shape=good_x1, x2_shape=(4096, 384))
    add("reject_n_odd", x1_shape=good_x1, x2_shape=(4096, 255))
    add("reject_m520", x1_shape=(1, 520, 4096), x2_shape=good_x2)
    add("reject_m128", x1_shape=(1, 128, 4096), x2_shape=good_x2)
    add("reject_m64_small", x1_shape=(1, 64, 4096), x2_shape=good_x2)
    add("reject_k_not16", x1_shape=(1, 512, 4040),
        x2_shape=(4040, 1024))
    add("reject_k1536", x1_shape=(1, 512, 1536), x2_shape=(1536, 1024))
    add("reject_k1024", x1_shape=(1, 512, 1024), x2_shape=(1024, 1024))
    add("reject_k_mismatch", x1_shape=good_x1, x2_shape=(2048, 1024))
    add("reject_batch2", x1_shape=(2, 512, 4096), x2_shape=good_x2,
        out_shape=(2, 512, 512))
    add("reject_rank1_x1", x1_shape=(16,), x2_shape=good_x2,
        out_shape=(1, 512, 512), x1_storage=(16,),
        y_storage=(1, 512, 512))
    add("reject_rank9_x1", x1_shape=(1, 1, 1, 1, 1, 1, 1, 512, 4096),
        x2_shape=good_x2)
    # Dtypes.
    add("reject_x1_fp32", x1_shape=good_x1, x2_shape=good_x2,
        x1_dtype=np.float32)
    add("reject_x2_fp32", x1_shape=good_x1, x2_shape=good_x2,
        x2_dtype=np.float32)
    add("reject_y_fp32", x1_shape=good_x1, x2_shape=good_x2,
        y_dtype=np.float32)
    return out


def _specs():
    small = {"x1": (1, 512, 1552), "x2": (1552, 1024)}
    return [
        # ---------------- A. Exact Qwen-Image-2.1 DiT production shapes
        # TP=2: S=4128, K=4096, gate/up concat sharded to N=12288,
        # output logical [1,4128,6144], out_scale=0.0625.
        {"name": "model_tp2_swiglu", "x1": (1, 4128, 4096),
         "x2": (4096, 12288), "out_scale": 0.0625,
         "amp1": 0.3, "amp2": 0.4, "seed": 88001},
        # TP=4: N=6144, output logical [1,4128,3072].
        {"name": "model_tp4_swiglu", "x1": (1, 4128, 4096),
         "x2": (4096, 6144), "out_scale": 0.0625,
         "amp1": 0.3, "amp2": 0.4, "seed": 88002},

        # ---------------- B. Legal shape/alignment boundaries
        {"name": "b01_rank2_min", "x1": (512, 1552), "x2": (1552, 1024),
         "amp1": 0.2, "amp2": 0.2, "seed": 88003},
        {"name": "b02_rank3_min", "x1": (1, 512, 1552),
         "x2": (1552, 1024), "amp1": 0.2, "amp2": 0.2, "seed": 88004},
        {"name": "b03_m256_n2048", "x1": (1, 256, 1552),
         "x2": (1552, 2048), "amp1": 0.2, "amp2": 0.2, "seed": 88005},
        {"name": "b04_m1024_n512", "x1": (1, 1024, 1552),
         "x2": (1552, 512), "amp1": 0.2, "amp2": 0.2, "seed": 88006},
        {"name": "b05_k2048", "x1": (1, 512, 2048),
         "x2": (2048, 1024), "amp1": 0.2, "amp2": 0.15, "seed": 88007},
        {"name": "b06_k4096", "x1": (1, 512, 4096),
         "x2": (4096, 1024), "amp1": 0.2, "amp2": 0.15, "seed": 88008},
        {"name": "b07_rank4_batch1", "x1": (1, 1, 512, 1552),
         "x2": (1552, 1024), "amp1": 0.2, "amp2": 0.2, "seed": 88009},
        # Explicit base_m above the L0A cap is clamped to 128 (accepted).
        {"name": "b08_base_m256_clamped", "x1": (1, 512, 1552),
         "x2": (1552, 1024), "base_m": 256, "amp1": 0.2, "amp2": 0.2,
         "seed": 88010},
        # K = 4032 (multiple of 64, not 128): slab depth 64, 63 full chunks.
        {"name": "b09_k4032", "x1": (1, 512, 4032),
         "x2": (4032, 1024), "amp1": 0.2, "amp2": 0.15, "seed": 88011},

        # ---------------- C. out_scale folded / non-folded paths
        {"name": "c01_scale_00625", **small, "out_scale": 0.0625,
         "amp1": 0.2, "amp2": 0.2, "seed": 88012},
        {"name": "c02_scale_05", **small, "out_scale": 0.5,
         "amp1": 0.2, "amp2": 0.2, "seed": 88013},
        {"name": "c03_scale_2", **small, "out_scale": 2.0,
         "amp1": 0.15, "amp2": 0.15, "seed": 88014},
        {"name": "c04_scale_01_mul", **small, "out_scale": 0.1,
         "amp1": 0.2, "amp2": 0.2, "seed": 88015},
        {"name": "c05_scale_3_mul", **small, "out_scale": 3.0,
         "amp1": 0.15, "amp2": 0.15, "seed": 88016},
        {"name": "c06_scale_neg1_mul", **small, "out_scale": -1.0,
         "amp1": 0.2, "amp2": 0.2, "seed": 88017},
        {"name": "c07_scale_zero_mul", **small, "out_scale": 0.0,
         "amp1": 0.2, "amp2": 0.2, "seed": 88018},

        # ---------------- D. Data patterns
        {"name": "d01_pat_zeros", **small, "out_scale": 1.0,
         "x1_pattern": "zeros", "x2_pattern": "normal", "seed": 88020},
        {"name": "d02_pat_small", **small, "out_scale": 1.0,
         "x1_pattern": "small", "x2_pattern": "small", "amp1": 1.0,
         "amp2": 1.0, "seed": 88021},
        {"name": "d03_pat_constant", **small, "out_scale": 1.0,
         "x1_pattern": "constant", "x2_pattern": "constant", "amp1": 0.05,
         "amp2": 0.05, "seed": 88022},
        {"name": "d04_pat_alt", **small, "out_scale": 1.0,
         "x1_pattern": "alt", "x2_pattern": "normal", "amp1": 0.1,
         "amp2": 0.2, "seed": 88023},
        {"name": "d05_pat_mixed", **small, "out_scale": 1.0,
         "x1_pattern": "mixed", "x2_pattern": "normal", "amp1": 1e-3,
         "amp2": 0.2, "seed": 88024},
        {"name": "d06_pat_ones", **small, "out_scale": 1.0,
         "x1_pattern": "ones", "x2_pattern": "normal", "amp1": 0.1,
         "amp2": 0.2, "seed": 88025},
        {"name": "d07_pat_negative", **small, "out_scale": 1.0,
         "x1_pattern": "negative", "x2_pattern": "normal", "amp1": 0.2,
         "amp2": 0.2, "seed": 88026},
        {"name": "d08_pat_row_zero", **small, "out_scale": 1.0,
         "x1_pattern": "row_zero", "x2_pattern": "normal", "amp1": 0.2,
         "amp2": 0.2, "seed": 88027},
        {"name": "d09_pat_large_scaled", **small, "out_scale": 1.0,
         "x1_pattern": "large", "x2_pattern": "normal", "amp1": 1e-3,
         "amp2": 0.2, "seed": 88028},
        {"name": "d10_pat_huge_scaled", **small, "out_scale": 1.0,
         "x1_pattern": "huge", "x2_pattern": "normal", "amp1": 1e-5,
         "amp2": 0.2, "seed": 88029},
        {"name": "d11_pat_spike_scaled", **small, "out_scale": 1.0,
         "x1_pattern": "spike", "x2_pattern": "normal", "amp1": 1e-4,
         "amp2": 0.1, "seed": 88030},
        {"name": "d12_pat_denorm", **small, "out_scale": 1.0,
         "x1_pattern": "denorm", "x2_pattern": "normal", "amp1": 1.0,
         "amp2": 0.2, "seed": 88031},
        {"name": "d13_pat_inf_smoke", **small, "out_scale": 1.0,
         "x1_pattern": "inf", "x2_pattern": "normal", "amp1": 0.2,
         "amp2": 0.2, "seed": 88032},
        {"name": "d14_pat_nan_smoke", **small, "out_scale": 1.0,
         "x1_pattern": "nan", "x2_pattern": "normal", "amp1": 0.2,
         "amp2": 0.2, "seed": 88033},

        # ---------------- E. Determinism soak
        {"name": "e01_stress_soak", **small, "out_scale": 0.0625,
         "amp1": 0.2, "amp2": 0.2, "seed": 88040, "stress": 3},
    ]


def cases(runtime):
    out = []
    for i, spec in enumerate(_specs()):
        kw = dict(spec)
        kw["x1_shape"] = kw.pop("x1")
        kw["x2_shape"] = kw.pop("x2")
        kw.setdefault("seed", 88100 + i)
        out.append(_build(runtime, **kw))
    out.extend(_rejections(runtime))
    return out
