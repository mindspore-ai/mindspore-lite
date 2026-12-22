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
"""FusedQkProjNormRopeNdSplit single-operator case matrix (Atlas 300I Duo).

Semantics (x1/wq/wk FRACTAL_NZ fp16, gamma/cos/sin ND fp16; x1 [1, S, K],
wq/wk [K, N], N = NH * 128, cos/sin [S, 64]):
    y = fp16( x1 @ w )                              # fp32 Cube GEMM -> fp16
    u = y.float() * rsqrt(mean(y.float()^2) + eps) * gamma.float()
    real = u[..., 0::2] * cos - u[..., 1::2] * sin  # GPT-J even/odd rotation
    imag = u[..., 0::2] * sin + u[..., 1::2] * cos
    q = cat([real, imag], -1)                       # per head, [1, S, N]
    q_img = q[:, text_len:], q_txt = q[:, :text_len],
    k = k_proj, k_txt = k[:, :text_len]

Coverage: deployment shapes, sequence/head/K sweeps, text_len and epsilon
variants, rope and gamma variants, the full data-pattern set, derive-by-zero
attributes, determinism soak, and documented rejections. Accuracy is gated by
nrmse / cosine against an fp32 golden reproducing the fp16 GEMM staging.

The matrix has 104 cases (80 positive + 24 metadata rejections), including
the exact Qwen-Image-2.1 DiT scenarios for both TP degrees: TP=4 (heads/rank
8, S=4128/text_len=32 and S=4224/text_len=128) and TP=2 (heads/rank 16, same
two S/text_len pairs), K=4096, head_dim=128, eps=1e-6.
"""
import zlib

import numpy as np

from aclnn_runtime import ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, PATTERNS, cosine, gen, nrmse, salted_rng, \
    smoke_metrics

OP = "FusedQkProjNormRopeNdSplit"
FRACTAL = 16
HEAD_DIM = 128
HALF = HEAD_DIM // 2
DEFAULT_EPS = 1e-6
NRMSE_TOL = 1e-3
COSINE_TOL = 0.9999
SMOKE_PATTERNS = tuple(ABNORMAL) + ("fp16_max",)
OUT_NAMES = ("q_img", "q_txt", "k", "k_txt")


def _rope_tables(rows, kind, rng):
    """cos/sin [rows, 64] tables: realistic angles, identity, zeros, random."""
    if kind == "unitary":
        theta = 10000.0 ** (-np.arange(HALF, dtype=np.float32) * 2.0 / HEAD_DIM)
        angles = np.arange(rows, dtype=np.float32)[:, None] * theta[None, :]
        return (np.cos(angles).astype(np.float16),
                np.sin(angles).astype(np.float16))
    if kind == "identity":
        return (np.ones((rows, HALF), np.float16),
                np.zeros((rows, HALF), np.float16))
    if kind == "zeros":
        return (np.zeros((rows, HALF), np.float16),
                np.zeros((rows, HALF), np.float16))
    if kind == "half_turn":
        return (np.zeros((rows, HALF), np.float16),
                np.ones((rows, HALF), np.float16))
    return (rng.uniform(-1.0, 1.0, (rows, HALF)).astype(np.float16),
            rng.uniform(-1.0, 1.0, (rows, HALF)).astype(np.float16))


def _ref_split(q, k, tl):
    return {
        "q_img": np.ascontiguousarray(q[:, tl:]),
        "q_txt": np.ascontiguousarray(q[:, :tl]),
        "k": np.ascontiguousarray(k),
        "k_txt": np.ascontiguousarray(k[:, :tl]),
    }


def _make(runtime, name, s, k, nh, text_len, epsilon=DEFAULT_EPS,
          pattern="normal", gamma_pattern="normal", gamma_k_pattern=None,
          rope="random", weight_scale=0.05, num_heads_attr=None,
          head_dim_attr=None, stress=0, seed=0):
    """Build one fused QK projection + norm + RoPE + split case."""
    if num_heads_attr is None:
        num_heads_attr = nh
    if head_dim_attr is None:
        head_dim_attr = HEAD_DIM
    rng = salted_rng(seed)
    d = HEAD_DIM
    n = nh * d
    x = gen((1, s, k), pattern, seed)
    wq = (rng.standard_normal((k, n)) * weight_scale).astype(np.float16)
    wk = (rng.standard_normal((k, n)) * weight_scale).astype(np.float16)
    gq = gen((d,), gamma_pattern, seed + 3)
    gk = gen((d,), gamma_k_pattern or gamma_pattern, seed + 4)
    cos, sin = _rope_tables(s, rope, rng)

    t_x1 = runtime.tensor_nz(x, FRACTAL, "x1")
    t_wq = runtime.tensor_nz(wq, FRACTAL, "wq")
    t_wk = runtime.tensor_nz(wk, FRACTAL, "wk")
    t_gq = runtime.tensor(gq, ACL_FORMAT_ND, "gamma_q")
    t_gk = runtime.tensor(gk, ACL_FORMAT_ND, "gamma_k")
    t_cos = runtime.tensor(cos, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor(sin, ACL_FORMAT_ND, "sin")
    shapes = {
        "q_img": (1, s - text_len, n),
        "q_txt": (1, text_len, n),
        "k": (1, s, n),
        "k_txt": (1, text_len, n),
    }
    outs = [runtime.out(shapes[key], np.float16, ACL_FORMAT_ND, key)
            for key in OUT_NAMES]
    args = [t_x1, t_wq, t_wk, t_gq, t_gk, t_cos, t_sin,
            int(num_heads_attr), int(head_dim_attr), float(epsilon),
            int(text_len)] + outs

    xf = x.reshape(s, -1).astype(np.float32)
    eps32 = np.float32(epsilon)

    def chain(w, g):
        y = (xf @ w.astype(np.float32)).astype(np.float16).astype(np.float32)
        yf = y.reshape(s, nh, d)
        var = np.mean(yf * yf, axis=-1, keepdims=True, dtype=np.float32)
        inv = np.float32(1.0) / np.sqrt(var + eps32)
        u = (yf * inv) * g.astype(np.float32)[None, None, :]
        even, odd = u[..., 0::2], u[..., 1::2]
        c = cos.astype(np.float32)[:, None, :]
        sc = sin.astype(np.float32)[:, None, :]
        real = even * c - odd * sc
        imag = even * sc + odd * c
        return np.concatenate([real, imag],
                              axis=-1).reshape((1, s, n)).astype(np.float16)

    ref = _ref_split(chain(wq, gq), chain(wk, gk), text_len)

    def check(outs_decoded):
        if pattern in SMOKE_PATTERNS:
            return smoke_metrics(outs_decoded)
        res = {}
        for key in OUT_NAMES:
            got = outs_decoded[key]
            want = ref[key]
            err = nrmse(got, want)
            cos_sim = cosine(got, want)
            diff = np.abs(got.astype(np.float32) - want.astype(np.float32))
            res[f"{key}_nrmse"] = (err, err <= NRMSE_TOL)
            res[f"{key}_cosine"] = (cos_sim, cos_sim >= COSINE_TOL)
            res[f"{key}_max_abs_err"] = (float(diff.max()), True)
        return res

    tag = (f"S{s}_K{k}_NH{nh}_TL{text_len}_{pattern}_g{gamma_pattern}"
           f"_{rope}_eps{epsilon:g}_w{weight_scale:g}")
    decode = {key: np.float16 for key in OUT_NAMES}
    return BaseCase(f"{name}__{tag}", OP, args, outs, tag, check,
                    decode=decode, seed=seed, refs=ref, stress=stress,
                    repeat_check=pattern not in SMOKE_PATTERNS)


def _rejected(runtime, name, x_shape=(1, 64, 256), wq_shape=(256, 256),
              wk_shape=(256, 256), gq_shape=(128,), gk_shape=(128,),
              cos_shape=(64, 64), sin_shape=(64, 64), num_heads=2,
              head_dim=HEAD_DIM, epsilon=DEFAULT_EPS, text_len=32,
              x_dtype=np.float16, wq_dtype=np.float16, gq_dtype=np.float16,
              y_dtype=np.float16, seed=0):
    """Metadata-only contract violation: tiling must refuse it."""
    s = x_shape[1] if len(x_shape) >= 3 else 64
    n = wq_shape[1] if len(wq_shape) >= 2 else 256
    n = max(1, int(n))
    img_rows = max(1, s - text_len) if s > text_len else 1
    txt_rows = max(1, text_len) if text_len > 0 else 1
    t_x1 = runtime.tensor_meta(x_shape, x_dtype, ACL_FORMAT_FRACTAL_NZ, "x1",
                               fractal_cols=FRACTAL)
    t_wq = runtime.tensor_meta(wq_shape, wq_dtype, ACL_FORMAT_FRACTAL_NZ,
                               "wq", fractal_cols=FRACTAL)
    t_wk = runtime.tensor_meta(wk_shape, wq_dtype, ACL_FORMAT_FRACTAL_NZ,
                               "wk", fractal_cols=FRACTAL)
    t_gq = runtime.tensor_meta(gq_shape, gq_dtype, ACL_FORMAT_ND, "gamma_q")
    t_gk = runtime.tensor_meta(gk_shape, np.float16, ACL_FORMAT_ND, "gamma_k")
    t_cos = runtime.tensor_meta(cos_shape, np.float16, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor_meta(sin_shape, np.float16, ACL_FORMAT_ND, "sin")
    outs = [
        runtime.tensor_meta((1, img_rows, n), y_dtype, ACL_FORMAT_ND, "q_img"),
        runtime.tensor_meta((1, txt_rows, n), y_dtype, ACL_FORMAT_ND, "q_txt"),
        runtime.tensor_meta((1, max(1, s), n), y_dtype, ACL_FORMAT_ND, "k"),
        runtime.tensor_meta((1, txt_rows, n), y_dtype, ACL_FORMAT_ND, "k_txt"),
    ]
    args = [t_x1, t_wq, t_wk, t_gq, t_gk, t_cos, t_sin,
            int(num_heads), int(head_dim), float(epsilon), int(text_len)] + outs
    return BaseCase(name, OP, args, [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def _rejections(runtime):
    """Build the shape/attribute rejection matrix."""
    out = []

    def add(name, **kwargs):
        out.append(_rejected(runtime, name, seed=40000 + len(out), **kwargs))

    # Shape / rank / divisibility contract.
    add("reject_x_rank2", x_shape=(64, 256))
    add("reject_x_rank4", x_shape=(1, 1, 64, 256))
    add("reject_wq_rank3", wq_shape=(1, 256, 256))
    add("reject_batch2", x_shape=(2, 64, 256))
    add("reject_s_mod16", x_shape=(1, 24, 256))
    add("reject_k_mod256", x_shape=(1, 64, 128), wq_shape=(128, 256),
        wk_shape=(128, 256))
    add("reject_n_mod128", wq_shape=(256, 64), wk_shape=(256, 64))
    add("reject_wq_k_mismatch", wq_shape=(128, 256))
    add("reject_wk_k_mismatch", wk_shape=(128, 256))
    add("reject_wk_n_mismatch", wk_shape=(256, 128))
    # Norm weights and rope tables.
    add("reject_gq_rank2", gq_shape=(1, 128))
    add("reject_gq_len64", gq_shape=(64,))
    add("reject_gk_len192", gk_shape=(192,))
    add("reject_cos_numel", cos_shape=(32, 64))
    add("reject_sin_numel", sin_shape=(64, 32))
    # Attributes.
    add("reject_text_len_0", text_len=0)
    add("reject_text_len_neg", text_len=-32)
    add("reject_text_len_ge_s", text_len=64)
    add("reject_text_len_mod32", text_len=16)
    add("reject_num_heads_mismatch", num_heads=4)
    add("reject_head_dim_mismatch", head_dim=64)
    # Dtypes.
    add("reject_x_fp32", x_dtype=np.float32)
    add("reject_gq_fp32", gq_dtype=np.float32)
    add("reject_y_fp32", y_dtype=np.float32)
    return out


def cases(runtime):
    """Matrix: deployment shapes, sweeps, attr variants, patterns, rejects."""
    out = []

    def add(name, s, k, nh, text_len, **kwargs):
        kwargs.setdefault("seed", 60000 + zlib.crc32(name.encode()) % 8000)
        out.append(_make(runtime, name, s, k, nh, text_len, **kwargs))

    # A. Deployment-like shapes for both Qwen-Image-2.1 TP degrees:
    # TP=4 default heads/rank=8 (N=1024) and TP=2 heads/rank=16 (N=2048),
    # S=text_len(32)+image_tokens(4096)=4128 (and 4224 for 128-token text).
    add("deploy_4128_tl32", 4128, 4096, 8, 32, rope="unitary", seed=60001)
    add("deploy_4224_tl128", 4224, 4096, 8, 128, rope="unitary", seed=60002)
    add("model_tp2_4128_tl32", 4128, 4096, 16, 32, rope="unitary",
        epsilon=1e-6, seed=60003)
    add("model_tp2_4224_tl128", 4224, 4096, 16, 128, rope="unitary",
        epsilon=1e-6, seed=60004)

    # B. Sequence sweep across m-tile (256) / sub-quadrant (128) / text
    #    boundaries and per-core ragged tails.
    for s, tl in ((48, 32), (64, 32), (80, 32), (128, 32), (128, 64),
                  (240, 32), (256, 32), (272, 32), (512, 64), (528, 32),
                  (1024, 128), (2048, 128)):
        add(f"s{s}_tl{tl}", s, 256, 2, tl)
    # Wave-schedule exercise: NH=8 with mTiles=2 enables the 2-wave path.
    add("s272_nh8_wave2", 272, 256, 8, 32)

    # C. K sweep across the 256-element slab boundary.
    for k in (256, 512, 768, 1024, 2048):
        add(f"k{k}", 64, k, 2, 32)

    # D. Head sweep: NH=1/3/4/8/16 exercise 1-wave, non-divisible and the
    #    2-wave head-group schedules (S=1024 -> mTiles=4).
    for nh in (1, 2, 3, 4, 8, 16):
        add(f"nh{nh}", 1024, 256, nh, 32)

    # E. text_len boundary sweep (all multiples of 32 below S=512).
    for tl in (32, 64, 96, 128, 160, 256, 480):
        add(f"tl{tl}", 512, 256, 2, tl)

    # F. Epsilon variants (0.0 only on a well-conditioned normal input).
    for eps in (DEFAULT_EPS, 1e-5, 1e-3, 1.0, 0.0):
        add(f"eps{eps:g}", 128, 256, 2, 32, epsilon=eps)

    # G. Rope variants.
    for rope in ("unitary", "identity", "zeros", "half_turn", "random"):
        add(f"rope_{rope}", 128, 256, 2, 32, rope=rope)

    # H. Gamma patterns and asymmetric q/k gamma.
    for gpat in ("normal", "ones", "zeros", "negative", "constant", "small",
                 "large"):
        add(f"gamma_{gpat}", 128, 256, 2, 32, gamma_pattern=gpat)
    add("gamma_q_ones_k_zeros", 128, 256, 2, 32,
        gamma_pattern="ones", gamma_k_pattern="zeros")
    add("gamma_q_neg_k_normal", 128, 256, 2, 32,
        gamma_pattern="negative", gamma_k_pattern="normal")

    # I. Weight-scale variants, including zero weights.
    for ws in (0.0, 0.02, 0.1, 0.5):
        add(f"wscale{ws:g}", 128, 256, 2, 32, weight_scale=ws)

    # J. Attribute derivation: num_heads/head_dim == 0 derive from shapes.
    add("derive_attrs_zero", 128, 256, 2, 32, num_heads_attr=0,
        head_dim_attr=0)
    add("attrs_explicit", 128, 256, 2, 32)

    # K. Full data-pattern set on a nominal shape.
    for pat in PATTERNS:
        add(f"pat_{pat}", 64, 256, 2, 32, pattern=pat)

    # L. Determinism soak.
    add("stress_soak", 272, 512, 4, 64, stress=3)

    out.extend(_rejections(runtime))
    return out
