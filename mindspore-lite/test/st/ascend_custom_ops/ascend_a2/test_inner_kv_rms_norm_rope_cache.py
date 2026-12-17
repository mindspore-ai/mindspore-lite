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
"""InnerKvRmsNormRopeCache single-operator case matrix (Atlas 800I A2).

The operator fuses the decode KV prelude into one kernel:

    k_out[0, h, pos] = RoPE_rotate_half(RMSNorm(qkv_k[h]) * gamma)
    v_out[0, h, pos] = qkv_v[h]
    other cache rows = copies of k_cache / v_cache

Semantics covered by the matrix:

1. Cache geometry boundaries: H/L/D ranges (D power of two and multiple of
   16, 16..512), row counts crossing core and copy-tile boundaries, and the
   last cache position.
2. qkv layouts: arbitrary rank (1D/2D/3D), zero or nonzero q prefix, and the
   k/v blocks at the flat tail of qkv.
3. Index dtypes (int32/int64), positions (first/middle/last), epsilon values,
   gamma forms, and rotary table forms (unitary, random, zeros, sentinel
   second half).
4. All 19 data patterns from test_utils; inf/nan go through smoke metrics.
5. Contract rejections for every tiling guard: invalid D, cache rank/batch/
   layout, table lengths, index length/dtype, short qkv, and invalid dtypes.

Golden semantics: RMSNorm runs in fp32 with the kernel's two bf16 rounding
boundaries, RoPE runs in fp32 with a single final bf16 round, and the v row is
copied verbatim from qkv. Copy rows are gated bit-exactly; the computed k row
uses nrmse/cosine gates with an absolute floor for tiny magnitudes.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, PATTERNS, cosine, gen, salted_rng, smoke_metrics

OP = "InnerKvRmsNormRopeCache"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 5e-3
COSINE_TOL = 0.999
DEFAULT_EPS = 1e-6


def _round_bf16(arr):
    """Round an FP32 array to BF16 and back to FP32."""
    return np.asarray(arr, dtype=BF16).astype(np.float32)


def _reference(qkv_k, gamma, cos, sin, epsilon):
    """FP32 RMSNorm with bf16 boundaries, then RoPE rotate-half."""
    head_dim = np.shape(gamma)[0]
    half = head_dim // 2
    x = np.asarray(qkv_k, dtype=np.float32)
    g = np.asarray(gamma, dtype=np.float32)
    c = np.asarray(cos[:half], dtype=np.float32)
    s = np.asarray(sin[:half], dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mean_sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        rstd = np.sqrt(mean_sq + np.float32(epsilon))
        norm = _round_bf16(x / rstd)
        scaled = _round_bf16(norm * g[None, :])
        a = scaled[:, :half]
        b = scaled[:, half:]
        y0 = a * c[None, :] - b * s[None, :]
        y1 = b * c[None, :] + a * s[None, :]
        return np.concatenate([y0, y1], axis=-1).astype(BF16)


def _rope_tables(head_dim, kind, pos, rng):
    """Build full-length duplicated-half cos/sin tables [D]."""
    half = head_dim // 2
    if kind == "zeros":
        c1 = np.zeros(half, dtype=np.float32)
        s1 = np.zeros(half, dtype=np.float32)
    elif kind == "random":
        c1 = rng.uniform(-0.5, 0.5, half).astype(np.float32)
        s1 = rng.uniform(-0.5, 0.5, half).astype(np.float32)
    else:
        theta = 10000.0 ** (-np.arange(half, dtype=np.float32) * 2.0 / head_dim)
        angles = np.float32(pos) * theta
        c1 = np.cos(angles).astype(np.float32)
        s1 = np.sin(angles).astype(np.float32)
    if kind == "sentinel":
        c2 = np.full(half, 9.0, dtype=np.float32)
        s2 = np.full(half, -7.0, dtype=np.float32)
    else:
        c2 = c1
        s2 = s1
    return np.concatenate([c1, c2]).astype(BF16), np.concatenate([s1, s2]).astype(BF16)


def _gamma_values(head_dim, mode, rng):
    """Build the RMSNorm scale vector [D]."""
    if mode == "zeros":
        return np.zeros(head_dim, dtype=BF16)
    if mode == "ones":
        return np.ones(head_dim, dtype=BF16)
    if mode == "negative":
        return (-rng.uniform(0.5, 1.5, head_dim)).astype(BF16)
    return rng.uniform(0.5, 1.5, head_dim).astype(BF16)


def _qkv_shape(total, rank):
    """Shape with the requested rank whose element count is total."""
    if rank == 1:
        return (total,)
    if rank == 2:
        return (1, total)
    return (1, 1, total)


def _metric_dict(actual, ref):
    """Check-style result for the computed k row values."""
    a64 = np.asarray(actual, dtype=np.float64).ravel()
    r64 = np.asarray(ref, dtype=np.float64).ravel()
    diff = a64 - r64
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms_ref = float(np.sqrt(np.mean(r64 * r64))) if r64.size else 0.0
    nrmse = (float(np.sqrt(np.mean(diff * diff)) / max(rms_ref, 1e-12))
             if diff.size else 0.0)
    cos_val = cosine(a64, r64) if a64.size else 1.0
    scale = float(np.max(np.abs(r64))) if r64.size else 0.0
    tiny = scale < 1e-4
    ok = (nrmse <= NRMSE_TOL and cos_val >= COSINE_TOL) or (
        tiny and max_abs <= 1e-5)
    return {
        "k_pos_max_abs_err": (max_abs, (0.0, float("inf"),
                                        bool(np.isfinite(max_abs)))),
        "k_pos_nrmse": (nrmse, (0.0, NRMSE_TOL, bool(ok))),
        "k_pos_cosine": (cos_val, (COSINE_TOL, 1.0, bool(ok))),
    }


def _exact_equal(actual, ref):
    """Bit-exact comparison of two BF16 arrays."""
    left = np.ascontiguousarray(actual)
    right = np.ascontiguousarray(ref)
    return left.shape == right.shape and left.dtype == right.dtype and \
        left.tobytes() == right.tobytes()


def _make(runtime, name, *, heads=2, cache_len=16, head_dim=64, q_part=128,
          qkv_rank=1, pos=3, index_dtype=np.int64, epsilon=DEFAULT_EPS,
          rope="unitary", gamma_mode="random", pattern="normal", seed=0):
    """Build one case: BF16 tensors, exact-copy golden, numeric k gates."""
    rng = salted_rng(seed)
    total = q_part + 2 * heads * head_dim
    qkv_flat = gen((1, total), pattern, seed, BF16).reshape(total)
    qkv = qkv_flat.reshape(_qkv_shape(total, qkv_rank))
    gamma = _gamma_values(head_dim, gamma_mode, rng)
    cos, sin = _rope_tables(head_dim, rope, pos, rng)
    index = np.asarray([pos], dtype=index_dtype)
    cache_shape = (1, heads, cache_len, head_dim)
    k_cache = gen(cache_shape, pattern, seed + 1, BF16)
    v_cache = gen(cache_shape, pattern, seed + 2, BF16)

    kv_offset = total - 2 * heads * head_dim
    k_rows = qkv_flat[kv_offset:kv_offset + heads * head_dim].reshape(
        heads, head_dim)
    v_rows = qkv_flat[kv_offset + heads * head_dim:].reshape(
        heads, head_dim)
    k_rows_ref = _reference(k_rows, gamma, cos, sin, epsilon)
    k_ref = k_cache.copy()
    v_ref = v_cache.copy()
    for h in range(heads):
        k_ref[0, h, pos, :] = k_rows_ref[h]
        v_ref[0, h, pos, :] = v_rows[h]

    t_qkv = runtime.tensor(qkv, ACL_FORMAT_ND, "qkv")
    t_gamma = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_cos = runtime.tensor(cos, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor(sin, ACL_FORMAT_ND, "sin")
    t_index = runtime.tensor(index, ACL_FORMAT_ND, "index")
    t_kcache = runtime.tensor(k_cache, ACL_FORMAT_ND, "k_cache")
    t_vcache = runtime.tensor(v_cache, ACL_FORMAT_ND, "v_cache")
    t_kout = runtime.out(cache_shape, BF16, ACL_FORMAT_ND, "k_cache_out")
    t_vout = runtime.out(cache_shape, BF16, ACL_FORMAT_ND, "v_cache_out")
    args = [t_qkv, t_gamma, t_cos, t_sin, t_index, t_kcache, t_vcache,
            float(epsilon), t_kout, t_vout]

    def check(outs):
        """Gate computed k rows numerically and copied rows exactly."""
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        k_out = outs["k_cache_out"]
        v_out = outs["v_cache_out"]
        act_rows = np.stack([k_out[0, h, pos, :] for h in range(heads)])
        ref_rows = np.stack([k_ref[0, h, pos, :] for h in range(heads)])
        k_copy_ok = _exact_equal(k_out[0, :, np.arange(cache_len) != pos, :],
                                 k_ref[0, :, np.arange(cache_len) != pos, :])
        v_ok = _exact_equal(v_out, v_ref)
        return {
            **_metric_dict(act_rows, ref_rows),
            "k_copy_exact": (int(k_copy_ok), bool(k_copy_ok)),
            "v_exact": (int(v_ok), bool(v_ok)),
        }

    dt = "i32" if np.dtype(index_dtype) == np.dtype(np.int32) else "i64"
    tag = (f"H{heads}_L{cache_len}_D{head_dim}_Q{q_part}_R{qkv_rank}_p{pos}"
           f"_idx{dt}_eps{epsilon:g}_{rope}_{gamma_mode}_{pattern}")
    shape = f"qkv{_qkv_shape(total, qkv_rank)}+cache{cache_shape}"
    return BaseCase(f"{name}__{tag}", OP, args, [t_kout, t_vout], shape, check,
                    decode={"k_cache_out": BF16, "v_cache_out": BF16},
                    seed=seed,
                    refs={"k_cache_out": k_ref, "v_cache_out": v_ref},
                    repeat_check=pattern not in ABNORMAL)


def _no_metrics(outs):
    """No-op gate: expect_error cases are judged by the harness."""
    del outs
    return {}


def _rejected(runtime, name, *, heads=2, cache_len=16, head_dim=64,
              q_part=128, gamma_len=None, cos_len=None, sin_len=None,
              index_numel=1, index_dtype=np.int64, k_shape=None, v_shape=None,
              qkv_dtype=BF16, table_dtype=BF16, qkv_numel=None, seed=0):
    """A contract violation: GetWorkspaceSize must refuse it."""
    rng = salted_rng(seed)
    total = qkv_numel if qkv_numel is not None else (
        q_part + 2 * heads * head_dim)
    qkv = rng.uniform(-1.0, 1.0, total).astype(qkv_dtype)
    gamma = rng.uniform(0.5, 1.5, gamma_len or head_dim).astype(table_dtype)
    cos = rng.uniform(-0.5, 0.5, cos_len or head_dim).astype(table_dtype)
    sin = rng.uniform(-0.5, 0.5, sin_len or head_dim).astype(table_dtype)
    index = np.zeros(index_numel, dtype=index_dtype)
    k_shape = k_shape or (1, heads, cache_len, head_dim)
    v_shape = v_shape or (1, heads, cache_len, head_dim)
    k_cache = rng.uniform(-1.0, 1.0, k_shape).astype(BF16)
    v_cache = rng.uniform(-1.0, 1.0, v_shape).astype(BF16)
    out_shape = (1, heads, cache_len, head_dim)
    t_qkv = runtime.tensor(qkv, ACL_FORMAT_ND, "qkv")
    t_gamma = runtime.tensor(gamma, ACL_FORMAT_ND, "gamma")
    t_cos = runtime.tensor(cos, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor(sin, ACL_FORMAT_ND, "sin")
    t_index = runtime.tensor(index, ACL_FORMAT_ND, "index")
    t_kcache = runtime.tensor(k_cache, ACL_FORMAT_ND, "k_cache")
    t_vcache = runtime.tensor(v_cache, ACL_FORMAT_ND, "v_cache")
    t_kout = runtime.out(out_shape, BF16, ACL_FORMAT_ND, "k_cache_out")
    t_vout = runtime.out(out_shape, BF16, ACL_FORMAT_ND, "v_cache_out")
    args = [t_qkv, t_gamma, t_cos, t_sin, t_index, t_kcache, t_vcache,
            float(DEFAULT_EPS), t_kout, t_vout]
    return BaseCase(name, OP, args, [], "reject", _no_metrics,
                    expect_error=True, seed=seed)


def _rejects(runtime):
    """Contract-rejection cases over the A2 tiling guards."""
    cases_out = [
        _rejected(runtime, "r01_d96_not_power_two", head_dim=96, seed=7400),
        _rejected(runtime, "r02_d24_not_aligned", head_dim=24, seed=7401),
        _rejected(runtime, "r03_d8_below_min", head_dim=8, seed=7402),
        _rejected(runtime, "r04_d1024_above_max", head_dim=1024, seed=7403),
        _rejected(runtime, "r05_cache_rank3",
                  k_shape=(2, 16, 64), v_shape=(2, 16, 64), seed=7404),
        _rejected(runtime, "r06_cache_batch2",
                  k_shape=(2, 2, 16, 64), v_shape=(2, 2, 16, 64), seed=7405),
        _rejected(runtime, "r07_kv_layout_mismatch",
                  v_shape=(1, 2, 17, 64), seed=7406),
        _rejected(runtime, "r08_gamma_len_mismatch", gamma_len=32, seed=7407),
        _rejected(runtime, "r09_cos_len_mismatch", cos_len=32, seed=7408),
        _rejected(runtime, "r10_sin_len_mismatch", sin_len=80, seed=7409),
        _rejected(runtime, "r11_index_numel2", index_numel=2, seed=7410),
        _rejected(runtime, "r12_index_dtype_fp16", index_dtype=np.float16,
                  seed=7411),
        _rejected(runtime, "r13_qkv_too_short",
                  qkv_numel=2 * 2 * 64 - 16, seed=7412),
        _rejected(runtime, "r14_qkv_dtype_fp16", qkv_dtype=np.float16,
                  seed=7413),
        _rejected(runtime, "r15_table_dtype_fp16", table_dtype=np.float16,
                  seed=7414),
    ]
    return cases_out


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    specs = [
        # A. cache geometry and core/copy-tile boundaries
        {"name": "a01_min_h1_l1_d16", "heads": 1, "cache_len": 1,
         "head_dim": 16, "q_part": 0, "pos": 0},
        {"name": "a02_h1_l2_d16_pos1", "heads": 1, "cache_len": 2,
         "head_dim": 16, "q_part": 64, "pos": 1},
        {"name": "a03_h2_l17_d32_rank2", "heads": 2, "cache_len": 17,
         "head_dim": 32, "q_part": 128, "qkv_rank": 2, "pos": 7},
        {"name": "a04_h4_l64_d64_rank3", "heads": 4, "cache_len": 64,
         "head_dim": 64, "q_part": 256, "qkv_rank": 3, "pos": 0},
        {"name": "a05_h8_l128_d128_poslast", "heads": 8, "cache_len": 128,
         "head_dim": 128, "q_part": 512, "pos": 127},
        {"name": "a06_h16_l64_d256", "heads": 16, "cache_len": 64,
         "head_dim": 256, "q_part": 1024, "pos": 33},
        {"name": "a07_h2_l32_d512_maxd", "heads": 2, "cache_len": 32,
         "head_dim": 512, "q_part": 512, "pos": 5},
        {"name": "a08_h48_l128_d64_multitile", "heads": 48, "cache_len": 128,
         "head_dim": 64, "q_part": 1024, "pos": 65},
        {"name": "a09_h1_l256_d128_rowtail", "heads": 1, "cache_len": 256,
         "head_dim": 128, "q_part": 128, "pos": 255},
        {"name": "a10_h3_l65_d128_oddrows", "heads": 3, "cache_len": 65,
         "head_dim": 128, "q_part": 384, "pos": 17},
        {"name": "a11_h8_l1024_d128_long_cache", "heads": 8,
         "cache_len": 1024, "head_dim": 128, "q_part": 512, "pos": 777},

        # B. index dtype / position and qkv layout
        {"name": "b01_index_int32", "heads": 2, "cache_len": 32,
         "head_dim": 64, "q_part": 128, "pos": 5,
         "index_dtype": np.int32},
        {"name": "b02_index_int64_pos0", "heads": 2, "cache_len": 32,
         "head_dim": 64, "q_part": 128, "pos": 0},
        {"name": "b03_qkv_no_q_prefix", "heads": 2, "cache_len": 16,
         "head_dim": 64, "q_part": 0, "pos": 9},
        {"name": "b04_qkv_rank2_q_prefix", "heads": 2, "cache_len": 16,
         "head_dim": 64, "q_part": 256, "qkv_rank": 2, "pos": 3},
        {"name": "b05_qkv_rank3", "heads": 2, "cache_len": 16,
         "head_dim": 64, "q_part": 256, "qkv_rank": 3, "pos": 3},

        # C. rotary tables, epsilon and gamma forms
        {"name": "c01_rope_random", "rope": "random"},
        {"name": "c02_rope_zeros", "rope": "zeros"},
        {"name": "c03_rope_sentinel_second_half", "rope": "sentinel"},
        {"name": "c04_eps_1e5", "epsilon": 1e-5},
        {"name": "c05_eps_1e3", "epsilon": 1e-3},
        {"name": "c06_eps_0_nonzero", "epsilon": 0.0},
        {"name": "c07_gamma_ones", "gamma_mode": "ones"},
        {"name": "c08_gamma_zeros", "gamma_mode": "zeros"},
        {"name": "c09_gamma_negative", "gamma_mode": "negative"},
    ]
    for pat in PATTERNS:
        specs.append({"name": f"pat_{pat}", "heads": 2, "cache_len": 16,
                      "head_dim": 64, "q_part": 64, "pos": 3,
                      "pattern": pat})
    return specs


def cases(runtime):
    """Return the InnerKvRmsNormRopeCache A2 case list."""
    built = [_make(runtime, seed=7100 + idx, **spec)
             for idx, spec in enumerate(_specs())]
    return built + _rejects(runtime)
