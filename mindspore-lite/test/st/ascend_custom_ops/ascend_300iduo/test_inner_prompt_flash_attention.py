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
"""InnerPromptFlashAttention single-operator case matrix (Atlas 300I Duo).

``cases()`` is parameterised as a "layout x head-count relation x S1/S2 x
mask x inner_precise x D x data pattern" matrix (54 cases) following the
operator's supported range, with the boundaries under stress:

  A. layout x MHA/GQA/MQA (8): BNSD/BSH x MHA(1/1), GQA(4/2, 8/2, 16/4),
     MQA(4/1) x D in {64,128} x B=1/2.
  B. S1/S2 boundaries (8): minimal legal S1 32 / 64, 32!=S2, S2 not a
     multiple of 128 (192), S2<128 without mask (96), S1=384 (3x128),
     S1=S2=512, S2=1024 long KV.
  C. S1!=S2 + bool causal mask (9): S1<S2 / S1>S2 both ways, S2=64/96/192
     (the % and 32-alignment boundaries), BSH layout, GQA + high precision.
  D. D sweep (6): D=256 in BNSD/BSH/GQA, D=128 with tiny S1=32, D=64 with
     long KV.
  E. inner_precise 0/1 (5): high precision (bmm1/softmax fully FP32) covers
     BNSD/BSH/GQA/mask/D=256; high performance (default) covers S1=384.
  F. Data patterns (14): q/k all-zero, tiny(1e-6), small(1e-3), large
     amplitude (sigma~2), large(sigma=100, precision 0), huge(sigma=1e4,
     near fp16 saturation, precision 0), mixed (row magnitudes spanning
     ~1e5), alt, constant; plus v-side huge/negative/mixed/alt/ones.
  G. batch (4): B=3/4/8 small shapes, B=2 + mask.

Unsupported (no cases built): non-empty pse_shift, PA/prefix,
non-bool mask, layouts other than BSH/BNSD, S1 neither 128-aligned nor
32/64, S1/S2 not 16-aligned under mask, int8/bf16 inputs. ``inner_precise=4``
(approximate) does have a kernel on 300I Duo, but per requirement this
matrix only covers 0/1.

Inputs follow ``test_utils.gen``; **the golden and the device copy share one
and the same fp16 array**. Criteria follow the original implementation:
nrmse <= 5e-3, cosine >= 0.999, and max_abs_err only gates NaN/Inf.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import gen

OP = "InnerPromptFlashAttention"

NRMSE_TOL = 5e-3
COSINE_TOL = 0.999
INT_MAX = 2147483647
# Per-case device memory budget (rough: q/k/v/out one fp16 copy each + one
# mask copy)
MAX_DEVICE_BYTES = 64 * 1024 * 1024


def _ref_attention(q, k, v, scale, mask):
    """q [B,N,S1,D], k/v [B,Nkv,S2,D]; mask bool [S1,S2] (True = masked)."""
    n, nkv = q.shape[1], k.shape[1]
    if nkv < n:
        rep = n // nkv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    scores = np.einsum("bnsd,bntd->bnst", qf, kf) * np.float32(scale)
    if mask is not None:
        scores = scores + np.where(mask, np.float32(-10000.0), np.float32(0.0))
    mx = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - mx)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return np.einsum("bnst,bntd->bnsd", probs, vf)


def _make(runtime, name, layout, b, n, nkv, s1, s2, d, mask='none', precise=1, seed=0,
          qk_pattern="normal", v_pattern="normal", qk_amp=1.0, v_amp=1.0):
    """Build one BaseCase.

    ``qk_amp`` / ``v_amp`` are the scales for ``test_utils.gen``: under
    ``normal`` sigma = 0.5*amp, i.e. the default 1.0 -> sigma=0.5 (matching
    the old implementation). q/k/v use different seeds, but **each array is
    generated exactly once**: the device copy and the golden are the same
    object.

    Amplitude vs softmax: the score std is ~(sigma_q*sigma_k) (scale=1/sqrt(D)
    already cancels D); with inner_precise=1 the bmm1 output is FP16, so
    sigma_q*sigma_k must stay far below 65504; the sigma~1e4 huge
    combinations are only built under inner_precise=0 (bmm1/softmax fully
    FP32).
    """
    rng_seed = int(seed)
    if layout == "BNSD":
        q = gen((b, n, s1, d), qk_pattern, rng_seed, np.float16, qk_amp)
        k = gen((b, nkv, s2, d), qk_pattern, rng_seed + 1, np.float16, qk_amp)
        v = gen((b, nkv, s2, d), v_pattern, rng_seed + 2, np.float16, v_amp)
        out_shape = (b, n, s1, d)
    else:  # BSH
        q = gen((b, s1, n * d), qk_pattern, rng_seed, np.float16, qk_amp)
        k = gen((b, s2, nkv * d), qk_pattern, rng_seed + 1, np.float16, qk_amp)
        v = gen((b, s2, nkv * d), v_pattern, rng_seed + 2, np.float16, v_amp)
        out_shape = (b, s1, n * d)

    mask = None
    if mask == "causal":
        mask = np.triu(np.ones((s1, s2), np.bool_), k=1)

    elems = (int(q.size) + int(k.size) + int(v.size)
             + int(np.prod(out_shape)) + (int(mask.size) if mask is not None else 0))
    if elems * 2 > MAX_DEVICE_BYTES:
        raise ValueError("case exceeds 64MB device budget")

    t_q = runtime.tensor(q, ACL_FORMAT_ND, "query")
    t_k = runtime.tensor(k, ACL_FORMAT_ND, "key")
    t_v = runtime.tensor(v, ACL_FORMAT_ND, "value")
    t_mask = runtime.tensor(mask, ACL_FORMAT_ND, "mask") if mask is not None else None
    t_out = runtime.out(out_shape, np.float16, ACL_FORMAT_ND, "out")

    scale = float(1.0 / np.sqrt(d))
    args = [t_q, t_k, t_v, None, t_mask, None, None,
            None, None, None, None, None,
            int(n), scale, INT_MAX, 0, layout, int(nkv), 0, int(precise), t_out]

    qn = q.reshape(b, n, s1, d) if layout == "BNSD" else \
        q.reshape(b, s1, n, d).transpose(0, 2, 1, 3)
    kn = k.reshape(b, nkv, s2, d) if layout == "BNSD" else \
        k.reshape(b, s2, nkv, d).transpose(0, 2, 1, 3)
    vn = v.reshape(b, nkv, s2, d) if layout == "BNSD" else \
        v.reshape(b, s2, nkv, d).transpose(0, 2, 1, 3)
    ref = _ref_attention(qn, kn, vn, scale, mask)
    if layout == "BSH":
        ref = ref.transpose(0, 2, 1, 3).reshape(out_shape)

    def check(outs):
        out_flat = outs["out"].astype(np.float64).ravel()
        ref_flat = ref.astype(np.float64).ravel()
        cos = float(out_flat @ ref_flat
                    / (np.linalg.norm(out_flat) * np.linalg.norm(ref_flat) + 1e-12))
        nrmse = float(np.sqrt(((out_flat - ref_flat) ** 2).mean())
                      / (np.sqrt((ref_flat ** 2).mean()) + 1e-12))
        return {
            "max_abs_err": (float(np.abs(out_flat - ref_flat).max()),
                            bool(np.isfinite(out_flat).all())),
            "nrmse": (nrmse, nrmse <= NRMSE_TOL),
            "cosine": (cos, cos >= COSINE_TOL),
        }

    shape = f"{layout}_B{b}N{n}K{nkv}S1{s1}S2{s2}D{d}_{mask}_p{precise}"
    if (qk_pattern, v_pattern) != ("normal", "normal"):
        shape += f"_{qk_pattern}_{v_pattern}"
    return BaseCase(f"{name}__{shape}", OP, args, [t_out], shape, check,
                decode={"out": np.float16}, seed=seed, refs={"out": ref})


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # --------------------------------------- A. layout x MHA/GQA/MQA
        {"name": "p01_bnsd_mha", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "p02_bnsd_gqa4_2", "layout": "BNSD", "b": 1, "n": 4, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "p03_bsh_mha", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "p04_bsh_gqa4_2", "layout": "BSH", "b": 1, "n": 4, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        # MQA: N=4 / N_kv=1 (group ratio 4)
        {"name": "p05_bnsd_mqa4_1", "layout": "BNSD", "b": 1, "n": 4, "nkv": 1, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "p06_bnsd_gqa8_2_d128", "layout": "BNSD", "b": 1, "n": 8, "nkv": 2, "s1": 256, "s2": 256, "d": 128,
         "mask": "none", "precise": 1},
        # GQA group ratio 4 + 16 heads, D=128
        {"name": "p07_bsh_gqa16_4_d128", "layout": "BSH", "b": 1, "n": 16, "nkv": 4, "s1": 128, "s2": 128, "d": 128,
         "mask": "none", "precise": 1},
        {"name": "p08_bnsd_mha_b2_d128", "layout": "BNSD", "b": 2, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 128,
         "mask": "none", "precise": 1},

        # ------------------------------------------------ B. S1/S2 bounds
        # Minimal legal S1 32 (with 64, the only S1 values that need not be
        # 128-aligned)
        {"name": "p09_s1_32_d128", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 32, "s2": 32, "d": 128,
         "mask": "none", "precise": 1},
        {"name": "p10_s1_64", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 64, "s2": 64, "d": 64,
         "mask": "none", "precise": 1},
        # S1=32 != S2=128 (this operator's enhancement point)
        {"name": "p11_s1_32_s2_128", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 32, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        # S2 not a multiple of 128 (192), no mask
        {"name": "p12_s2_192_nomask", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 64, "s2": 192, "d": 64,
         "mask": "none", "precise": 1},
        # S2 < 128 without mask (96)
        {"name": "p13_s2_96_nomask", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 96, "d": 64,
         "mask": "none", "precise": 1},
        # S1 = 384 = 3x128 (multiple outer blocks)
        {"name": "p14_s1_384", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 384, "s2": 384, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "p15_s512_d128", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 512, "s2": 512, "d": 128,
         "mask": "none", "precise": 1},
        # Long KV (S2=1024), BSH layout
        {"name": "p16_bsh_s2_1024", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 256, "s2": 1024, "d": 64,
         "mask": "none", "precise": 1},

        # ------------------------------- C. S1 != S2 + bool causal mask
        # mask constraints: S1%16==0, S2%16==0, mask last dim %32==0, and
        # S2%32==0 when S2<128
        {"name": "c01_s1_128_s2_256_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 256,
         "d": 64, "mask": "causal", "precise": 1},
        {"name": "c02_s1_32_s2_128_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 32, "s2": 128, "d": 64,
         "mask": "causal", "precise": 1},
        # S2=96: a multiple of both 16 and 32 (mask last-dim %32 boundary)
        {"name": "c03_s1_64_s2_96_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 64, "s2": 96, "d": 64,
         "mask": "causal", "precise": 1},
        # S1 > S2
        {"name": "c04_s1_128_s2_64_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 64, "d": 64,
         "mask": "causal", "precise": 1},
        {"name": "c05_s1_256_s2_512_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 256, "s2": 512,
         "d": 64, "mask": "causal", "precise": 1},
        {"name": "c06_bsh_s1_128_s2_256_causal", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 256,
         "d": 64, "mask": "causal", "precise": 1},
        {"name": "c07_s1_128_s2_128_causal_d128", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128,
         "d": 128, "mask": "causal", "precise": 1},
        # GQA + mask + high precision
        {"name": "c08_gqa_s1_64_s2_96_causal_p0", "layout": "BNSD", "b": 1, "n": 4, "nkv": 2, "s1": 64, "s2": 96,
         "d": 64, "mask": "causal", "precise": 0},
        # S2=192 (not a multiple of 128; under mask requires 16/32 alignment)
        {"name": "c09_s1_128_s2_192_causal", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 192,
         "d": 64, "mask": "causal", "precise": 1},

        # ------------------------------------------------------ D. D sweep
        {"name": "d01_d256_mha", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 256,
         "mask": "none", "precise": 1},
        {"name": "d02_d256_gqa4_2", "layout": "BNSD", "b": 1, "n": 4, "nkv": 2, "s1": 128, "s2": 128, "d": 256,
         "mask": "none", "precise": 1},
        {"name": "d03_d256_bsh_s64", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 64, "s2": 64, "d": 256,
         "mask": "none", "precise": 1},
        {"name": "d04_d256_s256", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 256, "s2": 256, "d": 256,
         "mask": "none", "precise": 1},
        {"name": "d05_d128_s1_32", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 32, "s2": 32, "d": 128,
         "mask": "none", "precise": 1},
        {"name": "d06_d64_s2_512", "layout": "BNSD", "b": 1, "n": 4, "nkv": 2, "s1": 128, "s2": 512, "d": 64,
         "mask": "none", "precise": 1},

        # --------------------------------------------- E. inner_precise
        {"name": "e01_p0_bnsd_d64", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 0},
        {"name": "e02_p0_gqa_d128", "layout": "BNSD", "b": 1, "n": 4, "nkv": 2, "s1": 128, "s2": 128, "d": 128,
         "mask": "none", "precise": 0},
        {"name": "e03_p0_bsh_causal", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 256, "d": 64,
         "mask": "causal", "precise": 0},
        {"name": "e04_p0_d256_s64", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 64, "s2": 64, "d": 256,
         "mask": "none", "precise": 0},
        {"name": "e05_p1_s384", "layout": "BSH", "b": 1, "n": 2, "nkv": 2, "s1": 384, "s2": 384, "d": 64,
         "mask": "none", "precise": 1},

        # ------------------------------------------------ F. data patterns
        # q/k all-zero -> scores=0 -> uniform softmax -> out = mean(v)
        {"name": "f01_qk_zeros", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "zeros"},
        # q/k tiny (1e-6) -> underflows to 0, equivalent to uniform softmax
        {"name": "f02_qk_tiny", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "tiny"},
        {"name": "f03_qk_small", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "small"},
        # Large-amplitude q/k (sigma=2): bmm1 is FP16 under inner_precise=1
        # but still safe
        {"name": "f04_qk_scaled4_p1", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_amp": 4.0},
        # large (sigma=100): scores sigma~1e4, needs high precision (FP32
        # bmm1) to avoid FP16 overflow
        {"name": "f05_qk_large_p0", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 0, "qk_pattern": "large"},
        # huge (sigma=1e4, near fp16 saturation): only valid on the
        # high-precision (FP32) path
        {"name": "f06_qk_huge_p0", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 0, "qk_pattern": "huge"},
        # v near saturation: the output is a convex combination of v, so its
        # amplitude cannot exceed max|v|
        {"name": "f07_v_huge", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "v_pattern": "large", "v_amp": 4.0},
        {"name": "f08_v_negative", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "v_pattern": "negative"},
        # v row magnitudes spanning ~1e5 (scalar differences along the S2
        # axis)
        {"name": "f09_v_mixed", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "v_pattern": "mixed", "v_amp": 1e-3},
        # q row magnitudes spanning ~1e5 (S1 axis); each softmax row
        # normalises on its own
        {"name": "f10_qk_mixed", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "mixed", "qk_amp": 2e-3},
        # Alternating signs: the q.k sums along the D axis cancel each other
        {"name": "f11_qk_alt", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "alt"},
        {"name": "f12_v_alt", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "v_pattern": "alt"},
        # Constant q/k (0.7): scores constant -> uniform softmax
        {"name": "f13_qk_constant", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "qk_pattern": "constant"},
        {"name": "f14_v_ones", "layout": "BNSD", "b": 1, "n": 2, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1, "v_pattern": "ones"},

        # ------------------------------------------------------- G. batch
        {"name": "g01_b3_gqa", "layout": "BNSD", "b": 3, "n": 4, "nkv": 2, "s1": 128, "s2": 128, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "g02_bsh_b4", "layout": "BSH", "b": 4, "n": 2, "nkv": 2, "s1": 64, "s2": 64, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "g03_b8_s32", "layout": "BNSD", "b": 8, "n": 2, "nkv": 2, "s1": 32, "s2": 32, "d": 64,
         "mask": "none", "precise": 1},
        {"name": "g04_b2_s1_128_s2_256_causal", "layout": "BNSD", "b": 2, "n": 2, "nkv": 2, "s1": 128, "s2": 256,
         "d": 64, "mask": "causal", "precise": 1},
    ]


def cases(runtime):
    """Scenario list (one BaseCase per entry)."""
    return [_make(runtime, seed=700 + i, **spec) for i, spec in enumerate(_specs())]
