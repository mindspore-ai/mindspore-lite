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
"""InnerChunkGatedDeltaRule single-operator case matrix (Atlas 800I A2).

The case matrix covers the A2 (arch22) operator's supported range:

1. Single-chunk and multi-chunk T with chunk tails (64 / 65 / 128 / 200)
2. The optional decay gate g on/off
3. Both low-precision dtypes (FP16 and BF16; the 7 flexible tensors must
   share one dtype, g stays FP32)
4. Dk / Dv combinations within the <= 128 limit
5. MHA / GQA head combinations (Nv % Nk == 0)
6. Batch packing with variable per-batch lengths
7. Data patterns (normal / zeros / tiny / large / spike; inf and nan are
   completion-only smoke cases)
8. Contract rejections: Dk or Dv above 128, Nv not a multiple of Nk, mixed
   low dtypes, and FP32 state (ascend950-only; rejected on 910b)

Accuracy: the numpy golden follows the 8-step chunkwise formula (the
triangular inverse via ``np.linalg.inv(I-A)``) with FP32 intermediates.
Unlike the 300I Duo version, the A2 kernel carries state across chunks in
the low dtype (final_state storage), so the golden rounds the scaled state
before adding and rounds the updated state after each chunk. Gates: FP16
nrmse <= 5e-3 and cosine >= 0.999; BF16 nrmse <= 2e-2 and cosine >= 0.995;
max_abs_err is reported only (fails only on NaN/Inf).

``initial_state`` is a read-only input and ``final_state`` an independent
output, so no in-place state reset is needed before the check.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, salted_rng, smoke_metrics

OP = "InnerChunkGatedDeltaRule"
BF16 = ml_dtypes.bfloat16
CHUNK_SIZE = 64          # fixed by the operator, not configurable
FP16_NRMSE_TOL = 5e-3
FP16_COSINE_TOL = 0.999
BF16_NRMSE_TOL = 1e-2
BF16_COSINE_TOL = 0.999


def _tols(dtype):
    """Return (nrmse_tol, cosine_tol) for one low-precision dtype."""
    if np.dtype(dtype) == np.dtype(np.float16):
        return FP16_NRMSE_TOL, FP16_COSINE_TOL
    return BF16_NRMSE_TOL, BF16_COSINE_TOL


def _round_low(arr, dtype):
    """Round FP32 intermediates to the low dtype and back to FP32."""
    return np.asarray(arr).astype(dtype).astype(np.float32)


def _metrics(actual, ref):
    """Return (max_abs_err, nrmse, cosine)."""
    actual = np.asarray(actual, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    diff = actual - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms_ref = float(np.sqrt(np.mean(ref * ref))) if ref.size else 0.0
    nrmse = float(np.sqrt(np.mean(diff * diff)) / max(rms_ref, 1e-12)) if ref.size else 0.0
    cosine_val = cosine(actual, ref) if ref.size else 1.0
    return max_abs, nrmse, cosine_val


def _metric_dict(tag, actual, ref, dtype):
    """Check-style result: metric -> (value, (lo, hi, ok)).

    Tiny magnitudes (tiny/denorm inputs) fall into the low-precision
    underflow region where relative metrics are meaningless: those use the
    absolute floor |err| <= 1e-6 instead.
    """
    nrmse_tol, cosine_tol = _tols(dtype)
    max_abs, nrmse, cosine_val = _metrics(actual, ref)
    ref_scale = float(np.max(np.abs(np.asarray(ref, np.float64)))) if np.size(ref) else 0.0
    tiny = ref_scale < 1e-4
    ok_rel = (nrmse <= nrmse_tol and cosine_val >= cosine_tol)
    ok = (ok_rel or (tiny and max_abs <= 1e-6))
    return {
        f"{tag}_max_abs_err": (max_abs, (0.0, float("inf"), bool(np.isfinite(max_abs)))),
        f"{tag}_nrmse": (nrmse, (0.0, nrmse_tol, bool(ok))),
        f"{tag}_cosine": (cosine_val, (cosine_tol, 1.0, bool(ok))),
    }


def _reference(query, key, value, beta, state0, lengths, g, scale, dtype):
    """The 8-step chunkwise formula, per batch / V head / chunk.

    query/key: [T, Hqk, Dk]  value/beta: [T, Hv, *]  state0: [B, Hv, Dv, Dk]
    Returns (out [T, Hv, Dv], final_state [B, Hv, Dv, Dk]), both in the
    input low dtype.

    Conventions shared with the kernel:
      * g_cumsum is the prefix sum WITHIN one chunk (the kernel redoes the
        PrefixSum per chunk)
      * the internal state layout is [Dk, Dv]; the public interface is
        [Dv, Dk], transposed here to align
      * A2 carries the state across chunks in the low dtype: the scaled
        state is rounded low before the chunk's state update and the updated
        state is rounded low before the next chunk
      * qk_head = v_head / max(Hv // Hqk, 1)
    """
    total, hqk, dk = query.shape   # hqk only drives the qk_head mapping ratio
    batch, hv, dv = state0.shape[0], state0.shape[1], state0.shape[2]
    ratio = max(hv // hqk, 1)

    q_all = query.astype(np.float32)
    k_all = key.astype(np.float32)
    v_all = value.astype(np.float32)
    b_all = beta.astype(np.float32)

    out = np.zeros((total, hv, dv), dtype=np.float32)
    final = np.zeros((batch, hv, dv, dk), dtype=np.float32)
    causal = np.arange(CHUNK_SIZE)[:, None] >= np.arange(CHUNK_SIZE)[None, :]

    seq0 = 0
    for batch_idx, length in enumerate(lengths):
        for head in range(hv):
            qk = head // ratio
            st = state0[batch_idx, head].T.astype(np.float32)  # [Dk, Dv]
            for c0 in range(0, length, CHUNK_SIZE):
                n = min(CHUNK_SIZE, length - c0)
                sl = slice(seq0 + c0, seq0 + c0 + n)
                q = q_all[sl, qk] * np.float32(scale)   # scale applies to both Q sites
                k = k_all[sl, qk]
                v = v_all[sl, head]
                bta = b_all[sl, head]
                if g is not None:
                    g_cumsum = np.cumsum(g[sl, head].astype(np.float32))
                else:
                    g_cumsum = np.zeros(n, dtype=np.float32)
                exp_g = np.exp(g_cumsum)
                decay = np.where(causal[:n, :n],
                                 np.exp(g_cumsum[:, None] - g_cumsum[None, :]),
                                 0.0).astype(np.float32)
                k_beta = k * bta[:, None]
                attn = -(k_beta @ k.T) * decay
                attn = np.tril(attn, -1)
                attn = np.linalg.inv(np.eye(n, dtype=np.float32) - attn)
                attn_i = np.tril((q @ k.T) * decay)     # lower + diagonal
                k_cumdecay = attn @ (k_beta * exp_g[:, None])
                v_new = attn @ (v * bta[:, None]) - k_cumdecay @ st
                out[sl, head] = (q * exp_g[:, None]) @ st + attn_i @ v_new
                weight = np.exp(g_cumsum[-1] - g_cumsum)
                st_scaled = _round_low(exp_g[-1] * st, dtype)
                st = _round_low(st_scaled + (k * weight[:, None]).T @ v_new, dtype)
            final[batch_idx, head] = st.T
        seq0 += length
    return out.astype(dtype), final.astype(dtype)


def _make(runtime, name, *, lengths=(128,), hqk=2, hv=2, dk=64, dv=64,
          use_g=True, dtype=np.float16, pattern="normal", seed=0):
    """Build one case. ``lengths`` holds each batch's real length; T = sum."""
    lengths = [int(length) for length in lengths]
    total = int(sum(lengths))
    batch = len(lengths)
    rng = salted_rng(seed)

    def l2norm(x):
        xf = x.astype(np.float32)
        norm = xf / np.sqrt((xf * xf).sum(axis=-1, keepdims=True) + 1e-6)
        return norm.astype(dtype)

    # Inputs are rounded first; the golden uses the rounded values (the same
    # bits the kernel reads). q/k need L2 normalisation (the kernel assumes
    # unit norms).
    query = l2norm(gen((total, hqk, dk), pattern, seed, dtype))
    key = l2norm(gen((total, hqk, dk), pattern, seed + 1, dtype))
    value = gen((total, hv, dv), pattern, seed + 2, dtype)
    # beta in 0.2~0.7: keeps (I-A) conditioning controlled while the rank-1
    # corrections stay significant
    beta = rng.uniform(0.2, 0.7, (total, hv)).astype(dtype)
    state0 = gen((batch, hv, dv, dk), pattern, seed + 3, dtype, scale=0.05)
    # g is log-domain decay; keep it small so exp(g_cumsum) does not
    # underflow to 0 at long T and kill the cross-chunk terms
    g = (-rng.uniform(0.005, 0.05, (total, hv))).astype(np.float32) if use_g else None
    asl = np.asarray(lengths, dtype=np.int32)
    scale = float(1.0 / np.sqrt(dk))

    t_q = runtime.tensor(query, ACL_FORMAT_ND, "query")
    t_k = runtime.tensor(key, ACL_FORMAT_ND, "key")
    t_v = runtime.tensor(value, ACL_FORMAT_ND, "value")
    t_beta = runtime.tensor(beta, ACL_FORMAT_ND, "beta")
    t_state = runtime.tensor(state0, ACL_FORMAT_ND, "initial_state")
    t_asl = runtime.tensor(asl, ACL_FORMAT_ND, "actual_seq_lengths")
    t_g = runtime.tensor(g, ACL_FORMAT_ND, "g") if g is not None else None
    t_out = runtime.out((total, hv, dv), dtype, ACL_FORMAT_ND, "out")
    t_final = runtime.out((batch, hv, dv, dk), dtype, ACL_FORMAT_ND,
                          "final_state")

    args = [t_q, t_k, t_v, t_beta, t_state, t_asl, t_g, float(scale),
            t_out, t_final]

    ref_out, ref_final = _reference(query, key, value, beta, state0, lengths,
                                    g, scale, dtype)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        return {**_metric_dict("out", outs["out"], ref_out, dtype),
                **_metric_dict("final_state", outs["final_state"], ref_final,
                               dtype)}

    dt = "fp16" if np.dtype(dtype) == np.dtype(np.float16) else "bf16"
    shape = (f"T{total}xB{batch}xHQK{hqk}xHV{hv}xDK{dk}xDV{dv}_{dt}"
             f"{'_g' if use_g else ''}lens{lengths}_{pattern}")
    return BaseCase(name, OP, args, [t_out, t_final], shape, check,
                    decode={"out": dtype, "final_state": dtype},
                    seed=seed, refs={"out": ref_out, "final_state": ref_final},
                    repeat_check=pattern not in ABNORMAL)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------------- A. T / chunk tails
        {"name": "a01_t64_nog", "lengths": (64,), "use_g": False},
        {"name": "a02_t64_g", "lengths": (64,), "use_g": True},
        {"name": "a03_t65_tail", "lengths": (65,), "use_g": True},
        {"name": "a04_t128_multichunk", "lengths": (128,), "use_g": True},
        {"name": "a05_t200_tail_3chunks", "lengths": (200,), "use_g": True},

        # ---------------------------------------------- B. BF16 dispatch
        {"name": "b01_bf16_t64_nog", "lengths": (64,), "use_g": False,
         "dtype": BF16},
        {"name": "b02_bf16_t128_g", "lengths": (128,), "use_g": True,
         "dtype": BF16},

        # ------------------------------------------------ C. Dk / Dv dims
        {"name": "c01_dk128_dv128", "lengths": (64,), "dk": 128, "dv": 128,
         "use_g": False},
        {"name": "c02_dk64_dv128", "lengths": (64,), "dk": 64, "dv": 128,
         "use_g": True},
        {"name": "c03_dk128_dv64", "lengths": (64,), "dk": 128, "dv": 64,
         "use_g": True},
        {"name": "c04_dk96_dv96", "lengths": (64,), "dk": 96, "dv": 96,
         "use_g": True},

        # ----------------------------------------------- D. heads / GQA
        {"name": "d01_h1x1", "lengths": (64,), "hqk": 1, "hv": 1,
         "use_g": False},
        {"name": "d02_h4x4", "lengths": (64,), "hqk": 4, "hv": 4,
         "use_g": False},
        {"name": "d03_gqa_h2x4", "lengths": (64,), "hqk": 2, "hv": 4,
         "use_g": True},
        {"name": "d04_gqa_h1x2", "lengths": (64,), "hqk": 1, "hv": 2,
         "use_g": False},

        # ------------------------------------------ E. batch packing
        {"name": "e01_lens_64_32", "lengths": (64, 32), "use_g": True},
        {"name": "e02_lens_32_64", "lengths": (32, 64), "use_g": False},
        {"name": "e03_lens_16_16_16_16", "lengths": (16, 16, 16, 16),
         "use_g": True},

        # --------------------------------------------- F. data patterns
        {"name": "f01_zeros", "lengths": (64,), "use_g": True,
         "pattern": "zeros"},
        {"name": "f02_tiny", "lengths": (64,), "use_g": True,
         "pattern": "tiny"},
        {"name": "f03_large", "lengths": (64,), "use_g": False,
         "pattern": "large"},
        {"name": "f04_spike", "lengths": (64,), "use_g": False,
         "pattern": "spike"},
        {"name": "f05_inf_smoke", "lengths": (64,), "use_g": True,
         "pattern": "inf"},
        {"name": "f06_nan_smoke", "lengths": (64,), "use_g": True,
         "pattern": "nan"},
    ]


def _no_metrics(outs):
    """No-op gate: expect_error cases are judged by the harness, never by check."""
    del outs
    return {}


def _rejected(runtime, name, *, lengths=(128,), hqk=2, hv=2, dk=64, dv=64,
              dtype=np.float16, state_dtype=None, q_dtype=None, seed=0):
    """A contract violation: GetWorkspaceSize must refuse it."""
    total = int(sum(lengths))
    batch = len(lengths)
    rng = salted_rng(seed)
    state_dtype = dtype if state_dtype is None else state_dtype
    q_dtype = dtype if q_dtype is None else q_dtype
    query = rng.uniform(-1.0, 1.0, (total, hqk, dk)).astype(q_dtype)
    key = rng.uniform(-1.0, 1.0, (total, hqk, dk)).astype(dtype)
    value = rng.uniform(-1.0, 1.0, (total, hv, dv)).astype(dtype)
    beta = rng.uniform(0.2, 0.7, (total, hv)).astype(dtype)
    state = (rng.uniform(-1.0, 1.0, (batch, hv, dv, dk)) * 0.05).astype(state_dtype)
    asl = np.asarray(list(lengths), dtype=np.int32)
    args = [runtime.tensor(query, ACL_FORMAT_ND, "query"),
            runtime.tensor(key, ACL_FORMAT_ND, "key"),
            runtime.tensor(value, ACL_FORMAT_ND, "value"),
            runtime.tensor(beta, ACL_FORMAT_ND, "beta"),
            runtime.tensor(state, ACL_FORMAT_ND, "initial_state"),
            runtime.tensor(asl, ACL_FORMAT_ND, "actual_seq_lengths"),
            None,
            float(1.0 / np.sqrt(dk))]
    t_out = runtime.out((total, hv, dv), dtype, ACL_FORMAT_ND, "out")
    t_final = runtime.out((batch, hv, dv, dk), state_dtype, ACL_FORMAT_ND,
                          "final_state")
    return BaseCase(name, OP, [*args, t_out, t_final], [], "reject",
                    _no_metrics, decode={"out": dtype, "final_state": state_dtype},
                    expect_error=True, seed=seed)


def _rejects(runtime):
    """Contract-rejection cases over the A2 tiling limits."""
    return [
        _rejected(runtime, "r01_dk144_over_limit", dk=144, seed=9100),
        _rejected(runtime, "r02_dv144_over_limit", dv=144, seed=9101),
        _rejected(runtime, "r03_nv_ne_multiple_nk", hqk=4, hv=2, seed=9102),
        _rejected(runtime, "r04_mixed_low_dtype", q_dtype=BF16, seed=9103),
        _rejected(runtime, "r05_fp32_state", state_dtype=np.float32,
                  seed=9104),
        _rejected(runtime, "r06_bf16_fp32_state", dtype=BF16,
                  state_dtype=np.float32, seed=9105),
    ]


def cases(runtime):
    """Return the InnerChunkGatedDeltaRule A2 case list."""
    built = [_make(runtime, seed=8100 + idx, **spec)
             for idx, spec in enumerate(_specs())]
    return built + _rejects(runtime)
