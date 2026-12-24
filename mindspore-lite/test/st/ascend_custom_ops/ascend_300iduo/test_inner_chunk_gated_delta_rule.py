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
"""InnerChunkGatedDeltaRule single-operator case matrix (Atlas 300I Duo).

The case matrix follows the operator's supported range:

1. T sweep with chunk tails (192 = 3 full chunks, 200 = 3x64 + 8)
2. Dk buckets (64/80/96/128) x Dv combinations
3. Heads: MHA / GQA (Hv < Hqk, nvPerNk = 1) / Hv > Hqk (V head reuses every
   nvPerNk-th Q/K head)
4. Batch packing with variable per-batch lengths
5. Gate g on/off across buckets
6. Dk > 128 fallback path (slow, small shapes only)
7. T=512 multi-chunk: cross-chunk FP32 state passing (with g)
8. Chunk-boundary stress (lengths at 63/64/65/127/129, tiny batches, Dv at
   the minimum vStep)
9. Contract rejections: Dv not a multiple of 16 (the 16-column write-back
   tiles; tiling refuses it) and a dtype outside the op-def (the aclnn
   front end refuses it). Both surface at GetWorkspaceSize.
10. Determinism soak: mix_T256_dk128_g1 runs extra bit-exact launches to
    catch intermittent final_state corruption from the UB reuse race; an
    external --stress above this floor additionally rotates the input seed
    every STRESS_ROTATE_EVERY launches.

Accuracy: the numpy golden follows the 8-step chunkwise formula (the
triangular inverse via ``np.linalg.inv(I-A)``) with FP32 intermediates and
FP16 outputs. Gates: nrmse <= 5e-3 and cosine >= 0.999; max_abs_err is
reported only (fails only on NaN/Inf).

``initial_state`` is a read-only input and ``final_state`` an independent
output, so unlike RecurrentGatedDeltaRule no in-place stateRef reset is
needed before the check.
"""
import ctypes

import numpy as np

from aclnn_runtime import (ACL_FORMAT_ND, ACL_MEMCPY_HOST_TO_DEVICE,
                           BaseCase)
from test_utils import ABNORMAL, cosine, gen, salted_rng, smoke_metrics

OP = "InnerChunkGatedDeltaRule"

CHUNK_SIZE = 64          # fixed by the operator, not configurable
NRMSE_TOL = 5e-3
COSINE_TOL = 0.999
STRESS_RUNS = 100        # soak the known final_state race case; --stress raises
STRESS_ROTATE_EVERY = 50
STRESS_SEED_STRIDE = 100000


# --------------------------------------------------------------------- metric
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


def _metric_dict(tag, actual, ref):
    """Check-style result: metric -> (value, (lo, hi, ok)).

    Tiny magnitudes (tiny/denorm inputs) fall into the fp16 underflow region
    where relative metrics are meaningless: those use the absolute floor
    |err| <= 1e-6 instead.
    """
    max_abs, nrmse, cosine_val = _metrics(actual, ref)
    ref_scale = float(np.max(np.abs(np.asarray(ref, np.float64)))) if np.size(ref) else 0.0
    tiny = ref_scale < 1e-4
    ok_rel = (nrmse <= NRMSE_TOL and cosine_val >= COSINE_TOL)
    ok = (ok_rel or (tiny and max_abs <= 1e-6))
    return {
        f"{tag}_max_abs_err": (max_abs, (0.0, float("inf"), bool(np.isfinite(max_abs)))),
        f"{tag}_nrmse": (nrmse, (0.0, NRMSE_TOL, bool(ok))),
        f"{tag}_cosine": (cosine_val, (COSINE_TOL, 1.0, bool(ok))),
    }


# -------------------------------------------------------------------- golden
def _reference(query, key, value, beta, state0, lengths, g, scale):
    """The 8-step chunkwise formula, per batch / V head / chunk.

    query/key: [T, Hqk, Dk]  value/beta: [T, Hv, *]  state0: [B, Hv, Dv, Dk]
    Returns (out [T, Hv, Dv], final_state [B, Hv, Dv, Dk]), both fp16.

    Conventions shared with the kernel:
      * g_cumsum is the prefix sum WITHIN one chunk (the kernel redoes the
        PrefixSum per chunk)
      * the internal state layout is [Dk, Dv]; the public interface is
        [Dv, Dk], transposed here to align
      * the state stays FP32 across chunks; only the final results cast FP16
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
                # 1. coefficient prep: in-chunk cumsum / causal decay matrix
                if g is not None:
                    g_cumsum = np.cumsum(g[sl, head].astype(np.float32))
                else:
                    g_cumsum = np.zeros(n, dtype=np.float32)
                exp_g = np.exp(g_cumsum)
                decay = np.where(causal[:n, :n],
                                 np.exp(g_cumsum[:, None] - g_cumsum[None, :]),
                                 0.0).astype(np.float32)
                # 2. in-chunk recursive attention matrix (strict lower) + QK attn
                k_beta = k * bta[:, None]
                attn = -(k_beta @ k.T) * decay
                attn = np.tril(attn, -1)
                attn = np.linalg.inv(np.eye(n, dtype=np.float32) - attn)
                attn_i = np.tril((q @ k.T) * decay)     # lower + diagonal
                # 3. in-chunk state interaction
                k_cumdecay = attn @ (k_beta * exp_g[:, None])
                v_new = attn @ (v * bta[:, None]) - k_cumdecay @ st
                # 4. output and cross-chunk state update (state stays FP32)
                out[sl, head] = (q * exp_g[:, None]) @ st + attn_i @ v_new
                weight = np.exp(g_cumsum[-1] - g_cumsum)
                st = exp_g[-1] * st + (k * weight[:, None]).T @ v_new
            final[batch_idx, head] = st.T
        seq0 += length
    return out.astype(np.float16), final.astype(np.float16)


# ---------------------------------------------------------------------- case
def _h2d(tensor, arr):
    """Copy a new host array into an existing device input buffer."""
    arr = np.ascontiguousarray(arr, dtype=tensor.host.dtype)
    tensor.host = arr
    tensor.rt.check_ret(tensor.rt.acl.aclrtMemcpy(
        tensor.ptr, ctypes.c_size_t(arr.nbytes),
        arr.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_size_t(arr.nbytes), ACL_MEMCPY_HOST_TO_DEVICE), "H2D(stress)")


def _make(runtime, name, *, lengths=(128,), hqk=2, hv=2, dk=64, dv=64,
          use_g=True, pattern="normal", seed=0, stress=0):
    """Build one case. ``lengths`` holds each batch's real length; T = sum."""
    lengths = [int(length) for length in lengths]
    total = int(sum(lengths))
    batch = len(lengths)

    def l2norm(x):
        return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + 1e-6)

    def build_inputs(seed_shift):
        """Generate one seed variant of the case inputs."""
        base = seed + seed_shift
        rng = salted_rng(base)
        # FP16 inputs are rounded first; the golden uses the rounded values
        # (the same bits the kernel reads). q/k need L2 normalisation (the
        # kernel assumes unit norms).
        query = l2norm(gen((total, hqk, dk), pattern, base))
        key = l2norm(gen((total, hqk, dk), pattern, base + 1))
        value = gen((total, hv, dv), pattern, base + 2)
        # beta in 0.2~0.7: keeps (I-A) conditioning controlled while the
        # rank-1 corrections stay significant
        beta = rng.uniform(0.2, 0.7, (total, hv)).astype(np.float16)
        state0 = gen((batch, hv, dv, dk), pattern, base + 3, scale=0.05)
        # g is log-domain decay; keep it small so exp(g_cumsum) does not
        # underflow to 0 at T=512 and kill the cross-chunk terms
        g = (-rng.uniform(0.005, 0.05, (total, hv))).astype(np.float32) \
            if use_g else None
        return query, key, value, beta, state0, g

    query, key, value, beta, state0, g = build_inputs(0)
    asl = np.asarray(lengths, dtype=np.int32)
    scale = float(1.0 / np.sqrt(dk))

    t_q = runtime.tensor(query, ACL_FORMAT_ND, "query")
    t_k = runtime.tensor(key, ACL_FORMAT_ND, "key")
    t_v = runtime.tensor(value, ACL_FORMAT_ND, "value")
    t_beta = runtime.tensor(beta, ACL_FORMAT_ND, "beta")
    t_state = runtime.tensor(state0, ACL_FORMAT_ND, "initial_state")
    t_asl = runtime.tensor(asl, ACL_FORMAT_ND, "actual_seq_lengths")
    t_g = runtime.tensor(g, ACL_FORMAT_ND, "g") if g is not None else None
    t_out = runtime.out((total, hv, dv), np.float16, ACL_FORMAT_ND, "out")
    t_final = runtime.out((batch, hv, dv, dk), np.float16, ACL_FORMAT_ND,
                          "final_state")

    args = [t_q, t_k, t_v, t_beta, t_state, t_asl, t_g, float(scale),
            t_out, t_final]

    ref_out, ref_final = _reference(query, key, value, beta, state0, lengths,
                                    g, scale)

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        return {**_metric_dict("out", outs["out"], ref_out),
                **_metric_dict("final_state", outs["final_state"], ref_final)}

    def set_stress_inputs(variant):
        """Switch the soak inputs to the next seed variant in place.

        Variant -1 restores the original inputs used by the accuracy check.
        """
        shift = 0 if variant <= 0 else variant * STRESS_SEED_STRIDE
        q, k, v, b, s, gg = build_inputs(shift)
        for tensor, arr in ((t_q, q), (t_k, k), (t_v, v),
                            (t_beta, b), (t_state, s)):
            _h2d(tensor, arr)
        if t_g is not None:
            _h2d(t_g, gg)

    shape = (f"T{total}xB{batch}xHQK{hqk}xHV{hv}xDK{dk}xDV{dv}"
             f"{'_g' if use_g else ''}lens{lengths}_{pattern}")
    rotate = (STRESS_ROTATE_EVERY, set_stress_inputs) if stress else None
    return BaseCase(name, OP, args, [t_out, t_final], shape, check,
                    decode={"out": np.float16, "final_state": np.float16},
                    seed=seed, refs={"out": ref_out, "final_state": ref_final},
                    repeat_check=pattern not in ABNORMAL, stress=stress,
                    stress_rotate=rotate)


def _specs():
    """Scenario matrix over T / chunk tails / Dk buckets / GQA / batch
    packing / gate presence / the Dk>128 fallback path."""
    specs = []

    def add(name, **kw):
        specs.append({"name": name, **kw})

    # A. T sweep (chunk tails: 192 = 3 chunks, 200 = 3x64 + 8)
    for total, use_g in ((64, False), (128, False), (128, True), (192, True),
                         (200, True), (256, True), (320, True), (448, True)):
        add(f"t{total}_g{int(use_g)}", lengths=(total,), use_g=use_g)
    # B. Dk bucket x Dv
    for dk, dv in ((64, 64), (80, 80), (96, 96), (128, 128), (64, 128),
                   (128, 64), (96, 128), (80, 64), (128, 96), (64, 96)):
        add(f"dk{dk}_dv{dv}", lengths=(128,), dk=dk, dv=dv, use_g=False)
    # C. Heads: MHA / GQA (Hv < Hqk) / many heads
    for hqk, hv in ((1, 1), (2, 2), (4, 4), (8, 8), (4, 2), (8, 2), (8, 4), (2, 1)):
        add(f"hqk{hqk}_hv{hv}", lengths=(128,), hqk=hqk, hv=hv, use_g=True)
    # D. Batch packing / variable lengths
    for lens in ((64, 64), (32, 32, 32, 32), (64, 128), (128, 64),
                 (96, 96, 96), (8, 8, 8, 8, 8), (64, 8, 64)):
        add("lens_" + "_".join(map(str, lens)), lengths=lens, use_g=True)
    # E. Gate on/off across buckets
    for dk in (64, 80, 96, 128):
        add(f"dk{dk}_nog", lengths=(128,), dk=dk, dv=dk, use_g=False)
    # F. Dk > 128 fallback (slow, not recommended) -- minimal shapes only
    for dk in (144, 160, 192):
        add(f"dk{dk}_fallback", lengths=(128,), hqk=1, hv=1, dk=dk, dv=64,
            use_g=False)
    # G. Long-context cross-chunk state (kept to two cases for runtime)
    add("t512_multichunk", lengths=(512,), use_g=True)
    add("t384_multichunk", lengths=(384,), use_g=True)
    # H. GQA + batch + long context
    add("gqa4_2_b2", lengths=(128, 128), hqk=4, hv=2, use_g=True)
    add("gqa8_4_b2_t256", lengths=(128, 128), hqk=8, hv=4, dk=128, dv=128,
        use_g=True)
    # I. Hv > Hqk (nvPerNk > 1): the V head reuses every nvPerNk-th Q/K head
    for hqk, hv in ((1, 2), (2, 4), (2, 8)):
        add(f"hv_gt_hqk_{hqk}_{hv}", lengths=(128,), hqk=hqk, hv=hv,
            use_g=False)
    # K. Chunk-boundary stress: lengths just below / at / just above a 64-chunk,
    #    tiny batches, and Dv at the minimum vStep.
    for lens in ((63,), (64,), (65,), (127,), (129,), (1,), (2, 63), (64, 63),
                 (65, 64)):
        add("edge_" + "_".join(map(str, lens)), lengths=lens, use_g=True)
    add("edge_dv16", lengths=(128,), dk=64, dv=16, use_g=False)
    add("edge_dv16_tail", lengths=(70,), dk=128, dv=16, use_g=True)
    # J. More bucket x gate x tail combinations. The ((64, 192), 128, True)
    # shape exercises the final_state MTE3/UB reuse path with sequential
    # heads, so soak it with extra bit-exact launches.
    for lens, dk, use_g, stress in (
            ((256,), 80, True, 0), ((200,), 96, True, 0),
            ((192,), 128, False, 0), ((64, 192), 128, True, STRESS_RUNS),
            ((256, 256), 64, True, 0), ((448,), 96, False, 0)):
        add(f"mix_T{sum(lens)}_dk{dk}_g{int(use_g)}", lengths=lens, dk=dk,
            dv=dk, use_g=use_g, stress=stress)
    # L. Common shape grid: T x Dk bucket combinations
    for total in (64, 128, 256):
        for dk in (64, 80, 96, 128):
            add(f"grid_t{total}_dk{dk}", lengths=(total,), dk=dk, dv=dk,
                use_g=total != 64)
    # M. Head combinations (MHA / GQA both directions)
    for hqk, hv in ((1, 1), (2, 2), (4, 4), (2, 4), (4, 8), (8, 16), (16, 16)):
        add(f"grid_h{hqk}_{hv}", lengths=(128,), hqk=hqk, hv=hv, dk=64, dv=64,
            use_g=True)
    # N. Data patterns (incl. all-zero / abnormal; abnormal smoke only)
    for pat in ("zeros", "tiny", "large", "fp16_max", "denorm", "neg_zero",
                "spike", "row_zero", "inf", "nan"):
        add(f"pat_{pat}", lengths=(128,), use_g=True, pattern=pat)
    # O. Extra combinations: variable-length packing x heads / buckets
    for lens, hqk, hv, dk in (((64, 32), 4, 2, 64), ((32, 64, 32), 2, 2, 80),
                              ((128, 64), 8, 4, 96), ((96, 160), 1, 1, 128),
                              ((16, 16, 16, 16), 2, 2, 64),
                              ((63, 1), 2, 2, 64), ((1, 1, 1), 1, 1, 64)):
        add(f"pack_{sum(lens)}_" + "_".join(map(str, lens)), lengths=lens,
            hqk=hqk, hv=hv, dk=dk, dv=dk, use_g=True)
    return specs


def cases(runtime):
    """Return the InnerChunkGatedDeltaRule case list."""
    out = [_make(runtime, seed=5300 + i, **spec)
           for i, spec in enumerate(_specs())]
    # P. Contract rejections (probe-verified to surface at GetWorkspaceSize).
    out.append(_rejected(runtime, "reject_dv72", dv=72, seed=5900))
    out.append(_rejected(runtime, "reject_dv136", dv=136, seed=5901))
    out.append(_rejected(runtime, "reject_fp32_query", q_dtype=np.float32,
                         seed=5902))
    return out


def _rejected(runtime, name, dv=72, q_dtype=np.float16, seed=0):
    """A contract violation: GetWorkspaceSize must refuse it.

    ``dv`` must be a multiple of 16 (the write-back copies whole 16-column
    tiles; any other width used to spill into the next head's rows), and
    ``q_dtype`` must match the fp16 op-def (the aclnn front end checks the
    port dtypes/formats against it).
    """
    total, hqk, dk, hv = 128, 2, 64, 2
    rng = salted_rng(seed)
    query = rng.uniform(-1.0, 1.0, (total, hqk, dk)).astype(q_dtype)
    key = rng.uniform(-1.0, 1.0, (total, hqk, dk)).astype(np.float16)
    value = rng.uniform(-1.0, 1.0, (total, hv, dv)).astype(np.float16)
    beta = rng.uniform(0.2, 0.7, (total, hv)).astype(np.float16)
    state = (rng.uniform(-1.0, 1.0, (1, hv, dv, dk)) * 0.05).astype(np.float16)
    asl = np.asarray([total], dtype=np.int32)
    args = [runtime.tensor(query, ACL_FORMAT_ND, "query"),
            runtime.tensor(key, ACL_FORMAT_ND, "key"),
            runtime.tensor(value, ACL_FORMAT_ND, "value"),
            runtime.tensor(beta, ACL_FORMAT_ND, "beta"),
            runtime.tensor(state, ACL_FORMAT_ND, "initial_state"),
            runtime.tensor(asl, ACL_FORMAT_ND, "actual_seq_lengths"),
            None,
            float(1.0 / np.sqrt(dk))]
    t_out = runtime.out((total, hv, dv), np.float16, ACL_FORMAT_ND, "out")
    t_final = runtime.out((1, hv, dv, dk), np.float16, ACL_FORMAT_ND,
                          "final_state")
    return BaseCase(name, OP, [*args, t_out, t_final], [], "reject",
                    lambda unused_outs: {}, expect_error=True, seed=seed)
