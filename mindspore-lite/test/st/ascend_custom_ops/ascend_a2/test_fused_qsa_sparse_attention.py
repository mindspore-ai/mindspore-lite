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
"""FusedQsaSparseAttention single-operator case matrix (Atlas 800I A2).

Single-pass prefill sparse attention over 4-token groups.  For a query row
``r`` of batch element ``b`` and KV head ``kvh`` the kernel attends to

    visible(r, t) = (t <= r)
                    AND ( group_bit(r, t // 4)
                          OR (t // 4 == r // 4 AND (r & 3) != 3) )
    out[b, r, h] = softmax_{t visible}(0.0625 * q[b, r, h] . k[b, kvh, t]) . v

``group_bit`` is the per-row set of group ids in ``topk_groups[b, r, :]``;
``-1`` pads the list and any other negative or out-of-range id never matches a
real group (the ids stay device data, so the kernel only compares them against
the lane index).  The last term is the forming-group band: rows whose group is
still open (``r & 3 != 3``) also see every token of their own group up to
``r``, which is what keeps the first rows and every row with an empty
selection non-degenerate.  A row that ends up with no visible token at all
(all ids ``-1``, ``r & 3 == 3``) divides by a zero row sum and yields NaN;
that contract is asserted only as "the launch completes".

Group ids must be distinct per row (the kernel ORs the 16 bits of a lane by
summing ``2^(g & 15)``, which is exact only for distinct ids), so duplicate
ids are outside the contract and are not generated.  The KV range is the
contiguous prefix of the task and ``kv == Align64(tq)``: k/v must be padded
with fewer than 64 rows, and those pad rows are invisible to every query.

The matrix covers:

  A. deployment shapes: the 512/2048/4608-token prefill contexts of the
     per-rank GQA layouts, plus the 4600-token tail that exercises the
     Align64 KV padding.
  B. boundaries: tq = 1 and the 64-row task / 65-row tail, the
     ng = 1/2/4/8/16/32/64 head-group layouts (including the multi-Cube-job
     ng = 16 path and the full MAX_GROUPS = 64 ng cap), hq/hkv at the 64/8
     caps, kv at the 16384 cap and a B = 2 batch.
  C. routing: a dense all-groups selection, the forming band alone, empty lane
     plus band, negative / out-of-range ids mixed with valid ones, and the
     all-invalid NaN contract.
  D. data patterns: zeros, tiny, large, huge, constant (uniform softmax),
     alternating, mixed per-head magnitudes, spike, denormal, negative and
     row-zero q, plus inf/nan (ABNORMAL: completion only).
  E. rejections: unaligned kv, tq > kv, over-padded kv, head dim != 256,
     mismatched key/value head dim, topk width != 512, ng > 4 not a multiple
     of 4, ng above the MAX_GROUPS = 64 cap, hq not divisible by hkv, hkv
     above the cap and a non-bf16 query.

The golden reproduces the kernel's numeric chain: bf16 inputs widened to fp32,
fp32 score matmul and 0.0625 scale, fp32 row max/exp/sum, a bf16 round of the
probabilities (CAST_RINT) before the P @ V matmul, fp32 accumulation of O and a
bf16 round of the normalized output.  The denominator is the fp32 exp sum, not
the bf16-rounded P sum, exactly as the kernel accumulates it.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, salted_rng, smoke_metrics

OP = "FusedQsaSparseAttention"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 2e-2
COSINE_TOL = 0.999
COSINE_FLOOR = 1e-6
# The harness keeps every case's device buffers alive until the runtime
# closes, so each case is capped and the suite stays inside one card.
MAX_CASE_BYTES = 96 * 1024 * 1024
TOPK = 512
GROUP = 4
HEAD_DIM = 256
SCALE = np.float32(0.0625)
ROW_CHUNK = 256
INT32_MAX = 2 ** 31 - 1
INT32_MIN = -2 ** 31
# Selection modes understood by _row_groups.
DENSE = "dense"
BAND = "band"
EMPTY = "empty"
MIXED = "mixed_invalid"
ALL_INVALID = "all_invalid"
RANDOM = "random"


def _align64(value):
    """Round a token count up to the operator's 64-row KV pitch."""
    return (value + 63) // 64 * 64


def _group_present(idx, num_groups):
    """Boolean [B, Tq, num_groups] group-selection bitmap from the id tensor."""
    batch, tq, _ = idx.shape
    present = np.zeros((batch, tq, num_groups), dtype=bool)
    valid = (idx >= 0) & (idx < num_groups)
    bi, ri, si = np.nonzero(valid)
    present[bi, ri, idx[bi, ri, si]] = True
    return present


def _visible(present_b, r0, nrow, kv):
    """[nrow, kv] visibility bitmap of one batch, rows [r0, r0+nrow)."""
    tok = np.arange(kv, dtype=np.int64)
    grp = tok >> 2
    rows = np.arange(r0, r0 + nrow, dtype=np.int64)
    causal = tok[None, :] <= rows[:, None]
    selected = present_b[r0:r0 + nrow][:, grp]
    own = grp[None, :] == (rows >> 2)[:, None]
    band = own & (((rows & 3) != 3)[:, None])
    return causal & (selected | band)


def _softmax_chunk(qc, kt, vv, mask):
    """One row chunk of the golden: scores, masked softmax, P @ V, normalize."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        score = (qc @ kt) * SCALE
        top = np.where(mask, score, -np.inf).max(axis=-1)
        prob = np.exp(np.where(mask, score - top[..., None], -np.inf))
        denom = prob.sum(axis=-1, dtype=np.float32)
        pbf = prob.astype(BF16).astype(np.float32)
        numerator = pbf @ vv
        return (numerator / denom[..., None]).astype(BF16)


def _golden(query, key, val, idx):
    """fp32 golden with the kernel's bf16 rounding points (row-chunked)."""
    batch, tq, hq, _ = query.shape
    hkv = key.shape[1]
    kv = key.shape[2]
    ng = hq // hkv
    present = _group_present(idx, kv // GROUP)
    qf = query.astype(np.float32)
    kf = key.astype(np.float32)
    vf = val.astype(np.float32)
    out = np.empty(query.shape, dtype=BF16)
    for bi in range(batch):
        for kvh in range(hkv):
            kt = np.ascontiguousarray(kf[bi, kvh].T)
            vv = vf[bi, kvh]
            h0 = kvh * ng
            for r0 in range(0, tq, ROW_CHUNK):
                nrow = min(ROW_CHUNK, tq - r0)
                mask = _visible(present[bi], r0, nrow, kv)
                qc = qf[bi, r0:r0 + nrow, h0:h0 + ng, :].transpose(1, 0, 2)
                chunk = _softmax_chunk(qc, kt, vv, mask)
                out[bi, r0:r0 + nrow, h0:h0 + ng, :] = chunk.transpose(1, 0, 2)
    return out


def _cyclic_excluding(g_valid, own, count, offset, rng):
    """[Tq, count] distinct group ids drawn from [0, g_valid) minus each own id.

    A cyclic walk rooted just past the row's own group plus a shared random
    permutation: every row gets a different, unsorted, duplicate-free subset
    and the own group (needed by rows with ``r & 3 == 3``) is never repeated.
    """
    if count <= 0:
        return np.empty((own.shape[0], 0), dtype=np.int64)
    perm = rng.permutation(g_valid - 1)[:count].astype(np.int64)
    walk = (offset[:, None] + perm[None, :]) % (g_valid - 1)
    return (own[:, None] + 1 + walk) % g_valid


def _row_groups(tq, g_valid, own, offset, mode, nsel, rng):
    """[Tq, selected] group ids of one batch element for the requested mode."""
    if mode == DENSE:
        width = min(TOPK, g_valid)
        groups = np.tile(np.arange(width, dtype=np.int64), (tq, 1))
        tail = (own >= width) & ((np.arange(tq) & 3) == 3)
        groups[tail, -1] = own[tail]
        return groups
    if mode == BAND:
        return own[:, None]
    if mode == EMPTY:
        groups = np.full((tq, 1), -1, dtype=np.int64)
        closing = (np.arange(tq) & 3) == 3
        groups[closing, 0] = own[closing]
        return groups
    if mode == ALL_INVALID:
        return np.full((tq, TOPK), -1, dtype=np.int64)
    width = min(nsel, g_valid)
    groups = np.concatenate([own[:, None],
                             _cyclic_excluding(g_valid, own, width - 1, offset, rng)],
                            axis=1)
    if mode == MIXED:
        junk = np.tile(np.array([INT32_MAX, -1, INT32_MIN]), (tq, 1))
        groups = np.concatenate([groups, junk], axis=1)
    return groups


def _make_ids(rng, batch, tq, g_valid, mode, nsel):
    """[B, Tq, 512] int32 group-id tensor with -1 padding."""
    idx = np.full((batch, tq, TOPK), -1, dtype=np.int32)
    own = np.arange(tq, dtype=np.int64) // GROUP
    offset = (np.arange(tq, dtype=np.int64) * 97 + 13) % g_valid
    for bi in range(batch):
        groups = _row_groups(tq, g_valid, own, offset, mode, nsel, rng)
        idx[bi, :, :groups.shape[1]] = groups.astype(np.int32)
    return idx


def _metrics(outs, ref):
    """nrmse gate plus cosine on outputs with real energy."""
    got = outs["out"].astype(np.float32)
    ref_f = ref.astype(np.float32)
    err = nrmse(got, ref_f)
    metrics = {"out_nrmse": (err, err <= NRMSE_TOL)}
    # cosine() floors its denominator, so it is meaningless on subnormal-scale
    # output; nrmse carries those cases.
    rms = float(np.sqrt(np.mean(ref_f.astype(np.float64) ** 2)))
    if rms >= COSINE_FLOOR:
        cos = cosine(got, ref_f)
        metrics["out_cosine"] = (cos, cos >= COSINE_TOL)
    return metrics


def _make(runtime, name, tq, hq, hkv, batch=1, mode=RANDOM, nsel=16,
          q_pat="normal", k_pat="normal", v_pat="normal", completion=False,
          seed=0):
    """Build one accuracy case: device tensors, golden and accuracy gates."""
    kv = _align64(tq)
    in_bytes = (2 * batch * tq * hq * HEAD_DIM + 2 * batch * hkv * kv * HEAD_DIM) * 2
    in_bytes += batch * tq * TOPK * 4
    if in_bytes > MAX_CASE_BYTES:
        raise ValueError(f"case {name} needs {in_bytes} bytes, over the budget")
    query = gen((batch, tq, hq, HEAD_DIM), q_pat, seed, BF16)
    key = gen((batch, hkv, kv, HEAD_DIM), k_pat, seed + 1, BF16)
    val = gen((batch, hkv, kv, HEAD_DIM), v_pat, seed + 2, BF16)
    g_valid = (tq + GROUP - 1) // GROUP
    idx = _make_ids(salted_rng(seed + 3), batch, tq, g_valid, mode, nsel)
    abnormal = any(pat in ABNORMAL for pat in (q_pat, k_pat, v_pat))
    skip = abnormal or completion
    ref = None if skip else _golden(query, key, val, idx)

    t_q = runtime.tensor(query, ACL_FORMAT_ND, "query")
    t_k = runtime.tensor(key, ACL_FORMAT_ND, "key")
    t_v = runtime.tensor(val, ACL_FORMAT_ND, "value")
    t_i = runtime.tensor(idx, ACL_FORMAT_ND, "topk_groups")
    t_out = runtime.out(query.shape, BF16, ACL_FORMAT_ND, "out")

    def check(outs):
        if skip:
            return smoke_metrics(outs)
        return _metrics(outs, ref)

    shape = f"B{batch}_T{tq}_HQ{hq}_HKV{hkv}_KV{kv}"
    return BaseCase(f"{name}__{shape}", OP, [t_q, t_k, t_v, t_i, t_out], [t_out],
                    shape, check, decode={"out": BF16}, repeat_check=not skip,
                    seed=seed, refs=None if skip else {"out": ref})


def _no_metrics(outs):
    """Rejection cases are judged by ``expect_error``, never by accuracy."""
    del outs
    return {}


def _reject(runtime, name, q_shape, kv_shape, idx_shape, q_dtype=BF16, seed=0):
    """Build a tiling-rejection case from explicit, possibly inconsistent shapes."""
    t_q = runtime.tensor(gen(q_shape, "normal", seed, q_dtype), ACL_FORMAT_ND,
                         "query")
    t_k = runtime.tensor(gen(kv_shape, "normal", seed + 1, BF16), ACL_FORMAT_ND,
                         "key")
    t_v = runtime.tensor(gen(kv_shape, "normal", seed + 2, BF16), ACL_FORMAT_ND,
                         "value")
    t_i = runtime.tensor(np.zeros(idx_shape, dtype=np.int32), ACL_FORMAT_ND,
                         "topk_groups")
    t_out = runtime.out(q_shape, BF16, ACL_FORMAT_ND, "out")
    return BaseCase(name, OP, [t_q, t_k, t_v, t_i, t_out], [t_out], name,
                    _no_metrics, decode={"out": BF16}, expect_error=True,
                    seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------ A. deployment shapes
        {"name": "a01_ctx512_hq4_hkv1", "tq": 512, "hq": 4, "hkv": 1,
         "nsel": 512},
        {"name": "a02_ctx2048_hq16_hkv4", "tq": 2048, "hq": 16, "hkv": 4,
         "nsel": 512},
        {"name": "a03_ctx4608_hq4_hkv1", "tq": 4608, "hq": 4, "hkv": 1,
         "nsel": 512},
        {"name": "a04_ctx4600_kv_pad", "tq": 4600, "hq": 4, "hkv": 1,
         "nsel": 512},

        # ------------------------------------------- B. boundaries
        {"name": "b01_tq1_kv64_ng1", "tq": 1, "hq": 1, "hkv": 1, "mode": BAND,
         "nsel": 1},
        {"name": "b02_tq64_kv64", "tq": 64, "hq": 1, "hkv": 1, "nsel": 8},
        {"name": "b03_tq65_tail_ng2", "tq": 65, "hq": 2, "hkv": 1, "nsel": 8},
        {"name": "b04_tq257_ng4_hkv2", "tq": 257, "hq": 8, "hkv": 2,
         "nsel": 32},
        {"name": "b05_hq16_ng16_multijob", "tq": 128, "hq": 16, "hkv": 1,
         "nsel": 16},
        {"name": "b06_hq64_hkv8_caps", "tq": 128, "hq": 64, "hkv": 8,
         "nsel": 16},
        {"name": "b07_kv_max16384", "tq": 16384, "hq": 1, "hkv": 1,
         "nsel": 512},
        {"name": "b08_b2_tq320_hkv2", "batch": 2, "tq": 320, "hq": 8, "hkv": 2,
         "nsel": 32},
        {"name": "b09_hq32_hkv1_ng32", "tq": 128, "hq": 32, "hkv": 1,
         "nsel": 16},
        {"name": "b10_hq64_hkv1_ng64", "tq": 128, "hq": 64, "hkv": 1,
         "nsel": 16},

        # ---------------------------------- C. routing / index semantics
        {"name": "c01_dense_all_groups", "tq": 1024, "hq": 4, "hkv": 1,
         "mode": DENSE},
        {"name": "c02_band_only", "tq": 256, "hq": 4, "hkv": 1, "mode": BAND,
         "nsel": 1},
        {"name": "c03_empty_lanes_band", "tq": 256, "hq": 4, "hkv": 1,
         "mode": EMPTY, "nsel": 1},
        {"name": "c04_invalid_ids_mixed", "tq": 256, "hq": 4, "hkv": 1,
         "mode": MIXED, "nsel": 16},
        {"name": "c05_all_invalid_completion", "tq": 256, "hq": 4, "hkv": 1,
         "mode": ALL_INVALID, "completion": True},

        # ------------------------------------------ D. data patterns
        {"name": "d01_q_zeros", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "zeros"},
        {"name": "d02_tiny", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "tiny", "k_pat": "tiny"},
        {"name": "d03_large", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "large"},
        {"name": "d04_huge", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "huge"},
        {"name": "d05_constant_softmax", "tq": 256, "hq": 4, "hkv": 1,
         "nsel": 16, "q_pat": "constant", "k_pat": "constant"},
        {"name": "d06_alt_scores", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "alt", "k_pat": "alt"},
        {"name": "d07_mixed_heads", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "mixed"},
        {"name": "d08_spike", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "spike"},
        {"name": "d09_denorm", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "denorm", "k_pat": "denorm"},
        {"name": "d10_negative", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "negative"},
        {"name": "d11_row_zero", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "row_zero"},
        {"name": "d12_inf", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "q_pat": "inf"},
        {"name": "d13_nan", "tq": 256, "hq": 4, "hkv": 1, "nsel": 16,
         "k_pat": "nan"},
    ]


def _rejects(runtime):
    """Tiling-rejection cases: illegal extents, layouts and dtypes."""
    return [
        _reject(runtime, "r01_kv300_unaligned", (1, 300, 4, 256),
                (1, 1, 300, 256), (1, 300, 512)),
        _reject(runtime, "r02_tq300_above_kv256", (1, 300, 4, 256),
                (1, 1, 256, 256), (1, 300, 512)),
        _reject(runtime, "r03_tq300_kv512_over_padded", (1, 300, 4, 256),
                (1, 1, 512, 256), (1, 300, 512)),
        _reject(runtime, "r04_head_dim128", (1, 64, 4, 128),
                (1, 1, 64, 128), (1, 64, 512)),
        _reject(runtime, "r05_topk_width256", (1, 64, 4, 256),
                (1, 1, 64, 256), (1, 64, 256)),
        _reject(runtime, "r06_ng6_partial_job", (1, 64, 6, 256),
                (1, 1, 64, 256), (1, 64, 512)),
        _reject(runtime, "r07_hq5_not_divisible_hkv2", (1, 64, 5, 256),
                (1, 2, 64, 256), (1, 64, 512)),
        _reject(runtime, "r08_hkv16_over_cap", (1, 64, 16, 256),
                (1, 16, 64, 256), (1, 64, 512)),
        _reject(runtime, "r09_query_fp16", (1, 64, 4, 256),
                (1, 1, 64, 256), (1, 64, 512), q_dtype=np.float16),
        _reject(runtime, "r10_kv_head_dim128", (1, 64, 4, 256),
                (1, 1, 64, 128), (1, 64, 512)),
        _reject(runtime, "r11_ng68_over_groups_cap", (1, 64, 68, 256),
                (1, 1, 64, 256), (1, 64, 512)),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_make(runtime, seed=1100 + idx, **spec)
             for idx, spec in enumerate(_specs())]
    return built + _rejects(runtime)
