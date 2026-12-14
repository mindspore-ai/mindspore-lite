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
"""InnerMoeDecodeUp single-operator case matrix (Atlas 800I A2).

One-token Mixture-of-Experts gate/up projection with the fused swiglu. For
every routed slot ``e`` and every swiglu column ``j`` the operator dots the
shared decode vector against the selected expert's gate row ``j`` and up row
``I + j``, rounds each dot to bf16 and emits

    gate      = f32(bf16(dot(x, w[idx[e], j, :])))
    up        = f32(bf16(dot(x, w[idx[e], I + j, :])))
    out[e, j] = bf16(up * (gate * sigmoid(gate)))

with ``x [H]``, ``w [E, 2*I, H]``, ``idx [TOPK]`` int32 and ``out [TOPK, I]``.
Slots whose id is negative or outside ``[0, E)`` produce an exact zero row:
the ids are device data (the op is graph-capture safe), so the kernel cannot
reject them on the host and zeroes the slot instead. The gate sigmoid is the
fp32 ``1 / (exp(-gate) + 1)`` chain (Exp, Adds, Div), not a library sigmoid.

Layout constraints: H must be a power-of-two multiple of 64 (a 64-lane
reduce window folded by one more WholeReduceSum over the H/64 partials) and
at most 4096. I has no alignment constraint; TOPK has no fixed cap, but the
per-core output span and prefetch queue must fit the 192 KiB AIV UB, which
the tiling checks.

The matrix covers:

  A. deployment shapes: the 2048/4096-wide hidden projections with 4/8/10
     routed slots and narrow or wide expert counts.
  B. boundaries: H at the 64 minimum, I at 1, top-k at 1 and 256, a single
     expert, fewer tasks than cores, a partially filled epilogue group, an
     I without 64 alignment, and the accepted ``[1, TOPK]`` id layout.
  C. routed-id semantics: duplicate ids, invalid ids mixed with valid ones,
     invalid ids on both edges, and an all-invalid selection (exact zeros).
  D. data patterns: zeros, tiny, large, huge, mixed-magnitude, spike,
     denormal, negative, alternating, constant, zero weight rows, plus
     inf/nan (ABNORMAL: completion only).
  E. tiling rejections: H off the 64 grid or off the power-of-two ladder,
     H over the cap, x/w shape mismatches, an odd 2*I, a rank-2 w, an id
     vector whose per-core output span overflows UB, and a non-bf16 x.

The golden reproduces the kernel's rounding points (one bf16 round of each
dot, fp32 swiglu, one bf16 round of the product) with numpy's fp32 reduction
order; nrmse over the bf16 output is the gate, and cosine is only gated once
the reference energy clears the shared 1e-6 RMS floor.

The bf16 scalar type comes from ``ml_dtypes``, which the shared A2 custom-op ST
CI environment installs for the suite; this directory carries no requirements
file of its own.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, salted_rng, smoke_metrics

OP = "InnerMoeDecodeUp"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 2e-2
COSINE_TOL = 0.999
COSINE_FLOOR = 1e-6
# The harness keeps every case's device buffers alive until the runtime
# closes, so each case is capped and the suite stays inside one card.
MAX_DEVICE_BYTES = 96 * 1024 * 1024


def _expert_ids(rng, experts, topk, mode):
    """Routed expert ids for one case; ``mode`` picks the id distribution."""
    if mode == "all_invalid":
        return np.full((topk,), -1, dtype=np.int32)
    if mode == "same":
        return np.zeros((topk,), dtype=np.int32)
    ids = rng.integers(0, experts, topk).astype(np.int32)
    if mode == "invalid":
        ids[0] = -1
        ids[1 % topk] = experts
        ids[2 % topk] = experts + 7
    elif mode == "edges_invalid":
        ids[0] = -5
        ids[topk - 1] = experts + 9
    return ids


def _golden(x, w, idx):
    """fp32 reference reproducing the kernel's per-dot bf16 rounding points."""
    xf = x.astype(np.float32)
    wf = w.astype(np.float32)
    half = w.shape[1] // 2
    out = np.zeros((idx.size, half), dtype=np.float32)
    with np.errstate(over="ignore", under="ignore"):
        for slot, expert in enumerate(idx.tolist()):
            if expert < 0 or expert >= w.shape[0]:
                continue
            gate = np.sum(xf * wf[expert, :half], axis=-1, dtype=np.float32)
            up = np.sum(xf * wf[expert, half:], axis=-1, dtype=np.float32)
            # The bmm output rounding: both dots round to bf16, then swiglu.
            gate = gate.astype(BF16).astype(np.float32)
            up = up.astype(BF16).astype(np.float32)
            sig = np.float32(1.0) / (np.exp(-gate) + np.float32(1.0))
            out[slot] = (gate * sig) * up
    return out.astype(BF16)


def _make_check(out_ref, idx, experts, mode):
    """Accuracy gates: nrmse always, cosine above the floor, id contracts."""
    invalid = (idx < 0) | (idx >= experts)

    def check(outs):
        """Compare the device output with the golden and the id contracts."""
        out = outs["out"].astype(np.float32)
        ref = out_ref.astype(np.float32)
        err = nrmse(out, ref)
        metrics = {"out_nrmse": (err, err <= NRMSE_TOL)}
        # cosine() floors its denominator, so it says nothing once the
        # reference energy is below the floor; nrmse carries those cases.
        if float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) >= COSINE_FLOOR:
            sim = cosine(out, ref)
            metrics["out_cosine"] = (sim, sim >= COSINE_TOL)
        if invalid.any():
            zero = bool(np.all(outs["out"][invalid].astype(np.float32) == 0.0))
            metrics["invalid_slots_zero"] = (int(zero), zero)
        if mode == "same":
            rows = outs["out"].reshape(out.shape[0], -1)
            same = all(np.array_equal(rows[0], row) for row in rows[1:])
            metrics["duplicate_slots_identical"] = (int(same), same)
        return metrics
    return check


def _make(runtime, name, h, i, experts, topk, x_pattern="normal",
          w_pattern="normal", idx_mode="random", idx_2d=False, seed=0):
    """Build one accuracy case: device tensors, golden and accuracy gates."""
    nbytes = (topk * i + experts * 2 * i * h + topk) * 2 + topk * 4
    if nbytes > MAX_DEVICE_BYTES:
        raise ValueError(f"case {name} needs {nbytes} bytes, over the budget")
    x = gen((h,), x_pattern, seed, BF16)
    w = gen((experts, 2 * i, h), w_pattern, seed + 1, BF16)
    idx = _expert_ids(salted_rng(seed + 2), experts, topk, idx_mode)
    idx_flat = idx.copy()
    if idx_2d:
        idx = idx.reshape(1, topk)
    abnormal = any(pat in ABNORMAL for pat in (x_pattern, w_pattern))
    out_ref = None if abnormal else _golden(x, w, idx_flat)

    t_x = runtime.tensor(x, ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(w, ACL_FORMAT_ND, "w")
    t_idx = runtime.tensor(idx, ACL_FORMAT_ND, "idx")
    t_out = runtime.out((topk, i), BF16, ACL_FORMAT_ND, "out")

    check = smoke_metrics if abnormal else _make_check(out_ref, idx_flat,
                                                       experts, idx_mode)
    tag = f"{name}__H{h}_I{i}_E{experts}_K{topk}"
    if abnormal:
        tag += f"_{x_pattern}_{w_pattern}"
    return BaseCase(tag, OP, [t_x, t_w, t_idx, t_out], [t_out],
                    f"H{h}_I{i}_E{experts}_K{topk}", check,
                    decode={"out": BF16}, repeat_check=not abnormal, seed=seed,
                    refs=None if out_ref is None else {"out": out_ref})


def _no_metrics(outs):
    """Rejection cases are judged by ``expect_error`` and never reach accuracy."""
    del outs
    return {}


def _reject(runtime, name, x_len, w_shape, idx_len, out_shape, seed=0):
    """Build one tiling-rejection case from explicit, possibly illegal shapes."""
    t_x = runtime.tensor(gen((x_len,), "normal", seed, BF16), ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(gen(w_shape, "normal", seed + 1, BF16), ACL_FORMAT_ND, "w")
    t_idx = runtime.tensor(np.zeros((idx_len,), dtype=np.int32), ACL_FORMAT_ND, "idx")
    t_out = runtime.out(out_shape, BF16, ACL_FORMAT_ND, "out")
    return BaseCase(f"{name}__x{x_len}_w{len(w_shape)}d", OP,
                    [t_x, t_w, t_idx, t_out], [t_out],
                    f"reject_x{x_len}_w{len(w_shape)}d", _no_metrics,
                    decode={"out": BF16}, expect_error=True, seed=seed)


def _reject_dtype(runtime, name, seed=0):
    """An fp16 x: the op def registers bf16 only, so tiling must reject it."""
    t_x = runtime.tensor(gen((256,), "normal", seed, np.float16),
                         ACL_FORMAT_ND, "x")
    t_w = runtime.tensor(gen((8, 128, 256), "normal", seed + 1, BF16),
                         ACL_FORMAT_ND, "w")
    t_idx = runtime.tensor(np.zeros((4,), dtype=np.int32), ACL_FORMAT_ND, "idx")
    t_out = runtime.out((4, 64), BF16, ACL_FORMAT_ND, "out")
    return BaseCase(f"{name}__x_fp16", OP, [t_x, t_w, t_idx, t_out], [t_out],
                    "reject_x_fp16", _no_metrics, decode={"out": BF16},
                    expect_error=True, seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------------ A. deployment shapes
        {"name": "a01_h2048_i512_e16_k8", "h": 2048, "i": 512, "experts": 16,
         "topk": 8},
        {"name": "a02_h4096_i512_e8_k10", "h": 4096, "i": 512, "experts": 8,
         "topk": 10},
        {"name": "a03_h1024_i256_e64_k4", "h": 1024, "i": 256, "experts": 64,
         "topk": 4},
        {"name": "a04_h512_i2048_e16_k6", "h": 512, "i": 2048, "experts": 16,
         "topk": 6},

        # --------------------------------------------- B. boundaries
        # H = 64 is the single-window floor (H/64 = 1); 128 exercises the
        # two-partial fold; I has no alignment rule (I = 1 and I = 3); TOPK
        # runs from 1 to 256 and can fall below the AIV count.
        {"name": "b01_h64_min", "h": 64, "i": 64, "experts": 4, "topk": 8},
        {"name": "b02_h128_m2", "h": 128, "i": 128, "experts": 8, "topk": 4},
        {"name": "b03_i1_min", "h": 256, "i": 1, "experts": 4, "topk": 8},
        {"name": "b04_k1_min", "h": 256, "i": 128, "experts": 8, "topk": 1},
        {"name": "b05_single_expert", "h": 512, "i": 128, "experts": 1,
         "topk": 4},
        {"name": "b06_tasks_below_cores", "h": 64, "i": 3, "experts": 4,
         "topk": 2},
        {"name": "b07_partial_group", "h": 64, "i": 9, "experts": 8,
         "topk": 64},
        {"name": "b08_idx_rank2", "h": 256, "i": 64, "experts": 8, "topk": 8,
         "idx_2d": True},
        {"name": "b09_i3_no_alignment", "h": 128, "i": 3, "experts": 8,
         "topk": 8},
        {"name": "b10_k256_max", "h": 64, "i": 64, "experts": 16, "topk": 256},

        # ------------------------------------------ C. routed-id semantics
        {"name": "c01_duplicate_ids", "h": 256, "i": 128, "experts": 8,
         "topk": 8, "idx_mode": "same"},
        {"name": "c02_invalid_mixed", "h": 256, "i": 128, "experts": 8,
         "topk": 8, "idx_mode": "invalid"},
        {"name": "c03_all_invalid", "h": 256, "i": 128, "experts": 8,
         "topk": 8, "idx_mode": "all_invalid"},
        {"name": "c04_invalid_edges", "h": 256, "i": 128, "experts": 8,
         "topk": 8, "idx_mode": "edges_invalid"},

        # ---------------------------------------------- D. data patterns
        {"name": "d01_x_zeros", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "zeros"},
        {"name": "d02_w_zeros", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "zeros"},
        {"name": "d03_tiny", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "tiny", "w_pattern": "tiny"},
        {"name": "d04_large", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "large"},
        {"name": "d05_huge", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "huge", "w_pattern": "large"},
        {"name": "d06_mixed", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "mixed"},
        {"name": "d07_spike", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "spike"},
        {"name": "d08_denorm", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "denorm", "w_pattern": "denorm"},
        {"name": "d09_w_negative", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "negative"},
        {"name": "d10_alt", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "alt", "w_pattern": "alt"},
        {"name": "d11_constant", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "constant", "w_pattern": "constant"},
        {"name": "d12_row_zero", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "row_zero"},
        {"name": "d13_inf", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "x_pattern": "inf"},
        {"name": "d14_nan", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "nan"},
    ]


def _rejects(runtime):
    """Tiling-rejection cases: illegal extents, shapes and dtypes."""
    return [
        # H/64 = 3 is not a power of two, so the partial fold is unsupported.
        _reject(runtime, "r01_h192_not_pow2", 192, (8, 128, 192), 4, (4, 64)),
        # 2080 is not a multiple of the 64-lane reduce window.
        _reject(runtime, "r02_h2080_unaligned", 2080, (8, 128, 2080), 4,
                (4, 64)),
        # H above the 4096 cap.
        _reject(runtime, "r03_h8192_over_cap", 8192, (4, 64, 8192), 2, (2, 32)),
        # x length disagrees with the weight hidden width.
        _reject(runtime, "r04_x_len_mismatch", 1024, (8, 128, 2048), 4, (4, 64)),
        # An odd 2*I has no integral gate/up split.
        _reject(runtime, "r05_w_odd_2i", 256, (8, 129, 256), 4, (4, 64)),
        # w must be rank 3.
        _reject(runtime, "r06_w_rank2", 256, (8, 32768), 4, (4, 64)),
        # The per-core output span no longer fits UB once TOPK is this large.
        _reject(runtime, "r07_topk_ub_overflow", 4096, (1, 2, 4096), 1500000,
                (1500000, 1)),
        # x must be bf16.
        _reject_dtype(runtime, "r08_x_fp16"),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_make(runtime, seed=900 + i, **spec)
             for i, spec in enumerate(_specs())]
    return built + _rejects(runtime)
