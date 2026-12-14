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
"""InnerMoeDecodeDown single-operator case matrix (Atlas 800I A2).

One-token Mixture-of-Experts down projection: for every output row ``r`` the
operator dots the per-slot activate rows ``inter[e, :]`` against the selected
experts' weight rows ``w[idx[e], r, :]``, rounds each dot product to bf16,
scales it by the routed weight and accumulates over the top-k slots:

    acc = sum_e f32(bf16(dot(inter[e], w[idx[e], r]))) * f32(topk_w[e])
    out[r] = bf16(acc)

Slots whose id is negative or outside ``[0, E)`` contribute nothing, which is
what makes the op graph-capture safe (the ids stay device data).

The matrix covers:

  A. deployment shapes: the 2048/4096-wide hidden projections with 8/10
     selected slots and narrow expert counts, plus a short hidden.
  B. boundaries: I at the 64-lane minimum and the 1024 cap, H at the tiling
     minimum 16 and the 8192 cap, top-k at 1 and 256, a single expert and a
     padded (non power-of-two) expert count.
  C. tiling rejections: unaligned / out-of-range I, H with no supported block
     height, top-k above the cap, and the shape-consistency checks.
  D. routed-id semantics: duplicates, negative / out-of-range ids mixed with
     valid ones, and an all-invalid selection whose output must be zero.
  E. data patterns: zeros, tiny, large, mixed, spike, denormal, negative
     routed weights, plus inf/nan (ABNORMAL: completion only).

The golden reproduces the kernel's rounding points (one bf16 round of each
dot, fp32 accumulation of the weighted terms) with numpy's fp32 reduction
order; the gate is nrmse over the bf16 output.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, salted_rng, smoke_metrics

OP = "InnerMoeDecodeDown"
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
        return np.full((topk,), 0, dtype=np.int32)
    ids = rng.integers(0, experts, topk).astype(np.int32)
    if mode == "invalid":
        ids[0] = -1
        ids[1 % topk] = experts
        ids[2 % topk] = experts + 7
    return ids


def _golden(inter, w, idx, topk_w):
    """fp32 reference with the kernel's per-dot bf16 rounding point."""
    inter_f = inter.astype(np.float32)
    w_f = w.astype(np.float32)
    tw = topk_w.astype(np.float32)
    acc = np.zeros(w.shape[1], dtype=np.float32)
    for slot, expert in enumerate(idx.tolist()):
        if expert < 0 or expert >= w.shape[0]:
            continue
        dot = np.sum(inter_f[slot] * w_f[expert], axis=-1, dtype=np.float32)
        dot = dot.astype(BF16).astype(np.float32)
        acc = acc + dot * tw[slot]
    return acc.astype(BF16)


def _make(runtime, name, h, i, experts, topk, inter_pattern="normal",
          w_pattern="normal", topk_pattern="normal", idx_mode="random", seed=0):
    """Build one case: device tensors, golden and accuracy gates."""
    nbytes = (topk * i + experts * h * i + topk) * 2 + topk * 4
    if nbytes > MAX_DEVICE_BYTES:
        raise ValueError(f"case {name} needs {nbytes} bytes, over the budget")
    inter = gen((topk, i), inter_pattern, seed, BF16)
    w = gen((experts, h, i), w_pattern, seed + 1, BF16)
    topk_w = gen((topk,), topk_pattern, seed + 2, BF16, 0.25)
    idx = _expert_ids(salted_rng(seed + 3), experts, topk, idx_mode)
    abnormal = any(pat in ABNORMAL for pat in (inter_pattern, w_pattern, topk_pattern))
    out_ref = None if abnormal else _golden(inter, w, idx, topk_w)

    t_inter = runtime.tensor(inter, ACL_FORMAT_ND, "inter")
    t_w = runtime.tensor(w, ACL_FORMAT_ND, "w")
    t_idx = runtime.tensor(idx, ACL_FORMAT_ND, "idx")
    t_tw = runtime.tensor(topk_w, ACL_FORMAT_ND, "topk_w")
    t_out = runtime.out((h,), BF16, ACL_FORMAT_ND, "out")

    def check(outs):
        if abnormal:
            return smoke_metrics(outs)
        out = outs["out"].astype(np.float32)
        ref = out_ref.astype(np.float32)
        out_nrmse = nrmse(out, ref)
        metrics = {"out_nrmse": (out_nrmse, out_nrmse <= NRMSE_TOL)}
        # cosine() floors its denominator at 1e-12, so on subnormal-magnitude
        # outputs two identical vectors still score ~0; nrmse carries those
        # cases and cosine is only gated once the reference has real energy.
        if float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) >= COSINE_FLOOR:
            out_cos = cosine(out, ref)
            metrics["out_cosine"] = (out_cos, out_cos >= COSINE_TOL)
        return metrics

    tag = f"{name}__H{h}_I{i}_E{experts}_K{topk}"
    if abnormal:
        tag += f"_{inter_pattern}_{w_pattern}_{topk_pattern}"
    return BaseCase(tag, OP, [t_inter, t_w, t_idx, t_tw, t_out], [t_out],
                    f"H{h}_I{i}_E{experts}_K{topk}", check,
                    decode={"out": BF16}, repeat_check=not abnormal, seed=seed,
                    refs=None if out_ref is None else {"out": out_ref})


def _no_metrics(outs):
    """Rejection cases are judged by ``expect_error`` and never reach accuracy."""
    del outs
    return {}


def _reject(runtime, name, inter_shape, w_shape, idx_len, tw_len, seed=0):
    """Build a tiling-rejection case from explicit, possibly inconsistent input shapes."""
    i = w_shape[-1]
    topk = inter_shape[0]
    inter = gen(inter_shape, "normal", seed, BF16)
    idx = np.zeros((idx_len,), dtype=np.int32)
    t_inter = runtime.tensor(inter, ACL_FORMAT_ND, "inter")
    t_w = runtime.tensor(gen(w_shape, "normal", seed + 1, BF16), ACL_FORMAT_ND, "w")
    t_idx = runtime.tensor(idx, ACL_FORMAT_ND, "idx")
    t_tw = runtime.tensor(gen((tw_len,), "normal", seed + 2, BF16), ACL_FORMAT_ND, "topk_w")
    h = w_shape[1] if len(w_shape) == 3 else max(1, w_shape[0] // topk)
    t_out = runtime.out((h,), BF16, ACL_FORMAT_ND, "out")
    return BaseCase(f"{name}__K{topk}_I{i}", OP,
                    [t_inter, t_w, t_idx, t_tw, t_out], [t_out],
                    f"reject_K{topk}_I{i}", _no_metrics,
                    decode={"out": BF16}, expect_error=True, seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------ A. deployment shapes
        {"name": "a01_h2048_i512", "h": 2048, "i": 512, "experts": 32, "topk": 8},
        {"name": "a02_h4096_i1024", "h": 4096, "i": 1024, "experts": 8, "topk": 10},
        {"name": "a03_h1024_i256", "h": 1024, "i": 256, "experts": 64, "topk": 4},
        {"name": "a04_h640_i320", "h": 640, "i": 320, "experts": 16, "topk": 6},

        # ------------------------------------------- B. boundaries
        {"name": "b01_i64_min", "h": 128, "i": 64, "experts": 8, "topk": 8},
        {"name": "b02_i1024_max", "h": 64, "i": 1024, "experts": 4, "topk": 4},
        {"name": "b03_h16_min", "h": 16, "i": 64, "experts": 4, "topk": 2},
        {"name": "b04_h8192_max", "h": 8192, "i": 64, "experts": 2, "topk": 4},
        {"name": "b05_topk1", "h": 256, "i": 128, "experts": 8, "topk": 1},
        {"name": "b06_topk256_max", "h": 16, "i": 64, "experts": 256, "topk": 256},
        {"name": "b07_single_expert", "h": 512, "i": 128, "experts": 1, "topk": 4},
        {"name": "b08_h48_block", "h": 48, "i": 128, "experts": 8, "topk": 4},
        {"name": "b09_h32_block", "h": 32, "i": 128, "experts": 8, "topk": 4},
        {"name": "b10_h80_16block", "h": 80, "i": 128, "experts": 8, "topk": 4},

        # ---------------------------------- C. routed-id semantics
        {"name": "c01_duplicate_ids", "h": 256, "i": 128, "experts": 8, "topk": 8,
         "idx_mode": "same"},
        {"name": "c02_invalid_mixed", "h": 256, "i": 128, "experts": 8, "topk": 8,
         "idx_mode": "invalid"},
        {"name": "c03_all_invalid", "h": 256, "i": 128, "experts": 8, "topk": 8,
         "idx_mode": "all_invalid"},

        # ------------------------------------------ D. data patterns
        {"name": "d01_inter_zeros", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "zeros"},
        {"name": "d02_w_zeros", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "zeros"},
        {"name": "d03_topk_zeros", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "topk_pattern": "zeros"},
        {"name": "d04_tiny", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "tiny", "w_pattern": "tiny"},
        {"name": "d05_large", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "large"},
        {"name": "d06_huge", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "huge", "w_pattern": "large"},
        {"name": "d07_mixed", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "mixed"},
        {"name": "d08_spike", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "spike"},
        {"name": "d09_denorm", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "denorm", "w_pattern": "denorm"},
        {"name": "d10_topk_negative", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "topk_pattern": "negative"},
        {"name": "d11_inf", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "inter_pattern": "inf"},
        {"name": "d12_nan", "h": 256, "i": 128, "experts": 8, "topk": 4,
         "w_pattern": "nan"},
    ]


def _rejects(runtime):
    """Tiling-rejection cases: illegal extents and inconsistent shapes."""
    return [
        _reject(runtime, "r01_i32_below_min", (4, 32), (8, 64, 32), 4, 4),
        _reject(runtime, "r02_i96_unaligned", (4, 96), (8, 64, 96), 4, 4),
        _reject(runtime, "r03_i1088_over_cap", (4, 1088), (8, 64, 1088), 4, 4),
        _reject(runtime, "r04_h100_no_block", (4, 128), (8, 100, 128), 4, 4),
        _reject(runtime, "r05_topk257_over_cap", (257, 64), (8, 64, 64), 257, 257),
        _reject(runtime, "r06_inter_slot_mismatch", (4, 128), (8, 64, 128), 8, 4),
        _reject(runtime, "r07_w_rank2", (4, 512), (512, 128), 4, 4),
        _reject(runtime, "r08_topk_w_len_mismatch", (4, 128), (8, 64, 128), 4, 8),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_make(runtime, seed=700 + i, **spec) for i, spec in enumerate(_specs())]
    return built + _rejects(runtime)
