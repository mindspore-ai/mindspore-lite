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
"""FusedKvRowWrite single-operator case matrix (Atlas 800I A2).

Ragged-decode KV write: one token's K/V row of every ``(b, h)`` tile is
scattered into the preallocated pools at the per-batch slot read from device
memory.  The operator is IN PLACE and has no aclnn output tensor::

    k_store[b, h, positions[b, 0], :] = k_row[b, h, 0, :]
    v_store[b, h, positions[b, 0], :] = v_row[b, h, 0, :]

``positions`` is ``[B, 1]`` int64, so there is exactly one slot per batch row;
all ``H`` heads of a batch land in their own ``[b, h]`` pool slice.  Repeated
position values across batch rows therefore never collide, and re-writing the
same row is idempotent (the harness bit-exact repeat check relies on that).
A position outside ``[0, L)`` is device data and cannot be rejected on the host:
the kernel skips that tile, leaving the pool untouched.

The operator moves raw bytes (GM -> UB -> GM), so the golden is an exact copy,
not an arithmetic reference.  Device and host buffers are compared bit for bit
at two disjoint row sets: the written rows must equal the golden, and every
untouched row must stay byte-identical.  Because the harness reads only the
tensors listed in ``outs``, the mutated ``k_store``/``v_store`` are passed
there with explicit decode names.

The matrix covers:

  A. deployment shapes: the Qwen4 decode pools ``[B, H, L, W]`` with W=256
     (head_dim) and L up to the 32768 position bound.
  B. boundaries: W at the 16-element (32 B) minimum and a wide row, L=1, the
     minimal [1, 1, 1, W] tile, many heads, and more tiles than AIV cores.
  C. position semantics: first / last / middle slot, duplicate values across
     batch rows, invalid positions mixed with valid ones (skipped), and an
     all-invalid selection that must leave both pools untouched.
  D. data patterns: zeros, tiny, large, huge, mixed, spike, denormal, negative,
     alternating, plus inf/nan (ABNORMAL: completion only).
  E. tiling rejections: unaligned/short W, a row with L != 1, positions rank /
     width errors, mismatched v_store W and L, a non-int64 positions tensor, the
     empty (L=0) pool, and a row too wide to fit in the AIV UB staging buffer.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, gen, smoke_metrics

OP = "FusedKvRowWrite"
BF16 = ml_dtypes.bfloat16
# The harness keeps every case's device buffers alive until the runtime
# closes, so each case is capped and the suite stays inside one card.
MAX_DEVICE_BYTES = 96 * 1024 * 1024
POS_DTYPE = np.int64


def _positions(batch, length, mode):
    """Per-batch slot table ``[B, 1]`` for one position scenario."""
    if mode == "first":
        values = [0] * batch
    elif mode == "last":
        values = [length - 1] * batch
    elif mode == "mid":
        values = [length // 2] * batch
    elif mode == "ramp":
        values = [(idx * length) // max(batch, 1) for idx in range(batch)]
    elif mode == "mixed":
        base = [0, length - 1, length // 2, 1, length - 2]
        values = [base[idx % len(base)] for idx in range(batch)]
    elif mode == "duplicate":
        # Deliberately repeat one in-range slot across every batch row.
        values = [max(1, length // 8)] * batch
    elif mode == "invalid_mixed":
        base = [length // 2, length, -1, length + 7]
        values = [base[idx % len(base)] for idx in range(batch)]
    elif mode == "all_invalid":
        base = [length, -1, length + 7]
        values = [base[idx % len(base)] for idx in range(batch)]
    else:
        raise ValueError(f"unknown position mode {mode}")
    return np.asarray(values, dtype=POS_DTYPE).reshape(batch, 1)


def _written_mask(positions, heads, length):
    """Rows ``[B, H, L]`` the kernel is required to write for these slots."""
    mask = np.zeros((positions.shape[0], heads, length), dtype=bool)
    for batch in range(positions.shape[0]):
        slot = int(positions[batch, 0])
        if 0 <= slot < length:
            mask[batch, :, slot] = True
    return mask


def _golden(store, row, positions):
    """Exact expected pool: the row copied into each in-range slot."""
    ref = store.copy()
    length = ref.shape[2]
    for batch in range(ref.shape[0]):
        slot = int(positions[batch, 0])
        if 0 <= slot < length:
            ref[batch, :, slot, :] = row[batch, :, 0, :]
    return ref


def _bytes_equal(actual, expected, mask):
    """Bit-exact comparison over a boolean row selection."""
    return np.asarray(actual)[mask].tobytes() == np.asarray(expected)[mask].tobytes()


def _check(k_orig, v_orig, k_ref, v_ref, written, abnormal):
    """Accuracy gate: written rows match golden, untouched rows stay intact."""
    def check(outs):
        if abnormal:
            return smoke_metrics(outs)
        metrics = {}
        for name, orig, ref in (("k_store", k_orig, k_ref), ("v_store", v_orig, v_ref)):
            actual = outs[name]
            written_ok = _bytes_equal(actual, ref, written)
            untouched_ok = _bytes_equal(actual, orig, ~written)
            metrics[f"{name}_written_bit_exact"] = (
                1.0 if written_ok else 0.0, written_ok, "exact")
            metrics[f"{name}_untouched_bit_exact"] = (
                1.0 if untouched_ok else 0.0, untouched_ok, "exact")
        return metrics
    return check


def _make(runtime, name, batch, heads, length, width, pos_mode,
          k_store_pattern="normal", v_store_pattern="normal",
          k_row_pattern="normal", v_row_pattern="normal", seed=0):
    """Build one accuracy case from explicit shapes and position semantics."""
    nbytes = (2 * batch * heads * length * width + 2 * batch * heads * width
              + batch) * 2 + batch * 8
    if nbytes > MAX_DEVICE_BYTES:
        raise ValueError(f"case {name} needs {nbytes} bytes, over the budget")
    positions = _positions(batch, length, pos_mode)
    k_store = gen((batch, heads, length, width), k_store_pattern, seed, BF16)
    v_store = gen((batch, heads, length, width), v_store_pattern, seed + 1, BF16)
    k_row = gen((batch, heads, 1, width), k_row_pattern, seed + 2, BF16)
    v_row = gen((batch, heads, 1, width), v_row_pattern, seed + 3, BF16)
    abnormal = any(pat in ABNORMAL for pat in
                   (k_store_pattern, v_store_pattern, k_row_pattern, v_row_pattern))
    written = _written_mask(positions, heads, length)
    refs = None
    if not abnormal:
        refs = {"k_store": _golden(k_store, k_row, positions),
                "v_store": _golden(v_store, v_row, positions)}
    check = _check(k_store, v_store,
                   None if refs is None else refs["k_store"],
                   None if refs is None else refs["v_store"], written, abnormal)

    t_k = runtime.tensor(k_store, ACL_FORMAT_ND, "k_store")
    t_v = runtime.tensor(v_store, ACL_FORMAT_ND, "v_store")
    t_kr = runtime.tensor(k_row, ACL_FORMAT_ND, "k_row")
    t_vr = runtime.tensor(v_row, ACL_FORMAT_ND, "v_row")
    t_pos = runtime.tensor(positions, ACL_FORMAT_ND, "positions")

    tag = f"{name}__B{batch}_H{heads}_L{length}_W{width}"
    return BaseCase(tag, OP, [t_k, t_v, t_kr, t_vr, t_pos], [t_k, t_v],
                    f"B{batch}_H{heads}_L{length}_W{width}", check,
                    decode={"k_store": BF16, "v_store": BF16},
                    repeat_check=True, seed=seed, refs=refs)


def _no_metrics(outs):
    """Rejection cases are judged by ``expect_error`` and never reach accuracy."""
    del outs
    return {}


def _reject(runtime, name, store_shape, row_shape, pos_shape,
            v_store_shape=None, pos_dtype=POS_DTYPE, seed=0):
    """Build a tiling-rejection case from explicit, possibly bad inputs."""
    v_shape = store_shape if v_store_shape is None else v_store_shape
    k_store = gen(store_shape, "normal", seed, BF16)
    v_store = gen(v_shape, "normal", seed + 1, BF16)
    k_row = gen(row_shape, "normal", seed + 2, BF16)
    v_row = gen(row_shape, "normal", seed + 3, BF16)
    positions = np.zeros(pos_shape, dtype=pos_dtype)
    t_k = runtime.tensor(k_store, ACL_FORMAT_ND, "k_store")
    t_v = runtime.tensor(v_store, ACL_FORMAT_ND, "v_store")
    t_kr = runtime.tensor(k_row, ACL_FORMAT_ND, "k_row")
    t_vr = runtime.tensor(v_row, ACL_FORMAT_ND, "v_row")
    t_pos = runtime.tensor(positions, ACL_FORMAT_ND, "positions")
    return BaseCase(f"{name}__" + "x".join(str(dim) for dim in store_shape), OP,
                    [t_k, t_v, t_kr, t_vr, t_pos], [],
                    "reject_" + "_".join(str(dim) for dim in store_shape),
                    _no_metrics, expect_error=True, seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_make``."""
    return [
        # ------------------------------------ A. deployment shapes
        {"name": "a01_qwen4_B1H2L4096W256_first", "batch": 1, "heads": 2,
         "length": 4096, "width": 256, "pos_mode": "first"},
        {"name": "a02_qwen4_B1H1L4632W256_mid", "batch": 1, "heads": 1,
         "length": 4632, "width": 256, "pos_mode": "mid"},
        {"name": "a03_qwen4_B2H2L2048W256_mixed", "batch": 2, "heads": 2,
         "length": 2048, "width": 256, "pos_mode": "mixed"},
        {"name": "a04_qwen4_B1H2L8192W256_last", "batch": 1, "heads": 2,
         "length": 8192, "width": 256, "pos_mode": "last"},
        {"name": "a05_long_ctx_B1H1L32768W256_mid", "batch": 1, "heads": 1,
         "length": 32768, "width": 256, "pos_mode": "mid"},

        # ------------------------------------------- B. boundaries
        {"name": "b01_W16_min", "batch": 1, "heads": 2, "length": 128,
         "width": 16, "pos_mode": "last"},
        {"name": "b02_single_slot_L1", "batch": 1, "heads": 1, "length": 1,
         "width": 16, "pos_mode": "first"},
        {"name": "b03_min_tile_L8", "batch": 1, "heads": 1, "length": 8,
         "width": 16, "pos_mode": "mid"},
        {"name": "b04_H16_multihead", "batch": 1, "heads": 16, "length": 64,
         "width": 64, "pos_mode": "mixed"},
        {"name": "b05_tiles64_core_rotation", "batch": 2, "heads": 32,
         "length": 32, "width": 32, "pos_mode": "ramp"},
        {"name": "b06_W512_wide_row", "batch": 1, "heads": 1, "length": 256,
         "width": 512, "pos_mode": "last"},
        {"name": "b07_B4_batch", "batch": 4, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "mixed"},

        # ---------------------------------- C. position semantics
        {"name": "c01_pos_first", "batch": 1, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "first"},
        {"name": "c02_pos_last", "batch": 1, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "last"},
        {"name": "c03_duplicate_slots", "batch": 2, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "duplicate"},
        {"name": "c04_invalid_mixed", "batch": 3, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "invalid_mixed"},
        {"name": "c05_all_invalid", "batch": 2, "heads": 2, "length": 64,
         "width": 32, "pos_mode": "all_invalid"},
        {"name": "c06_positions_scrambled", "batch": 4, "heads": 1, "length": 64,
         "width": 32, "pos_mode": "mixed"},

        # ------------------------------------------ D. data patterns
        {"name": "d01_normal", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid"},
        {"name": "d02_zeros", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "zeros", "v_store_pattern": "zeros",
         "k_row_pattern": "zeros", "v_row_pattern": "zeros"},
        {"name": "d03_tiny", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "tiny", "v_store_pattern": "tiny",
         "k_row_pattern": "tiny", "v_row_pattern": "tiny"},
        {"name": "d04_large", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "large", "v_store_pattern": "large",
         "k_row_pattern": "large", "v_row_pattern": "large"},
        {"name": "d05_huge", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "huge", "v_store_pattern": "huge",
         "k_row_pattern": "huge", "v_row_pattern": "huge"},
        {"name": "d06_mixed", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "mixed", "v_store_pattern": "mixed",
         "k_row_pattern": "mixed", "v_row_pattern": "mixed"},
        {"name": "d07_spike", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "spike", "v_store_pattern": "spike",
         "k_row_pattern": "spike", "v_row_pattern": "spike"},
        {"name": "d08_denorm", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "denorm", "v_store_pattern": "denorm",
         "k_row_pattern": "denorm", "v_row_pattern": "denorm"},
        {"name": "d09_negative", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "negative", "v_store_pattern": "negative",
         "k_row_pattern": "negative", "v_row_pattern": "negative"},
        {"name": "d10_alt", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid",
         "k_store_pattern": "alt", "v_store_pattern": "alt",
         "k_row_pattern": "alt", "v_row_pattern": "alt"},
        {"name": "d11_inf", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid", "k_row_pattern": "inf"},
        {"name": "d12_nan", "batch": 1, "heads": 2, "length": 64,
         "width": 64, "pos_mode": "mid", "v_row_pattern": "nan"},
    ]


def _rejects(runtime):
    """Tiling-rejection cases: illegal extents, ranks, dtypes and shapes."""
    return [
        _reject(runtime, "r01_w24_unaligned", (1, 1, 8, 24), (1, 1, 1, 24), (1, 1)),
        _reject(runtime, "r02_w8_below_min", (1, 1, 8, 8), (1, 1, 1, 8), (1, 1)),
        _reject(runtime, "r03_row_length_2", (1, 1, 8, 16), (1, 1, 2, 16), (1, 1)),
        _reject(runtime, "r04_positions_rank1", (1, 1, 8, 16), (1, 1, 1, 16), (1,)),
        _reject(runtime, "r05_positions_width2", (1, 1, 8, 16), (1, 1, 1, 16), (1, 2)),
        _reject(runtime, "r06_v_store_width_mismatch", (1, 1, 8, 16), (1, 1, 1, 16), (1, 1),
                v_store_shape=(1, 1, 8, 32)),
        _reject(runtime, "r07_positions_int32", (1, 1, 8, 16), (1, 1, 1, 16), (1, 1),
                pos_dtype=np.int32),
        _reject(runtime, "r08_empty_pool_L0", (1, 1, 0, 16), (1, 1, 1, 16), (1, 1)),
        # The kernel addresses both pools with a single L taken from k_store, so
        # a shorter v_store would be written out of bounds.
        _reject(runtime, "r09_v_store_length_mismatch", (1, 1, 8, 16), (1, 1, 1, 16), (1, 1),
                v_store_shape=(1, 1, 4, 16)),
        # W = 131072 -> 256 KiB row, larger than the ~192 KiB AIV UB.
        _reject(runtime, "r10_row_over_ub", (1, 1, 1, 131072), (1, 1, 1, 131072), (1, 1)),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_make(runtime, seed=800 + idx, **spec) for idx, spec in enumerate(_specs())]
    return built + _rejects(runtime)
