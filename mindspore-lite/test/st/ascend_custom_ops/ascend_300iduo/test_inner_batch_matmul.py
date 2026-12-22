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
"""InnerBatchMatMul single-operator case matrix (Atlas 300I Duo Cube path).

Semantics: y = x1 @ x2 [+ bias], with x1/x2/bias in FRACTAL_NZ and y in ND.

``cases()`` is parameterised as a "shape x bias form x batch broadcast x
base_m/base_n x data pattern" matrix (69 cases), covering every supported form
of the operator and stressing the boundaries:

  A. Shape/alignment boundaries (14): minimal legal edges 16 (M=N=K=16),
     M=16 with wide/narrow N, 16/32/48 alignment, non-256-aligned
     (48/80/144/208/496), K tails (80/144/1552), K>1536 2x2 big tiles,
     M=1024 long rows, N=16 in 3D.
  B. Bias forms (11): none / row-broadcast [..,1,N] / full [..,M,N] x
     2D/3D/multi-batch-dims x batch-dim broadcast (bias batch=1 to 2).
  C. Batch broadcast (11): x1 or x2 batch=1, both-way broadcast, multi batch
     dims [2,3], rank-6 / rank-8 (6 batch dims, the supported upper bound),
     batch=4, and broadcast combined with bias.
  D. base_m/base_n tuning (9): 16/16, 32/128, 64/64, 128/256, non-power-of-2
     48/80, above-limit clamping (256/512), base_n only, tuning + bias.
  E. Data patterns (14): zeros / tiny / large / huge / constant / alt / mixed
     (row magnitudes spanning ~1e5) / negative / ones, including near-fp16
     saturation inputs (huge x tiny pairs whose products stay representable),
     the all-zero output path and the bias-only output path.
  F. Real-deployment projection shapes (10): large-M, long-K k/v
     projection forms taken from real inference deployments; a shape class
     that once exposed an accuracy regression, kept under permanent
     regression coverage; plus a grpSched = 2 remainder-block shape
     (mTiles % cpg != 0) so the tiles that do not fill a whole A phase stay
     covered, and the four exact Qwen-Image-2.1 DiT projections (TP=2/TP=4
     to_out and mlp_out, rank-3 batch=1, S=4128).

Inputs follow ``test_utils.gen``; **the golden and the device copy share one
and the same array** (generated once as fp16, then packed for the device and
accumulated in fp64), so a second RNG draw cannot pollute the comparison.

Accuracy contract: the Cube accumulates in fp32 and casts once
back to fp16; the golden accumulates in fp64 then casts to fp16. The NZ
packing actually copied to the device is additionally unpacked with nz2nd and
compared elementwise against the logical ND array (goldens are always
logical ND); it must be exactly 0 when packing is correct.
Tolerances follow the original implementation: without bias
max_abs_err <= 0.01 and L2 relative error < 3e-3; bias forms gate only the
relative error <= 1e-2 (the absolute bound is relaxed to 0.02 to absorb 1
fp16 ulp when |y| < 16).

Input amplitudes are chosen so |y| stays on the order of 10 or below (fp16
1 ulp <= 0.0078), so the absolute tolerance also holds for full-scale
inputs. Per-case device memory is capped at 512MB (asserted at construction)
so the exact deployment projections fit; the fp64 golden is accumulated in
row chunks for rank-3/batch-1 projection shapes to bound host memory.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND, BaseCase, nd2nz, nz2nd
from test_utils import gen

OP = "InnerBatchMatMul"

# FRACTAL_NZ fractal edge: fp16 packs the last two dims as 16x16, batch dims
# stay outermost.
FRACTAL = 16
# No-bias tolerances (user contract: max_abs_err <= 0.01 and relative
# error < 3e-3 against the fp16-cast result)
ABS_ERR_NO_BIAS = 0.01
REL_ERR_NO_BIAS = 3e-3
# Bias-form tolerances: the observed error vs the FP64 golden is ~2.9e-4
# relative; only the relative error is gated here
REL_ERR_BIAS = 1e-2
# Bias-form absolute bound: for |y| < 16 the fp16 1 ulp is 0.015625, so 0.02
# just absorbs the rounding
ABS_ERR_BIAS = 0.02
# Per-case device memory budget (rough upper bound: inputs + output + NZ
# packed copies).  The exact model mlp_out projections are ~135MB raw
# (4.1k x 6.1k @ 6.1k x 4.1k), so the cap is raised from the original 64MB.
MAX_DEVICE_BYTES = 512 * 1024 * 1024


def _nz_roundtrip_max_err(host, rows, cols, ref):
    """Unpack the NZ storage actually copied to the device back to ND and
    compare it elementwise against the logical array.

    ``host`` is the DevTensor host buffer (the nd2nz output, flattened per
    batch block); ``ref`` is the logical ND array [batch..., rows, cols].
    Returns the max absolute error, which must stay 0.0 when the packing is
    correct.
    """
    ref = np.asarray(ref)
    blocks = int(np.prod(ref.shape[:-2])) if ref.ndim > 2 else 1
    flat = np.asarray(host).reshape(blocks, -1)
    ref3 = ref.reshape(blocks, rows, cols)
    worst = 0.0
    for blk in range(blocks):
        back = nz2nd(flat[blk], rows, cols, FRACTAL, ref.dtype)
        diff = np.abs(back.astype(np.float32) - ref3[blk].astype(np.float32))
        if diff.size:
            worst = max(worst, float(diff.max()))
    return worst


def _row_bias_tensor(runtime, bias, name="bias"):
    """Register a row-broadcast bias [batch..., 1, N] as NZ.

    The logical row count is 1 while NZ storage must be 16-aligned in the row
    direction (16 rows per n_cols-fractal); the kernel reads only row 0 of each
    16x16 fractal (row 0 carries the bias). So zero-pad to 16 rows
    before packing, while registering the view shape as the original
    [batch..., 1, N] (tiling tells row broadcast apart by it).
    """
    bias = np.asarray(bias).astype(np.float16)
    n_cols = bias.shape[-1]
    padded = np.zeros(bias.shape[:-2] + (FRACTAL, n_cols), dtype=np.float16)
    padded[..., 0:1, :] = bias
    packed = nd2nz(padded, FRACTAL)
    storage = padded.shape[:-2] + (n_cols // FRACTAL, 1, 16, FRACTAL)
    bias_t = runtime.tensor(packed, ACL_FORMAT_FRACTAL_NZ, name,
                             view_shape=bias.shape, storage_shape=storage)
    # Packing self-check: unpack the 16 rows of every batch block; row 0 must
    # equal the logical bias.
    blocks = int(np.prod(bias.shape[:-2])) if bias.ndim > 2 else 1
    flat = np.ascontiguousarray(packed).reshape(blocks, -1)
    bias_flat = bias.reshape(blocks, 1, n_cols)
    err = 0.0
    for blk in range(blocks):
        back = nz2nd(flat[blk], FRACTAL, n_cols, FRACTAL, np.float16)
        err = max(err, float(np.abs(back[0:1].astype(np.float32) -
                                    bias_flat[blk].astype(np.float32)).max()))
    return bias_t, err


def _dims(shape):
    """[2,64,128] -> '2x64x128' (PERF lines are key=value: no spaces)."""
    return "x".join(str(int(d)) for d in shape)


def _matmul_fp64_chunked(x1, x2):
    """fp64 matmul followed by one cast to fp16, accumulated in row chunks.

    For rank-2/rank-3 x1 with rank-2 x2 (the model projection form), only one
    row block of the output is materialized in fp64 at a time, capping the
    host temporary at ~M_chunk x N x 8 bytes.  Other broadcast forms keep the
    full numpy matmul (their shapes are small under the case budget).
    """
    if x2.ndim == 2 and x1.ndim in (2, 3):
        lead = x1.shape[:-2]
        cols = x2.shape[1]
        x1_2d = x1.reshape(-1, x1.shape[-1])
        total_rows = x1_2d.shape[0]
        x2_64 = x2.astype(np.float64)
        out = np.empty((total_rows, cols), dtype=np.float16)
        chunk = 256
        for start in range(0, total_rows, chunk):
            end = min(total_rows, start + chunk)
            block = x1_2d[start:end].astype(np.float64) @ x2_64
            out[start:end] = block.astype(np.float16)
        return out.reshape(lead + (x1.shape[-2], cols))
    return np.matmul(x1.astype(np.float64), x2.astype(np.float64)).astype(np.float16)


def _build(runtime, name, x1_shape, x2_shape, bias_shape=None, base_m=0, base_n=0,
           x1_pattern="normal", x2_pattern="normal", amp1=0.4, amp2=0.4,
           bias_pattern="normal", amp_bias=0.4, seed=0):
    """Build one InnerBatchMatMul case.

    ``amp*`` is the scale passed to ``test_utils.gen``: under ``normal``
    sigma = 0.5*amp, i.e. the default 0.4 -> sigma=0.2 (same order as the old
    ``rng.standard_normal * 0.2``). The three tensors use different seeds but
    each array is generated exactly once -- the device copy and the golden
    are the same object.
    """
    x1_shape = tuple(int(d) for d in x1_shape)
    x2_shape = tuple(int(d) for d in x2_shape)

    if x1_shape[-1] != x2_shape[-2]:
        raise ValueError("K mismatch")
    for dim in (x1_shape[-2], x1_shape[-1], x2_shape[-1]):
        if dim % FRACTAL != 0:
            raise ValueError(f"dim {dim} not {FRACTAL}-aligned")
    if x1_shape[-2] < FRACTAL:
        raise ValueError("M must be >= 16")
    if len(x1_shape) > 8 or len(x2_shape) > 8:
        raise ValueError("rank > 8")

    x1 = gen(x1_shape, x1_pattern, seed, np.float16, amp1)
    x2 = gen(x2_shape, x2_pattern, seed + 1, np.float16, amp2)

    t_x1 = runtime.tensor_nz(x1, FRACTAL, "x1")
    t_x2 = runtime.tensor_nz(x2, FRACTAL, "x2")
    nz_err = max(_nz_roundtrip_max_err(t_x1.host, x1.shape[-2], x1.shape[-1], x1),
                 _nz_roundtrip_max_err(t_x2.host, x2.shape[-2], x2.shape[-1], x2))

    t_bias = None
    bias = None
    if bias_shape is not None:
        bias_shape = tuple(int(d) for d in bias_shape)
        if bias_shape[-1] != x2_shape[-1]:
            raise ValueError("bias last dim must equal N")
        if bias_shape[-2] not in (1, x1_shape[-2]):
            raise ValueError("bias must be [..,1,N] or [..,M,N]")
        bias = gen(bias_shape, bias_pattern, seed + 2, np.float16, amp_bias)
        if bias_shape[-2] == 1:
            t_bias, b_err = _row_bias_tensor(runtime, bias, "bias")
        else:
            t_bias = runtime.tensor_nz(bias, FRACTAL, "bias")
            b_err = _nz_roundtrip_max_err(t_bias.host, bias.shape[-2],
                                          bias.shape[-1], bias)
        nz_err = max(nz_err, b_err)

    # Golden: fp64 accumulation (the Cube accumulates in fp32), one final
    # cast back to fp16; batch dims expand via numpy right-aligned broadcast
    # rules, so the output shape is the broadcast shape.
    if bias is None:
        y_ref = _matmul_fp64_chunked(x1, x2)
    else:
        y_ref = np.matmul(x1.astype(np.float64), x2.astype(np.float64))
        y_ref = (y_ref + bias.astype(np.float64)).astype(np.float16)

    # Device memory budget (one copy each of input/output + rough NZ copies)
    elems = int(np.prod(x1_shape)) + int(np.prod(x2_shape)) + int(np.prod(y_ref.shape))
    if bias_shape is not None:
        elems += int(np.prod(bias_shape))
    if elems * 2 * 3 > MAX_DEVICE_BYTES:
        raise ValueError("case exceeds 512MB device budget")

    t_y = runtime.out(y_ref.shape, np.float16, ACL_FORMAT_ND, "y")
    # aclnn positional args: x1, x2, biasOptional, adjX1, adjX2, baseM,
    # baseN, out
    args = [t_x1, t_x2, t_bias, 0, 0, int(base_m), int(base_n), t_y]

    abs_tol = ABS_ERR_NO_BIAS if bias is None else ABS_ERR_BIAS
    rel_tol = REL_ERR_NO_BIAS if bias is None else REL_ERR_BIAS

    def check(outs):
        y = outs["y"].astype(np.float32).reshape(y_ref.shape)
        ref = y_ref.astype(np.float32)
        abs_err = float(np.max(np.abs(y - ref)))
        denom = float(np.linalg.norm(ref.ravel()))
        rel_err = float(np.linalg.norm((y - ref).ravel()) / max(denom, 1e-12))
        return {
            "y_max_abs_err": (abs_err, abs_err <= abs_tol),
            "y_rel_l2_err": (rel_err, rel_err <= rel_tol),
            "nz_pack_max_abs_err": (nz_err, nz_err <= 0.0),
        }

    # BaseCase.name also carries shape/pattern/options for --case-filter and log
    # grepping (must not contain spaces).
    tag = f"{_dims(x1_shape)}__{_dims(x2_shape)}"
    if bias_shape is not None:
        tag += f"__b{_dims(bias_shape)}"
    if base_m or base_n:
        tag += f"__bm{base_m}bn{base_n}"
    if (x1_pattern, x2_pattern) != ("normal", "normal"):
        tag += f"__{x1_pattern}_{x2_pattern}"

    shape = f"x1{_dims(x1_shape)}@x2{_dims(x2_shape)}"
    if bias_shape is not None:
        shape += f"+b{_dims(bias_shape)}"
    if base_m or base_n:
        shape += f",baseM={base_m},baseN={base_n}"

    return BaseCase(f"{name}__{tag}", OP, args, [t_y], shape, check,
                decode={"y": np.float16}, seed=seed, refs={"y": y_ref})


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_build``."""
    return [
        # -------------------------------------------- A. shape/alignment
        # Minimal legal edges: M=N=K=16 (smallest values with M>=16 and
        # 16-alignment everywhere)
        {"name": "a01_min_all16", "x1": (16, 16), "x2": (16, 16)},
        # M=16, N=16, K=256: tiny M (smallM path) + very narrow N
        {"name": "a02_min_m16_n16", "x1": (16, 256), "x2": (256, 16)},
        # 16-alignment boundaries: 32 / 48 (not a power of two)
        {"name": "a03_aligned32", "x1": (32, 32), "x2": (32, 32)},
        {"name": "a04_aligned48", "x1": (48, 48), "x2": (48, 48)},
        # M/N/K 16-aligned but not 256-aligned
        {"name": "a05_non256_a", "x1": (48, 144), "x2": (144, 80)},
        {"name": "a06_non256_b", "x1": (80, 208), "x2": (208, 48)},
        {"name": "a07_non256_c", "x1": (144, 80), "x2": (80, 496)},
        # K tails: 1552 (big-K branch above 1536), 80 (chunk below 128)
        {"name": "a08_k_tail1552", "x1": (64, 1552), "x2": (1552, 128), "amp1": 0.3, "amp2": 0.3},
        {"name": "a09_k_tail80", "x1": (64, 80), "x2": (80, 64)},
        # K>1536 with M/N>=256: triggers the 2x2 super tile (tileMul=2)
        {"name": "a10_large_k2x2", "x1": (1024, 2048), "x2": (2048, 1024), "amp1": 0.2, "amp2": 0.2},
        # Long rows M=1024 / narrow N=64 and M=16 / wide N=1024
        {"name": "a11_m1024_n64", "x1": (1024, 256), "x2": (256, 64)},
        {"name": "a12_m16_n1024", "x1": (16, 256), "x2": (256, 1024)},
        # Basic 3D form and minimal N in 3D
        {"name": "a13_base_3d", "x1": (2, 64, 256), "x2": (2, 256, 128)},
        {"name": "a14_3d_n16", "x1": (2, 128, 64), "x2": (2, 64, 16)},

        # ------------------------------------------------------- B. bias
        {"name": "b01_row_bias_3d", "x1": (2, 64, 256), "x2": (2, 256, 128), "bias_shape": (2, 1, 128)},
        {"name": "b02_full_bias_3d", "x1": (2, 64, 256), "x2": (2, 256, 128), "bias_shape": (2, 64, 128)},
        {"name": "b03_row_bias_2d", "x1": (64, 256), "x2": (256, 128), "bias_shape": (1, 128)},
        {"name": "b04_full_bias_2d", "x1": (64, 256), "x2": (256, 128), "bias_shape": (64, 128)},
        # [1,1,N] row broadcast
        {"name": "b05_row_bias_1x1", "x1": (1, 64, 256), "x2": (1, 256, 128), "bias_shape": (1, 1, 128)},
        # Multi-batch-dim bias (bias shares the two output batch dims)
        {"name": "b06_row_bias_multibatch", "x1": (2, 3, 64, 256), "x2": (2, 3, 256, 128),
         "bias_shape": (2, 3, 1, 128)},
        # Bias batch-dim broadcast (bias batch=1 -> output batch=2)
        {"name": "b07_full_bias_bcast", "x1": (2, 64, 256), "x2": (2, 256, 128), "bias_shape": (1, 64, 128)},
        # Row broadcast / full bias under very narrow M=16 rows
        {"name": "b08_row_bias_m16", "x1": (16, 256), "x2": (256, 128), "bias_shape": (1, 128)},
        {"name": "b09_full_bias_m16", "x1": (16, 256), "x2": (256, 128), "bias_shape": (16, 128)},
        # Row broadcast with very wide N=1024
        {"name": "b10_row_bias_n1024", "x1": (2, 32, 128), "x2": (2, 128, 1024), "bias_shape": (2, 1, 1024),
         "amp1": 0.4, "amp2": 0.3},
        # Non-256-aligned shape + full bias
        {"name": "b11_full_bias_non256", "x1": (48, 144), "x2": (144, 80), "bias_shape": (48, 80)},

        # --------------------------------------------- C. batch broadcast
        {"name": "c01_bcast_x1_b1", "x1": (1, 64, 256), "x2": (2, 256, 128)},
        {"name": "c02_bcast_x2_b1", "x1": (2, 64, 256), "x2": (1, 256, 128)},
        {"name": "c03_bcast_both_b1", "x1": (1, 64, 256), "x2": (1, 256, 128)},
        # Multi-batch-dim right-aligned broadcast [2,3] vs [1,3]
        {"name": "c04_multi_bcast", "x1": (2, 3, 64, 256), "x2": (1, 3, 256, 128)},
        {"name": "c05_multi_bcast2", "x1": (2, 1, 64, 256), "x2": (1, 3, 256, 128)},
        {"name": "c06_batch4", "x1": (4, 32, 64), "x2": (4, 64, 32)},
        # rank-6 inputs (4 batch dims) + both-way broadcast
        {"name": "c07_rank6_bcast", "x1": (2, 1, 2, 1, 16, 32), "x2": (1, 2, 1, 2, 32, 16)},
        # rank-8 inputs (6 batch dims, the supported upper bound)
        {"name": "c08_rank8_bcast", "x1": (2, 2, 1, 2, 1, 2, 16, 32), "x2": (1, 2, 2, 1, 2, 1, 32, 16)},
        # Broadcast combined with bias
        {"name": "c09_multibcast_row_bias", "x1": (2, 3, 64, 256), "x2": (1, 3, 256, 128),
         "bias_shape": (2, 3, 1, 128)},
        {"name": "c10_bcast_x2_row_bias", "x1": (2, 64, 256), "x2": (1, 256, 128), "bias_shape": (2, 1, 128)},
        {"name": "c11_bcast_x1_full_bias", "x1": (1, 64, 256), "x2": (2, 256, 128), "bias_shape": (2, 64, 128)},

        # -------------------------------------- D. base_m / base_n tuning
        {"name": "d01_base32x128", "x1": (128, 256), "x2": (256, 512), "base_m": 32, "base_n": 128},
        {"name": "d02_base16x16", "x1": (64, 64), "x2": (64, 64), "base_m": 16, "base_n": 16},
        {"name": "d03_base128x256", "x1": (256, 256), "x2": (256, 256), "base_m": 128, "base_n": 256},
        {"name": "d04_base64x64", "x1": (128, 256), "x2": (256, 128), "base_m": 64, "base_n": 64},
        # Non-power-of-two base tiles that are still multiples of 16
        {"name": "d05_base48x80", "x1": (96, 144), "x2": (144, 160), "base_m": 48, "base_n": 80},
        # Above-limit clamping: base_m cap 128, base_n cap 256
        {"name": "d06_base_clamp_m256", "x1": (256, 512), "x2": (512, 256), "base_m": 256, "base_n": 0},
        {"name": "d07_base_clamp_n512", "x1": (256, 512), "x2": (512, 256), "base_m": 0, "base_n": 512},
        # base_n only / tuning combined with bias
        {"name": "d08_base_m0_n64", "x1": (128, 256), "x2": (256, 128), "base_m": 0, "base_n": 64},
        {"name": "d09_base32x128_bias", "x1": (128, 256), "x2": (256, 512), "base_m": 32, "base_n": 128,
         "bias_shape": (128, 512)},

        # ------------------------------------------------- E. data patterns
        # All-zero: every accumulation term is 0, hits the absmax==0 / empty
        # accumulation path
        {"name": "e01_pat_x1_zeros", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "zeros"},
        {"name": "e02_pat_both_zeros", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "zeros",
         "x2_pattern": "zeros"},
        # Cross-magnitude product: tiny(1e-5) x large(1e2), product ~1e-3
        {"name": "e03_pat_tiny_x_large", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "tiny", "amp1": 10.0,
         "x2_pattern": "large", "amp2": 1.0},
        # Near-fp16-saturation inputs: huge(sigma=1e4) x tiny(1e-6), product
        # ~1e-2, output stays in the safe range
        {"name": "e04_pat_huge_x_tiny", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "huge", "amp1": 1.0,
         "x2_pattern": "tiny", "amp2": 1.0},
        # Reversed pairing (huge on the right matrix)
        {"name": "e05_pat_tiny_x_huge", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "tiny", "amp1": 1.0,
         "x2_pattern": "huge", "amp2": 1.0},
        # large(sigma=100) x small(1e-3)
        {"name": "e06_pat_large_x_small", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "large", "amp1": 1.0,
         "x2_pattern": "small", "amp2": 1.0},
        # Constant inputs: zero variance along the reduce axis, y = K*a*b
        {"name": "e07_pat_constant", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "constant", "amp1": 0.2,
         "x2_pattern": "constant", "amp2": 0.2},
        # Alternating signs: sums along the K axis cancel each other
        {"name": "e08_pat_alt", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "alt", "amp1": 1.0,
         "x2_pattern": "normal", "amp2": 0.2},
        # Row magnitudes spanning ~1e5 (5e-7 .. 5e-2): accumulation with
        # strongly differing per-row magnitudes
        {"name": "e09_pat_mixed_rows", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "mixed", "amp1": 5e-4,
         "x2_pattern": "normal", "amp2": 0.4},
        # One-sided negative
        {"name": "e10_pat_negative", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "negative", "amp1": 0.4,
         "x2_pattern": "normal", "amp2": 0.4},
        # All-ones left matrix: each row of y equals a column sum of x2
        {"name": "e11_pat_ones", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "ones", "amp1": 1.0,
         "x2_pattern": "normal", "amp2": 0.1},
        # Bias-only output: with x1 all zeros, y must equal bias exactly
        {"name": "e12_pat_zero_full_bias", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "zeros",
         "bias_shape": (64, 128)},
        # Mixed row magnitudes + row-broadcast bias
        {"name": "e13_pat_mixed_row_bias", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "mixed", "amp1": 5e-4,
         "bias_shape": (1, 128)},
        # Near-saturation product + full bias
        {"name": "e14_pat_huge_tiny_bias", "x1": (64, 256), "x2": (256, 128), "x1_pattern": "huge", "amp1": 1.0,
         "x2_pattern": "tiny", "amp2": 1.0, "bias_shape": (64, 128)},

        # ---------------- F. real-deployment projection shapes
        # (regression blind spot)
        # k/v projection with N=512, K=2560 and M>=256: a 2x2 super tile
        # with no N tail. A large-M long-K class that once exposed an
        # accuracy regression; must stay under permanent regression.
        {"name": "f01_tp_kv_m1024", "x1": (1024, 2560), "x2": (2560, 512), "amp1": 0.25, "amp2": 0.25},
        # M=4096 would exceed the 64MB per-case device budget, so M=2048
        # (still 2x2 + 8 super tiles) covers it.
        {"name": "f02_tp_kv_m2048", "x1": (2048, 2560), "x2": (2560, 512), "amp1": 0.25, "amp2": 0.25},
        # k/v projection with N=1024, K=2560
        {"name": "f03_1p_kv_m1024", "x1": (1024, 2560), "x2": (2560, 1024), "amp1": 0.25, "amp2": 0.15},
        # rank-3 batch=1: the rank a graph-exported Custom node actually
        # uses (dynamic M)
        {"name": "f04_rank3_batch1", "x1": (1, 512, 2560), "x2": (2560, 1024), "amp1": 0.25, "amp2": 0.15},
        # Balanced form: exactly one super tile per core under 2x2
        {"name": "f05_2x2_one_tile_per_core", "x1": (512, 2048), "x2": (2048, 512), "amp1": 0.25, "amp2": 0.25},
        # grpSched = 2 with a non-zero remainder block (mTiles % cpg != 0): the A tiles left over
        # after the whole phases are flattened over ni and dealt out evenly, so every core still
        # ends with the same tile count and no tile is dropped. Expected tiling on an 8-AIC device:
        # 2x2 super tiles, mTiles=10, nTiles=4, usedCoreNum=8, coreGroups=1, cpg=8, rem=2 ->
        # 5 steps per core covering 40 = mTiles*nTiles tiles. A skipped or duplicated tile shows up
        # directly in the accuracy check (its output rows stay at the fresh-buffer value).
        {"name": "f06_grp2_remainder", "x1": (2560, 1552), "x2": (1552, 1024), "amp1": 0.2, "amp2": 0.2},
        # Exact Qwen-Image-2.1 DiT projections (rank-3 batch=1, S=4128):
        # TP=2/TP=4 attention to_out and FFN mlp_out. Input amplitudes keep
        # |y| O(1) for the long-K mlp_out projections.
        {"name": "f07_model_tp2_to_out", "x1": (1, 4128, 2048), "x2": (2048, 4096),
         "amp1": 0.2, "amp2": 0.1},
        {"name": "f08_model_tp4_to_out", "x1": (1, 4128, 1024), "x2": (1024, 4096),
         "amp1": 0.2, "amp2": 0.1},
        {"name": "f09_model_tp2_mlp_out", "x1": (1, 4128, 6144), "x2": (6144, 4096),
         "amp1": 0.2, "amp2": 0.1},
        {"name": "f10_model_tp4_mlp_out", "x1": (1, 4128, 3072), "x2": (3072, 4096),
         "amp1": 0.2, "amp2": 0.1},
    ]


def cases(runtime):
    """Scenario list (one BaseCase per entry).

    ``_specs()`` uses ``x1`` / ``x2`` as shape keys while ``_build``'s
    parameter names are ``x1_shape`` / ``x2_shape``; rename here before
    expanding.
    """
    out = []
    for i, spec in enumerate(_specs()):
        kw = dict(spec)
        kw["x1_shape"] = kw.pop("x1")
        kw["x2_shape"] = kw.pop("x2")
        out.append(_build(runtime, seed=200 + i, **kw))
    return out
