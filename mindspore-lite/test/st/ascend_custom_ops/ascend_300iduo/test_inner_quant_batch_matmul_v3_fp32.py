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
"""InnerQuantBatchMatmulV3Fp32 single-operator case matrix (Atlas 300I Duo).

W8A8 quantized batch matmul with the per-token dequantization epilogue and a
float32 output (x1 int8 NZ [M, K], x2 int8 NZ [N, K] with transpose_x2=1,
scale fp32 [N], pertoken_scale fp32 [M] required, optional int32 bias [N],
y fp32 NZ [M, N]):

    acc[m, n] = sum_k x1[m, k] * x2[n, k]          # int32 L0C accumulate
    acc      += bias[n]                            # only when offset is absent
    y[m, n]   = fp32(acc) * scale[n] * pertoken_scale[m]

The int32 accumulation is exact and the epilogue keeps both multiplies in
fp32 (no fp16 convergence cast), so the golden is bit-exact. Ports are
detected by their DECLARED format (not the storage shape), so the standard
[M, K] view registration drives the NZ kernel path correctly; only the origin
shapes feed m / n / k.

Contract highlights: k must be a multiple of 32 (int8 NZ C0); transpose_x2
must be 1, quant_dtype must be 0 (float32, matching y) and group_size 0; the
offset port takes part in binding only and drops bias on this per-token path.

Rejection cases cover the guards that surface at GetWorkspaceSize: the shape
contract in tiling (k a multiple of 32, x1/x2 k agreement, agreeing batch
dims), the op-def dtype/format contract (fp16 scale, ND x1, wrong
quant_dtype), the scale, pertoken and bias numel contracts, and uint32/uint64
bounds for shapes and derived tiling fields. Oversized-shape cases declare
metadata-only tensors and stop after the workspace query, so a missing guard
fails cleanly without launching a kernel on an oversized buffer. Attribute
values other than quant_dtype are fixed by the aclnn call and not varied here.
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_ND, BaseCase, nz2nd
from test_utils import salted_rng, smoke_metrics

OP = "InnerQuantBatchMatmulV3Fp32"

NRMSE_TOL = 1e-5
COSINE_TOL = 0.99999
INT8_FRACTAL_COLS = 32      # int8 NZ C0 (512B fractals)
FP32_FRACTAL_COLS = 16      # fp32 y NZ column strip written by the kernel

INT8_PATTERNS = ("uniform", "small", "extremes", "zeros", "sparse", "const")
SCALE_PATTERNS = ("uniform", "tiny", "large", "zeros")
FP32_ABNORMAL = ("inf", "nan")


def _int8_data(shape, pattern, rng):
    """int8 activations/weights: full-range, small-range, saturation, ..."""
    shape = tuple(shape)
    if pattern == "uniform":
        return rng.integers(-128, 128, shape, dtype=np.int8)
    if pattern == "small":
        return rng.integers(-16, 16, shape, dtype=np.int8)
    if pattern == "zeros":
        return np.zeros(shape, np.int8)
    if pattern == "extremes":
        flat = np.where(rng.random(shape) < 0.5, 127, -127)
        return flat.astype(np.int8)
    if pattern == "sparse":
        data = np.zeros(shape, np.int8)
        mask = rng.random(shape) < 0.02
        data[mask] = rng.choice([-127, 127], size=int(mask.sum())).astype(np.int8)
        return data
    if pattern == "const":
        return np.full(shape, 5, np.int8)
    raise ValueError(f"unknown int8 pattern {pattern}")


def _scale_data(shape, pattern, rng, use_abnormal=False):
    """scale / pertoken_scale weights: uniform, tiny, large, zeros or inf."""
    if use_abnormal:
        return np.where(rng.random(shape) < 0.5, np.inf, -np.inf).astype(np.float32)
    if pattern == "uniform":
        return rng.uniform(0.01, 0.1, shape).astype(np.float32)
    if pattern == "tiny":
        return rng.uniform(1e-4, 1e-3, shape).astype(np.float32)
    if pattern == "large":
        return rng.uniform(1.0, 10.0, shape).astype(np.float32)
    if pattern == "zeros":
        return np.zeros(shape, np.float32)
    raise ValueError(f"unknown scale pattern {pattern}")


def _golden(x1, x2, scale, pertoken, bias):
    """Exact int32 accumulation + the fixed two-multiply fp32 epilogue."""
    acc = x1.astype(np.int32) @ np.swapaxes(x2.astype(np.int32), -1, -2)
    if bias is not None:
        acc = acc + bias.astype(np.int32)
    y = acc.astype(np.float32) * scale[..., None, :] * pertoken[..., :, None]
    return y.astype(np.float32)


def _make(runtime, name, m_rows, n_out, kdim, batch=0, bias=False,
          offset=False, act_pattern="uniform", scale_pattern="uniform",
          abnormal=False, seed=0):
    """Build one case: NZ int8 inputs, exact golden, fp32 gates."""
    rng = salted_rng(seed)
    lead = (batch,) if batch else ()
    x1_shape = lead + (m_rows, kdim)
    x2_shape = lead + (n_out, kdim)
    x1 = _int8_data(x1_shape, act_pattern, rng)
    x2 = _int8_data(x2_shape, act_pattern, rng)
    scale = _scale_data((n_out,), scale_pattern, rng, use_abnormal=abnormal)
    pertoken = _scale_data((m_rows,), scale_pattern, rng, use_abnormal=abnormal)
    bias_data = rng.integers(-1000, 1000, (n_out,)).astype(np.int32) if bias else None

    t_x1 = runtime.tensor_nz(x1, INT8_FRACTAL_COLS, "x1")
    t_x2 = runtime.tensor_nz(x2, INT8_FRACTAL_COLS, "x2")
    t_scale = runtime.tensor(scale, ACL_FORMAT_ND, "scale")
    # The offset port binds but is ignored on the per-token path; when it is
    # present the bias is dropped by contract.
    t_offset = runtime.tensor(np.zeros(n_out, np.float32), ACL_FORMAT_ND, "offset") \
        if offset else None
    t_bias = runtime.tensor(bias_data, ACL_FORMAT_ND, "bias") \
        if bias_data is not None else None
    t_pertoken = runtime.tensor(pertoken, ACL_FORMAT_ND, "pertoken_scale")
    t_y = runtime.out_nz(lead + (m_rows, n_out), np.float32, FP32_FRACTAL_COLS, "y")

    ref = _golden(x1, x2, scale, pertoken,
                  None if offset else bias_data)

    def _decode(raw):
        shape = lead + (m_rows, n_out)
        blocks = batch if batch else 1
        flat = np.asarray(raw).reshape(blocks, -1)
        out = np.stack([nz2nd(flat[i], m_rows, n_out, FP32_FRACTAL_COLS, np.float32)
                        for i in range(blocks)])
        return out.reshape(shape)

    def check(outs):
        if abnormal:
            return smoke_metrics(outs)
        y = _decode(outs["y"])
        y64 = np.asarray(y, np.float64).ravel()
        r64 = np.asarray(ref, np.float64).ravel()
        fin = np.isfinite(y64) & np.isfinite(r64)
        mask_mismatch = int(np.count_nonzero(np.isfinite(y64) != np.isfinite(r64)))
        if fin.any():
            diff = y64[fin] - r64[fin]
            nrmse = float(np.sqrt(np.mean(diff * diff))
                          / (np.sqrt(np.mean(r64[fin] * r64[fin])) + 1e-12))
            norm_y = float(np.linalg.norm(y64[fin]))
            norm_r = float(np.linalg.norm(r64[fin]))
            cos = 1.0 if norm_y == 0.0 and norm_r == 0.0 else \
                float(y64[fin] @ r64[fin] / (norm_y * norm_r + 1e-12))
            max_abs = float(np.abs(diff).max())
        else:
            nrmse, cos, max_abs = 0.0, 1.0, 0.0
        return {
            "nonfinite_mismatch": (mask_mismatch, mask_mismatch == 0),
            "max_abs_err": (max_abs, True),
            "nrmse": (nrmse, nrmse <= NRMSE_TOL),
            "cosine": (cos, cos >= COSINE_TOL),
        }

    tag = (f"M{m_rows}xN{n_out}xK{kdim}"
           + (f"_B{batch}" if batch else "")
           + ("_bias" if bias and not offset else "")
           + ("_offset" if offset else "")
           + f"_{act_pattern}_{scale_pattern}")
    return BaseCase(f"{name}__{tag}", OP,
                    [t_x1, t_x2, t_scale, t_offset, t_bias, t_pertoken,
                     0, 0, 1, 0, t_y], [t_y], tag, check,
                    decode={"y": np.float32}, seed=seed, refs={"y": ref},
                    repeat_check=not abnormal)


def cases(runtime):
    """Matrix: shape grid, K multiples, bias/offset, batch, patterns, reject."""
    specs = []

    def add(name, m_rows, n_out, kdim, **kw):
        specs.append({"name": name, "m_rows": m_rows, "n_out": n_out,
                      "kdim": kdim, "seed": 8000 + len(specs), **kw})

    # A. Shape grid (M/N/K) with K a multiple of 32
    for (m_rows, n_out, kdim) in ((16, 64, 64), (32, 128, 128), (64, 64, 256),
                                  (128, 256, 256), (256, 512, 512),
                                  (7, 33, 32), (1, 16, 96), (512, 512, 1024)):
        add(f"grid_m{m_rows}_n{n_out}_k{kdim}", m_rows, n_out, kdim)
    # B. Large-K accumulation (int32 exactness across many base blocks,
    #    including the deployment K values); the full [1536, 12288, 4096]
    #    deployment shape is left out only because its int32 golden matmul is
    #    too slow for CI -- the swizzle override it exercises is a pure
    #    schedule change and does not alter numerics.
    add("large_k2048", 32, 64, 2048)
    add("large_k4096", 16, 32, 4096)
    add("deploy_k8192", 16, 64, 8192)
    add("deploy_k12288", 16, 64, 12288)
    # C. Bias path (offset absent -> bias applies)
    add("bias", 64, 128, 256, bias=True)
    add("bias_large_m", 256, 64, 512, bias=True)
    # D. Offset path (offset present -> bias dropped by contract)
    add("offset_only", 64, 128, 256, offset=True)
    add("offset_plus_bias_ignored", 64, 128, 256, bias=True, offset=True)
    # E. Batch folding (leading batch dims)
    add("batch2", 32, 64, 128, batch=2)
    add("batch3_bias", 16, 32, 64, batch=3, bias=True)
    # F. int8 data patterns
    for pat in INT8_PATTERNS:
        add(f"act_{pat}", 64, 128, 256, act_pattern=pat)
    # G. scale / pertoken patterns (tiny / large / zeros -> y zero contract)
    for pat in SCALE_PATTERNS:
        add(f"scale_{pat}", 64, 128, 256, scale_pattern=pat)
    # H. Abnormal scales (inf -> smoke only: no numeric contract)
    add("abnormal_scale", 64, 128, 256, abnormal=True)
    out = [_make(runtime, **spec) for spec in specs]
    # I. Contract rejections: k not a 32 multiple / mismatched between x1 and
    #    x2, disagreeing batch dims (tiling), fp16 scale dtype, ND x1 storage,
    #    quant_dtype != 0 (the def/tiling pin fp32 y).
    out.append(_rejected(runtime, "reject_k48", (64, 48), (128, 48),
                         seed=8100))
    out.append(_rejected(runtime, "reject_k_mismatch", (64, 256), (128, 288),
                         seed=8101))
    out.append(_rejected(runtime, "reject_batch_mismatch", (2, 32, 256),
                         (3, 128, 256), seed=8102))
    out.append(_rejected(runtime, "reject_scale_fp16", (64, 256), (128, 256),
                         scale_dtype=np.float16, seed=8103))
    out.append(_rejected(runtime, "reject_x1_nd", (64, 256), (128, 256),
                         x1_nz=False, seed=8104))
    out.append(_rejected(runtime, "reject_quant_dtype_fp16", (64, 256),
                         (128, 256), quant_dtype=1, seed=8105))
    # J. Guard failures restored by the bool-return fix and tiling overflow
    #    boundaries (metadata-only descriptors; no kernel launch).
    out.append(_rejected_meta(runtime, "reject_scale_numel", {
        "x1": (64, 256), "x2": (128, 256), "scale": (127,)}, seed=8106))
    out.append(_rejected_meta(runtime, "reject_pertoken_numel", {
        "x1": (64, 256), "x2": (128, 256), "pertoken": (63,)}, seed=8107))
    out.append(_rejected_meta(runtime, "reject_bias_numel", {
        "x1": (64, 256), "x2": (128, 256), "bias": (127,)}, seed=8108))
    out.append(_rejected_meta(runtime, "reject_batch_gt_u32", {
        "x1": (4294967296, 64, 256),
        "x2": (4294967296, 128, 256)}, seed=8109))
    out.append(_rejected_meta(runtime, "reject_batch_product_gt_u32", {
        "x1": (65536, 65536, 64, 256),
        "x2": (65536, 65536, 128, 256)}, seed=8110))
    out.append(_rejected_meta(runtime, "reject_m_gt_u32", {
        "x1": (4294967296, 256), "x2": (128, 256)}, seed=8111))
    out.append(_rejected_meta(runtime, "reject_k_gt_u32", {
        "x1": (16, 4294967296), "x2": (16, 4294967296)}, seed=8112))
    out.append(_rejected_meta(runtime, "reject_n_gt_u32", {
        "x1": (16, 32), "x2": (4294967296, 32)}, seed=8113))
    out.append(_rejected_meta(runtime, "reject_coreloop_gt_u32", {
        "x1": (2, 8388608, 32), "x2": (2, 8388608, 32)}, seed=8114))
    # The compact y descriptor keeps CANN's own size math in range; tiling must
    # reject the uint64 loop-product overflow before output shape matters.
    out.append(_rejected_meta(runtime, "reject_loop_product_overflow", {
        "x1": (65536, 4294967295, 32),
        "x2": (65536, 4294967295, 32),
        "y": (65536, 1, 1)}, seed=8115))
    return out


def _rejected_meta(runtime, name, shapes, seed=0):
    """A metadata-only contract violation: GetWorkspaceSize must refuse it.

    Shapes are declared to aclnn but backed by tiny buffers; the case stops at
    workspace query so a missing guard fails instead of launching a kernel on
    an oversized tensor. ``shapes`` may override x1, x2, m, n, scale,
    pertoken, bias and y; defaults follow the standard matmul contract.
    """
    x1_shape = tuple(shapes["x1"])
    x2_shape = tuple(shapes["x2"])
    m_rows = int(shapes.get("m", x1_shape[-2]))
    n_out = int(shapes.get("n", x2_shape[-2]))
    scale_shape = tuple(shapes.get("scale", (n_out,)))
    pertoken_shape = tuple(shapes.get("pertoken", (m_rows,)))
    y_shape = tuple(shapes.get("y", x1_shape[:-1] + (n_out,)))
    bias_shape = shapes.get("bias")
    t_x1 = runtime.tensor_meta(x1_shape, np.int8, ACL_FORMAT_FRACTAL_NZ, "x1",
                               INT8_FRACTAL_COLS)
    t_x2 = runtime.tensor_meta(x2_shape, np.int8, ACL_FORMAT_FRACTAL_NZ, "x2",
                               INT8_FRACTAL_COLS)
    t_scale = runtime.tensor_meta(scale_shape, np.float32, name="scale")
    t_bias = (runtime.tensor_meta(tuple(bias_shape), np.int32, name="bias")
              if bias_shape is not None else None)
    t_pertoken = runtime.tensor_meta(pertoken_shape, np.float32,
                                     name="pertoken_scale")
    t_y = runtime.tensor_meta(y_shape, np.float32, ACL_FORMAT_FRACTAL_NZ, "y",
                              FP32_FRACTAL_COLS)
    return BaseCase(name, OP,
                    [t_x1, t_x2, t_scale, None, t_bias, t_pertoken,
                     0, 0, 1, 0, t_y], [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def _rejected(runtime, name, x1_shape, x2_shape, scale_dtype=np.float32,
              x1_nz=True, quant_dtype=0, seed=0):
    """A contract violation: GetWorkspaceSize must refuse it.

    ``x2``'s K may differ from ``x1``'s (k mismatch); ``x1_nz`` registers x1
    ND instead of FRACTAL_NZ (the ports are NZ-only); ``scale_dtype`` may be
    fp16 (the op-def fixes fp32); ``quant_dtype`` may disagree with the fp32
    y descriptor (tiling cross-checks it).
    """
    rng = salted_rng(seed)
    x1 = rng.integers(-128, 128, x1_shape, dtype=np.int8)
    x2 = rng.integers(-128, 128, x2_shape, dtype=np.int8)
    m_rows = int(np.prod(x1_shape[:-1]))
    n_out = int(np.prod(x2_shape[:-1]))
    scale = rng.uniform(0.01, 0.1, n_out).astype(scale_dtype)
    pertoken = rng.uniform(0.01, 0.1, m_rows).astype(np.float32)
    t_x1 = (runtime.tensor_nz(x1, INT8_FRACTAL_COLS, "x1") if x1_nz
            else runtime.tensor(x1, ACL_FORMAT_ND, "x1"))
    t_x2 = runtime.tensor_nz(x2, INT8_FRACTAL_COLS, "x2")
    t_scale = runtime.tensor(scale, ACL_FORMAT_ND, "scale")
    t_pertoken = runtime.tensor(pertoken, ACL_FORMAT_ND, "pertoken_scale")
    t_y = runtime.out_nz(x1_shape[:-1] + (x2_shape[-2],), np.float32,
                         FP32_FRACTAL_COLS, "y")
    return BaseCase(name, OP,
                    [t_x1, t_x2, t_scale, None, None, t_pertoken,
                     quant_dtype, 0, 1, 0, t_y], [], "reject",
                    lambda unused_outs: {}, expect_error=True, seed=seed)
