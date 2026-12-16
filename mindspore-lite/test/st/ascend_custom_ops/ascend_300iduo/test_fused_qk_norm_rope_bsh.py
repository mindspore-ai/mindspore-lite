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
"""FusedQKNormRopeBSH single-operator case matrix (Atlas 300I Duo).

Semantics (all ports ND fp16): q [M..., Hq*D], k [M..., Hkv*D],
gamma_q/gamma_k [D], cos/sin [M..., D/2], epsilon attr. Per head h of q/k:

    rms = 1 / sqrt(mean_d(x^2) + epsilon)          # fp32 statistics
    u   = x * rms * gamma[d]                        # fp32, single rounding
    out[0:D/2]  = u[0:D/2] * cos - u[D/2:] * sin    # NeoX rotate-half
    out[D/2:]   = u[D/2:] * cos + u[0:D/2] * sin

The golden evaluates the whole chain in fp64 on the exact fp16 inputs and
gates with nrmse <= 1e-3 / cosine >= 0.9999 (output is fp16, ~5e-4
quantisation); max_abs_err is reported only.

Coverage follows the operator's supported range: D in {32, 64, 128}
(power of two), arbitrary Hq/Hkv (GQA, MHA, 16-head groups with non-16
multiples), arbitrary leading dims, ragged row tails, epsilon variants,
both synthetic and realistic rotary tables, the full data-pattern set and
the documented rejections (D non-power-of-two / out of range, gamma length
mismatch, shape products and layout spans that overflow uint32 tiling fields,
and layouts that exceed the UB budget).
"""
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, gen, salted_rng, smoke_metrics

OP = "FusedQKNormRopeBSH"

NRMSE_TOL = 1e-3
COSINE_TOL = 0.9999
DEFAULT_EPS = 1e-6
HEAD_DIMS = (32, 64, 128)


def _rope_tables(rows, head_dim, kind, rng):
    """cos/sin [rows, D/2] tables: synthetic or realistic NeoX angles."""
    half = head_dim // 2
    if kind == "unitary":
        theta = 10000.0 ** (-np.arange(half, dtype=np.float32) * 2.0 / head_dim)
        angles = np.arange(rows, dtype=np.float32)[:, None] * theta[None, :]
        return np.cos(angles).astype(np.float16), np.sin(angles).astype(np.float16)
    if kind == "zeros":
        return np.zeros((rows, half), np.float16), np.zeros((rows, half), np.float16)
    # "random": independent cos/sin covering the whole [-1, 1] square
    return (rng.uniform(-1.0, 1.0, (rows, half)).astype(np.float16),
            rng.uniform(-1.0, 1.0, (rows, half)).astype(np.float16))


def _reference(x, gamma, cos, sin, epsilon):
    """fp64 golden on the exact fp16 values sent to the device.

    ``head_dim`` is gamma's length and ``heads`` follows from x's tail
    (H * D), both derived here so the helper stays within the five-argument
    guideline.
    """
    head_dim = np.shape(gamma)[0]
    heads = np.shape(x)[-1] // head_dim
    x64 = np.asarray(x, dtype=np.float64).reshape(-1, heads, head_dim)
    g64 = np.asarray(gamma, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True)
                        + np.float64(epsilon))
    u = x64 * inv * g64[None, None, :]
    half = head_dim // 2
    u1, u2 = u[..., :half], u[..., half:]
    c64 = np.asarray(cos, dtype=np.float64)[:, None, :]
    s64 = np.asarray(sin, dtype=np.float64)[:, None, :]
    y = np.concatenate([u1 * c64 - u2 * s64, u2 * c64 + u1 * s64], axis=-1)
    return y.reshape(np.shape(x))


def _make(runtime, name, m_rows, hq, hkv, head_dim, pattern="normal",
          rope="random", epsilon=DEFAULT_EPS, seed=0):
    """Build one case: ND tensors, fp64 golden, nrmse / cosine gates."""
    rng = salted_rng(seed)
    q = gen((m_rows, hq * head_dim), pattern, seed)
    k = gen((m_rows, hkv * head_dim), pattern, seed + 1)
    gamma_q = rng.uniform(0.5, 1.5, head_dim).astype(np.float16)
    gamma_k = rng.uniform(0.5, 1.5, head_dim).astype(np.float16)
    cos, sin = _rope_tables(m_rows, head_dim, rope, rng)

    t_q = runtime.tensor(q, ACL_FORMAT_ND, "q")
    t_k = runtime.tensor(k, ACL_FORMAT_ND, "k")
    t_gq = runtime.tensor(gamma_q, ACL_FORMAT_ND, "gammaQ")
    t_gk = runtime.tensor(gamma_k, ACL_FORMAT_ND, "gammaK")
    t_cos = runtime.tensor(cos, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor(sin, ACL_FORMAT_ND, "sin")
    t_qo = runtime.out((m_rows, hq * head_dim), np.float16, ACL_FORMAT_ND, "qOut")
    t_ko = runtime.out((m_rows, hkv * head_dim), np.float16, ACL_FORMAT_ND, "kOut")

    ref_q = _reference(q, gamma_q, cos, sin, epsilon)
    ref_k = _reference(k, gamma_k, cos, sin, epsilon)

    def _gate(actual, ref):
        a64 = np.asarray(actual, dtype=np.float64).ravel()
        r64 = np.asarray(ref, dtype=np.float64).ravel()
        diff = a64 - r64
        nrmse = float(np.sqrt(np.mean(diff * diff))
                      / (np.sqrt(np.mean(r64 * r64)) + 1e-12))
        norm_a = float(np.linalg.norm(a64))
        norm_r = float(np.linalg.norm(r64))
        cos_sim = 1.0 if norm_a == 0.0 and norm_r == 0.0 else \
            float(a64 @ r64 / (norm_a * norm_r + 1e-12))
        return nrmse, cos_sim, float(np.abs(diff).max())

    def check(outs):
        if pattern in ABNORMAL:
            return smoke_metrics(outs)
        nrmse_q, cos_q, max_q = _gate(outs["qOut"], ref_q)
        nrmse_k, cos_k, max_k = _gate(outs["kOut"], ref_k)
        return {
            "q_max_abs_err": (max_q, True),
            "q_nrmse": (nrmse_q, nrmse_q <= NRMSE_TOL),
            "q_cosine": (cos_q, cos_q >= COSINE_TOL),
            "k_max_abs_err": (max_k, True),
            "k_nrmse": (nrmse_k, nrmse_k <= NRMSE_TOL),
            "k_cosine": (cos_k, cos_k >= COSINE_TOL),
        }

    tag = f"M{m_rows}_H{hq}_{hkv}_D{head_dim}_{pattern}_{rope}_eps{epsilon:g}"
    return BaseCase(f"{name}__{tag}", OP,
                    [t_q, t_k, t_gq, t_gk, t_cos, t_sin, float(epsilon),
                     t_qo, t_ko], [t_qo, t_ko], tag, check,
                    decode={"qOut": np.float16, "kOut": np.float16}, seed=seed,
                    refs={"qOut": ref_q, "kOut": ref_k},
                    repeat_check=pattern not in ABNORMAL)


def cases(runtime):
    """Matrix: deploy shapes, D/H sweeps, rows, rope kinds, eps, patterns."""
    specs = []

    def add(name, m_rows, hq, hkv, head_dim, pattern="normal", rope="random",
            epsilon=DEFAULT_EPS):
        specs.append({"name": name, "m_rows": m_rows, "hq": hq, "hkv": hkv,
                      "head_dim": head_dim, "pattern": pattern, "rope": rope,
                      "epsilon": epsilon, "seed": 7000 + len(specs)})

    # A. Deployment-style shapes (long rows, 16-head groups, GQA kv)
    add("deploy_q16_kv2_d128", 4608, 16, 2, 128, rope="unitary")
    add("deploy_q32_kv8_d128", 512, 32, 8, 128, rope="unitary")
    add("deploy_q16_kv4_d128", 4160, 16, 4, 128, rope="unitary")
    # B. D sweep x head relations (MHA / GQA / MQA)
    for head_dim in HEAD_DIMS:
        add(f"d{head_dim}_mha", 128, 4, 4, head_dim)
        add(f"d{head_dim}_gqa", 128, 8, 2, head_dim)
        add(f"d{head_dim}_mqa", 128, 4, 1, head_dim)
    # C. Head-count edges: single head, 16-head group boundary, non-16
    #    multiples (tail groups are dummy-free by contract)
    add("h1_d128", 64, 1, 1, 128)
    add("h16_d64", 64, 16, 16, 64)
    add("h20_kv5_d64", 64, 20, 5, 64)
    add("h17_kv3_d32", 64, 17, 3, 32)
    # Four groups at D=128 leave only the R=1 row block inside the UB budget;
    # five groups (the rejection case below) exceed it.
    add("groups4_ub_edge_d128", 1, 48, 1, 128)
    # D. Row tails and size edges (row-block boundaries)
    for rows in (1, 15, 16, 17, 63, 64, 129, 130):
        add(f"rows{rows}", rows, 2, 2, 64)
    # E. Rotary table kinds
    for rope in ("unitary", "zeros", "random"):
        add(f"rope_{rope}", 64, 2, 2, 64, rope=rope)
    # F. Epsilon variants
    for eps in (DEFAULT_EPS, 1e-3, 0.0):
        add(f"eps{eps:g}", 64, 2, 2, 64, epsilon=eps)
    # G. Data patterns on a nominal shape
    for pat in ("zeros", "tiny", "small", "large", "huge", "constant", "alt",
                "mixed", "negative", "ones"):
        add(f"pat_{pat}", 128, 2, 2, 64, pattern=pat)
    # H. Extreme / abnormal inputs (inf/nan -> smoke only)
    for pat in ("fp16_max", "denorm", "neg_zero", "spike", "row_zero",
                "inf", "nan"):
        add(f"ext_{pat}", 64, 2, 2, 64, pattern=pat)
    out = [_make(runtime, **spec) for spec in specs]
    # I. Documented rejections: D non-power-of-two / below 32 / above 128,
    #    and a gamma length mismatch between q and k.
    out.append(_rejected(runtime, "reject_d96", head_dim=96, seed=7900))
    out.append(_rejected(runtime, "reject_d16", head_dim=16, seed=7901))
    out.append(_rejected(runtime, "reject_d256", head_dim=256, seed=7902))
    out.append(_rejected(runtime, "reject_gamma_mismatch", head_dim=64,
                         gamma_k_len=32, seed=7903))
    out.append(_rejected(runtime, "reject_q_tail_nondiv", head_dim=64,
                         q_tail=96, seed=7904))
    out.append(_rejected(runtime, "reject_cos_numel", head_dim=64,
                         cos_half=16, seed=7905))
    # J. Overflow and resource-limit rejections at tiling boundaries.
    out.append(_rejected_meta(runtime, "reject_gamma_dim_narrowing", {
        "gamma_q": (4294967360,), "gamma_k": (4294967360,)}, seed=7906))
    out.append(_rejected_meta(runtime, "reject_q_last_dim_gt_u32", {
        "q": (1, 4294967424)}, seed=7907))
    out.append(_rejected_meta(runtime, "reject_m_product_gt_u32", {
        "q": (65536, 65536, 128)}, seed=7908))
    out.append(_rejected_meta(runtime, "reject_q_span_gt_u32", {
        "q": (1, 4294967168)}, seed=7909))
    out.append(_rejected_meta(runtime, "reject_kv_span_gt_u32", {
        "k": (1, 4294967168)}, seed=7910))
    out.append(_rejected_meta(runtime, "reject_groups_ub_budget", {
        "q": (1, 49 * 128), "rows": 1}, seed=7911))
    out.append(_rejected_meta(runtime, "reject_negative_m", {
        "q": (-1, 128)}, seed=7912))
    return out


def _rejected_meta(runtime, name, shapes, seed=0):
    """A metadata-only contract violation: GetWorkspaceSize must refuse it.

    Shapes are declared to aclnn but backed by tiny buffers; the case stops at
    workspace query so a missing overflow guard fails instead of launching a
    kernel on an oversized tensor. ``shapes`` may override q, k, gamma_q,
    gamma_k, cos, sin, head_dim and rows; the defaults form a minimal shape.
    """
    head_dim = int(shapes.get("head_dim", 128))
    rows = int(shapes.get("rows", 1))
    q_shape = tuple(shapes.get("q", (rows, head_dim)))
    k_shape = tuple(shapes.get("k", (rows, head_dim)))
    gamma_q_shape = tuple(shapes.get("gamma_q", (head_dim,)))
    gamma_k_shape = tuple(shapes.get("gamma_k", (head_dim,)))
    cos_shape = tuple(shapes.get("cos", (rows, head_dim // 2)))
    sin_shape = tuple(shapes.get("sin", cos_shape))
    t_q = runtime.tensor_meta(q_shape, np.float16, name="q")
    t_k = runtime.tensor_meta(k_shape, np.float16, name="k")
    t_gq = runtime.tensor_meta(gamma_q_shape, np.float16, name="gammaQ")
    t_gk = runtime.tensor_meta(gamma_k_shape, np.float16, name="gammaK")
    t_cos = runtime.tensor_meta(cos_shape, np.float16, name="cos")
    t_sin = runtime.tensor_meta(sin_shape, np.float16, name="sin")
    t_qo = runtime.tensor_meta(q_shape, np.float16, name="qOut")
    t_ko = runtime.tensor_meta(k_shape, np.float16, name="kOut")
    return BaseCase(name, OP,
                    [t_q, t_k, t_gq, t_gk, t_cos, t_sin, float(DEFAULT_EPS),
                     t_qo, t_ko], [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def _rejected(runtime, name, head_dim, gamma_k_len=None, q_tail=None,
              cos_half=None, seed=0):
    """A contract violation: tiling must refuse it loudly.

    ``gamma_k_len`` mismatches q's D; ``q_tail`` breaks the H*D divisibility;
    ``cos_half`` gives cos/sin a wrong rotary-table length.
    """
    rows, hq, hkv = 32, 2, 2
    q = gen((rows, q_tail or hq * head_dim), "normal", seed)
    k = gen((rows, hkv * head_dim), "normal", seed + 1)
    gamma_q = np.ones(head_dim, np.float16)
    gamma_k = np.ones(gamma_k_len or head_dim, np.float16)
    cos = np.zeros((rows, cos_half or head_dim // 2), np.float16)
    sin = np.zeros((rows, cos_half or head_dim // 2), np.float16)
    t_q = runtime.tensor(q, ACL_FORMAT_ND, "q")
    t_k = runtime.tensor(k, ACL_FORMAT_ND, "k")
    t_gq = runtime.tensor(gamma_q, ACL_FORMAT_ND, "gammaQ")
    t_gk = runtime.tensor(gamma_k, ACL_FORMAT_ND, "gammaK")
    t_cos = runtime.tensor(cos, ACL_FORMAT_ND, "cos")
    t_sin = runtime.tensor(sin, ACL_FORMAT_ND, "sin")
    t_qo = runtime.out((rows, np.shape(q)[1]), np.float16, ACL_FORMAT_ND, "qOut")
    t_ko = runtime.out((rows, hkv * head_dim), np.float16, ACL_FORMAT_ND, "kOut")
    return BaseCase(name, OP,
                    [t_q, t_k, t_gq, t_gk, t_cos, t_sin, float(DEFAULT_EPS),
                     t_qo, t_ko], [], "reject", lambda unused_outs: {},
                    expect_error=True, seed=seed)
