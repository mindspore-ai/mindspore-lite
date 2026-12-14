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
"""FusedHyperconnMixInject single-operator case matrix (Atlas 800I A2).

The operator fuses the hyper-connection stream mix and the block re-injection
of ``lite_boost`` ``model.py::_gated_residual_forward``.  With
``cols = ns * hidden`` and the streams laid out contiguously:

    mixed      = bf16( mean_s bf16( bf16(sigmoid(mix_gate_s)) * normed_s ) )
    new_hidden = bf16( hyper_input + bf16( block_out * bf16(2*sigmoid(logits/4)) ) )

where every product between two bf16 tensors rounds back to bf16 (the kernel
is an fp32 arithmetic lane with explicit bf16 materialisation points),
``sigmoid`` is ``1/(1+Exp(-x))`` with the reciprocal done by ``Div``, and the
mean factor is ``1/ns`` computed in fp32.  The golden mirrors that chain
exactly: upcast the bf16 inputs, round at each point the kernel materialises
bf16 (sigmoid output, per-stream product, inject scalar and term, both
outputs), add the streams in ascending order and apply the fp32 ``1/ns``
factor.  The device must match within nrmse 1e-2; cosine is only meaningful
above the shared 1e-6 RMS floor, so low-energy cases gate on nrmse alone.

Two reduced modes share the kernel: ``with_inject=false`` is the model-level
mixer call (``block_out`` / ``hyper_input`` are never read and ``new_hidden``
is a ``[.., 1]`` placeholder the caller ignores), and ``with_mix=false`` is
the inject-only decoder pass (``mixed`` is allocated but left unwritten).
Both are covered, but only the outputs the contract defines are numerically
checked; the unwritten output's content is undefined, so it is never asserted
(its max magnitude is logged for observation only).

The matrix covers:

  A. deployment shapes: prefill-like [1,1536,8192] (78 MiB of input, the
     largest case, under the shared 96 MiB per-case cap), decode [1,64,8192],
     a flattened 2-D batch, and both reduced modes.
  B. boundaries: hidden 64 / 128 / 512 / 1280 / 3840 / 7424 at the ns
     1/2/3/4/8/16 stream counts, rows 1 / 9 / 17 (partial core block),
     rank-3 and rank-4 leading dims, and the per-UB-budget maxima by ns.
  C. data patterns at a fixed shape: zeros, constant, zero rows, tiny,
     large, huge, mixed magnitudes, spike, denormal, alternating, plus
     inf/nan (ABNORMAL: completion only).
  D. tiling rejections: cols not divisible by ns, hidden not 64-aligned, ns
     above 16, UB overflow, mix_gate / inject_logits / block_out /
     hyper_input leading or last-dim mismatches, rank mismatches, the
     both-modes-disabled attr combination, and a non-bf16 input.
"""
import ml_dtypes
import numpy as np

from aclnn_runtime import ACL_FORMAT_ND, BaseCase
from test_utils import ABNORMAL, cosine, gen, nrmse, smoke_metrics

OP = "FusedHyperconnMixInject"
BF16 = ml_dtypes.bfloat16
NRMSE_TOL = 1e-2
COSINE_TOL = 0.999
COSINE_FLOOR = 1e-6
# Keep each case's inputs under the shared 96 MiB cap so the suite's live
# device buffers stay inside one card (outputs are not counted, as in the
# sibling matrices).
MAX_INPUT_BYTES = 96 * 1024 * 1024


def _round_bf16(arr):
    """Round fp32 values to bf16 (RNE) and return the exact fp32 upcast."""
    return np.asarray(arr, dtype=np.float32).astype(BF16).astype(np.float32)


def _golden_mix(normed, mix_gate, ns):
    """fp32 reference of the mix phase at every kernel bf16 rounding point."""
    shape = normed.shape
    cols = shape[-1]
    hidden = cols // ns
    rows = int(np.prod(shape[:-1]))
    gate = mix_gate.astype(np.float32).reshape(rows, cols)
    norm = normed.astype(np.float32).reshape(rows, cols)
    with np.errstate(over="ignore", invalid="ignore"):
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.negative(gate)))
    sig = _round_bf16(sig)                     # bf16 sigmoid output
    prod = _round_bf16(sig * norm).reshape(rows, ns, hidden)
    acc = np.zeros((rows, hidden), dtype=np.float32)
    for stream in range(ns):
        acc += prod[:, stream, :]              # kernel adds streams in order
    avg = np.float32(1.0) / np.float32(ns)
    return _round_bf16(acc * avg).reshape(shape[:-1] + (hidden,)).astype(BF16)


def _golden_inject(inject_logits, block_out, hyper_input, ns):
    """fp32 reference of the inject phase at every kernel bf16 rounding point."""
    shape = hyper_input.shape
    cols = shape[-1]
    hidden = cols // ns
    rows = int(np.prod(shape[:-1]))
    logits = inject_logits.astype(np.float32).reshape(rows, ns)
    y = _round_bf16(np.float32(-0.25) * logits)  # bf16(-logits / 4)
    with np.errstate(over="ignore", invalid="ignore"):
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(y))
    inj = _round_bf16(np.float32(2.0) * sig)     # bf16 per-stream scalar
    block = block_out.astype(np.float32).reshape(rows, hidden)
    hyper = hyper_input.astype(np.float32).reshape(rows, ns, hidden)
    term = _round_bf16(block[:, None, :] * inj[:, :, None])
    return _round_bf16(hyper + term).reshape(shape).astype(BF16)


def _unwritten_metric(arr):
    """Observe an output the contract leaves unwritten; never gates."""
    a = np.asarray(arr, dtype=np.float32)
    return (float(np.max(np.abs(a))) if a.size else 0.0, True)


def _compare(metrics, name, out, ref):
    """Record nrmse (always) and cosine (above the RMS floor) for one output."""
    out_f = out.astype(np.float32)
    ref_f = ref.astype(np.float32)
    err = nrmse(out_f, ref_f)
    metrics[f"{name}_nrmse"] = (err, err <= NRMSE_TOL)
    # nrmse carries the cases whose reference energy is below the floor.
    if float(np.sqrt(np.mean(ref_f * ref_f))) >= COSINE_FLOOR:
        sim = cosine(out_f, ref_f)
        metrics[f"{name}_cosine"] = (sim, sim >= COSINE_TOL)


def _case(runtime, name, shape, ns, with_inject=True, with_mix=True,
          patterns=None, seed=0):
    """Build one accuracy case: device tensors, golden and output gates."""
    shape = tuple(shape)
    cols = shape[-1]
    if cols % ns:
        raise ValueError(f"case {name}: cols {cols} not divisible by {ns}")
    hidden = cols // ns
    lead = shape[:-1]
    rows = int(np.prod(lead))
    pats = {"normed": "normal", "mix": "normal", "logits": "normal",
            "block": "normal", "hyper": "normal"}
    if patterns:
        pats.update(patterns)
    normed = gen(shape, pats["normed"], seed, BF16)
    mix_gate = gen(shape, pats["mix"], seed + 1, BF16)
    if with_inject:
        logits = gen(lead + (ns,), pats["logits"], seed + 2, BF16)
        block = gen(lead + (hidden,), pats["block"], seed + 3, BF16)
        hyper = gen(shape, pats["hyper"], seed + 4, BF16)
    else:
        # block_out / hyper_input / inject_logits are never read in mixer
        # mode; one leading row suffices (a full-size read would fault on the
        # short buffer, so this also pins the documented behaviour).
        logits = gen((1, ns), pats["logits"], seed + 2, BF16)
        block = gen((1, hidden), pats["block"], seed + 3, BF16)
        hyper = gen((1, cols), pats["hyper"], seed + 4, BF16)
    nbytes = sum(arr.nbytes for arr in (normed, mix_gate, logits, block, hyper))
    if nbytes > MAX_INPUT_BYTES:
        raise ValueError(f"case {name}: {nbytes} input bytes over the cap")
    abnormal = any(pat in ABNORMAL for pat in pats.values())
    refs = None
    if not abnormal:
        refs = {}
        if with_mix:
            refs["mixed"] = _golden_mix(normed, mix_gate, ns)
        if with_inject:
            refs["new_hidden"] = _golden_inject(logits, block, hyper, ns)

    mixed_shape = lead + (hidden,)
    new_shape = shape if with_inject else lead + (1,)
    t_normed = runtime.tensor(normed, ACL_FORMAT_ND, "normed")
    t_mix = runtime.tensor(mix_gate, ACL_FORMAT_ND, "mix_gate")
    t_logits = runtime.tensor(logits, ACL_FORMAT_ND, "inject_logits")
    t_block = runtime.tensor(block, ACL_FORMAT_ND, "block_out")
    t_hyper = runtime.tensor(hyper, ACL_FORMAT_ND, "hyper_input")
    t_mixed = runtime.out(mixed_shape, BF16, ACL_FORMAT_ND, "mixed")
    t_new = runtime.out(new_shape, BF16, ACL_FORMAT_ND, "new_hidden")

    def check(outs):
        if abnormal:
            return smoke_metrics(outs)
        metrics = {}
        # An output the contract leaves unwritten has undefined content, so it
        # is never numerically gated.  Log its max magnitude for observation
        # only: the harness zero-fills `out()`, so a nonzero value would only
        # mean the allocator was reused, not that the kernel broke its
        # contract (the contract promises "not written", not "reads as 0").
        if with_mix:
            _compare(metrics, "mixed", outs["mixed"], refs["mixed"])
        else:
            metrics["mixed_unwritten_maxabs"] = _unwritten_metric(
                outs["mixed"])
        if with_inject:
            _compare(metrics, "new_hidden", outs["new_hidden"],
                     refs["new_hidden"])
        else:
            metrics["new_hidden_unwritten_maxabs"] = _unwritten_metric(
                outs["new_hidden"])
        return metrics

    tag = f"{name}__r{rows}_c{cols}_ns{ns}"
    return BaseCase(tag, OP,
                    [t_normed, t_mix, t_logits, t_block, t_hyper,
                     bool(with_inject), bool(with_mix), t_mixed, t_new],
                    [t_mixed, t_new], f"r{rows}_c{cols}_ns{ns}", check,
                    decode={"mixed": BF16, "new_hidden": BF16},
                    repeat_check=not abnormal, seed=seed, refs=refs)


def _no_metrics(outs):
    """Rejection cases are asserted by the harness; no metric can be checked."""
    del outs
    return {}


def _reject(runtime, name, normed_shape, mix_shape, logits_shape,
            block_shape, hyper_shape, ns, with_inject=True, with_mix=True,
            normed_dtype=BF16, seed=0):
    """Build one rejection case from explicit, possibly illegal shapes."""
    normed_shape = tuple(normed_shape)
    cols = normed_shape[-1]
    hidden = cols // ns
    lead = normed_shape[:-1]
    t_normed = runtime.tensor(gen(normed_shape, "normal", seed, normed_dtype),
                              ACL_FORMAT_ND, "normed")
    t_mix = runtime.tensor(gen(tuple(mix_shape), "normal", seed + 1, BF16),
                           ACL_FORMAT_ND, "mix_gate")
    t_logits = runtime.tensor(
        gen(tuple(logits_shape), "normal", seed + 2, BF16), ACL_FORMAT_ND,
        "inject_logits")
    t_block = runtime.tensor(gen(tuple(block_shape), "normal", seed + 3, BF16),
                             ACL_FORMAT_ND, "block_out")
    t_hyper = runtime.tensor(gen(tuple(hyper_shape), "normal", seed + 4, BF16),
                             ACL_FORMAT_ND, "hyper_input")
    t_mixed = runtime.out(lead + (hidden,), BF16, ACL_FORMAT_ND, "mixed")
    new_shape = lead + (cols,) if with_inject else lead + (1,)
    t_new = runtime.out(new_shape, BF16, ACL_FORMAT_ND, "new_hidden")
    return BaseCase(f"{name}__c{cols}_ns{ns}", OP,
                    [t_normed, t_mix, t_logits, t_block, t_hyper,
                     bool(with_inject), bool(with_mix), t_mixed, t_new],
                    [t_mixed, t_new], f"reject_c{cols}_ns{ns}", _no_metrics,
                    decode={"mixed": BF16, "new_hidden": BF16},
                    expect_error=True, seed=seed)


def _specs():
    """Scenario table: one dict per entry, fields aligned with ``_case``."""
    return [
        # ------------------------------------------ A. deployment shapes
        {"name": "a01_prefill_like_1536x8192", "shape": (1, 1536, 8192),
         "ns": 4},
        {"name": "a02_decode_64x8192", "shape": (1, 64, 8192), "ns": 4},
        {"name": "a03_flat_160x4096", "shape": (160, 4096), "ns": 4},
        {"name": "a04_inject_only_128x8192", "shape": (1, 128, 8192),
         "ns": 4, "with_mix": False},
        {"name": "a05_mixer_only_512x8192", "shape": (1, 512, 8192),
         "ns": 4, "with_inject": False},

        # ----------------------------------------------- B. boundaries
        {"name": "b01_hidden64_min_ns1", "shape": (8, 64), "ns": 1},
        {"name": "b02_ns2_hidden128_rows9", "shape": (9, 256), "ns": 2},
        {"name": "b03_ns16_hidden1280_max", "shape": (2, 20480), "ns": 16},
        {"name": "b04_rows1_rank3", "shape": (1, 1, 2048), "ns": 4},
        {"name": "b05_rank4_flatten", "shape": (2, 3, 4, 2048), "ns": 4},
        {"name": "b06_rows17_partial_block", "shape": (17, 64), "ns": 1},
        {"name": "b07_hidden7424_max_ns1", "shape": (2, 7424), "ns": 1},
        {"name": "b08_hidden3840_max_ns4", "shape": (2, 15360), "ns": 4},
        {"name": "b09_ns8_hidden512", "shape": (5, 4096), "ns": 8},
        {"name": "b10_ns3_hidden64", "shape": (9, 192), "ns": 3},

        # -------------------------------------------- C. data patterns
        {"name": "c01_zeros", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "zeros", "mix": "zeros", "logits": "zeros",
                      "block": "zeros", "hyper": "zeros"}},
        {"name": "c02_constant", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "constant", "mix": "constant",
                      "logits": "constant", "block": "constant",
                      "hyper": "constant"}},
        {"name": "c03_row_zero", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "row_zero", "mix": "row_zero",
                      "logits": "row_zero", "block": "row_zero"}},
        {"name": "c04_tiny", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "tiny", "mix": "tiny", "logits": "tiny",
                      "block": "tiny"}},
        {"name": "c05_large", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "large", "mix": "large", "logits": "large",
                      "block": "large"}},
        {"name": "c06_huge", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "huge", "mix": "huge", "logits": "huge",
                      "block": "huge"}},
        {"name": "c07_mixed", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "mixed", "mix": "mixed", "logits": "mixed",
                      "block": "mixed", "hyper": "mixed"}},
        {"name": "c08_spike", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "spike", "mix": "spike", "logits": "spike",
                      "block": "spike"}},
        {"name": "c09_denorm", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "denorm", "mix": "denorm",
                      "logits": "denorm", "block": "denorm"}},
        {"name": "c10_alt", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "alt", "mix": "alt", "logits": "alt",
                      "block": "alt", "hyper": "alt"}},
        {"name": "c11_inf", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "inf"}},
        {"name": "c12_nan", "shape": (6, 2048), "ns": 4,
         "patterns": {"normed": "nan"}},
    ]


def _rejects(runtime):
    """Tiling-rejection contracts: illegal extents, shapes and attr combos."""
    return [
        # cols must split evenly into the streams.
        _reject(runtime, "r01_cols_not_divisible_ns", (4, 2048),
                (4, 2048), (4, 3), (4, 682), (4, 2048), 3),
        # hidden (= cols / ns) must stay a 64-lane multiple.
        _reject(runtime, "r02_hidden_not_64_aligned", (4, 96),
                (4, 96), (4, 1), (4, 96), (4, 96), 1),
        # numStreams cap is 16.
        _reject(runtime, "r03_ns_above_16", (4, 1216),
                (4, 1216), (4, 19), (4, 64), (4, 1216), 19),
        # hidden 4096 with 4 streams overflows the 192 KiB UB budget.
        _reject(runtime, "r04_ub_overflow", (2, 16384),
                (2, 16384), (2, 4), (2, 4096), (2, 16384), 4),
        # mix_gate is consumed row-for-row against normed.
        _reject(runtime, "r05_mix_leading_mismatch", (8, 2048),
                (4, 2048), (8, 4), (8, 512), (8, 2048), 4),
        # inject_logits is staged as [rows, ns]; its leading extent must match.
        _reject(runtime, "r06_logits_leading_mismatch", (8, 2048),
                (8, 2048), (4, 4), (8, 512), (8, 2048), 4),
        # block_out last dim must be the per-stream hidden size.
        _reject(runtime, "r07_block_last_dim_mismatch", (8, 2048),
                (8, 2048), (8, 4), (8, 576), (8, 2048), 4),
        # hyper_input last dim must be the full row width.
        _reject(runtime, "r08_hyper_last_dim_mismatch", (8, 2048),
                (8, 2048), (8, 4), (8, 512), (8, 1024), 4),
        # mix_gate rank must match normed.
        _reject(runtime, "r09_mix_rank_mismatch", (8, 2048),
                (2048,), (8, 4), (8, 512), (8, 2048), 4),
        # block_out rank must match normed.
        _reject(runtime, "r10_block_rank_mismatch", (8, 2048),
                (8, 2048), (8, 4), (512,), (8, 2048), 4),
        # At least one output phase must be enabled (README contract).
        _reject(runtime, "r11_both_modes_disabled", (8, 2048),
                (8, 2048), (1, 4), (1, 512), (1, 2048), 4,
                with_inject=False, with_mix=False),
        # Every input must be bf16.
        _reject(runtime, "r12_input_dtype_not_bf16", (4, 2048),
                (4, 2048), (4, 4), (4, 512), (4, 2048), 4,
                normed_dtype=np.float16),
    ]


def cases(runtime):
    """Scenario list: accuracy matrix followed by the rejection contracts."""
    built = [_case(runtime, seed=700 + i, **spec)
             for i, spec in enumerate(_specs())]
    return built + _rejects(runtime)
