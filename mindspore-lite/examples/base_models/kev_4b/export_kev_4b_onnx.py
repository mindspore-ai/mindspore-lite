#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
Export Kev-4B (Qwen3.5-4B-Base with the Kev LoRA merged in) to its ONNX graphs.

``--graphs`` selects what to write. The default ``state`` + ``branch`` pair is the offline
example; ``prefix`` + ``suffix`` is the optional split form for sharing a state and reusable
branch prefixes:

  kev_state   state row ``[<|fim_prefix|>] + state``  ->  conv / recurrent / KV caches
  kev_branch  one question row + those caches         ->  hidden states for the pointer head
  kev_prefix  one row continuing state caches          ->  the caches those tokens add
  kev_suffix  one row over separate state / prefix KV  ->  hidden states for the pointer head

``kev_prefix`` outputs the updated conv / recurrent states and only the KV its own row adds,
so a stored prefix cache entry does not repeat the shared state KV. It can also build the shared
state caches by continuing a one-column zero past that the mask hides. ``kev_suffix`` takes the
state KV and the prefix delta KV as separate inputs and concatenates them inside the graph.

The pointer head itself stays in numpy on the host (``head.npz``); the graphs end at the
last hidden state the head reads, so the exported graphs contain no head weights.

All graphs are batch-1 and fully dynamic in their sequence dimensions, which holds because
every expensive subgraph is exported as the CANN operator that does the same arithmetic:

* linear attention -> ``InnerChunkGatedDeltaRule``. The reference chunked delta rule unrolls
  ``seq_len // 64`` chunks at trace time and would freeze the dummy length into the graph, so it
  cannot be used for the deployed graph. This operator additionally needs the mslite vendor
  package; the ones below are CANN built-ins.
* the linear attention's causal conv + SiLU -> ``FusedCausalConvSilu``, which reads the left
  context from ``conv_state_in`` on the branch graph instead of an in-graph cache concat.
* norms -> ``InnerGemmaRmsNorm`` for the zero-centred form. Its add mode also swallows the
  residual add that feeds each norm, so the standalone Add pass disappears; the gated norm is
  the vendor ``FusedRmsNormGatedMul`` kernel; q/k per-head norm + partial RoPE is the vendor
  ``FusedQKNormRopeBSH`` kernel.
* the MLP's silu -> ``Swish``. The gate and up projections stay two separate MatMuls on purpose:
  merging them into one 18432-wide matmul makes GE fall back from MatMulV3 to MatMulV2, which
  costs more than the elementwise kernels it saves.
* full attention -> ``PromptFlashAttention`` on every graph, replacing the eager
  mask-add / softmax / matmul chain. The operator has to be given ``pre_tokens`` /
  ``next_tokens`` explicitly: without them a cross-attention call (branch / prefix / suffix:
  query length ``Lb`` against an extended key length) only matches the reference while the key
  length is at most 64, and computes something else above that. With both windows open the bool
  mask alone decides what is visible, which is what these graphs need (see the class docstring).
* the delta rule's q/k normalization -> ``L2Normalize``, one kernel instead of ``Square`` plus a
  fused reduce/rsqrt/multiply.

Every fusion is on by default: each one is checked against Kev's own torch implementation along
the whole state -> branch path, so a fusion that changed the result is a bug rather than a
configuration choice. The :class:`FusionConfig` fields also keep the fallback emitters alive:
construct it with a field set to False and pass it to ``main`` / ``export_graphs`` to export
that part with the ordinary small-operator chain. No environment variables are read.
"""

import argparse
from dataclasses import dataclass
import gc
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    # dynamo would try to trace the Custom op wrappers; the legacy exporter does not need it.
    import torch._dynamo

    torch._dynamo.disable()
except ImportError:
    pass

from transformers import AutoModelForCausalLM

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5MLP, Qwen3_5RMSNorm, Qwen3_5RMSNormGated, apply_rotary_pos_emb,
    )
except ImportError:
    print("Error: transformers with the qwen3_5 architecture is required (>= 5.19).")
    sys.exit(1)


LINEAR_ATTENTION = "linear_attention"
# torch.nn.Softplus() is F.softplus at the default beta=1, threshold=20; the module form keeps
# the call resolvable by static analysis, which cannot see into torch.nn.functional.
_SOFTPLUS = torch.nn.Softplus()
# Checksum of the masking value: additive masks are built on the host, and -10000 stays finite in
# fp16 (finfo(fp16).min is -65504, and two of those add up to -inf after a matmul).
MASK_FILL = -10000.0
# Custom-operator integration follows one shape for every operator:
#   <OP>_OP                 the operator name the Custom node carries
#   <Op>Function            a torch.autograd.Function whose symbolic() emits exactly that node
#   _<op>_custom(...)       adapter used by the traced model when the layouts differ
#   _install_<group>_ops()  class-level monkey patch, paired with _patched_<module>_forward()
INNER_CHUNK_GATED_DELTA_RULE_OP = "InnerChunkGatedDeltaRule"
INNER_GEMMA_RMS_NORM_OP = "InnerGemmaRmsNorm"
GEMMA_RMS_NORM_OP = "GemmaRmsNorm"
RMS_NORM_OP = "RmsNorm"
# CANN Swish is y = x * sigmoid(scale * x); silu is the scale = 1 case.
SWISH_OP = "Swish"
PROMPT_FLASH_ATTENTION_OP = "PromptFlashAttention"
# The delta rule's q/k normalization. The built-in clamps the squared sum at its own default
# (1e-4, a norm floor of 1e-2) and ignores the eps attribute, which is far below the norm of any
# real activation row.
L2_NORMALIZE_OP = "L2Normalize"
FUSED_CAUSAL_CONV_SILU_OP = "FusedCausalConvSilu"
QK_NORM_ROPE_OP = "FusedQKNormRopeBSH"
GATED_NORM_OP = "FusedRmsNormGatedMul"
ADD_RMS_NORM_BUILTIN_OP = "AddRmsNorm"


@dataclass(frozen=True)
class FusionConfig:
    """Per-fusion switches, each defaulting to the fused graph.

    Every field has a fallback emitter, so constructing the config with one set to False exports
    that part with the ordinary small-operator chain -- for A/B runs or when a vendor operator is
    unavailable. The exporter reads no environment variables.

    inner_gemma           CANN builtin GemmaRmsNorm -> the vendor InnerGemmaRmsNorm kernel
                          (flat-row tiling; the same node also serves the fused residual add,
                          see fused_add_norm, so x2 and the sum output are part of its
                          interface)
    fused_conv            causal depthwise conv + SiLU over [B, T, C] rows. The operator accepts
                          fp16 and bf16 (DataTypeList), so the fp16 graph passes fp16 straight
                          through; its conv-state output dangles because the graphs keep
                          extracting the cache from the fp16 projection (identical rows, no
                          dtype churn on the serving-visible cache tensors).
    fused_conv_branch     the conv of the graphs continuing from cached state (branch / prefix /
                          suffix) through the same op, with the left context in conv_state_in
                          (rows 1..k-1 of the [B, k, C] cache), so the fallback's in-graph cache
                          concat and dropped output rows are gone.
    fused_qk_norm_rope    q/k per-head norm + partial NeoX RoPE in one AIV kernel over flat BSH
                          rows ([..., H*D]) with half-form cos/sin tables, the same interface as
                          the FusedQKNormRopeBSH kernel; replaces both per-head norms and the
                          rotate_half slice/concat chain (q/k stay in BSH until the transposes
                          PromptFlashAttention already needed).
    fused_gated_norm      the linear attention's gated norm (RmsNorm + silu(gate) multiply) as
                          one AIV kernel instead of four elementwise passes.
    fused_add_norm        the residual add + zero-centred RMSNorm pair on the vendor
                          InnerGemmaRmsNorm kernel in add mode (x1/x2/gamma -> y/sum/rstd;
                          add_residual=1). Pure norm sites pass x twice and ignore the sum
                          output, so one op serves both nodes. It takes the raw zero-centred
                          weight (applies 1 + gamma itself) and computes the norm on the
                          fp16-rounded sum, so the chain is bitwise identical to
                          Add -> InnerGemmaRmsNorm while dropping one HBM round trip over the
                          residual stream. Mutually exclusive with add_rms_norm_builtin.
    add_rms_norm_builtin  the same pair as CANN's AddRmsNorm (x1/x2/gamma -> y/rstd/x): the
                          normed result feeds the projection and the sum output replaces the
                          standalone Add as the carried residual. The per-head q/k norms and
                          the gated norm keep their own nodes -- only the 2-D
                          input/post-attention layernorms and the final norm fuse.
    flat_linear           flatten every 3-D nn.Linear input to 2-D before the MatMul and reshape
                          the result back. GE's ONNX importer lowers a 3-D MatMul to
                          te_batchmatmul (BatchMatMul kernel, ~181 TFLOPS here) but a 2-D one to
                          MatMulV2, which the runtime dispatches by shape (MatMulV3 for the large
                          GEMMs and the cheap small-shape kernel otherwise). Numerics are
                          unchanged up to the GEMM kernel's own accumulation order.
    """

    inner_gemma: bool = True
    fused_conv: bool = True
    fused_conv_branch: bool = True
    fused_qk_norm_rope: bool = True
    fused_gated_norm: bool = True
    fused_add_norm: bool = True
    add_rms_norm_builtin: bool = False
    flat_linear: bool = True

    @property
    def gemma_norm_op(self):
        """Pure-norm operator: the vendor kernel, or the CANN built-in of the same shape."""
        return INNER_GEMMA_RMS_NORM_OP if self.inner_gemma else GEMMA_RMS_NORM_OP

    @property
    def fused_add(self):
        """True when a residual add fuses into the norm that consumes it."""
        return self.fused_add_norm or self.add_rms_norm_builtin

    @property
    def add_norm_op(self):
        """Operator serving the residual add + norm pair."""
        return INNER_GEMMA_RMS_NORM_OP if self.fused_add_norm else ADD_RMS_NORM_BUILTIN_OP


# "No window limit" for PromptFlashAttention's pre_tokens / next_tokens. The operator's defaults
# truncate cross-attention past 64 key columns; at or below 64 both settings agree, which is why
# only graphs continuing a past KV (branch / prefix / suffix) can tell them apart.
INT_MAX = 2147483647
# Linear-attention key head dim, set from the loaded config; the Custom op scales q by 1/sqrt(d).
KEY_HEAD_DIM = 128


def _install_flat_linear():
    """Flatten every 3-D nn.Linear input to 2-D before the MatMul and reshape it back."""
    original_forward = torch.nn.Linear.forward

    def flat_linear_forward(self, x):
        """2-D MatMul view of a 3-D input; GE dispatches MatMulV3 by shape."""
        if x.dim() == 3:
            batch, seq, hidden = x.shape
            return original_forward(self, x.reshape(batch * seq, hidden)).reshape(
                batch, seq, -1)
        return original_forward(self, x)

    torch.nn.Linear.forward = flat_linear_forward


def _l2norm(x, dim=-1, eps=1e-6):
    """L2-normalize the input tensor along ``dim``."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _chunk_gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state):
    """
    Reference chunked Gated DeltaNet rule (fp32 math).

    Trace-time ``range()`` loops make its graph shape-specific: it only runs inside
    ``InnerChunkGatedDeltaRuleFunction.forward`` during tracing, where the graph length is the
    exported dummy length.
    """
    initial_dtype = query.dtype
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, _ = key.shape
    value_head_dim = value.shape[-1]
    chunk_size = 64
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    query = query * (1 / (query.shape[-1] ** 0.5))

    value_beta = value * beta.unsqueeze(-1)
    key_beta = key * beta.unsqueeze(-1)
    query, key, value, key_beta, value_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, key_beta, value_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size).cumsum(-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp()).tril()
    strict_upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )
    attn = -((key_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(strict_upper, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ value_beta
    key_cumdecay = attn @ (key_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch_size, num_heads, key.shape[-1], value_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    for i in range(query.shape[2]):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        new_value = v_i - key_cumdecay[:, :, i] @ state
        out[:, :, i] = ((q_i * g[:, :, i, :, None].exp()) @ state
                        + (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]) @ new_value)
        state = (state * g[:, :, i, -1, None, None].exp()
                 + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2)
                 @ new_value)
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length]
    return out.transpose(1, 2).contiguous().to(initial_dtype), state if output_final_state else None


class InnerChunkGatedDeltaRuleFunction(torch.autograd.Function):
    """Export the Ascend InnerChunkGatedDeltaRule Custom operator (7 inputs, 2 outputs)."""

    @staticmethod
    def forward(ctx, query, key, value, beta, state, actual_seq_lengths, g_decay):
        """Run the PyTorch reference implementation used while tracing."""
        del ctx, actual_seq_lengths
        batch_size = state.shape[0]
        sequence_length = query.shape[0] // batch_size
        num_key_heads, key_dim = query.shape[1], query.shape[2]
        num_value_heads, value_dim = value.shape[1], value.shape[2]
        query_4d = query.reshape(batch_size, sequence_length, num_key_heads, key_dim)
        key_4d = key.reshape(batch_size, sequence_length, num_key_heads, key_dim)
        value_4d = value.reshape(batch_size, sequence_length, num_value_heads, value_dim)
        beta_3d = beta.reshape(batch_size, sequence_length, num_value_heads)
        g_3d = g_decay.reshape(batch_size, sequence_length, num_value_heads)
        if num_value_heads > num_key_heads:
            repeat = num_value_heads // num_key_heads
            query_4d = query_4d.repeat_interleave(repeat, dim=2)
            key_4d = key_4d.repeat_interleave(repeat, dim=2)
        out, final_state = _chunk_gated_delta_rule(
            query_4d, key_4d, value_4d, g_3d, beta_3d,
            initial_state=state.transpose(-2, -1).contiguous().float(),
            output_final_state=True,
        )
        out = out.reshape(-1, num_value_heads, value_dim).half()
        final_state = final_state.transpose(-2, -1).contiguous().half()
        return out, final_state

    @staticmethod
    def symbolic(graph, query, key, value, beta, state, actual_seq_lengths, g_decay):
        """Emit the Custom node with the attributes registered by the Ascend OpDef."""
        out, final_state = graph.op(
            "Custom",
            query, key, value, beta, state, actual_seq_lengths, g_decay,
            type_s=INNER_CHUNK_GATED_DELTA_RULE_OP,
            input_names_s=["query", "key", "value", "beta", "initial_state",
                           "actual_seq_lengths", "g"],
            optional_input_names_s=["g"],
            output_names_s=["out", "final_state"],
            output_num_i=2,
            input_index_i=list(range(7)),
            scale_value_f=1.0 / (KEY_HEAD_DIM ** 0.5),
            dtype_i=10,
            outputs=2,
        )
        out.setType(value.type().with_dtype(torch.float16))
        final_state.setType(state.type().with_dtype(torch.float16))
        return out, final_state


def _norm_op_node(graph, op_type, x, gamma, eps):
    """Emit a Custom node carrying a CANN built-in norm op, returning its y output.

    The Custom primitive is only the transport: GE resolves ``op_type`` in the CANN operator
    library, so both ops keep their own shape inference and no vendor kernel is involved. Each
    declares a second ``rstd`` output that nothing consumes; leaving it untyped lets the built-in
    infer-shape function fill it in, which is why this beats a hand-written op here.
    """
    y, _ = graph.op(  # rstd is left untyped; GE's infer-shape supplies it
        "Custom", x, gamma, outputs=2,
        type_s=op_type,
        input_names_s=["x", "gamma"],
        output_names_s=["y", "rstd"],
        output_num_i=2,
        epsilon_f=float(eps),
    )
    y.setType(x.type())
    return y


def _inner_gemma_norm_node(graph, x1, x2, gamma, eps, add_residual):
    """Emit the vendor ``InnerGemmaRmsNorm`` Custom node, returning its (y, sum) outputs.

    One op serves both the pure norm and the residual-add + norm pair: with ``add_residual``
    it computes x1 + x2, writes the fp16-rounded sum and norms that; without it, it norms x1
    directly and the (dangling) sum output is never written. Pure sites therefore pass x1 twice,
    which keeps the op's input arity fixed -- GE compares a Custom node's inputs against the
    OpDef exactly at OM build, so an optional input is not an option.
    """
    y, total, _ = graph.op(  # rstd is left untyped; GE's infer-shape supplies it
        "Custom", x1, x2, gamma, outputs=3,
        type_s=INNER_GEMMA_RMS_NORM_OP,
        input_names_s=["x1", "x2", "gamma"],
        output_names_s=["y", "sum", "rstd"],
        output_num_i=3,
        input_index_i=list(range(3)),
        epsilon_f=float(eps),
        add_residual_i=int(add_residual),
    )
    y.setType(x1.type())
    total.setType(x1.type())
    return y, total


class GemmaRmsNormFunction(torch.autograd.Function):
    """Export Qwen3.5's zero-centred RMSNorm as one norm node.

    Both forms compute y = rmsnorm(x, eps) * (1 + gamma) in fp32 and round once -- the same
    expression as ``Qwen3_5RMSNorm.forward``, which stores its weight as a deviation from 1.
    ``FusionConfig.inner_gemma`` selects the vendor ``InnerGemmaRmsNorm`` kernel in its pure
    (no-add) mode; with it off the CANN built-in ``GemmaRmsNorm`` takes the same interface.
    """

    @staticmethod
    def forward(ctx, x, weight, eps, norm_op):
        del ctx, norm_op
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        return (norm * (1.0 + weight.float())).type_as(x)

    @staticmethod
    def symbolic(graph, x, weight, eps, norm_op):
        if norm_op == INNER_GEMMA_RMS_NORM_OP:
            y, _ = _inner_gemma_norm_node(graph, x, x, weight, eps, 0)
            return y
        return _norm_op_node(graph, norm_op, x, weight, eps)


class AddRmsNormFunction(torch.autograd.Function):
    """Export the residual add + zero-centred RMSNorm pair as the CANN built-in ``AddRmsNorm``.

    y = rmsnorm(x1 + x2, eps) * gamma, with the sum returned as a second ``x`` output so the
    carried residual never makes a standalone Add pass. The modules store their weight as a
    deviation from 1, so ``_add_rms_norm`` exports ``weight + 1`` as the gamma constant.
    """

    @staticmethod
    def forward(ctx, x1, x2, gamma, eps):
        del ctx
        total = x1.float() + x2.float()
        norm = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + eps)
        return (norm * gamma.float()).type_as(x1), total.type_as(x1)

    @staticmethod
    def symbolic(graph, x1, x2, gamma, eps):
        """Emit the Custom node: y/rstd/x from x1, x2, gamma with epsilon as a float attr."""
        y, _, total = graph.op(  # rstd is left untyped; GE's infer-shape supplies it
            "Custom", x1, x2, gamma, outputs=3,
            type_s=ADD_RMS_NORM_BUILTIN_OP,
            input_names_s=["x1", "x2", "gamma"],
            output_names_s=["y", "rstd", "x"],
            output_num_i=3,
            input_index_i=list(range(3)),
            epsilon_f=float(eps),
        )
        y.setType(x1.type())
        total.setType(x1.type())
        return y, total


class InnerGemmaAddRmsNormFunction(torch.autograd.Function):
    """Export the residual add + zero-centred RMSNorm pair as vendor ``InnerGemmaRmsNorm``.

    y = rmsnorm(x1 + x2, eps) * (1 + gamma), with the fp16-rounded sum returned as a second
    output so the carried residual never makes a standalone Add pass. This is the add mode of
    the same kernel that serves the pure norm; it applies the zero-centring itself, so gamma is
    the module weight as stored.
    """

    @staticmethod
    def forward(ctx, x1, x2, gamma, eps):
        del ctx
        total = x1.float() + x2.float()
        norm = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + eps)
        return (norm * (1.0 + gamma.float())).type_as(x1), total.type_as(x1)

    @staticmethod
    def symbolic(graph, x1, x2, gamma, eps):
        """Emit the add-mode Custom node: y/sum from x1, x2, gamma."""
        return _inner_gemma_norm_node(graph, x1, x2, gamma, eps, 1)


def _add_rms_norm(norm, x1, x2, fusions):
    """Fuse one residual add with the zero-centred norm that consumes it; returns (sum, normed).

    ``norm`` is a Qwen3_5RMSNorm module whose weight is the deviation from 1. The CANN
    AddRmsNorm node wants the plain multiplier (``weight + 1``); the vendor InnerGemmaRmsNorm
    add mode applies the +1 itself, so each operator gets the gamma form it expects.
    """
    weight = norm.weight.detach()
    if fusions.fused_add_norm:
        normed, total = InnerGemmaAddRmsNormFunction.apply(x1, x2, weight.contiguous(), norm.eps)
    else:
        gamma = (weight + 1.0).contiguous()
        normed, total = AddRmsNormFunction.apply(x1, x2, gamma, norm.eps)
    return total, normed


class RmsNormFunction(torch.autograd.Function):
    """Export the gated RMSNorm as CANN ``RmsNorm`` plus the silu(gate) multiply.

    RmsNorm covers norm(x) * weight in one kernel; this CANN version has no gated-norm variant,
    so the gate factor stays three elementwise nodes on a [rows, head_dim] tensor.
    """

    @staticmethod
    def forward(ctx, x, weight, gate, eps):
        del ctx
        input_dtype = x.dtype
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        # Replicates the module: the normalized value is rounded to the input dtype before the
        # weight, and the silu factor stays fp32 until the closing cast.
        norm = weight * norm.to(input_dtype)
        return (norm * F.silu(gate.float())).to(input_dtype)

    @staticmethod
    def symbolic(graph, x, weight, gate, eps):
        y = _norm_op_node(graph, RMS_NORM_OP, x, weight, eps)
        sigmoid = graph.op("Sigmoid", gate)
        sigmoid.setType(gate.type())
        silu_gate = graph.op("Mul", gate, sigmoid)
        silu_gate.setType(gate.type())
        out = graph.op("Mul", y, silu_gate)
        out.setType(x.type())
        return out


class GatedNormFunction(torch.autograd.Function):
    """Export the gated RMSNorm as the fused ``FusedRmsNormGatedMul`` vendor kernel.

    Same expression as :class:`RmsNormFunction` -- RmsNorm plus ``* silu(gate)`` -- but one AIV
    kernel reads x and gate once and writes y once instead of four elementwise passes.
    """

    @staticmethod
    def forward(ctx, x, weight, gate, eps):
        del ctx
        input_dtype = x.dtype
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        norm = weight * norm.to(input_dtype)
        return (norm * F.silu(gate.float())).to(input_dtype)

    @staticmethod
    def symbolic(graph, x, weight, gate, eps):
        """Emit the Custom node: y = rmsnorm(x) * weight * silu(gate), epsilon as a float attr."""
        y = graph.op(
            "Custom", x, weight, gate, outputs=1,
            type_s=GATED_NORM_OP,
            input_names_s=["x", "weight", "gate"],
            output_names_s=["y"],
            output_num_i=1,
            epsilon_f=float(eps),
        )
        y.setType(x.type())
        return y


class QkNormRopeFunction(torch.autograd.Function):
    """Export q/k per-head norm + partial RoPE as the fused ``FusedQKNormRopeBSH`` kernel.

    The interface matches the ``FusedQKNormRopeBSH`` operator: q/k are flat BSH rows ([..., H*D]) and cos/sin are
    NeoX half tables ([..., ROT/2]). The kernel normalizes each head row (zero-centred gamma,
    fp32 statistics) and applies the partial rotary transform to the first ``ROT`` columns. The
    graph keeps its two transposes to the BNSD layout PromptFlashAttention consumes, so the
    rotate_half slice/concat chain and both per-head norms leave the graph while the value-info
    shapes stay unchanged.
    """

    @staticmethod
    def forward(ctx, q, k, gamma_q, gamma_k, cos, sin, eps):
        """Eager reference: per-head norm with 1+gamma, then the split-half partial RoPE."""
        del ctx

        def one(x, gamma):
            d = gamma.shape[-1]
            heads = x.shape[-1] // d
            rows = x.float().reshape(*x.shape[:-1], heads, d)
            xn = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + eps)
            xn = (xn * (1.0 + gamma.float())).type_as(x)
            half = cos.shape[-1]
            rotary = 2 * half
            # cos/sin are [..., half]; add the head axis for the [..., H, D] rows
            cosf, sinf = cos.float().unsqueeze(-2), sin.float().unsqueeze(-2)
            out = xn.clone()
            out[..., :half] = xn[..., :half] * cosf - xn[..., half:rotary] * sinf
            out[..., half:rotary] = xn[..., half:rotary] * cosf + xn[..., :half] * sinf
            return out.reshape(*x.shape)

        return one(q, gamma_q), one(k, gamma_k)

    @staticmethod
    def symbolic(graph, q, k, gamma_q, gamma_k, cos, sin, eps):
        """Emit the two-output Custom node over flat BSH q/k; epsilon is a float attr."""
        q_out, k_out = graph.op(
            "Custom", q, k, gamma_q, gamma_k, cos, sin, outputs=2,
            type_s=QK_NORM_ROPE_OP,
            input_names_s=["q", "k", "gamma_q", "gamma_k", "cos", "sin"],
            output_names_s=["q_out", "k_out"],
            output_num_i=2,
            epsilon_f=float(eps),
        )
        q_out.setType(q.type())
        k_out.setType(k.type())
        return q_out, k_out


def _install_norm_ops(fusions):
    """Patch the two norm modules at class level; every instance is ours in this exporter."""

    def rms_norm_forward(self, x):
        """Drop-in replacement for ``Qwen3_5RMSNorm.forward``."""
        return GemmaRmsNormFunction.apply(x, self.weight, self.eps, fusions.gemma_norm_op)

    def rms_norm_gated_forward(self, x, gate):
        """Drop-in replacement for ``Qwen3_5RMSNormGated.forward``."""
        if fusions.fused_gated_norm:
            return GatedNormFunction.apply(x, self.weight, gate, self.variance_epsilon)
        return RmsNormFunction.apply(x, self.weight, gate, self.variance_epsilon)

    Qwen3_5RMSNorm.forward = rms_norm_forward
    Qwen3_5RMSNormGated.forward = rms_norm_gated_forward


class SwishFunction(torch.autograd.Function):
    """Export the MLP's silu as the CANN built-in ``Swish``.

    ``Qwen3_5MLP`` writes silu as Sigmoid followed by Mul on a [tokens, intermediate] tensor.
    GE leaves that pair as two full-size elementwise kernels here, so the fused form saves one
    round trip of the whole activation through HBM.
    """

    @staticmethod
    def forward(ctx, x):
        del ctx
        return F.silu(x)

    @staticmethod
    def symbolic(graph, x):
        y = graph.op("Custom", x, outputs=1, type_s=SWISH_OP,
                     input_names_s=["x"], output_names_s=["y"], output_num_i=1, scale_f=1.0)
        y.setType(x.type())
        return y


def _patched_mlp_forward(self, x):
    """Drop-in replacement for ``Qwen3_5MLP.forward`` with the activation routed to Swish."""
    gate, up = self.gate_proj(x), self.up_proj(x)
    return self.down_proj(SwishFunction.apply(gate) * up)


def _install_mlp_ops(text_model):
    """Patch the MLP class after checking every layer shares the activation this assumes."""
    for layer in text_model.layers:
        if type(layer.mlp.act_fn).__name__ != "SiLUActivation":
            raise SystemExit(
                f"MLP activation is {type(layer.mlp.act_fn).__name__}, not SiLU; "
                "exporting it as Swish would change the model")
    Qwen3_5MLP.forward = _patched_mlp_forward


class PromptFlashAttentionFunction(torch.autograd.Function):
    """Export full attention as the CANN built-in ``PromptFlashAttention``.

    Both graphs use it: the state graph's causal self-attention (query and key length ``S``) and
    the branch graph's cross-attention (query ``Lb`` against key ``Ls + Lb``). ``pre_tokens`` and
    ``next_tokens`` must be exported explicitly; with the operator's defaults a branch-shaped call
    only agrees with the reference up to 64 key columns and computes something else above that
    (measured: key 128 with an all-visible mask still misses a numpy reference by 0.18). With both
    windows open the bool mask alone decides visibility, so the state graph's causal mask and the
    branch's "prefix visible, row causal" mask are both honoured at every length probed (key up to
    2304).
    """

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, num_kv_heads, scale):
        del ctx
        repeat = num_heads // num_kv_heads
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)
        weights = torch.matmul(query, key.transpose(2, 3)) * scale
        weights = weights.masked_fill(atten_mask, MASK_FILL)
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(weights, value)

    @staticmethod
    def symbolic(graph, query, key, value, atten_mask, num_heads, num_kv_heads, scale):
        """Export one Custom node; ``sparse_mode=0`` takes the mask as passed, True = masked."""
        out = graph.op(
            "Custom", query, key, value, atten_mask, outputs=1,
            type_s=PROMPT_FLASH_ATTENTION_OP,
            input_names_s=["query", "key", "value", "atten_mask"],
            output_names_s=["attention_out"],
            output_num_i=1,
            num_heads_i=int(num_heads),
            num_key_value_heads_i=int(num_kv_heads),
            scale_value_f=float(scale),
            input_layout_s="BNSD",
            sparse_mode_i=0,
            # Both windows open, otherwise the operator's own sparse window (not the exported
            # mask) decides what a cross-attention call may see once the key length exceeds 64.
            pre_tokens_i=INT_MAX,
            next_tokens_i=INT_MAX,
        )
        out.setType(query.type())
        return out


class L2NormalizeFunction(torch.autograd.Function):
    """Export the delta rule's q/k normalization as the CANN built-in ``L2Normalize``.

    The eager form costs two kernels (a ``Square`` and one fused reduce/rsqrt/multiply) over the
    whole q and k tensors; the built-in does it in one, 0.026 ms against 0.066 ms per call at
    S=2048.
    """

    @staticmethod
    def forward(ctx, x, eps):
        del ctx
        return _l2norm(x, dim=-1, eps=eps)

    @staticmethod
    def symbolic(graph, x, eps):
        """Export one Custom node; the axis is the last dimension, as in ``_l2norm``."""
        y = graph.op("Custom", x, outputs=1, type_s=L2_NORMALIZE_OP,
                     input_names_s=["x"], output_names_s=["y"], output_num_i=1,
                     axis_i=[-1], eps_f=float(eps))
        y.setType(x.type())
        return y


def _l2_normalize_custom(x):
    """q/k normalization of the delta rule on the CANN ``L2Normalize`` operator."""
    return L2NormalizeFunction.apply(x, 1e-6)


# Shared zeros conv_state_in for fresh-sequence conv sites (one exported constant per
# (device, dtype, shape), referenced by every site instead of one constant each).
_CONV_STATE_ZEROS = {}


class FusedCausalConvSiluFunction(torch.autograd.Function):
    """Export the FusedCausalConvSilu Custom operator (5 inputs, 2 outputs).

    Causal depthwise conv + SiLU over [B, T, C] rows: the kernel opens the first window's
    k-1 left rows from ``cache`` ([B, k, C] conv state; its rows 1..k-1 — row 0 only feeds
    the following step's cache and is ignored), then computes
    ``y[t] = silu(bias + sum_j w[j] * x[t-k+1+j])`` in fp32 and emits the last k input rows
    as the conv cache. A fresh sequence (the state graph) passes a memoized zeros constant
    (materialized by :func:`_conv_silu_custom`, outside this Function) — its rows reproduce
    the in-kernel zero pad. The graph node is always the 5-input REQUIRED form: GE stamps
    every Custom-node input Required at OM build and compares against the OpDef exactly, so
    an Optional def input would fail the check. Registered for BF16 and FP16 (DataTypeList,
    B=1 / k=4 / C%512==0 tiling checks, which this model satisfies); the fp16 graph passes
    fp16 straight through with no boundary casts. The state output dangles: the graphs
    extract the cache from the fp16 projection instead, so the serving-visible cache dtype
    is untouched.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, seq_len, cache):
        """Reference causal conv + silu in fp32, as the kernel computes it."""
        del ctx, seq_len
        k = weight.shape[0]
        rows = x.shape[1]
        xpad = torch.nn.functional.pad(x.float(), (0, 0, k - 1, 0))
        padded = torch.cat([cache[:, 1:, :].float(), x.float()], dim=1)
        acc = bias.float() + weight[0].float() * padded[:, 0:rows, :]
        for j in range(1, k):
            acc += weight[j].float() * padded[:, j:j + rows, :]
        state = xpad[:, -k:, :]
        return torch.nn.functional.silu(acc).to(x.dtype), state.to(x.dtype)

    @staticmethod
    def symbolic(graph, x, weight, bias, seq_len, cache):
        """Emit the Custom node with the attributes registered by the Ascend OpDef.

        The node is always the 5-input REQUIRED form: ``cache`` is the [B, k, C] conv state
        (a memoized zeros constant for fresh sequences), replacing the old wiring's in-graph
        cache concat.
        """
        names = ["x", "weight", "bias", "seq_len", "conv_state_in"]
        y, conv_state = graph.op(
            "Custom", x, weight, bias, seq_len, cache,
            type_s=FUSED_CAUSAL_CONV_SILU_OP,
            input_names_s=names,
            output_names_s=["y", "conv_state"],
            output_num_i=2,
            input_index_i=list(range(5)),
            outputs=2,
        )
        y.setType(x.type())
        conv_state.setType(x.type())
        return y, conv_state


def _conv_silu_custom(layer, x_rows, cache=None):
    """One Gated DeltaNet conv through FusedCausalConvSilu; returns silu(conv(x)) in x's dtype.

    ``x_rows`` is [B, T, C]. ``cache`` passes the [B, k, C] conv state to the op's
    conv_state_in so it supplies the first window's left context itself and no in-graph
    cache concat is needed; ``cache=None`` (fresh sequence, the state graph) materializes a
    shared zeros constant whose rows reproduce the zero pad. ``seq_len`` stays an all-zero
    constant: it only steers the (dangling) cache output, and the clamp turns 0 into a
    harmless 1-row window. The op accepts fp16 directly, so no boundary casts are needed in
    the fp16 graph.
    """
    weight = layer.conv1d.weight.detach().squeeze(1).transpose(0, 1).contiguous()
    bias = (layer.conv1d.bias.detach() if layer.conv1d.bias is not None
            else torch.zeros(layer.conv_dim, dtype=layer.conv1d.weight.dtype, device=x_rows.device))
    seq_len = torch.zeros(8, dtype=torch.int32, device=x_rows.device)
    if cache is None:
        # Fresh sequence: zeros conv_state_in reproduces the kernel's zero pad. Memoized on
        # (device, dtype, shape) so every fresh site shares one exported constant. Born here
        # — OUTSIDE the autograd Function: a tensor created inside forward and consumed by
        # symbolic segfaults the legacy exporter's graph stitching.
        k = weight.shape[0]
        key = (x_rows.device.type, x_rows.device.index, x_rows.dtype, k, x_rows.shape[0], x_rows.shape[2])
        cache = _CONV_STATE_ZEROS.get(key)
        if cache is None:
            cache = torch.zeros(x_rows.shape[0], k, x_rows.shape[2], dtype=x_rows.dtype, device=x_rows.device)
            _CONV_STATE_ZEROS[key] = cache
    y, _ = FusedCausalConvSiluFunction.apply(x_rows, weight, bias, seq_len, cache)
    return y


def _chunk_gated_delta_rule_custom(query, key, value, g, beta, initial_state):
    """Adapt the model's [B, L, H, D] layout to the flat [tokens, H, D] Custom-op layout.

    The q/k rows go through the host L2Normalize node first, then the rule receives the
    normalized rows.
    """
    batch_size, sequence_length = query.shape[0], query.shape[1]
    token_count = batch_size * sequence_length
    num_value_heads, value_dim = value.shape[2], value.shape[3]
    query = _l2_normalize_custom(query)
    key = _l2_normalize_custom(key)
    query_flat = query.reshape(token_count, query.shape[2], query.shape[3]).half()
    key_flat = key.reshape(token_count, key.shape[2], key.shape[3]).half()
    value_flat = value.reshape(token_count, num_value_heads, value_dim).half()
    beta_flat = beta.reshape(token_count, num_value_heads).half()
    g_flat = g.reshape(token_count, num_value_heads).float()
    if initial_state is None:
        state_custom = torch.zeros(batch_size, num_value_heads, value_dim, query.shape[3],
                                   dtype=torch.float16, device=query.device)
    else:
        state_custom = initial_state.transpose(-2, -1).contiguous().half()
    seq_lengths = torch.onnx.operators.shape_as_tensor(query)[1:2].to(torch.int32).expand(batch_size)
    out, state_out = InnerChunkGatedDeltaRuleFunction.apply(
        query_flat.contiguous(), key_flat.contiguous(), value_flat.contiguous(),
        beta_flat.contiguous(), state_custom, seq_lengths, g_flat.contiguous(),
    )
    out = out.reshape(batch_size, sequence_length, num_value_heads, value_dim).to(query.dtype)
    return out, state_out.transpose(-2, -1).contiguous().float()


def _delta_rule(layer, mixed_qkv, z, gates, initial_state=None, fused_conv=True):
    """Gated DeltaNet tail shared by both graphs: split q/k/v, run the rule, gate, project.

    ``mixed_qkv`` is [B, C, T] on the baseline export and [B, T, C] when the conv feeding it
    ran through the fused kernel (state graph: ``FusionConfig.fused_conv``; branch graph:
    ``FusionConfig.fused_conv_branch``, which can be turned off independently).
    ``gates`` is ``(beta, g)``. ``initial_state`` is None on the state graph (the rule starts
    from zeros) and the cached recurrent state on the branch graph.
    """
    if fused_conv:
        batch_size, seq_len = mixed_qkv.shape[0], mixed_qkv.shape[1]
        query, key, value = torch.split(
            mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
        )
    else:
        batch_size, seq_len = mixed_qkv.shape[0], mixed_qkv.shape[-1]
        query, key, value = torch.split(
            mixed_qkv.transpose(1, 2), [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
        )
    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)
    beta, g = gates
    core_attn_out, state = _chunk_gated_delta_rule_custom(query, key, value, g, beta, initial_state)
    state = state.float() if state is not None else None
    core_attn_out = layer.norm(core_attn_out.reshape(-1, layer.head_v_dim),
                               z.reshape(-1, layer.head_v_dim))
    return layer.out_proj(core_attn_out.reshape(batch_size, seq_len, -1)), state


def _linear_attn_gates(layer, hidden_states):
    """beta = sigmoid(in_proj_b) and the fp32 decay g of the delta rule."""
    beta = layer.in_proj_b(hidden_states).sigmoid()
    g = -layer.A_log.float().exp() * _SOFTPLUS(layer.in_proj_a(hidden_states).float()
                                               + layer.dt_bias)
    return beta, g


def _causal_conv(layer, full_qkv, left_context):
    """Depthwise causal conv over ``left_context`` cached columns followed by the row tokens.

    ``conv1d`` pads both sides by ``k-1``, so its output is ``left_context + length + k - 1``
    wide: the first ``left_context`` entries belong to the cached columns and the last ``k-1``
    look into the right padding, so dropping both ends leaves one output per row token. Both
    slice offsets are constant, which keeps the graph dynamic-shape safe.
    """
    return layer.conv1d(full_qkv)[:, :, left_context:-(layer.conv_kernel_size - 1)]


def _linear_attn_state(layer, hidden_states, fusions):
    """State graph: one Gated DeltaNet layer from scratch, returning its output and both caches."""
    batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    projected = layer.in_proj_qkv(hidden_states)
    # The conv state is the pre-convolution tail: the k columns the next row needs as left context.
    # Taking them before the transpose keeps the slice on a contiguous [batch, k, channels] block;
    # after it, the same columns are a k-element gather per channel over the whole [C, seq] tensor.
    conv_state = projected[:, -layer.conv_kernel_size:, :].transpose(1, 2)
    z = layer.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, layer.head_v_dim)
    gates = _linear_attn_gates(layer, hidden_states)
    if fusions.fused_conv:
        # The fused conv consumes the [B, T, C] projection directly and zero-pads its causal
        # window in-kernel, which is what conv1d's pad produced on this fresh sequence.
        mixed_qkv = _conv_silu_custom(layer, projected)
    else:
        mixed_qkv = F.silu(_causal_conv(layer, projected.transpose(1, 2), 0))
    out, recurrent_state = _delta_rule(layer, mixed_qkv, z, gates,
                                       fused_conv=fusions.fused_conv)
    return out, conv_state, recurrent_state


def _linear_attn_branch(layer, hidden_states, conv_state, recurrent_state, fusions,
                        need_caches=False):
    """One Gated DeltaNet layer continuing from caches; returns output and optional caches.

    The prefix graph asks for the updated caches that form its prefix cache entry; the branch and
    suffix graphs only read the output. ``conv_state`` holds the last ``k`` raw projection tokens
    of the preceding row, so the last ``k`` columns of the concatenated projection are the next
    row's cache.
    """
    batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    projected = layer.in_proj_qkv(hidden_states)
    z = layer.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, layer.head_v_dim)
    gates = _linear_attn_gates(layer, hidden_states)
    full_qkv = None
    if fusions.fused_conv_branch:
        # The op takes the k-1 left-context rows from its conv_state_in (rows 1..k-1 of the
        # [B, k, C] cache; row 0 only feeds the following step's cache), so the in-graph
        # cache concat and the k-1 dropped output rows disappear. The graph cache is
        # [B, C, k] channel-major; the transpose adapts it to the kernel's row layout. The
        # kernel's conv-state output dangles -- the next step's cache is the same fp16
        # projection tail the state graph already returns.
        mixed_qkv = _conv_silu_custom(layer, projected, cache=conv_state.transpose(1, 2))
    else:
        # conv_state holds the k columns the conv needs as left context, so prepending it and
        # dropping both padded ends yields exactly one output per new token.
        full_qkv = torch.cat([conv_state, projected.transpose(1, 2)], dim=-1).to(layer.conv1d.weight.dtype)
        mixed_qkv = F.silu(_causal_conv(layer, full_qkv, conv_state.shape[-1]))
    out, recurrent_state = _delta_rule(layer, mixed_qkv, z, gates, recurrent_state,
                                       fused_conv=fusions.fused_conv_branch)
    if not need_caches:
        return out, None, None
    if full_qkv is None:
        # The fused conv only emits the attention input; its dead cache output is replaced
        # here by the raw projection tail the state graph already uses.
        full_qkv = torch.cat([conv_state, projected.transpose(1, 2)], dim=-1).to(
            layer.conv1d.weight.dtype)
    conv_state = full_qkv[:, :, -layer.conv_kernel_size:]
    return out, conv_state, recurrent_state


def _full_attn_forward(layer, hidden_states, position_embeddings, attention_mask, fusions, past=None):
    """Full-attention layer over ``past``; returns output and this row's own (key, value)."""
    batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    head_dim = layer.head_dim
    num_heads = layer.config.num_attention_heads
    num_kv_heads = layer.config.num_key_value_heads
    qkv = layer.q_proj(hidden_states).reshape(batch_size, seq_len, -1, head_dim * 2)
    query_states, gate = torch.chunk(qkv, 2, dim=-1)
    gate = gate.reshape(batch_size, seq_len, -1)
    key_states = layer.k_proj(hidden_states).reshape(batch_size, seq_len, -1, head_dim)
    value_states = layer.v_proj(hidden_states).reshape(
        batch_size, seq_len, -1, head_dim
    ).transpose(1, 2)
    cos, sin = position_embeddings
    if fusions.fused_qk_norm_rope:
        # The kernel fuses both per-head norms and the partial RoPE over flat BSH rows with
        # NeoX half tables, the kernel's interface; the BNSD transposes
        # PromptFlashAttention needs stay outside the node.
        half = cos.shape[-1] // 2
        q_out, k_out = QkNormRopeFunction.apply(
            query_states.reshape(batch_size, seq_len, -1),
            key_states.reshape(batch_size, seq_len, -1),
            layer.q_norm.weight, layer.k_norm.weight,
            cos[..., :half], sin[..., :half], layer.q_norm.eps)
        query_states = q_out.reshape(batch_size, seq_len, -1, head_dim).transpose(1, 2)
        key_states = k_out.reshape(batch_size, seq_len, -1, head_dim).transpose(1, 2)
    else:
        query_states = layer.q_norm(query_states).transpose(1, 2)
        key_states = layer.k_norm(key_states).transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    key_delta, value_delta = key_states, value_states
    if past is not None:
        key_states = torch.cat([past[0], key_states], dim=2)
        value_states = torch.cat([past[1], value_states], dim=2)
    scaling = getattr(layer, "scaling", 1.0 / (head_dim ** 0.5))
    # The additive mask turns into the operator's bool form; -10000 is the only value the mask
    # builder writes, so any negative entry means masked. The operator takes the concatenated
    # keys and values like the eager path; the returned key/value stay the row's own delta.
    attn_output = PromptFlashAttentionFunction.apply(
        query_states, key_states, value_states, attention_mask < -1,
        num_heads, num_kv_heads, scaling)
    attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return layer.o_proj(attn_output), key_delta, value_delta


def _layer_map(layers):
    """Per decoder layer: its kind and the index of its cache slot."""
    mapping, linear_idx, full_idx = [], 0, 0
    for layer in layers:
        if layer.block_type == LINEAR_ATTENTION:
            mapping.append((LINEAR_ATTENTION, linear_idx))
            linear_idx += 1
        else:
            mapping.append(("full_attention", full_idx))
            full_idx += 1
    return mapping


class KevStateModel(torch.nn.Module):
    """State graph: one row in, the three caches the branch graph continues from out."""

    def __init__(self, text_model, fusions):
        super().__init__()
        self.text_model = text_model
        self.fusions = fusions

    def forward(self, input_ids, position_ids, attention_mask):
        """Run the state row and stack the caches.

        The MLP output's residual add is deferred to the next loop iteration: with
        ``FusionConfig.fused_add`` it fuses into that layer's input norm as one add-norm
        node. When the option is off the emitted graph is the same DAG as the straight-line
        form.
        """
        hidden_states = self.text_model.embed_tokens(input_ids)
        position_embeddings = self.text_model.rotary_emb(hidden_states, position_ids)
        caches = {"conv": [], "recurrent": [], "kv": []}
        mlp_out = None  # the previous layer's MLP output, still awaiting its residual add
        for layer in self.text_model.layers:
            if mlp_out is None:
                attn_in = layer.input_layernorm(hidden_states)
            elif self.fusions.fused_add:
                hidden_states, attn_in = _add_rms_norm(layer.input_layernorm, hidden_states,
                                                       mlp_out, self.fusions)
            else:
                hidden_states = hidden_states + mlp_out
                attn_in = layer.input_layernorm(hidden_states)
            attn_out = self._attention(layer, attn_in, position_embeddings, attention_mask, caches)
            if self.fusions.fused_add:
                hidden_states, mlp_in = _add_rms_norm(layer.post_attention_layernorm,
                                                      hidden_states, attn_out, self.fusions)
            else:
                hidden_states = hidden_states + attn_out
                mlp_in = layer.post_attention_layernorm(hidden_states)
            mlp_out = layer.mlp(mlp_in)
        # The state graph outputs caches only, so the final MLP output's residual add dangles
        # and the exporter prunes it (same dead tail as the straight-line form).
        return (torch.stack(caches["conv"]), torch.stack(caches["recurrent"]),
                torch.stack(caches["kv"]))

    def _attention(self, layer, hidden_states, position_embeddings, attention_mask, caches):
        """Dispatch one layer and record its cache."""
        if layer.block_type == LINEAR_ATTENTION:
            out, conv_state, recurrent_state = _linear_attn_state(
                layer.linear_attn, hidden_states, self.fusions)
            caches["conv"].append(conv_state)
            caches["recurrent"].append(recurrent_state)
            return out
        out, key_states, value_states = _full_attn_forward(
            layer.self_attn, hidden_states, position_embeddings, attention_mask, self.fusions)
        caches["kv"].extend([key_states, value_states])
        return out


class KevBranchModel(torch.nn.Module):
    """Branch graph: one question row continuing the state caches, out come its hidden states."""

    def __init__(self, text_model, fusions):
        super().__init__()
        self.text_model = text_model
        self.fusions = fusions
        self.layer_map = _layer_map(text_model.layers)

    def forward(self, input_ids, position_ids, attention_mask,
                past_conv_states, past_recurrent_states, past_kv_cache):
        """Run the branch row over the cached state, returning the final hidden states.

        Same deferred-residual structure as the state graph: with ``FusionConfig.fused_add``
        each residual add fuses into the norm that consumes it, and the tail pair lands in
        the final norm.
        """
        hidden_states = self.text_model.embed_tokens(input_ids)
        position_embeddings = self.text_model.rotary_emb(hidden_states, position_ids)
        mlp_out = None  # the previous layer's MLP output, still awaiting its residual add
        for index, layer in enumerate(self.text_model.layers):
            kind, slot = self.layer_map[index]
            if mlp_out is None:
                attn_in = layer.input_layernorm(hidden_states)
            elif self.fusions.fused_add:
                hidden_states, attn_in = _add_rms_norm(layer.input_layernorm, hidden_states,
                                                       mlp_out, self.fusions)
            else:
                hidden_states = hidden_states + mlp_out
                attn_in = layer.input_layernorm(hidden_states)
            if kind == LINEAR_ATTENTION:
                attn_out, _, _ = _linear_attn_branch(layer.linear_attn, attn_in,
                                                     past_conv_states[slot],
                                                     past_recurrent_states[slot],
                                                     self.fusions)
            else:
                past = (past_kv_cache[2 * slot], past_kv_cache[2 * slot + 1])
                attn_out, _, _ = _full_attn_forward(layer.self_attn, attn_in,
                                                    position_embeddings, attention_mask,
                                                    self.fusions, past)
            if self.fusions.fused_add:
                hidden_states, mlp_in = _add_rms_norm(layer.post_attention_layernorm,
                                                      hidden_states, attn_out, self.fusions)
            else:
                hidden_states = hidden_states + attn_out
                mlp_in = layer.post_attention_layernorm(hidden_states)
            mlp_out = layer.mlp(mlp_in)
        if self.fusions.fused_add:
            # The tail residual add rides inside the final norm's add-norm node; the graph
            # output is the normed value, not the carried residual.
            _, hidden_states = _add_rms_norm(self.text_model.norm, hidden_states, mlp_out,
                                             self.fusions)
        else:
            hidden_states = hidden_states + mlp_out
            hidden_states = self.text_model.norm(hidden_states)
        return hidden_states


class KevPrefixModel(torch.nn.Module):
    """Prefix graph: one row continuing past caches, out come the caches it adds.

    With a zero past (conv / recurrent zeros and one zero KV column hidden by the mask) this
    graph builds the shared state caches exactly like the state graph. With that state as past,
    it returns the row's end conv / recurrent state and only the KV its own tokens add.
    """

    def __init__(self, text_model, fusions):
        super().__init__()
        self.text_model = text_model
        self.fusions = fusions
        self.layer_map = _layer_map(text_model.layers)

    def forward(self, input_ids, position_ids, attention_mask,
                past_conv_states, past_recurrent_states, past_kv_cache):
        """Run one row over the past caches and stack the caches it leaves."""
        hidden_states = self.text_model.embed_tokens(input_ids)
        position_embeddings = self.text_model.rotary_emb(hidden_states, position_ids)
        caches = {"conv": [], "recurrent": [], "kv": []}
        mlp_out = None  # the previous layer's MLP output, still awaiting its residual add
        for index, layer in enumerate(self.text_model.layers):
            kind, slot = self.layer_map[index]
            if mlp_out is None:
                attn_in = layer.input_layernorm(hidden_states)
            elif self.fusions.fused_add:
                hidden_states, attn_in = _add_rms_norm(layer.input_layernorm, hidden_states,
                                                       mlp_out, self.fusions)
            else:
                hidden_states = hidden_states + mlp_out
                attn_in = layer.input_layernorm(hidden_states)
            if kind == LINEAR_ATTENTION:
                attn_out, conv_state, recurrent_state = _linear_attn_branch(
                    layer.linear_attn, attn_in, past_conv_states[slot],
                    past_recurrent_states[slot], self.fusions, need_caches=True)
                caches["conv"].append(conv_state)
                caches["recurrent"].append(recurrent_state)
            else:
                past = (past_kv_cache[2 * slot], past_kv_cache[2 * slot + 1])
                attn_out, key_states, value_states = _full_attn_forward(
                    layer.self_attn, attn_in, position_embeddings, attention_mask,
                    self.fusions, past)
                caches["kv"].extend([key_states, value_states])
            if self.fusions.fused_add:
                hidden_states, mlp_in = _add_rms_norm(layer.post_attention_layernorm,
                                                      hidden_states, attn_out, self.fusions)
            else:
                hidden_states = hidden_states + attn_out
                mlp_in = layer.post_attention_layernorm(hidden_states)
            mlp_out = layer.mlp(mlp_in)
        return (torch.stack(caches["conv"]), torch.stack(caches["recurrent"]),
                torch.stack(caches["kv"]))


class KevSuffixModel(torch.nn.Module):
    """Suffix graph: one row over separately supplied state KV and prefix delta KV.

    The raw branch graph takes a single past KV, so every stored prefix cache entry would carry
    a copy of the shared state KV. This graph takes the state KV and the prefix delta separately
    and concatenates them per full-attention layer, so the shared state is stored once and each
    prefix cache entry holds only its own tokens' KV.
    """

    def __init__(self, text_model, fusions):
        super().__init__()
        self.text_model = text_model
        self.fusions = fusions
        self.layer_map = _layer_map(text_model.layers)

    def forward(self, input_ids, position_ids, attention_mask, past_conv_states,
                past_recurrent_states, past_kv_cache, past_state_kv):
        """Run the suffix row over state KV + prefix delta, returning final hidden states."""
        hidden_states = self.text_model.embed_tokens(input_ids)
        position_embeddings = self.text_model.rotary_emb(hidden_states, position_ids)
        mlp_out = None  # the previous layer's MLP output, still awaiting its residual add
        for index, layer in enumerate(self.text_model.layers):
            kind, slot = self.layer_map[index]
            if mlp_out is None:
                attn_in = layer.input_layernorm(hidden_states)
            elif self.fusions.fused_add:
                hidden_states, attn_in = _add_rms_norm(layer.input_layernorm, hidden_states,
                                                       mlp_out, self.fusions)
            else:
                hidden_states = hidden_states + mlp_out
                attn_in = layer.input_layernorm(hidden_states)
            if kind == LINEAR_ATTENTION:
                attn_out, _, _ = _linear_attn_branch(
                    layer.linear_attn, attn_in, past_conv_states[slot],
                    past_recurrent_states[slot], self.fusions)
            else:
                past = (torch.cat([past_state_kv[2 * slot], past_kv_cache[2 * slot]], dim=2),
                        torch.cat([past_state_kv[2 * slot + 1], past_kv_cache[2 * slot + 1]],
                                  dim=2))
                attn_out, _, _ = _full_attn_forward(
                    layer.self_attn, attn_in, position_embeddings, attention_mask,
                    self.fusions, past)
            if self.fusions.fused_add:
                hidden_states, mlp_in = _add_rms_norm(layer.post_attention_layernorm,
                                                      hidden_states, attn_out, self.fusions)
            else:
                hidden_states = hidden_states + attn_out
                mlp_in = layer.post_attention_layernorm(hidden_states)
            mlp_out = layer.mlp(mlp_in)
        if self.fusions.fused_add:
            # The tail residual add rides inside the final norm's add-norm node; the graph
            # output is the normed value, not the carried residual.
            _, hidden_states = _add_rms_norm(self.text_model.norm, hidden_states, mlp_out,
                                             self.fusions)
        else:
            hidden_states = hidden_states + mlp_out
            hidden_states = self.text_model.norm(hidden_states)
        return hidden_states


def _causal_mask(length, past_len, dtype=torch.float16, device=None):
    """Additive causal mask for one row: [1, 1, length, past_len + length]."""
    total = past_len + length
    row = torch.arange(length, device=device).unsqueeze(1)
    col = torch.arange(total, device=device).unsqueeze(0)
    allowed = col <= (past_len + row)
    mask = torch.zeros(1, 1, length, total, dtype=dtype, device=device)
    return mask.masked_fill(~allowed[None, None], MASK_FILL)


def _dummies(args):
    """Example inputs: only the shapes matter, but the masks must be the real causal ones.

    The branch row continues a state of ``past_len`` tokens that starts at position 0, so its
    positions start at ``past_len`` and its mask has ``past_len`` prefix columns -- which is why
    ``--dummy-past-len`` defaults to ``--dummy-state-len`` rather than to an unrelated length.
    The prefix row continues the same past; the suffix row continues a state plus a prefix delta
    of ``--dummy-delta-len`` tokens, whose columns it sees as past.
    """
    device = args.device
    state_len, branch_len = args.dummy_state_len, args.dummy_branch_len
    prefix_len, delta_len = args.dummy_prefix_len, args.dummy_delta_len
    past_len = args.dummy_past_len if args.dummy_past_len is not None else state_len
    suffix_past_len = past_len + delta_len
    return {
        "state_ids": torch.randint(0, args.vocab_size, (1, state_len),
                                   dtype=torch.int64, device=device),
        "state_pos": torch.arange(state_len, device=device).unsqueeze(0),
        "state_mask": _causal_mask(state_len, 0, device=device),
        "branch_ids": torch.randint(0, args.vocab_size, (1, branch_len),
                                    dtype=torch.int64, device=device),
        "branch_pos": torch.arange(past_len, past_len + branch_len,
                                   device=device).unsqueeze(0),
        "branch_mask": _causal_mask(branch_len, past_len, device=device),
        "prefix_ids": torch.randint(0, args.vocab_size, (1, prefix_len),
                                    dtype=torch.int64, device=device),
        "prefix_pos": torch.arange(past_len, past_len + prefix_len,
                                   device=device).unsqueeze(0),
        "prefix_mask": _causal_mask(prefix_len, past_len, device=device),
        "suffix_pos": torch.arange(suffix_past_len, suffix_past_len + branch_len,
                                   device=device).unsqueeze(0),
        "suffix_mask": _causal_mask(branch_len, suffix_past_len, device=device),
        "past_conv": torch.randn(args.num_linear, 1, args.conv_dim, args.conv_kernel_size,
                                 dtype=torch.float16, device=device),
        "past_recurrent": torch.randn(args.num_linear, 1, args.num_v_heads,
                                      args.key_head_dim, args.value_head_dim, device=device),
        "past_kv": torch.randn(2 * args.num_full, 1, args.num_kv_heads, past_len,
                               args.head_dim, dtype=torch.float16, device=device),
        "delta_kv": torch.randn(2 * args.num_full, 1, args.num_kv_heads, delta_len,
                                args.head_dim, dtype=torch.float16, device=device),
    }


def _export(graph, path, spec, dynamic_axes):
    """Run the legacy exporter (the only one that understands old-style ``symbolic``).

    ``spec`` holds the example inputs plus their input/output names.
    """
    from torch.onnx import utils as onnx_utils

    print(f"--- exporting {path.name} (dummy tokens: {spec['inputs'][0].shape[-1]})")
    with torch.no_grad():
        onnx_utils.export(
            graph, spec["inputs"], str(path), input_names=spec["input_names"],
            output_names=spec["output_names"], opset_version=14,
            do_constant_folding=True, dynamic_axes=dynamic_axes,
        )


def _check_custom_nodes(path, expected, pure_norm_op):
    """Fail the export when a Custom operator is missing, duplicated, or left half-fused.

    ``expected`` is exact for the operators whose count is structural: the delta rule is one per
    linear-attention layer, ``L2Normalize`` two per linear-attention layer, ``Swish`` one per
    live MLP, and the gated ``RmsNorm`` one per live linear-attention layer (the state graph
    drops the norm of a last layer that is a linear one: only its recurrent state is used, and
    the norm plus ``out_proj`` after the rule feed nothing). The pure norm
    (``pure_norm_op``) is not -- the exporter drops nodes that never reach an output, so the
    state graph keeps 102
    of the model's 105 norms (the closing norm and the last layer's dead q_norm and
    post-attention norm disappear). What must hold instead is that every norm was fused: no
    eager chain is left, and ``Pow`` / ``ReduceMean`` do not appear at all.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    counts, leftover = {}, {}
    for node in model.graph.node:
        if node.op_type == "Custom":
            for attr in node.attribute:
                if attr.name == "type":
                    name = attr.s.decode()
                    counts[name] = counts.get(name, 0) + 1
        elif node.op_type in ("Pow", "ReduceMean"):
            leftover[node.op_type] = leftover.get(node.op_type, 0) + 1
    print(f"    {path.name}: {dict(sorted(counts.items()))}, "
          f"eager norm ops left: {dict(sorted(leftover.items()))}")
    # The pure norm is pruned per output, so its count is not structural: only require that
    # it is present and that no eager chain is left behind.
    wanted = {name: count for name, count in expected.items()
              if count and name != pure_norm_op}
    found = {name: count for name, count in counts.items() if name != pure_norm_op}
    if found != wanted or leftover or counts.get(pure_norm_op, 0) == 0:
        raise SystemExit(
            f"{path.name}: expected every RMSNorm fused with Custom nodes {wanted},"
            f" found {counts}, leftover norm ops {leftover}")


def _dynamic_axes():
    """Symbolic sequence axes of the four graphs."""
    state = {"input_ids": {1: "seq_len"}, "position_ids": {1: "seq_len"},
             "attention_mask": {2: "seq_len", 3: "seq_len"},
             "present_kv_cache": {3: "seq_len"}}
    branch = {"input_ids": {1: "branch_len"}, "position_ids": {1: "branch_len"},
              "attention_mask": {2: "branch_len", 3: "total_len"},
              "past_kv_cache": {3: "past_len"}, "last_hidden_state": {1: "branch_len"}}
    prefix = {"input_ids": {1: "prefix_len"}, "position_ids": {1: "prefix_len"},
              "attention_mask": {2: "prefix_len", 3: "total_len"},
              "past_kv_cache": {3: "state_len"}, "present_kv_cache": {3: "prefix_len"}}
    suffix = {"input_ids": {1: "branch_len"}, "position_ids": {1: "branch_len"},
              "attention_mask": {2: "branch_len", 3: "total_len"},
              "past_kv_cache": {3: "delta_len"}, "past_state_kv": {3: "state_len"},
              "last_hidden_state": {1: "branch_len"}}
    return state, branch, prefix, suffix


def _graph_specs(dummies):
    """Example inputs and I/O names of every graph, keyed by graph name."""
    return {
        "state": {
            "inputs": (dummies["state_ids"], dummies["state_pos"], dummies["state_mask"]),
            "input_names": ["input_ids", "position_ids", "attention_mask"],
            "output_names": ["present_conv_states", "present_recurrent_states",
                             "present_kv_cache"],
        },
        "branch": {
            "inputs": (dummies["branch_ids"], dummies["branch_pos"], dummies["branch_mask"],
                       dummies["past_conv"], dummies["past_recurrent"], dummies["past_kv"]),
            "input_names": ["input_ids", "position_ids", "attention_mask",
                            "past_conv_states", "past_recurrent_states", "past_kv_cache"],
            "output_names": ["last_hidden_state"],
        },
        "prefix": {
            "inputs": (dummies["prefix_ids"], dummies["prefix_pos"], dummies["prefix_mask"],
                       dummies["past_conv"], dummies["past_recurrent"], dummies["past_kv"]),
            "input_names": ["input_ids", "position_ids", "attention_mask",
                            "past_conv_states", "past_recurrent_states", "past_kv_cache"],
            "output_names": ["present_conv_states", "present_recurrent_states",
                             "present_kv_cache"],
        },
        "suffix": {
            "inputs": (dummies["branch_ids"], dummies["suffix_pos"], dummies["suffix_mask"],
                       dummies["past_conv"], dummies["past_recurrent"], dummies["delta_kv"],
                       dummies["past_kv"]),
            "input_names": ["input_ids", "position_ids", "attention_mask", "past_conv_states",
                            "past_recurrent_states", "past_kv_cache", "past_state_kv"],
            "output_names": ["last_hidden_state"],
        },
    }


def _expected_custom_nodes(kind, args, fusions):
    """Exact non-pure Custom node counts for one exported graph.

    The state and prefix graphs output caches, not hidden states, so their last layer's MLP
    is dead code -- and so is that layer's attention when it is a full-attention one, whose
    KV cache comes from the projections before the attention itself. Branch and suffix keep
    every layer. When that dead last layer is a linear one, the gated norm after the delta
    rule goes with it: the rule still runs for the recurrent cache, but nothing reads its
    output.
    """
    cache_only = kind in ("state", "prefix")
    live_linear = args.num_linear - (args.last_linear if cache_only else 0)
    expected = {INNER_CHUNK_GATED_DELTA_RULE_OP: args.num_linear,
                RMS_NORM_OP: 0 if fusions.fused_gated_norm else live_linear,
                SWISH_OP: args.num_layers - int(cache_only),
                PROMPT_FLASH_ATTENTION_OP: args.num_full - (
                    args.last_full if cache_only else 0),
                L2_NORMALIZE_OP: 2 * args.num_linear}
    if fusions.fused_gated_norm:
        expected[GATED_NORM_OP] = live_linear
    if fusions.fused_qk_norm_rope:
        # Unlike the attention op, this node stays live in the cache-only graphs' dead last
        # layer: the KV cache stores k after its norm and rotary, so k_out is consumed
        # even when the attention itself is pruned.
        expected[QK_NORM_ROPE_OP] = args.num_full
    conv_fused = fusions.fused_conv if kind == "state" else fusions.fused_conv_branch
    if conv_fused:
        expected[FUSED_CAUSAL_CONV_SILU_OP] = args.num_linear
    if fusions.fused_add:
        # One node per post-attention pair plus one per input pair after the first layer.
        # The cache-only graphs' dead last layer prunes its own sites (2N-2); the hidden
        # graphs' tail pair lands in the final norm (2N).
        expected[fusions.add_norm_op] = 2 * args.num_layers - (2 if cache_only else 0)
    if fusions.inner_gemma:
        # Sites the add fusion leaves as pure norms: the first layer's input norm always
        # (no residual waiting), plus all layer norms and the final norm when the add fusion
        # is off. The per-head q/k norms stay live in the cache-only graphs even on their
        # dead last layer, because the KV cache consumes k after them.
        pure = 1 if fusions.fused_add else 2 * args.num_layers + (-1 if cache_only else 1)
        if not fusions.fused_qk_norm_rope:
            pure += 2 * args.num_full
        expected[INNER_GEMMA_RMS_NORM_OP] = expected.get(INNER_GEMMA_RMS_NORM_OP, 0) + pure
    return expected


def export_graphs(models, dummies, args, fusions=None):
    """Export the selected graphs, one subdirectory each, and check Custom node counts.

    The graphs must not share a directory: each writes its large weights as external data
    files named after the tensor, and graphs with the same shapes reuse the same traced MatMul
    numbers, so one export would silently overwrite another's weights. ``fusions`` defaults to
    every fusion on; pass a :class:`FusionConfig` to A/B a fallback chain.
    """
    fusions = FusionConfig() if fusions is None else fusions
    graphs = list(dict.fromkeys(args.graphs))
    specs = _graph_specs(dummies)
    axes = dict(zip(("state", "branch", "prefix", "suffix"), _dynamic_axes()))
    paths = {}
    for kind in graphs:
        path = args.output_dir / kind / f"kev_{kind}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        _export(models[kind], path, specs[kind], axes[kind])
        paths[kind] = path
    for kind in graphs:
        expected = _expected_custom_nodes(kind, args, fusions)
        _check_custom_nodes(paths[kind], expected, fusions.gemma_norm_op)


def _model_meta(text_model, args):
    """Fill the shape constants the dummy caches need from the loaded config."""
    config = text_model.config
    args.num_layers = len(config.layer_types)
    args.num_linear = sum(1 for kind in config.layer_types if kind == LINEAR_ATTENTION)
    args.num_full = args.num_layers - args.num_linear
    args.last_full = int(config.layer_types[-1] != LINEAR_ATTENTION)
    args.last_linear = int(config.layer_types[-1] == LINEAR_ATTENTION)
    linear = next(layer.linear_attn for layer in text_model.layers
                  if layer.block_type == LINEAR_ATTENTION)
    args.conv_dim = linear.conv_dim
    args.conv_kernel_size = linear.conv_kernel_size
    args.num_v_heads = linear.num_v_heads
    args.key_head_dim = linear.head_k_dim
    global KEY_HEAD_DIM
    KEY_HEAD_DIM = linear.head_k_dim
    args.value_head_dim = linear.head_v_dim
    args.num_kv_heads = config.num_key_value_heads
    args.head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads)
    args.vocab_size = config.vocab_size


def parse_args(argv=None):
    """Command line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", type=Path, required=True,
                        help="merged fp32 checkpoint directory (scripts/merge_lora.py output)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/onnx"))
    parser.add_argument("--graphs", nargs="+", choices=("state", "branch", "prefix", "suffix"),
                        default=["state", "branch"],
                        help="graphs to export; prefix/suffix is the optional split form")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dummy-state-len", type=int, default=64)
    parser.add_argument("--dummy-branch-len", type=int, default=16)
    parser.add_argument("--dummy-past-len", type=int, default=None,
                        help="cache length for branch / prefix traces "
                             "(default: --dummy-state-len)")
    parser.add_argument("--dummy-prefix-len", type=int, default=16,
                        help="prefix row length for the prefix trace")
    parser.add_argument("--dummy-delta-len", type=int, default=16,
                        help="prefix delta KV length for the suffix trace")
    args = parser.parse_args(argv)
    if any(length < 1 for length in (args.dummy_state_len, args.dummy_branch_len,
                                     args.dummy_prefix_len, args.dummy_delta_len)):
        parser.error("dummy lengths must be positive")
    if args.dummy_past_len is not None and args.dummy_past_len < 1:
        parser.error("--dummy-past-len must be positive")
    return args


def main(argv=None, fusions=None):
    """Load the merged checkpoint in fp16 and export the selected graphs."""
    args = parse_args(argv)
    fusions = FusionConfig() if fusions is None else fusions
    if fusions.flat_linear:
        _install_flat_linear()
    _install_norm_ops(fusions)
    merged = args.merged.expanduser().resolve()
    if not (merged / "config.json").is_file():
        raise SystemExit(
            f"--merged is not a local checkpoint directory: {args.merged}\n"
            f"  resolved against the current directory ({Path.cwd()}) to {merged}\n"
            "  pass the directory written by scripts/merge_lora.py; a path that does not\n"
            "  exist is treated by transformers as a Hub repo id, and loading then fails\n"
            "  with a network error against huggingface.co")
    print(f"--- loading merged checkpoint: {merged}")
    text_model = AutoModelForCausalLM.from_pretrained(
        str(merged), dtype=torch.float16, local_files_only=True).model
    text_model.eval().to(args.device)
    _model_meta(text_model, args)
    _install_mlp_ops(text_model)
    classes = {"state": KevStateModel, "branch": KevBranchModel,
               "prefix": KevPrefixModel, "suffix": KevSuffixModel}
    models = {kind: classes[kind](text_model, fusions).to(args.device).eval()
              for kind in dict.fromkeys(args.graphs)}
    export_graphs(models, _dummies(args), args, fusions)
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
