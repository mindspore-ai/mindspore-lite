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
# torch.nn.functional members are callable; pylint mis-reports them.
# The torch.autograd.Function shims below must match the base-class contract
# that pylint cannot see through torch's C-level definitions.
# pylint: disable=not-callable,abstract-method,arguments-differ
"""
Export Qwen3.5-4B model to ONNX format.

Qwen3.5-4B is a multimodal VL model with hybrid linear attention
(GatedDeltaNet) and full attention architecture. The export splits
the model into three ONNX files:
  - Vision Tower (dynamic patch axis, host-side position tensors)
  - LLM Prefill (host-merged inputs_embeds, dynamic sequence axis)
  - LLM Decode (fixed 4608 KV capacity, recurrent states + KV cache)
"""

import sys
import argparse
import gc
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import torch._dynamo

    torch._dynamo.disable()
except Exception:
    pass

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError:
    print("Error: transformers package not found or version too low.")
    print("Please install: pip install --upgrade transformers")
    sys.exit(1)


# Both SoC profiles share the prefill linear-attention operator, which comes
# from the mslite_custom_ops vendor:
#   - InnerChunkGatedDeltaRule  (prefill linear attention)
# The Decode linear-attention operator depends on --soc:
#   - Ascend 300IDUO: vendor RecurrentGatedDeltaRule (FP16)
#   - Atlas 800I A2: CANN built-in RecurrentGatedDeltaRule (BF16)
# Ascend 300IDUO additionally uses the vendor InnerBatchMatMul (selected prefill
# projections; 1.3~1.8x faster than BatchMatMulV3, prefill 512 ~8% end-to-end;
# decode keeps the built-in matmul because the op requires M/K/N to be
# 16-aligned).  The matching vendor must be installed before conversion.
#
# Graph shapes are fixed by design:
#   - Vision tower: dynamic patch axis, one model for 128/256/512 px.
#   - Prefill: host-merged ``inputs_embeds`` + dynamic sequence gears.
#   - Decode: fixed 4608 KV capacity.
#
# Export always runs on CPU.  The two trace sizes are placeholders that keep
# the traced graph valid; the dynamic axes accept every runtime gear.
EXPORT_DEVICE = "cpu"
TRACE_SEQ_LEN = 512
VISION_TRACE_IMAGE_SIZE = 512

# Target SoC profile.  Both profiles export the same three graphs; they differ
# in which CANN implementation runs behind each attention stage and in the
# recurrent-cache contract the Prefill -> Decode handover follows.
#   - Ascend 300IDUO: full attention is plain matmul, the recurrent cache
#     is FP32 in the model's [NV, DK, DV] layout, and the IFA cache is expanded
#     from GQA to MHA because the Ascend 300IDUO tiler rejects GQA at head_dim=256.
#   - Atlas 800I A2: full attention uses the CANN PromptFlashAttention
#     built-in, Decode uses the CANN built-in RecurrentGatedDeltaRule (BF16),
#     IFA reads the compact GQA cache, and the recurrent cache stays in the
#     kernel's own [NV, DV, DK] FP16 layout so Decode never transposes it.
SOC_VERSION = "300IDUO"
# InnerBatchMatMul is an Ascend 300IDUO vendor kernel; Atlas 800I A2 keeps the built-in matmul.
USE_INNER_BMM = True
USE_PFA = False
# The Decode graph reads the last Prefill logit only, so an Atlas 800I A2 Prefill has no
# reason to project every position through the 248K-wide vocabulary.
PREFILL_LAST_LOGITS = False
USE_IFA_GQA = False
STATE_KERNEL_LAYOUT = False
# Column-chunk count for the lm_head projection, see _project_vocab().
LM_HEAD_CHUNKS = 1
# Emit RecurrentGatedDeltaRule for the CANN built-in (BF16) instead of the
# vendor kernel (FP16), see _recurrent_gated_delta_rule_custom().
RGDR_BUILTIN = False

PFA_OP = "PromptFlashAttention"
# "No window limit" for PromptFlashAttention's pre_tokens/next_tokens.  The
# operator defaults truncate cross-attention past 64 key columns; with both
# windows open only the explicit mask decides visibility.
INT_MAX = 2147483647


def _l2norm(x, dim=-1, eps=1e-6):
    """
    L2 normalize the input tensor.
    """
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _project_vocab(lm_head, hidden_states, chunks):
    """Project hidden states to logits, optionally in vocabulary chunks.

    The single ``[1, 1, hidden] x [hidden, vocab]`` GEMM is the Decode hot spot
    on Atlas 800I A2: the graph keeps its weight in plain ND and reaches only about
    76 GB/s, while the same product split into narrower GEMMs runs at the
    ~600 GB/s the layer matmuls already achieve.  Splitting is purely an
    export-time shape change - the concatenated logits are unchanged.
    """
    if chunks <= 1:
        return lm_head(hidden_states)
    weight, bias = lm_head.weight, lm_head.bias
    vocab = weight.shape[0]
    step = -(-vocab // chunks)
    parts = []
    for start in range(0, vocab, step):
        stop = min(start + step, vocab)
        part_bias = None if bias is None else bias[start:stop]
        parts.append(F.linear(hidden_states, weight[start:stop], part_bias))
    return torch.cat(parts, dim=-1)


def _make_additive_causal_mask(attention_mask, q_len, k_len, past_len, dtype):
    """
    Make additive causal mask for the attention layer.
    """
    mask_value = torch.finfo(dtype).min
    ar_q = torch.arange(q_len, device=attention_mask.device)
    ar_k = torch.arange(k_len, device=attention_mask.device)
    causal = ar_k[None, :] > (past_len + ar_q[:, None])
    causal = causal.to(dtype) * mask_value
    causal = causal[None, None, :, :].expand(attention_mask.shape[0], 1, q_len, k_len)
    padding = (1.0 - attention_mask.to(dtype)) * mask_value
    padding = padding[:, None, None, :]
    return causal + padding


def _make_bool_causal_mask(attention_mask, q_len, k_len, past_len):
    """Bool mask for PromptFlashAttention: True means masked.

    PromptFlashAttention takes the visibility mask directly, so the additive
    -10000 form (and its fp16 overflow risk when causal and padding both
    apply) is avoided entirely.
    """
    ar_q = torch.arange(q_len, device=attention_mask.device)
    ar_k = torch.arange(k_len, device=attention_mask.device)
    allowed = ar_k[None, :] <= (past_len + ar_q[:, None])
    allowed = allowed[None, None, :, :] & attention_mask.to(torch.bool)[:, None, None, :]
    return ~allowed


def _chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                            output_final_state=False, use_qk_l2norm_in_kernel=False):
    """
    Chunk gated delta rule for the attention layer.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2)
            @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class InnerChunkGatedDeltaRuleFunction(torch.autograd.Function):
    """Export the seven-input InnerChunkGatedDeltaRule Custom operator.

    Both SoC profiles use this operator: the vendor ships one implementation
    per chip under the same name (``ascend_a2`` and ``ascend_300iduo``), so
    nothing here depends on --soc.
    """

    @staticmethod
    def forward(ctx, query, key, value, beta, state, actual_seq_lengths, g_decay):
        """Run the PyTorch reference implementation used while tracing."""
        del ctx, actual_seq_lengths
        if torch.onnx.is_in_onnx_export():
            token_count, num_v_heads, value_dim = (int(v) for v in value.shape)
            return (value.new_empty((token_count, num_v_heads, value_dim)),
                    state.new_empty(tuple(state.shape)))
        batch_size = state.shape[0]
        sequence_length = query.shape[0] // batch_size
        num_key_heads = query.shape[1]
        num_value_heads = value.shape[1]
        key_dim = query.shape[2]
        value_dim = value.shape[2]
        query_4d = query.reshape(
            batch_size, sequence_length, num_key_heads, key_dim
        )
        key_4d = key.reshape(
            batch_size, sequence_length, num_key_heads, key_dim
        )
        value_4d = value.reshape(
            batch_size, sequence_length, num_value_heads, value_dim
        )
        beta_3d = beta.reshape(batch_size, sequence_length, num_value_heads)
        g_3d = g_decay.reshape(batch_size, sequence_length, num_value_heads)
        if num_value_heads > num_key_heads:
            repeat = num_value_heads // num_key_heads
            query_4d = query_4d.repeat_interleave(repeat, dim=2)
            key_4d = key_4d.repeat_interleave(repeat, dim=2)
        state_model = state.transpose(-2, -1).contiguous().float()
        out, final_state = _chunk_gated_delta_rule(
            query_4d,
            key_4d,
            value_4d,
            g=g_3d,
            beta=beta_3d,
            chunk_size=64,
            initial_state=state_model,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        out = out.reshape(-1, num_value_heads, value_dim).to(torch.float16)
        final_state = final_state.transpose(-2, -1).contiguous().to(torch.float16)
        return out, final_state

    @staticmethod
    def symbolic(graph, query, key, value, beta, state, actual_seq_lengths, g_decay):
        """Export InnerChunkGatedDeltaRule as an ONNX Custom node."""
        scale_value = 1.0 / (128.0 ** 0.5)
        out, final_state = graph.op(
            "Custom",
            query,
            key,
            value,
            beta,
            state,
            actual_seq_lengths,
            g_decay,
            type_s="InnerChunkGatedDeltaRule",
            input_names_s=[
                "query", "key", "value", "beta", "initial_state",
                "actual_seq_lengths", "g",
            ],
            optional_input_names_s=["g"],
            output_names_s=["out", "final_state"],
            output_num_i=2,
            input_index_i=list(range(7)),
            scale_value_f=scale_value,
            dtype_i=10,
            outputs=2,
        )
        out.setType(value.type().with_dtype(torch.float16))
        final_state.setType(state.type().with_dtype(torch.float16))
        return out, final_state


def _chunk_gated_delta_rule_custom(query, key, value, g, beta, initial_state=None,
                                   output_final_state=False,
                                   use_qk_l2norm_in_kernel=False):
    """Qwen3.5 adapter for the seven-input InnerChunkGatedDeltaRule Custom operator.

    Prefill linear attention on both SoC profiles uses this operator; only the
    cache layout and dtype it hands back depend on --soc.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)

    batch_size, sequence_length, num_key_heads, key_dim = query.shape
    num_value_heads = value.shape[2]
    value_dim = value.shape[3]
    token_count = batch_size * sequence_length
    query_flat = query.reshape(token_count, num_key_heads, key_dim).contiguous().half()
    key_flat = key.reshape(token_count, num_key_heads, key_dim).contiguous().half()
    value_flat = value.reshape(
        token_count, num_value_heads, value_dim
    ).contiguous().half()
    beta_flat = beta.reshape(token_count, num_value_heads).contiguous().half()
    g_flat = g.reshape(token_count, num_value_heads).contiguous().float()

    if initial_state is None:
        state_custom = torch.zeros(
            batch_size, num_value_heads, value_dim, key_dim,
            dtype=torch.float16, device=query.device,
        )
    else:
        state_custom = initial_state.transpose(-2, -1).contiguous().half()
    query_shape = torch.onnx.operators.shape_as_tensor(query)
    actual_seq_lengths = query_shape[1:2].to(torch.int32).expand(batch_size)
    core_attn_out, state_out = InnerChunkGatedDeltaRuleFunction.apply(
        query_flat,
        key_flat,
        value_flat,
        beta_flat,
        state_custom,
        actual_seq_lengths,
        g_flat,
    )
    core_attn_out = core_attn_out.reshape(
        batch_size, sequence_length, num_value_heads, value_dim
    ).to(initial_dtype)
    # Reshape to a constant rank before transposing: the dynamic-shape GE pass
    # cannot infer the rank of a Custom output, and a following Transpose then
    # fails shape inference ("perm has wrong value[0]").
    state_out = state_out.reshape(-1, num_value_heads, value_dim, key_dim)
    state_out = state_out.transpose(-2, -1).contiguous().float()
    if not output_final_state:
        state_out = None
    return core_attn_out, state_out


def _recurrent_gated_delta_rule(query, key, value, g, beta, initial_state,
                                output_final_state=False, use_qk_l2norm_in_kernel=False):
    """
    Recurrent gated delta rule for the attention layer.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(value)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class RecurrentGatedDeltaRuleFunction(torch.autograd.Function):
    """Export RecurrentGatedDeltaRule as an Ascend Custom node.

    Two implementations share this OpDef: the mslite_custom_ops vendor kernel
    (FP16, used by Ascend 300IDUO) and the Atlas 800I A2 CANN built-in (BF16).
    Both store the recurrent matrix as [B, NV, DV, DK], while the HuggingFace
    Qwen3.5 implementation stores it as [B, NV, DK, DV]; the caller performs the
    layout conversions and returns the cache in the precision its profile
    declares: FP32 for Ascend 300IDUO, FP16 for Atlas 800I A2.
    """

    @staticmethod
    def forward(ctx, query, key, value, beta, state, actual_seq_lengths,
                ssm_state_indices, g_decay, num_accepted_tokens):
        """Run the PyTorch reference implementation used during ONNX export."""
        del ctx, ssm_state_indices, num_accepted_tokens
        scale_value = 1.0 / (128.0 ** 0.5)
        query_fp32 = query.float()
        key_fp32 = key.float()
        value_fp32 = value.float()
        beta_fp32 = beta.float()
        state_fp32 = state.float().clone()
        decay_fp32 = g_decay.float().exp()

        token_count, num_key_heads, _ = query_fp32.shape
        num_value_heads = value_fp32.shape[1]
        result = torch.zeros_like(value_fp32)
        seq_start = 0
        for batch_idx in range(actual_seq_lengths.numel()):
            seq_len = int(actual_seq_lengths[batch_idx].item())
            seq_end = min(seq_start + seq_len, token_count)
            for value_head in range(num_value_heads):
                key_head = value_head // (num_value_heads // num_key_heads)
                recurrent = state_fp32[batch_idx, value_head]
                for token_idx in range(seq_start, seq_end):
                    recurrent = recurrent * decay_fp32[token_idx, value_head]
                    key_t = key_fp32[token_idx, key_head]
                    query_t = query_fp32[token_idx, key_head] * float(scale_value)
                    delta = value_fp32[token_idx, value_head] - recurrent @ key_t
                    delta = delta * beta_fp32[token_idx, value_head]
                    recurrent = recurrent + torch.outer(delta, key_t)
                    result[token_idx, value_head] = recurrent @ query_t
                state_fp32[batch_idx, value_head] = recurrent
            seq_start = seq_end
        return result.to(value.dtype), state_fp32.to(state.dtype)

    @staticmethod
    def symbolic(graph, query, key, value, beta, state, actual_seq_lengths,
                 ssm_state_indices, g_decay, num_accepted_tokens):
        """Export RecurrentGatedDeltaRule as an ONNX Custom node."""
        scale_value = 1.0 / (128.0 ** 0.5)
        # The CANN built-in is a BF16 kernel; the vendor one is FP16. MindSpore
        # TypeId 42 is Float16 and 45 is BFloat16, ONNX TensorProto 10 is
        # FLOAT16 and 16 is BFLOAT16.
        out_type = 45 if RGDR_BUILTIN else 42
        onnx_dtype = 16 if RGDR_BUILTIN else 10
        out, state_out = graph.op(
            "Custom",
            query, key, value, beta, state, actual_seq_lengths,
            ssm_state_indices, g_decay, num_accepted_tokens,
            type_s="RecurrentGatedDeltaRule",
            input_names_s=[
                "query", "key", "value", "beta", "state",
                "actual_seq_lengths", "ssm_state_indices", "g", "gk",
                "num_accepted_tokens",
            ],
            # Keep the exported GE IR signature aligned with the registered
            # Ascend 300IDUO OpDef.  These optional inputs are still supplied below;
            # only gk is absent from this model adapter.
            optional_input_names_s=["g", "gk", "num_accepted_tokens"],
            input_index_i=[0, 1, 2, 3, 4, 5, 6, 7, 9],
            # Must match the names registered in recurrent_gated_delta_rule_def.cpp.
            output_names_s=["out", "state"],
            output_num_i=2,
            scale_value_f=scale_value,
            # Lite's Ascend Custom mapper falls back to the first input dtype
            # when a graph contains more than one Custom type, so keep the
            # public kernel boundary uniform. The recurrent math stays FP32
            # inside the kernel and the model casts the cache back below.
            output_types_i=[out_type, out_type],
            outputs_shape_s="3,-1,32,128,4,-1,32,128,128,",
            # Keep this attribute and the value metadata aligned with the
            # registered GE output contract.
            dtype_i=onnx_dtype,
            outputs=2,
        )
        # Both kernels do their recurrent arithmetic in FP32 but expose the
        # kernel dtype at the graph boundary: FP16 for the vendor kernel, BF16
        # for the CANN built-in.
        out.setType(value.type().with_dtype(
            torch.bfloat16 if RGDR_BUILTIN else torch.float16))
        state_out.setType(state.type().with_dtype(
            torch.bfloat16 if RGDR_BUILTIN else torch.float16))
        return out, state_out


def _recurrent_gated_delta_rule_custom(query, key, value, g, beta, initial_state,
                                       output_final_state=False,
                                       use_qk_l2norm_in_kernel=False):
    """Qwen3.5 adapter for the RGDR Custom operator."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        # Neither kernel implements Q/K L2 normalization.
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)

    batch_size, sequence_length, num_key_heads, key_dim = query.shape
    num_value_heads = value.shape[2]
    value_dim = value.shape[3]
    token_count = batch_size * sequence_length

    # The registered schemas accept one floating type for Q/K/V/beta/state even
    # when the surrounding model is exported with --dtype fp32 (FP16 for the
    # vendor kernel, BF16 for the CANN built-in).
    op_dtype = torch.bfloat16 if RGDR_BUILTIN else torch.float16
    query_flat = query.reshape(token_count, num_key_heads, key_dim).to(op_dtype).contiguous()
    key_flat = key.reshape(token_count, num_key_heads, key_dim).to(op_dtype).contiguous()
    value_flat = value.reshape(token_count, num_value_heads, value_dim).to(op_dtype).contiguous()
    beta_flat = beta.reshape(token_count, num_value_heads).to(op_dtype).contiguous()
    g_flat = g.reshape(token_count, num_value_heads).float().contiguous()

    # Custom kernel layout is [B, NV, DV, DK] and its state input is FP16. The
    # Ascend 300IDUO graph keeps its cache in FP32 and casts at the kernel boundary; the
    # Atlas 800I A2 profile keeps the cache in the kernel dtype/layout instead. The
    # built-in wants BF16, so only that path casts any further.
    state_custom = initial_state
    if not STATE_KERNEL_LAYOUT:
        state_custom = initial_state.transpose(-2, -1).contiguous()
    state_custom = state_custom.to(op_dtype)
    actual_seq_lengths = torch.full(
        (batch_size,), sequence_length, dtype=torch.int32, device=query.device
    )
    # The RGDR Decode export is fixed to batch one and a single token below,
    # so every token reads and updates state slot 0.  Keep this input constant:
    # exporting arange(...).repeat_interleave(...) produces an ONNX OneHot
    # subgraph that MindSpore Lite 2.9 cannot map for Ascend conversion.
    ssm_state_indices = torch.zeros(
        token_count, dtype=torch.int32, device=query.device
    )
    num_accepted_tokens = torch.full(
        (batch_size,), sequence_length, dtype=torch.int32, device=query.device
    )
    core_attn_out, state_out = RecurrentGatedDeltaRuleFunction.apply(
        query_flat, key_flat, value_flat, beta_flat, state_custom,
        actual_seq_lengths, ssm_state_indices, g_flat, num_accepted_tokens,
    )
    core_attn_out = core_attn_out.reshape(
        batch_size, sequence_length, num_value_heads, value_dim
    ).to(initial_dtype)
    # Keep an explicit constant-rank Reshape before the transpose: GE's
    # dynamic-shape pass cannot infer the rank of a Custom output, which makes
    # the following Transpose fail shape inference.
    state_out = state_out.reshape(-1, num_value_heads, value_dim, key_dim)
    # The Atlas 800I A2 profile keeps the model-facing cache in the FP16 the Decode
    # graph takes, so the round trip through the graph boundary stays loss-free;
    # Ascend 300IDUO keeps the original FP32 cache.
    if not STATE_KERNEL_LAYOUT:
        state_out = state_out.transpose(-2, -1).contiguous()
    if RGDR_BUILTIN or SOC_VERSION == "Atlas800IA2":
        state_out = state_out.to(torch.float16)
    else:
        state_out = state_out.float()
    if not output_final_state:
        state_out = None
    return core_attn_out, state_out


class InnerBatchMatMulFunction(torch.autograd.Function):
    """Export y = x1 @ x2 as the Ascend 300IDUO InnerBatchMatMul Custom operator."""

    @staticmethod
    def forward(ctx, x1, x2):
        """Reference implementation used while tracing.

        During ONNX tracing only the output shape/dtype is consumed (the graph
        comes from ``symbolic``), and fp16 CPU matmul is very slow.  Return an
        uninitialized tensor of the right shape to keep tracing fast.
        """
        del ctx
        if torch.onnx.is_in_onnx_export():
            batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
            return x1.new_empty(
                tuple(batch_shape) + (x1.shape[-2], x2.shape[-1])
            )
        return torch.matmul(x1, x2)

    @staticmethod
    def symbolic(graph, x1, x2):
        """Export the Custom node consumed by the mslite Ascend backend."""
        x1_sizes = x1.type().sizes()
        x2_sizes = x2.type().sizes()
        x1_dim = x1.type().dim()
        x2_dim = x2.type().dim()
        if x1_dim is None or x2_dim is None or x1_dim < 2 or x2_dim < 2:
            raise ValueError("InnerBatchMatMul requires rank >= 2 tensors")
        batch_rank = max(x1_dim, x2_dim) - 2
        # The prefill graph is compiled per sequence gear; keep M dynamic so the
        # same Custom node is valid for 32/512/1024/2048.  Some activations only
        # have a known rank during tracing, so unknown dims fall back to -1.
        if x1_sizes is not None and len(x1_sizes) == x1_dim:
            batch_dims = list(x1_sizes[:-2])
            m_dim = x1_sizes[-2]
        else:
            batch_dims = [-1] * batch_rank
            m_dim = -1
        n_dim = x2_sizes[-1] if (x2_sizes is not None and len(x2_sizes) == x2_dim) else -1
        out_sizes = batch_dims + [m_dim, n_dim]
        attr_dims = batch_dims + [-1, n_dim]
        out = graph.op(
            "Custom",
            x1,
            x2,
            type_s="InnerBatchMatMul",
            # No bias: encode the node with two inputs only.  The optional
            # three-slot encoding (input_index/optional_input_names) makes the
            # ONNX converter materialize a placeholder bias whose type/shape
            # breaks GE inference for the N=32 projections.
            input_names_s=["x1", "x2"],
            output_names_s=["y"],
            outputs_shape_s=",".join(str(v) for v in [len(attr_dims)] + attr_dims),
            output_num_i=1,
            # Lite's Ascend Custom mapper picks the first input dtype when a graph
            # has several Custom types; pin the output dtype to FP16.
            dtype_i=10,
        )
        out.setType(x1.type().with_sizes(out_sizes))
        return out


def _attach_inner_bmm_weights(module):
    """Attach transposed fp16 weights for the projections InnerBMM accelerates.

    Per the operator's per-shape study (tools/custom_kernels/.../inner_batch_matmul
    README section 4), only a subset of prefill projections is faster than the
    built-in BatchMatMulV3: mlp gate/up/down, both o_proj, in_proj_z and the
    small-N k/v projections.  q_proj / in_proj_qkv (N=8192) stay built-in, as do
    in_proj_a / in_proj_b (N=32: slower at seq=256 and the converter's GE
    dynamic-shape inference fails for that gear) and lm_head.
    """
    for layer in module.layers:
        projections = [
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ]
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is not None:
            # in_proj_a / in_proj_b are N=32: they are slower at seq=256 and
            # the ONNX converter's GE dynamic-shape inference fails for that
            # gear, so keep them on the built-in path.
            projections += [
                linear_attn.in_proj_z,
                linear_attn.out_proj,
            ]
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is not None:
            projections += [
                self_attn.k_proj,
                self_attn.v_proj,
                self_attn.o_proj,
            ]
        for sub in projections:
            if sub.weight.dtype != torch.float16 or sub.bias is not None:
                continue
            if hasattr(sub, "_inner_bmm_weight"):
                continue
            sub.register_buffer(
                "_inner_bmm_weight",
                sub.weight.detach().t().contiguous(),
                persistent=False,
            )


def _bmm_linear(layer, x):
    """Linear projection through InnerBatchMatMul when the shape is eligible."""
    if not hasattr(layer, "_inner_bmm_weight") or x.dtype != torch.float16:
        return layer(x)
    return InnerBatchMatMulFunction.apply(x, layer._inner_bmm_weight)


def _add_inner_bmm_value_info(onnx_path):
    """Record FP16 outputs for the InnerBatchMatMul Custom nodes.

    The ONNX exporter emits no value_info for Custom outputs.  Without it the
    converter defaults those tensors to FP32, which breaks same-dtype Concat
    nodes (e.g. the KV-cache stack).  Write the dtype/shape explicitly so the
    graph type inference propagates FP16 to every consumer.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    existing = {value.name for value in model.graph.value_info}
    changed = False
    for node in model.graph.node:
        if node.op_type != "Custom":
            continue
        attrs = {attr.name: attr for attr in node.attribute}
        if "type" not in attrs or attrs["type"].s != b"InnerBatchMatMul":
            continue
        out_name = node.output[0]
        if out_name in existing:
            continue
        dims = attrs["outputs_shape"].s.decode().rstrip(",").split(",")[1:]
        value_info = model.graph.value_info.add()
        value_info.name = out_name
        tensor_type = value_info.type.tensor_type
        tensor_type.elem_type = 10  # ONNX TensorProto.FLOAT16
        for dim in dims:
            out_dim = tensor_type.shape.dim.add()
            if int(dim) < 0:
                out_dim.dim_param = "dyn"
            else:
                out_dim.dim_value = int(dim)
        changed = True
    if changed:
        onnx.save(model, str(onnx_path))


def _mlp_forward(mlp, hidden_states):
    """MLP forward; the three GEMMs use the Custom op when eligible."""
    gate = _bmm_linear(mlp.gate_proj, hidden_states)
    up = _bmm_linear(mlp.up_proj, hidden_states)
    return _bmm_linear(mlp.down_proj, mlp.act_fn(gate) * up)


def _conv1d_as_conv2d(conv1d, x):
    """Depthwise causal conv1d expressed as a Conv2D.

    The converter's Conv weight-format pass cannot decide a rank-3 Conv while
    the sequence axis is dynamic ("format is invalid").  Presenting the same
    convolution as Conv2D over ``[B, C, 1, S]`` keeps the math identical and
    converts cleanly.
    """
    weight = conv1d.weight.unsqueeze(2)  # [C, 1, 1, K]
    kernel = int(conv1d.kernel_size[0])
    padded = x.unsqueeze(2)              # [B, C, 1, S]
    out = F.conv2d(padded, weight, conv1d.bias, padding=(0, kernel - 1),
                   groups=int(conv1d.groups))
    # Drop the singleton height axis by indexing instead of squeeze(2): the
    # legacy tracer cannot prove the conv output keeps it at 1 while the
    # sequence axis is dynamic, so squeeze() exports as Equal + If, which the
    # converter rejects (UNSUPPORTED OP: If).
    return out[:, :, 0]


def _decode_state_format(state):
    """Match the recurrent cache contract of the Decode graph.

    Decode hands the RGDR kernel the cache in its own FP16 [NV, DV, DK] layout,
    so Prefill emits the same thing: the dtype cast is loss-free (the kernel
    already writes FP16) and the layout transpose is paid once per request
    instead of once per Decode step per layer.
    """
    if state is None:
        return None
    if SOC_VERSION != "Atlas800IA2":
        # Ascend 300IDUO hands Decode an FP32 cache; leave its contract untouched.
        return state
    state = state.to(torch.float16)
    if STATE_KERNEL_LAYOUT:
        state = state.transpose(-2, -1).contiguous()
    return state


def _conv_state_last_real(mixed_qkv, attention_mask, kernel_size):
    """Take the Decode conv history from the last real tokens.

    ``mixed_qkv`` is the pre-convolution projection.  The runtime right-pads
    short prompts to a compiled gear, so its last ``kernel_size - 1`` columns
    are filler rows; Decode needs the projections that actually precede the
    last real token.  ``index_select`` flattens the batch axis, so this relies
    on the batch=1 graphs both exports build.
    """
    width = kernel_size - 1
    if attention_mask is None:
        return mixed_qkv[:, :, -width:]
    if mixed_qkv.shape[0] != 1:
        raise ValueError("padding-aware conv history assumes batch=1")
    seq_len = mixed_qkv.shape[2]
    valid = attention_mask.reshape(1, -1).sum(dim=1).to(torch.int64)
    offsets = torch.arange(width, device=mixed_qkv.device, dtype=torch.int64)
    index = (valid[:, None] - width + offsets[None, :]).clamp(0, seq_len - 1)
    gathered = torch.index_select(mixed_qkv, 2, index.reshape(-1))
    return gathered.reshape(mixed_qkv.shape[0], mixed_qkv.shape[1], width)


def _linear_attn_prefill(layer, hidden_states, attention_mask):
    """
    Linear attention prefill for the attention layer.
    """
    batch_size, seq_len, _ = hidden_states.shape
    hidden_states_input = hidden_states
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        hidden_states_input = hidden_states * attention_mask[:, :, None]

    mixed_qkv = _bmm_linear(layer.in_proj_qkv, hidden_states_input)
    mixed_qkv = mixed_qkv.transpose(1, 2)
    conv_state = _conv_state_last_real(
        mixed_qkv, attention_mask, layer.conv_kernel_size
    )

    z = _bmm_linear(layer.in_proj_z, hidden_states)
    z = z.reshape(batch_size, seq_len, -1, layer.head_v_dim)

    b = _bmm_linear(layer.in_proj_b, hidden_states)
    a = _bmm_linear(layer.in_proj_a, hidden_states)

    if layer.causal_conv1d_fn is not None:
        mixed_qkv = layer.causal_conv1d_fn(
            x=mixed_qkv,
            weight=layer.conv1d.weight.squeeze(1),
            bias=layer.conv1d.bias,
            activation=layer.activation,
            seq_idx=None,
        )
    else:
        mixed_qkv = F.silu(
            _conv1d_as_conv2d(layer.conv1d, mixed_qkv)[:, :, :seq_len]
        )

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
    )

    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)

    beta = b.sigmoid()
    if attention_mask is not None:
        # The recurrence is causal and the filler rows sit after every real
        # token, so padding can only reach Decode by writing the recurrent
        # state.  A zero beta makes each of those updates a no-op and keeps the
        # state identical to the run that exactly fills the gear.
        beta = beta * attention_mask[:, :, None].to(beta.dtype)
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)

    core_attn_out, last_recurrent_state = _chunk_gated_delta_rule_custom(
        query, key, value, g=g, beta=beta,
        initial_state=None, output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out = core_attn_out.reshape(-1, layer.head_v_dim)
    z = z.reshape(-1, layer.head_v_dim)
    core_attn_out = layer.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = _bmm_linear(layer.out_proj, core_attn_out)
    return output, conv_state, _decode_state_format(last_recurrent_state)


def _linear_attn_decode(layer, hidden_states, conv_state_in, recurrent_state_in):
    """
    Linear attention decode for the attention layer.
    """
    batch_size, seq_len, _ = hidden_states.shape

    mixed_qkv = layer.in_proj_qkv(hidden_states)
    mixed_qkv = mixed_qkv.transpose(1, 2)

    z = layer.in_proj_z(hidden_states)
    z = z.reshape(batch_size, seq_len, -1, layer.head_v_dim)

    b = layer.in_proj_b(hidden_states)
    a = layer.in_proj_a(hidden_states)

    state_len = conv_state_in.shape[-1]
    hidden_states_new = torch.cat([conv_state_in, mixed_qkv], dim=-1).to(layer.conv1d.weight.dtype)
    conv_state_out = hidden_states_new[:, :, -state_len:]
    out_conv = F.conv1d(
        hidden_states_new, layer.conv1d.weight, layer.conv1d.bias,
        padding=0, groups=hidden_states_new.shape[1],
    )
    mixed_qkv = F.silu(out_conv[:, :, -seq_len:])
    mixed_qkv = mixed_qkv.to(hidden_states.dtype)

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
    )

    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)

    beta = b.sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)

    core_attn_out, last_recurrent_state = _recurrent_gated_delta_rule_custom(
        query, key, value, g=g, beta=beta,
        initial_state=recurrent_state_in, output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out = core_attn_out.reshape(-1, layer.head_v_dim)
    z = z.reshape(-1, layer.head_v_dim)
    core_attn_out = layer.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = layer.out_proj(core_attn_out)
    return output, conv_state_out, last_recurrent_state


def _full_attn_forward(layer, hidden_states, position_embeddings, attention_mask,
                       past_key=None, past_value=None, use_bmm=False):
    """
    Full attention forward for the attention layer.
    """
    input_shape = hidden_states.shape[:-1]
    head_dim = layer.head_dim
    num_heads = layer.config.num_attention_heads
    num_kv_heads = layer.config.num_key_value_heads
    hidden_shape = (*input_shape, -1, head_dim)

    def _proj(proj_layer, x):
        return _bmm_linear(proj_layer, x) if use_bmm else proj_layer(x)

    qkv = _proj(layer.q_proj, hidden_states).view(*input_shape, -1, head_dim * 2)
    query_states, gate = torch.chunk(qkv, 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)

    query_states = layer.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = layer.k_norm(_proj(layer.k_proj, hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = _proj(layer.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key is not None:
        key_states = torch.cat([past_key, key_states], dim=2)
        value_states = torch.cat([past_value, value_states], dim=2)

    key_states_for_attn = key_states
    value_states_for_attn = value_states
    if num_kv_heads < num_heads:
        key_states_for_attn = key_states.repeat_interleave(num_heads // num_kv_heads, dim=1)
        value_states_for_attn = value_states.repeat_interleave(num_heads // num_kv_heads, dim=1)

    scaling = getattr(layer, "scaling", 1.0 / (head_dim ** 0.5))
    attn_weights = torch.matmul(query_states, key_states_for_attn.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states_for_attn)
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = _proj(layer.o_proj, attn_output)
    return attn_output, key_states, value_states


class IncreFlashAttentionFunction(torch.autograd.Function):
    """Export full-attention Decode as the CANN IncreFlashAttention op."""

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, scale_value,
                num_kv_heads):
        """Run a PyTorch reference implementation during ONNX tracing."""
        del ctx
        key_ref = key
        value_ref = value
        if 0 < num_kv_heads < num_heads:
            repeat = num_heads // num_kv_heads
            key_ref = key_ref.repeat_interleave(repeat, dim=1)
            value_ref = value_ref.repeat_interleave(repeat, dim=1)
        attn = torch.matmul(query, key_ref.transpose(2, 3)) * float(scale_value)
        if atten_mask is not None:
            mask = atten_mask.to(torch.bool)
            if mask.dim() == 4 and mask.shape[1] == 1:
                mask = mask.expand(attn.shape[0], attn.shape[1], mask.shape[2], mask.shape[3])
            attn = attn.masked_fill(mask, torch.finfo(attn.dtype).min)
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(query.dtype)
        output = torch.matmul(attn, value_ref)
        return output

    @staticmethod
    def symbolic(graph, query, key, value, atten_mask, num_heads, scale_value,
                 num_kv_heads):
        """Export an IncreFlashAttention Custom node."""
        inputs = [query, key, value]
        input_index = [0, 1, 2]
        if atten_mask is not None:
            inputs.append(atten_mask)
            input_index.append(3)
        output = graph.op(
            "Custom",
            *inputs,
            type_s="IncreFlashAttention",
            input_names_s=["query", "key", "value", "atten_mask"],
            optional_input_names_s=["atten_mask"],
            output_names_s=["attention_out"],
            output_num_i=1,
            input_index_i=input_index,
            num_heads_i=int(num_heads),
            scale_value_f=float(scale_value),
            input_layout_s="BNSD",
            num_key_value_heads_i=int(num_kv_heads),
            block_size_i=0,
            inner_precise_i=1,
        )
        output.setType(query.type())
        return output


def _incre_flash_attention(query, key, value, atten_mask, num_heads, scale_value,
                           num_kv_heads):
    """Call the fixed-cache incremental flash-attention Custom operator."""
    return IncreFlashAttentionFunction.apply(
        query, key, value, atten_mask, int(num_heads), float(scale_value), int(num_kv_heads),
    )


class ScatterUpdateFunction(torch.autograd.Function):
    """Export fixed KV-cache updates as the CANN Scatter Custom operator."""

    @staticmethod
    def forward(ctx, var, indices, updates, axis):
        """Run the cache update used while tracing the ONNX graph."""
        del ctx
        axis = int(axis)
        if axis != 2:
            raise ValueError(f"Only BNSD axis 2 is supported, but got axis={axis}")
        result = var.clone()
        positions = indices.to(torch.int64).reshape(-1)
        index = positions.reshape(-1, 1, 1, 1).expand(
            updates.size(0), updates.size(1), 1, updates.size(3)
        )
        result.scatter_(axis, index, updates.to(var.dtype))
        return result

    @staticmethod
    def symbolic(graph, var, indices, updates, axis):
        """Export a Scatter Custom node in update mode."""
        output = graph.op(
            "Custom",
            var,
            indices,
            updates,
            input_index_i=[0, 1, 2],
            input_names_s=["var", "indices", "updates"],
            optional_input_names_s=[],
            output_names_s=["var"],
            type_s="Scatter",
            reduce_s="update",
            axis_i=int(axis),
        )
        output.setType(var.type())
        return output


def _kv_cache_update(past, update, cache_pos):
    """Write the current key or value into a fixed-capacity BNSD cache."""
    indices = cache_pos.reshape(-1).to(torch.int64)
    return ScatterUpdateFunction.apply(past, indices, update.to(past.dtype), 2)


def _expand_kv_heads_for_ifa(cache, num_heads, num_kv_heads, head_dim):
    """Expand compact GQA cache heads to the MHA layout accepted by Ascend 300IDUO IFA."""
    if num_heads == num_kv_heads:
        return cache
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
        )
    repeat = num_heads // num_kv_heads
    batch_size = cache.shape[0]
    cache_len = cache.shape[2]
    return cache.unsqueeze(2).expand(
        batch_size, num_kv_heads, repeat, cache_len, head_dim
    ).reshape(batch_size, num_heads, cache_len, head_dim)


def _full_attn_decode_fixed(layer, hidden_states, position_embeddings,
                            attention_mask, past_key, past_value, cache_pos):
    """Run one full-attention Decode layer with a fixed-capacity KV cache."""
    input_shape = hidden_states.shape[:-1]
    head_dim = layer.head_dim
    num_heads = int(layer.config.num_attention_heads)
    num_kv_heads = int(layer.config.num_key_value_heads)
    hidden_shape = (*input_shape, -1, head_dim)

    qkv = layer.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2)
    query_states, gate = torch.chunk(qkv, 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = layer.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = layer.k_norm(layer.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = layer.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    key_cache = _kv_cache_update(past_key, key_states, cache_pos)
    value_cache = _kv_cache_update(past_value, value_states, cache_pos)
    scaling = getattr(layer, "scaling", 1.0 / (head_dim ** 0.5))
    if num_kv_heads < num_heads and not USE_IFA_GQA:
        # The current Ascend 300IDUO IFA tiler rejects GQA with head_dim=256.
        # Keep the persistent cache in compact GQA form and materialize an
        # equivalent MHA view only for the fused attention call.  The Atlas 800I A2
        # tiler takes num_key_value_heads natively, so it skips the copy.
        key_for_attn = _expand_kv_heads_for_ifa(
            key_cache, num_heads, num_kv_heads, head_dim
        )
        value_for_attn = _expand_kv_heads_for_ifa(
            value_cache, num_heads, num_kv_heads, head_dim
        )
        ifa_num_kv_heads = num_heads
    else:
        key_for_attn = key_cache
        value_for_attn = value_cache
        ifa_num_kv_heads = num_kv_heads
    attn_output = _incre_flash_attention(
        query_states.to(key_cache.dtype).contiguous(),
        key_for_attn.contiguous(), value_for_attn.contiguous(),
        attention_mask, num_heads, scaling, ifa_num_kv_heads,
    )
    attn_output = attn_output.to(hidden_states.dtype)
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = layer.o_proj(attn_output)
    return attn_output, key_cache, value_cache


class PromptFlashAttentionFunction(torch.autograd.Function):
    """Export full attention as CANN ``PromptFlashAttention``.

    The mask is the operator's bool visibility mask (True = masked), and the
    query/key windows are opened explicitly: with the operator defaults a
    cross-attention call agrees with the reference only up to 64 key columns.
    Both windows open leaves the exported mask as the only visibility rule.
    """

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, num_kv_heads, scale_value):
        """Eager reference used while tracing."""
        del ctx
        if 0 < num_kv_heads < num_heads:
            repeat = num_heads // num_kv_heads
            key = key.repeat_interleave(repeat, dim=1)
            value = value.repeat_interleave(repeat, dim=1)
        attn_weights = torch.matmul(query, key.transpose(2, 3)) * scale_value
        if atten_mask is not None:
            attn_weights = attn_weights.masked_fill(
                atten_mask.to(torch.bool), torch.finfo(attn_weights.dtype).min
            )
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(attn_weights, value)

    @staticmethod
    def symbolic(g, query, key, value, atten_mask, num_heads, num_kv_heads, scale_value):
        """Emit one Custom node; sparse_mode=0 takes the mask as passed."""
        inputs = [query, key, value]
        input_names = ["query", "key", "value"]
        if atten_mask is not None:
            inputs.append(atten_mask)
            input_names.append("atten_mask")
        return g.op(
            "Custom", *inputs,
            type_s=PFA_OP,
            input_names_s=input_names,
            output_names_s=["attention_out"],
            output_num_i=1,
            num_heads_i=int(num_heads),
            num_key_value_heads_i=int(num_kv_heads),
            scale_value_f=float(scale_value),
            input_layout_s="BNSD",
            sparse_mode_i=0,
            pre_tokens_i=INT_MAX,
            next_tokens_i=INT_MAX,
        )


def _full_attn_prefill_forward(layer, hidden_states, position_embeddings, attention_mask):
    """
    Full attention prefill forward for the attention layer.
    """
    input_shape = hidden_states.shape[:-1]
    head_dim = layer.head_dim
    num_heads = layer.config.num_attention_heads
    num_kv_heads = layer.config.num_key_value_heads
    hidden_shape = (*input_shape, -1, head_dim)

    qkv = layer.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2)
    query_states, gate = torch.chunk(qkv, 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)

    query_states = layer.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = layer.k_norm(layer.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = layer.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    scale_value = 1.0 / (head_dim ** 0.5)
    attn_output = PromptFlashAttentionFunction.apply(
        query_states, key_states, value_states, attention_mask,
        num_heads, num_kv_heads, scale_value,
    )

    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = layer.o_proj(attn_output)
    return attn_output, key_states, value_states


class Qwen35LlmPrefill(torch.nn.Module):
    """
    Qwen3.5 LLM prefill model for the attention layer.
    """
    def __init__(self, text_model, lm_head, max_seq_len=None,
                 last_logits_only=False, lm_head_chunks=1):
        """
        Initialize the Qwen3.5 LLM prefill model.

        The graph consumes already merged ``inputs_embeds`` so it contains no
        image-token gather/merge subgraph.  This keeps the graph structurally
        identical to the text-only decoder, which lets GE compile the dynamic
        sequence gears for image prompts as well, and makes the image and
        no-image deployments share one Prefill graph and conversion config.

        ``last_logits_only`` runs lm_head on the final position only: prefill is
        followed by decode, so earlier logits are never consumed, and dropping
        them removes both the projection and the ``[1, S, vocab]`` write.
        """
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.config = text_model.config
        self.max_seq_len = None if max_seq_len is None else int(max_seq_len)
        if USE_INNER_BMM:
            # Keep transposed fp16 weight constants on the decoder linears so
            # the InnerBatchMatMul node can consume them without graph
            # Transpose ops.  Atlas 800I A2 has no such kernel and keeps the built-in.
            _attach_inner_bmm_weights(text_model)
        self.last_logits_only = bool(last_logits_only)
        self.lm_head_chunks = int(lm_head_chunks)

    def forward(self, inputs_embeds, attention_mask, position_ids):
        """
        Forward function for the Qwen3.5 LLM prefill model.
        """
        q_len = inputs_embeds.shape[1]
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            mm_position_ids = position_ids[1:]
        else:
            mm_position_ids = position_ids

        position_embeddings = self.text_model.rotary_emb(inputs_embeds, mm_position_ids)
        k_len = q_len
        if USE_PFA:
            attn_mask = _make_bool_causal_mask(attention_mask, q_len, k_len, 0)
        else:
            attn_mask = _make_additive_causal_mask(
                attention_mask, q_len, k_len, 0, inputs_embeds.dtype
            )
        linear_attn_mask = attention_mask

        hidden_states = inputs_embeds
        present_conv = []
        present_recurrent = []
        present_kv = []

        for layer in self.text_model.layers:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)

            layer_type = getattr(layer, "block_type", None) or getattr(layer, "layer_type", None)
            if layer_type == "linear_attention":
                attn_out, conv_s, rec_s = _linear_attn_prefill(
                    layer.linear_attn, hidden_states, linear_attn_mask
                )
                hidden_states = residual + attn_out
                present_conv.append(conv_s)
                present_recurrent.append(rec_s)
            elif USE_PFA:
                attn_out, pk, pv = _full_attn_prefill_forward(
                    layer.self_attn, hidden_states, position_embeddings, attn_mask,
                )
                hidden_states = residual + attn_out
                present_kv.append(pk)
                present_kv.append(pv)
            else:
                attn_out, pk, pv = _full_attn_forward(
                    layer.self_attn, hidden_states, position_embeddings, attn_mask,
                    use_bmm=USE_INNER_BMM,
                )
                hidden_states = residual + attn_out
                present_kv.append(pk)
                present_kv.append(pv)

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = residual + _mlp_forward(layer.mlp, hidden_states)

        hidden_states = self.text_model.norm(hidden_states)
        if self.last_logits_only:
            # The runtime right-pads short prompts to a compiled gear, so the
            # last row is usually a filler row.  Project the last row whose
            # attention_mask is set instead, otherwise the first generated
            # token would come from a padding row's hidden state.
            last_index = attention_mask.reshape(attention_mask.shape[0], -1).sum(
                dim=1).to(torch.int64) - 1
            hidden_states = torch.index_select(
                hidden_states, 1, last_index.clamp_min(0))
        logits = _project_vocab(self.lm_head, hidden_states, self.lm_head_chunks)

        present_conv_stack = torch.stack(present_conv, dim=0) if present_conv else torch.zeros(0)
        present_recurrent_stack = torch.stack(present_recurrent, dim=0) if present_recurrent else torch.zeros(0)
        present_kv_stack = torch.stack(present_kv, dim=0) if present_kv else torch.zeros(0)
        if self.max_seq_len is not None and present_kv_stack.dim() >= 4:
            if present_kv_stack.shape[3] > self.max_seq_len:
                raise ValueError(
                    f"Prefill sequence length exceeds max_seq_len={self.max_seq_len}"
                )
            if present_kv_stack.shape[3] < self.max_seq_len:
                pad_size = self.max_seq_len - present_kv_stack.shape[3]
                present_kv_stack = F.pad(present_kv_stack, (0, 0, 0, pad_size))

        return logits, present_conv_stack, present_recurrent_stack, present_kv_stack


class Qwen35LlmDecode(torch.nn.Module):
    """
    Qwen3.5 LLM decode model for the attention layer.
    """
    def __init__(self, text_model, lm_head, lm_head_chunks=1):
        """
        Initialize the Qwen3.5 LLM decode model.
        """
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.config = text_model.config
        self.lm_head_chunks = int(lm_head_chunks)

    def forward(self, input_ids, attention_mask, position_ids,
                past_conv_states, past_recurrent_states, past_kv_cache):
        """
        Decode one token against a fixed-capacity KV cache.
        """
        inputs_embeds = self.text_model.embed_tokens(input_ids)
        q_len = input_ids.shape[1]

        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            mm_position_ids = position_ids[1:]
        else:
            mm_position_ids = position_ids

        position_embeddings = self.text_model.rotary_emb(inputs_embeds, mm_position_ids)
        max_seq_len = past_kv_cache.shape[3]
        total_valid_tokens = attention_mask.sum(dim=1, keepdim=True)
        cache_pos = (total_valid_tokens - q_len).reshape(())
        kv_range = torch.arange(
            max_seq_len, device=inputs_embeds.device, dtype=torch.int64
        )
        allowed = kv_range.view(1, -1) <= cache_pos.view(-1, 1)
        allowed = allowed & attention_mask.to(torch.bool)
        attn_mask = (~allowed).view(-1, 1, 1, max_seq_len)

        hidden_states = inputs_embeds
        present_conv = []
        present_recurrent = []
        present_kv = []
        linear_idx = 0
        kv_idx = 0

        for layer in self.text_model.layers:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)

            layer_type = getattr(layer, "block_type", None) or getattr(layer, "layer_type", None)
            if layer_type == "linear_attention":
                conv_s_in = past_conv_states[linear_idx]
                rec_s_in = past_recurrent_states[linear_idx]
                attn_out, conv_s_out, rec_s_out = _linear_attn_decode(
                    layer.linear_attn, hidden_states, conv_s_in, rec_s_in
                )
                hidden_states = residual + attn_out
                present_conv.append(conv_s_out)
                present_recurrent.append(rec_s_out)
                linear_idx += 1
            else:
                pk_in = past_kv_cache[kv_idx]
                pv_in = past_kv_cache[kv_idx + 1]
                attn_out, pk, pv = _full_attn_decode_fixed(
                    layer.self_attn, hidden_states, position_embeddings, attn_mask,
                    pk_in, pv_in, cache_pos,
                )
                hidden_states = residual + attn_out
                present_kv.append(pk)
                present_kv.append(pv)
                kv_idx += 2

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = residual + layer.mlp(hidden_states)

        hidden_states = self.text_model.norm(hidden_states)
        logits = _project_vocab(self.lm_head, hidden_states, self.lm_head_chunks)

        present_conv_stack = torch.stack(present_conv, dim=0) if present_conv else torch.zeros(0)
        present_recurrent_stack = torch.stack(present_recurrent, dim=0) if present_recurrent else torch.zeros(0)
        present_kv_stack = torch.stack(present_kv, dim=0) if present_kv else torch.zeros(0)

        return logits, present_conv_stack, present_recurrent_stack, present_kv_stack


def _get_model_meta(model):
    """
    Get model metadata for the attention layer.
    """
    text_model = model.model.language_model
    lm_head = model.lm_head
    config = text_model.config
    image_token_id = model.config.image_token_id

    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

    num_linear_layers = sum(1 for lt in config.layer_types if lt == "linear_attention")
    num_full_layers = sum(1 for lt in config.layer_types if lt == "full_attention")

    linear_key_head_dim = config.linear_key_head_dim
    linear_num_key_heads = config.linear_num_key_heads
    linear_value_head_dim = config.linear_value_head_dim
    linear_num_value_heads = config.linear_num_value_heads
    key_dim = linear_key_head_dim * linear_num_key_heads
    value_dim = linear_value_head_dim * linear_num_value_heads
    conv_dim = key_dim * 2 + value_dim
    conv_kernel_size = config.linear_conv_kernel_dim

    return {
        "text_model": text_model,
        "lm_head": lm_head,
        "image_token_id": image_token_id,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_linear_layers": num_linear_layers,
        "num_full_layers": num_full_layers,
        "linear_key_head_dim": linear_key_head_dim,
        "linear_num_key_heads": linear_num_key_heads,
        "linear_value_head_dim": linear_value_head_dim,
        "linear_num_value_heads": linear_num_value_heads,
        "conv_dim": conv_dim,
        "conv_kernel_size": conv_kernel_size,
    }


class DynamicVisionTowerWrapper(torch.nn.Module):
    """Vision tower with a dynamic patch-count axis.

    The learned position interpolation and the rotary coordinates depend only
    on ``grid_thw``.  Computing them inside the graph needs data-dependent
    Range/Reshape chains that GE cannot compile together with the dynamic
    patch axis, so they are inputs here and built on the host (see
    ``_build_vision_tensors`` in the inference script).
    """

    def __init__(self, vision_tower):
        """
        Initialize the dynamic vision tower wrapper.
        """
        super().__init__()
        self.vision_tower = vision_tower

    @staticmethod
    def _attention(attn, hidden_states, position_embeddings):
        """Full self-attention for one packed single-image sequence."""
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb_vision,
        )

        seq_length = hidden_states.shape[0]
        query, key, value = (
            attn.qkv(hidden_states)
            .reshape(seq_length, 3, attn.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        weights = torch.matmul(query, key.transpose(2, 3)) * attn.scaling
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
        output = torch.matmul(weights, value)
        output = output.transpose(1, 2).reshape(seq_length, -1).contiguous()
        return attn.proj(output)

    def forward(self, pixel_values, pos_indices, pos_weights, position_ids):
        """
        Forward function for the dynamic vision tower wrapper.

        The packed single-image layout means every patch attends to every other
        patch, matching the reference full-attention path (``cu_seqlens`` has a
        single segment for one image).
        """
        vision_tower = self.vision_tower
        hidden_states = vision_tower.patch_embed(pixel_values)
        pos_embeds = (vision_tower.pos_embed(pos_indices) * pos_weights[:, :, None]).sum(0)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        rotary = (
            position_ids.unsqueeze(-1) * vision_tower.rotary_pos_emb.inv_freq
        ).flatten(1)
        emb = torch.cat((rotary, rotary), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        for block in vision_tower.blocks:
            hidden_states = hidden_states + self._attention(
                block.attn, block.norm1(hidden_states), position_embeddings
            )
            hidden_states = hidden_states + block.mlp(block.norm2(hidden_states))
        return vision_tower.merger(hidden_states)


def export_vision_tower_dynamic(model, output_dir, device="cpu", vision_image_size=128):
    """Export the vision tower with a dynamic patch-count axis.

    The graph consumes ``pixel_values`` plus the three host-computed position
    tensors, so one MindIR serves every resolution whose patch count is
    compiled as a GE dynamic profile (see ``configs/config_vision_gears.ini``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "qwen3_5_vision.onnx"
    print(f"Exporting dynamic Vision Tower to {output_path}...")

    vision_tower = model.model.visual
    vision_tower.eval()
    vision_tower.to(device)
    wrapper = DynamicVisionTowerWrapper(vision_tower).eval()

    patch_size = int(model.config.vision_config.patch_size)
    grid_h = max(int(vision_image_size) // patch_size, 1)
    grid_w = grid_h
    num_patches = grid_h * grid_w
    temporal_patch_size = int(model.config.vision_config.temporal_patch_size)
    in_channels = int(model.config.vision_config.in_channels)
    patch_dim = in_channels * temporal_patch_size * patch_size * patch_size

    dummy_pixel_values = torch.randn(
        num_patches, patch_dim, device=device, dtype=torch.float16
    )
    dummy_pos_indices = torch.zeros(4, num_patches, device=device, dtype=torch.int64)
    dummy_pos_weights = torch.ones(4, num_patches, device=device, dtype=torch.float32)
    dummy_position_ids = torch.zeros(num_patches, 2, device=device, dtype=torch.int64)

    from torch.onnx import utils as onnx_utils

    with torch.no_grad():
        onnx_utils.export(
            wrapper,
            (dummy_pixel_values, dummy_pos_indices, dummy_pos_weights,
             dummy_position_ids),
            str(output_path),
            input_names=["pixel_values", "pos_indices", "pos_weights",
                         "vision_position_ids"],
            output_names=["image_embeds"],
            opset_version=14,
            do_constant_folding=True,
            dynamic_axes={
                "pixel_values": {0: "num_patches"},
                "pos_indices": {1: "num_patches"},
                "pos_weights": {1: "num_patches"},
                "vision_position_ids": {0: "num_patches"},
                "image_embeds": {0: "num_image_tokens"},
            },
        )
    print("Dynamic Vision Tower exported successfully "
          f"(tracing grid {grid_h}x{grid_w}={num_patches} patches).")


def _export_llm_prefill(prefill, output_dir, device, dummy_seq,
                        dtype=torch.float16):
    """
    Export the LLM prefill model of the Qwen3.5 model to ONNX format.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefill_path = output_dir / "qwen3_5_llm_prefill.onnx"
    if dummy_seq <= 0:
        raise ValueError(f"dummy_seq must be positive, but got {dummy_seq}")
    if prefill.max_seq_len is not None and dummy_seq > prefill.max_seq_len:
        raise ValueError(
            f"dummy_seq must be in [1, {prefill.max_seq_len}], but got {dummy_seq}"
        )
    dummy_attention_mask = torch.ones(1, dummy_seq, dtype=torch.int64, device=device)
    base_pos = torch.arange(dummy_seq, device=device, dtype=torch.int64).view(1, -1)
    dummy_position_ids = base_pos.unsqueeze(0).expand(4, 1, dummy_seq)
    output_names = ["logits", "present_conv_states", "present_recurrent_states",
                    "present_kv_cache"]
    # Host merges the vision embeddings, so the graph has no image-token
    # gather and behaves like the text-only decoder.  Image and no-image
    # deployments therefore share this graph and its conversion config.
    prefill_inputs = (
        torch.randn(1, dummy_seq, prefill.config.hidden_size,
                    device=device, dtype=dtype),
        dummy_attention_mask,
        dummy_position_ids,
    )
    input_names = ["inputs_embeds", "attention_mask", "position_ids"]
    dynamic_axes = {
        "inputs_embeds": {1: "seq_len"},
        "attention_mask": {1: "seq_len"},
        "position_ids": {2: "seq_len"},
    }
    if not prefill.last_logits_only:
        dynamic_axes["logits"] = {1: "seq_len"}
    if prefill.max_seq_len is None:
        dynamic_axes["present_kv_cache"] = {3: "seq_len"}
    from torch.onnx import utils as onnx_utils
    print(f"Exporting LLM prefill to {prefill_path} (inputs_embeds)...")
    with torch.no_grad():
        onnx_utils.export(
            prefill,
            prefill_inputs,
            str(prefill_path),
            input_names=input_names, output_names=output_names,
            opset_version=14, do_constant_folding=True, dynamic_axes=dynamic_axes,
        )
    if USE_INNER_BMM:
        _add_inner_bmm_value_info(prefill_path)
    print("LLM prefill exported successfully.")


def _export_llm_decode(decode, meta, output_dir, device, dummy_seq, max_seq_len=2048):
    """
    Export the fixed-capacity Custom Decode graph.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    decode_path = output_dir / "qwen3_5_llm_decode.onnx"
    dummy_step = 1
    dummy_past_len = dummy_seq
    kv_cache_len = max_seq_len
    if dummy_past_len <= 0:
        raise ValueError(f"dummy_seq must be positive, but got {dummy_past_len}")
    if dummy_past_len + dummy_step > kv_cache_len:
        raise ValueError(
            f"dummy_seq must be in [1, {kv_cache_len - dummy_step}], "
            f"but got {dummy_past_len}"
        )
    dummy_input_ids_step = torch.randint(
        0, 1000, (1, dummy_step), dtype=torch.int64, device=device
    )
    dummy_attention_mask_step = torch.zeros(
        1, kv_cache_len, dtype=torch.int64, device=device
    )
    dummy_attention_mask_step[:, :dummy_past_len + dummy_step] = 1
    step_pos = torch.tensor([[dummy_past_len]], dtype=torch.int64, device=device)
    dummy_position_ids_step = step_pos.unsqueeze(0).expand(4, 1, dummy_step)

    num_linear = meta["num_linear_layers"]
    num_full = meta["num_full_layers"]
    conv_dim = meta["conv_dim"]
    conv_kernel_size = meta["conv_kernel_size"]
    num_v_heads = meta["linear_num_value_heads"]
    k_head_dim = meta["linear_key_head_dim"]
    v_head_dim = meta["linear_value_head_dim"]
    num_kv_heads = meta["num_kv_heads"]
    head_dim = meta["head_dim"]

    dummy_past_conv = torch.zeros(
        num_linear, 1, conv_dim, conv_kernel_size - 1,
        dtype=torch.float16, device=device,
    )
    k_dim, v_dim = (v_head_dim, k_head_dim) if STATE_KERNEL_LAYOUT else \
        (k_head_dim, v_head_dim)
    # The Atlas 800I A2 profile keeps the recurrent cache in FP16 at the graph boundary;
    # Ascend 300IDUO keeps its original FP32 cache and casts inside the kernel path.
    recurrent_dtype = torch.float16 if SOC_VERSION == "Atlas800IA2" else torch.float32
    dummy_past_recurrent = torch.zeros(
        num_linear, 1, num_v_heads, k_dim, v_dim,
        dtype=recurrent_dtype, device=device,
    )
    dummy_past_kv = torch.zeros(
        2 * num_full, 1, num_kv_heads, kv_cache_len, head_dim,
        dtype=torch.float16, device=device,
    )

    input_names = ["input_ids", "attention_mask", "position_ids",
                   "past_conv_states", "past_recurrent_states", "past_kv_cache"]
    output_names = ["logits", "present_conv_states", "present_recurrent_states",
                    "present_kv_cache"]
    from torch.onnx import utils as onnx_utils
    print(f"Exporting LLM decode to {decode_path} (max_seq_len={max_seq_len})...")
    export_options = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": 14,
        "do_constant_folding": True,
    }
    with torch.no_grad():
        onnx_utils.export(
            decode,
            (dummy_input_ids_step, dummy_attention_mask_step, dummy_position_ids_step,
             dummy_past_conv, dummy_past_recurrent, dummy_past_kv),
            str(decode_path),
            **export_options,
        )
    print("LLM decode exported successfully.")


def export_llm_prefill_decode(model, output_dir, device="cpu", dummy_seq=8,
                              dtype=torch.float16, max_seq_len=2048):
    """
    Export the LLM prefill and decode models of the Qwen3.5 model to ONNX format.
    """
    meta = _get_model_meta(model)
    text_model = meta["text_model"]
    lm_head = meta["lm_head"]

    text_model.eval()
    lm_head.eval()
    text_model.to(device)
    lm_head.to(device)

    prefill = Qwen35LlmPrefill(
        text_model, lm_head, max_seq_len=max_seq_len,
        last_logits_only=PREFILL_LAST_LOGITS,
        lm_head_chunks=LM_HEAD_CHUNKS,
    ).to(device).eval()
    decode = Qwen35LlmDecode(
        text_model, lm_head, lm_head_chunks=LM_HEAD_CHUNKS,
    ).to(device).eval()

    # Independent component exports can assign the same graph-local external
    # data filename to different tensors.  Keep every graph self-contained so
    # that repeated or component-only exports cannot overwrite another graph.
    output_dir = Path(output_dir)
    _export_llm_prefill(
        prefill, output_dir / "prefill", device, dummy_seq, dtype=dtype,
    )
    _export_llm_decode(
        decode, meta, output_dir / "decode", device, dummy_seq,
        max_seq_len=max_seq_len,
    )


def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Export Qwen3.5-4B to ONNX")
    parser.add_argument(
        "--model-id", type=str,
        default="./Qwen3.5-4B",
        help="HuggingFace model ID or local path",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./qwen3_5_4b_onnx",
        help="Output directory",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=4608,
        help="Fixed Decode KV capacity and Prefill KV padding length "
             "(must exceed the largest prefill gear, 4096)",
    )
    parser.add_argument(
        "--dtype", type=str, default="fp16", choices=["fp16", "fp32"],
        help="Export dtype",
    )
    parser.add_argument(
        "--no-vision", action="store_true",
        help="No-image deployment: skip the vision tower and export only prefill+decode",
    )
    parser.add_argument(
        "--soc", type=str, default="300IDUO", choices=["300IDUO", "Atlas800IA2"],
        help="Target SoC profile; the Atlas800IA2 profile enables the CANN built-ins "
             "Ascend 300IDUO lacks",
    )
    parser.add_argument(
        "--lm-head-chunks", type=int, default=None,
        help="Split the lm_head vocabulary projection into N GEMMs. The single "
             "[1,1,hidden]x[hidden,vocab] GEMM runs at ~1/8 of the layer "
             "matmuls' bandwidth on Atlas 800I A2, so it defaults to 4; other SoCs "
             "keep the original single GEMM",
    )
    for _flag, _help in (
        ("pfa", "PromptFlashAttention for full attention"),
        ("prefill-last-logits", "lm_head on the last prefill position only"),
        ("ifa-gqa", "native GQA in IncreFlashAttention (Decode)"),
        ("state-kernel-layout", "carry the recurrent cache in RGDR kernel layout"),
        ("rgdr-builtin", "CANN built-in RecurrentGatedDeltaRule (BF16, Atlas 800I A2)"),
    ):
        parser.add_argument(
            f"--enable-{_flag}", dest=f"enable_{_flag.replace('-', '_')}",
            action=argparse.BooleanOptionalAction, default=None,
            help=f"Force {_help} on or off (default: see --soc profile)",
        )
    return parser.parse_args()


def _resolve_flag(value, soc_default):
    """An explicit CLI switch wins; otherwise follow the target SoC profile."""
    return soc_default if value is None else bool(value)


def _export_components(model, args, output_dir, torch_dtype):
    """Export Vision (unless --no-vision), Prefill and Decode to ONNX."""
    if not args.no_vision:
        export_vision_tower_dynamic(
            model, output_dir / "vision", EXPORT_DEVICE, VISION_TRACE_IMAGE_SIZE
        )
    export_llm_prefill_decode(
        model, output_dir, EXPORT_DEVICE, TRACE_SEQ_LEN,
        dtype=torch_dtype, max_seq_len=args.max_seq_len)


def main():
    """Export Qwen3.5-4B model to ONNX format."""
    args = _parse_args()

    global SOC_VERSION, USE_INNER_BMM, USE_PFA, PREFILL_LAST_LOGITS
    global USE_IFA_GQA, STATE_KERNEL_LAYOUT, LM_HEAD_CHUNKS, RGDR_BUILTIN
    SOC_VERSION = args.soc
    soc_default = SOC_VERSION == "Atlas800IA2"
    # InnerBatchMatMulCube is an Ascend 300IDUO vendor kernel; Atlas 800I A2 keeps the built-in.
    USE_INNER_BMM = not soc_default
    USE_PFA = _resolve_flag(args.enable_pfa, soc_default)
    # Decode reads the last Prefill logit only, so projecting every position
    # through the 248K-wide vocabulary is pure waste.
    PREFILL_LAST_LOGITS = _resolve_flag(args.enable_prefill_last_logits, soc_default)
    # The decode lm_head is one [1,1,2560]x[2560,248320] GEMM. On Atlas 800I A2 the graph
    # keeps its weight in ND and it streams at ~76 GB/s (46% of a decode step);
    # the same product as four ~62k-wide GEMMs measures ~700 GB/s, so Atlas 800I A2
    # splits it by default.
    LM_HEAD_CHUNKS = max(1, args.lm_head_chunks if args.lm_head_chunks is not None
                         else (4 if soc_default else 1))
    # The Ascend 300IDUO IFA tiler rejects GQA at head_dim=256, so it needs the expanded
    # cache; Atlas 800I A2 reads the compact one and saves the per-layer 16.8 MB copy.
    USE_IFA_GQA = _resolve_flag(args.enable_ifa_gqa, soc_default)
    # Decode pays the layout transpose once per step per layer, so the whole
    # graph pair keeps the kernel layout on Atlas 800I A2; other SoCs keep the model one.
    STATE_KERNEL_LAYOUT = _resolve_flag(args.enable_state_kernel_layout, soc_default)
    # Atlas 800I A2 ships RecurrentGatedDeltaRule as a CANN built-in, so the Decode graph
    # no longer depends on the vendor for the linear-attention op.
    RGDR_BUILTIN = _resolve_flag(args.enable_rgdr_builtin, soc_default)
    print(f"[export] soc={SOC_VERSION} pfa={USE_PFA} "
          f"last_logits={PREFILL_LAST_LOGITS} ifa_gqa={USE_IFA_GQA} "
          f"state_layout={'kernel' if STATE_KERNEL_LAYOUT else 'model'} "
          f"lm_head_chunks={LM_HEAD_CHUNKS} inner_bmm={USE_INNER_BMM} "
          f"rgdr_builtin={RGDR_BUILTIN}")
    print(f"vision=dynamic-patch prefill=inputs_embeds "
          f"decode_kv_capacity={args.max_seq_len}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    print(f"\nLoading model {args.model_id} in {args.dtype} for export...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        device_map=EXPORT_DEVICE,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    _export_components(model, args, output_dir, torch_dtype)

    print("Clearing memory after export...")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\nExport finished. Files saved in {args.output_dir}")


if __name__ == "__main__":
    main()
