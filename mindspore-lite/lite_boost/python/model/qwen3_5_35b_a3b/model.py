#!/usr/bin/env python3
# modified from
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
"""Qwen3.5-35B-A3B LiteBoost adapter: 300IDUO attention, GDN kernels, TP sharding, MoE.

The forwards here replace the ones in
``transformers.models.qwen3_5_moe.modeling_qwen3_5_moe`` (transformers 5.19.0).
The model is a hybrid: 30 layers of GatedDeltaNet linear attention and 10 of
full attention, every token routed through 256 experts (top-8) plus a shared
expert.  Three pieces are Ascend-specific and drive this file:

* the GatedDeltaNet chunk/recurrent kernels, served by the ``mslite`` custom
  operators (``chunk_gated_delta_rule`` / ``recurrent_gated_delta_rule``);
* full attention on 300IDUO, which has neither ``FlashAttentionScore`` nor
  ``FusedInferAttentionScore``, so it uses ``npu_prompt_flash_attention``
  (prefill) and ``npu_incre_flash_attention`` (decode);
* the MoE block, whose expert weights are packed ``[E, ...]`` tensors and are
  computed with CANN's grouped-matmul routing ops.
"""

from __future__ import annotations

import collections
import logging
import math
import os
import types
from typing import NamedTuple, Optional

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from lite_boost.ops import chunk_gated_delta_rule, recurrent_gated_delta_rule
from lite_boost.parallel import get_hcom_name, is_distributed_active

from .hf_loader import ShardDims, _shrink_config, _slice_tensor
from .._cache_limits import cache_limit_from_env

logger = logging.getLogger(__name__)

# ACL tensor formats: the state-taking ops are pinned to ND (2), the weight
# converters pack to FRACTAL_NZ (29).
_ND_FORMAT = 2
_NZ_FORMAT = 29

_IS_310P = None


def _is_310p() -> bool:
    """True on Atlas 300I Duo (Ascend 300IDUO).  Cached; the query is best-effort."""
    global _IS_310P
    if _IS_310P is None:
        try:
            import torch_npu
            name = torch_npu.npu.get_device_name(torch_npu.npu.current_device())
            _IS_310P = "310P" in name
        except (AttributeError, RuntimeError):
            _IS_310P = False
    return _IS_310P


class _RowParallelLinear(nn.Module):
    """Wrap a row-sharded `nn.Linear` so its forward fuses matmul + HCCL all-reduce."""

    def __init__(self, linear: nn.Linear, rank: int, world: int):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.rank = rank
        self.world = world
        self._hcom = None

    def forward(self, x):
        """Row-parallel linear: local matmul then all-reduce across TP ranks."""
        if self.world <= 1:
            return F.linear(x, self.weight, self.bias)
        bias = self.bias if self.rank == 0 else None
        # npu_mm_all_reduce_base is a A2 path; on 300IDUO it is absent, so the
        # default there is a plain matmul followed by an HCCL all-reduce.
        separate = os.environ.get(
            "LB_TP_SEPARATE_MM_AR", "1" if _is_310p() else "0")
        if separate == "1":
            partial = F.linear(x, self.weight, bias)
            dist.all_reduce(partial, op=dist.ReduceOp.SUM)
            return partial
        if self._hcom is None and is_distributed_active():
            self._hcom = get_hcom_name()
        import torch_npu
        if bias is not None:
            return torch_npu.npu_mm_all_reduce_base(
                x, self.weight.t(), self._hcom, bias=bias)
        return torch_npu.npu_mm_all_reduce_base(
            x, self.weight.t(), self._hcom)


class _MoEAllReduce(nn.Module):
    """Wrap a sharded MoE block so its output is all-reduced across TP ranks.

    Both halves of the block contribute: the experts are split on the
    intermediate dimension (intra-expert TP) and the shared expert's
    ``down_proj`` is row-sharded, so each rank holds a partial sum of the whole
    block output.  Summing them once at the block boundary covers both.
    """

    def __init__(self, moe_block: nn.Module, rank: int, world: int):
        super().__init__()
        self._moe = moe_block
        self.rank = rank
        self.world = world

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """TP-wrapped MoE forward: local experts then all-reduce the output."""
        local_out = self._moe(hidden_states)
        if self.world <= 1:
            return local_out
        if is_distributed_active():
            dist.all_reduce(local_out, op=dist.ReduceOp.SUM)
        return local_out


def _fused_rms_norm_forward(self, x):
    """Fused RMSNorm forward using `torch_npu.npu_rms_norm` (single aclnn op)."""
    import torch_npu
    out, _ = torch_npu.npu_rms_norm(x, self.fused_gamma, epsilon=self.eps)
    return out


def _patch_rms_norm(rms_norm_module):
    """Patch a `Qwen3_5MoeRMSNorm` to the fused forward.

    HF stores ``weight`` as a zero-centred gamma and applies ``1 + weight``, so
    the addition is folded into the buffer once instead of per token.
    """
    weight = rms_norm_module.weight
    with torch.no_grad():
        gamma = (1.0 + weight.float()).to(weight.dtype).contiguous()
    rms_norm_module.register_buffer("fused_gamma", gamma, persistent=False)
    rms_norm_module.forward = types.MethodType(
        _fused_rms_norm_forward, rms_norm_module)


def _fused_rms_norm_gated_forward(self, hidden_states, gate=None):
    """Fused RMSNormGated forward: `npu_rms_norm` + `silu(gate, fp32)` + mul."""
    import torch_npu
    norm_out, _ = torch_npu.npu_rms_norm(
        hidden_states, self.fused_gamma, epsilon=self.variance_epsilon)
    gate_act = torch.nn.functional.silu(gate.float())
    return (norm_out * gate_act).to(hidden_states.dtype)


def _patch_rms_norm_gated(norm_module):
    """Patch a `Qwen3_5MoeRMSNormGated` to the fused forward."""
    weight = norm_module.weight
    with torch.no_grad():
        gamma = weight.float().to(weight.dtype).contiguous()
    norm_module.register_buffer("fused_gamma", gamma, persistent=False)
    norm_module.forward = types.MethodType(
        _fused_rms_norm_gated_forward, norm_module)


def _fused_residual_layer_forward(self, hidden_states, position_embeddings,
                                  attention_mask=None, position_ids=None,
                                  past_key_values=None, **kwargs):
    """Decoder-layer forward fusing the mid-layer residual add + post-norm."""
    import torch_npu
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    if self.block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )
    hidden_states, _, residual = torch_npu.npu_add_rms_norm(
        residual, hidden_states, self.lb_paln_gamma, self.lb_paln_eps)
    hidden_states = self.mlp(hidden_states)
    if isinstance(hidden_states, tuple):
        hidden_states = hidden_states[0]
    return residual + hidden_states


def _patch_residual_layer_forward(layer):
    """Patch one `Qwen3_5MoeDecoderLayer` to `_fused_residual_layer_forward`."""
    if getattr(layer, "lb_paln_gamma", None) is not None:
        return False
    try:
        import torch_npu
        if not hasattr(torch_npu, "npu_add_rms_norm"):
            return False
    except ImportError:
        return False
    weight = layer.post_attention_layernorm.weight
    with torch.no_grad():
        # Qwen3.5 stores the RMSNorm weights as a zero-centred delta and
        # applies `1 + weight`; the post-attention norm is not the exception
        # (only the GDN gate norm keeps a plain weight), so the fused
        # add-norm has to fold the shift in like _patch_rms_norm does.
        gamma = (1.0 + weight.float()).to(weight.dtype).contiguous()
    layer.register_buffer("lb_paln_gamma", gamma, persistent=False)
    layer.lb_paln_eps = float(layer.post_attention_layernorm.eps)
    layer.forward = types.MethodType(_fused_residual_layer_forward, layer)
    return True


# Module-level kernel functions that HF's Qwen3_5MoeGatedDeltaNet.forward calls
# directly (see modeling_qwen3_5_moe.py). LiteBoost installs its replacements as
# attributes of the same name on each layer, so these globals need to be
# redirected to the layer that is currently running.
_GDN_GLOBAL_KERNELS = (
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
    "causal_conv1d_fn",
    "causal_conv1d_update",
)


def install_layer_scoped_kernels():
    """Redirect HF's module-global GDN kernel calls to the per-layer overrides.

    ``Qwen3_5MoeGatedDeltaNet.forward`` calls the *module-level*
    ``torch_chunk_gated_delta_rule`` / ``torch_recurrent_gated_delta_rule`` /
    ``causal_conv1d_fn`` / ``causal_conv1d_update``, so per-layer attributes
    would never be reached on a stock install.  This installs a thin
    ``forward`` wrapper that records the running layer and a dispatcher per
    global that forwards to the same-named attribute of that layer, falling
    back to the original HF function when it is absent or ``None``.

    Idempotent.
    """
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as modeling

    if getattr(modeling, "lb_layer_scope_installed", False):
        return
    gdn_cls = modeling.Qwen3_5MoeGatedDeltaNet
    orig_forward = gdn_cls.forward

    def _scoped_forward(self, *args, **kwargs):
        prev = getattr(modeling, "lb_active_layer", None)
        modeling.lb_active_layer = self
        try:
            hidden_states = kwargs.get("hidden_states")
            cache_params = kwargs.get("cache_params")
            attention_mask = kwargs.get("attention_mask")
            packed = _is_packed(kwargs)
            if hidden_states is not None and not packed and _gdn_decode_applicable(
                    self, hidden_states, cache_params, attention_mask):
                return _gdn_decode_step(self, hidden_states, cache_params)
            if hidden_states is not None and not packed and _gdn_verify_applicable(
                    hidden_states, cache_params, attention_mask):
                return _gdn_verify_step(self, hidden_states, cache_params)
            if hidden_states is not None and not packed and _gdn_prefill_applicable(
                    self, hidden_states, cache_params, attention_mask):
                if cache_params is not None:
                    _gdn_flush_state(self, cache_params)
                return _gdn_prefill_step(self, hidden_states, cache_params)
            if cache_params is not None:
                _gdn_flush_state(self, cache_params)
            return orig_forward(self, *args, **kwargs)
        finally:
            modeling.lb_active_layer = prev

    gdn_cls.forward = _scoped_forward
    modeling.lb_active_layer = None
    for name in _GDN_GLOBAL_KERNELS:
        _install_global_dispatch(modeling, name)
    modeling.lb_layer_scope_installed = True


def _install_global_dispatch(modeling, name):
    """Replace one modeling global with a layer-scoped dispatcher."""
    original = getattr(modeling, name)
    # HF's kernelised form drops the historical `torch_` prefix, which is also
    # the name LiteBoost installs; accept either spelling.
    attr_names = ((name, name[len("torch_"):]) if name.startswith("torch_")
                  else (name,))

    def _dispatch(*args, _names=attr_names, _original=original, **kwargs):
        layer = getattr(modeling, "lb_active_layer", None)
        kernel = None
        if layer is not None:
            for attr in _names:
                kernel = getattr(layer, attr, None)
                if kernel is not None:
                    break
        return (kernel if kernel is not None else _original)(*args, **kwargs)

    setattr(modeling, name, _dispatch)


_L2NORM_GAMMA: dict = {}


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Row L2 normalization, matching HF's `l2norm`.

    ``F.normalize`` would divide by ``clamp(norm, eps)`` via a separate sqrt and
    division; ``x * rsqrt(sum + eps)`` is what the reference kernels compute,
    and it is two launches cheaper per call.

    On 300IDUO the whole thing collapses into one RmsNorm kernel: RmsNorm is
    ``gamma * x * rsqrt(mean(x^2) + eps')``, so ``gamma = 1/sqrt(D)`` gives
    ``x / sqrt(sum + D*eps')``, and passing ``eps/D`` makes the eps term equal
    to the eager form's.  Per call that is 1 launch instead of 5 (mul, sum,
    add, rsqrt, mul), which is what a decode step is short of.
    """
    fused = (dim in (-1, x.dim() - 1) and x.dtype == torch.float16
             and os.environ.get("LB_FUSED_L2NORM", "1") == "1")
    if fused and _is_310p():
        return _l2norm_fused(x, eps)
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _l2norm_fused(x, eps):
    """`l2norm` as one `npu_rms_norm` launch (see `l2norm`)."""
    import torch_npu
    width = x.shape[-1]
    key = (width, str(x.device))
    gamma = _L2NORM_GAMMA.get(key)
    if gamma is None:
        gamma = torch.full((width,), float(width) ** -0.5,
                           dtype=x.dtype, device=x.device)
        _L2NORM_GAMMA[key] = gamma
    return torch_npu.npu_rms_norm(x.contiguous(), gamma, eps / width)[0]


def _zeros_state(layer: "nn.Module", batch_size: int, device, dtype) -> torch.Tensor:
    """Zero recurrent state `[B, num_v_heads, head_k_dim, head_v_dim]`."""
    return torch.zeros(
        batch_size, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim,
        device=device, dtype=dtype,
    )


class _TndPrefill(NamedTuple):
    """The chunk op's B==1 operands flattened to TND plus their shapes."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    beta: object
    g: object
    seq_len: int
    v_heads: int
    v_dim: int
    k_dim: int


def _tnd_prefill_operands(query, key, value, g, beta, use_l2norm):
    """Flatten B==1 S[B]ND operands to TND and optionally normalise q/k."""
    seq_len, heads = query.shape[1], query.shape[-2]
    q_tnd = query.reshape(seq_len, heads, query.shape[-1])
    k_tnd = key.reshape(seq_len, heads, query.shape[-1])
    if use_l2norm:
        q_tnd = l2norm(q_tnd, dim=-1)
        k_tnd = l2norm(k_tnd, dim=-1)
    v_heads, v_dim = value.shape[-2], value.shape[-1]
    beta_tnd = (beta.reshape(seq_len, v_heads) if beta is not None else None)
    g_tnd = (g.reshape(seq_len, v_heads).float() if g is not None else None)
    return _TndPrefill(q_tnd, k_tnd, value.reshape(seq_len, v_heads, v_dim),
                       beta_tnd, g_tnd, seq_len, v_heads, v_dim,
                       key.shape[-1])


def _tnd_prefill_call(ops, initial_state, output_final_state, scale_value,
                      device, low_dtype):
    """Run the CANN chunk op on prepared TND operands."""
    state_cann = _state_to_cann(initial_state, ops.v_heads, ops.v_dim,
                                ops.k_dim, device, low_dtype)
    seq_lengths = torch.full((1,), ops.seq_len, dtype=torch.int32,
                             device=device)
    beta = (ops.beta.to(low_dtype).contiguous()
            if ops.beta is not None else None)
    out_tnd, state_out_cann = torch.ops.lite_boost.chunk_gated_delta_rule(
        ops.q.to(low_dtype).contiguous(), ops.k.to(low_dtype).contiguous(),
        ops.v.to(low_dtype).contiguous(), beta, state_cann, seq_lengths,
        ops.g.contiguous() if ops.g is not None else None,
        float(scale_value),
    )
    if not output_final_state:
        return out_tnd, None
    return out_tnd, state_out_cann.transpose(-1, -2).contiguous()


def _chunk_gated_delta_rule_tnd(query, key, value, g, beta,
                                initial_state, output_final_state,
                                use_qk_l2norm_in_kernel, scale_value):
    """Prefill: B==1 direct TND call into the CANN chunk op."""
    dtype = query.dtype
    low_dtype = (dtype if dtype in (torch.bfloat16, torch.float16)
                 else torch.bfloat16)
    ops = _tnd_prefill_operands(query, key, value, g, beta,
                                use_qk_l2norm_in_kernel)
    out_tnd, state_out = _tnd_prefill_call(
        ops, initial_state, output_final_state, scale_value,
        query.device, low_dtype)
    return out_tnd.reshape(1, ops.seq_len, ops.v_heads, ops.v_dim), state_out


def _state_to_cann(initial_state, v_heads, v_dim, k_dim, device, dtype):
    """Recurrent state in the chunk op's [1, V, Dv, Dk] ND layout."""
    import torch_npu
    if initial_state is None:
        state = torch.zeros(1, v_heads, v_dim, k_dim, device=device,
                            dtype=dtype)
    else:
        state = initial_state.to(device=device, dtype=dtype) \
                            .transpose(-1, -2).contiguous()
    if torch_npu.get_npu_format(state) != _ND_FORMAT:
        state = torch_npu.npu_format_cast(state, _ND_FORMAT)
    return state


def _chunk_wrapper(layer: "nn.Module"):
    """Return a HF-signature chunk kernel that calls the LiteBoost aclnn op."""
    scale_value = 1.0 / math.sqrt(layer.head_k_dim)

    def _fn(query, key, value, g=None, beta=None, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=True, **kwargs):
        # HF forwards extra kwargs (cu_seqlens, cache_position, ...) that the
        # single-sequence TND path does not model; they are None/empty here.
        # The prefill fast path additionally supplies one real token count per
        # row, so a right-padded batch keeps each row's own final state.
        lengths = kwargs.pop("actual_seq_lengths", None)
        del kwargs
        # The TND path has no padded tail; a single row that declares less
        # than the rectangle has to take the packed BNSD path instead.
        if query.shape[0] == 1 and (
                lengths is None or int(lengths[0]) == query.shape[1]):
            return _chunk_gated_delta_rule_tnd(
                query, key, value, g, beta, initial_state,
                output_final_state, use_qk_l2norm_in_kernel, scale_value,
            )
        return _chunk_batched(
            layer, query, key, value, g, beta,
            _ChunkOpts(initial_state, output_final_state,
                       use_qk_l2norm_in_kernel, scale_value),
            lengths)

    return _fn


class _ChunkOpts(NamedTuple):
    """Per-call options of the chunk fallback, bundled to keep its args short."""

    initial_state: object
    output_final_state: bool
    use_qk_l2norm_in_kernel: bool
    scale_value: float


class _ChunkInputs(NamedTuple):
    """The chunk op's operands, moved to BNSD and optionally l2-normalised."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    beta: object
    g: object


def _chunk_inputs(query, key, value, g, beta, use_l2norm):
    """Move the SBND outputs to BNSD and normalise q/k when asked."""
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    if use_l2norm:
        q = l2norm(q, dim=-1)
        k = l2norm(k, dim=-1)
    return _ChunkInputs(
        q, k, v,
        beta.transpose(1, 2).contiguous() if beta is not None else None,
        g.transpose(1, 2).contiguous() if g is not None else None)


def _chunk_state(layer, opts, q, actual_seq_lengths):
    """Initial state and per-row token counts in the op's dtype and layout."""
    batch, seq_len = q.shape[0], q.shape[2]
    device, dtype = q.device, q.dtype
    if opts.initial_state is None:
        state_in = _zeros_state(layer, batch, device, dtype)
    else:
        state_in = opts.initial_state.to(device=device, dtype=dtype)
    if actual_seq_lengths is None:
        actual_seq_lengths = torch.full((batch,), seq_len, dtype=torch.int32,
                                        device=device)
    else:
        actual_seq_lengths = actual_seq_lengths.to(device=device,
                                                   dtype=torch.int32)
    return state_in, actual_seq_lengths


def _chunk_batched(layer, query, key, value, g, beta, opts,
                   actual_seq_lengths=None):
    """Batched prefill fallback: BNSD call into the chunk op."""
    inputs = _chunk_inputs(query, key, value, g, beta,
                           opts.use_qk_l2norm_in_kernel)
    state_in, lengths = _chunk_state(layer, opts, inputs.q,
                                     actual_seq_lengths)
    out_bnsd, state_out = chunk_gated_delta_rule(
        inputs.q, inputs.k, inputs.v, inputs.beta, state_in, lengths,
        g=inputs.g, scale_value=opts.scale_value,
    )
    if not opts.output_final_state:
        state_out = None
    return out_bnsd.transpose(1, 2).contiguous(), state_out


def _recurrent_wrapper(layer: "nn.Module", opt_f2: bool = True):
    """Return a HF-signature recurrent kernel that calls the LiteBoost aclnn op."""
    scale_value = 1.0 / math.sqrt(layer.head_k_dim)

    def _fn(query, key, value, g=None, beta=None, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=True, **kwargs):
        # HF forwards extra kwargs (cu_seqlens, ...); the recurrent op takes none.
        del kwargs
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        if use_qk_l2norm_in_kernel:
            q = l2norm(q, dim=-1)
            k = l2norm(k, dim=-1)
        beta_bnsd = beta.transpose(1, 2) if beta is not None else None
        g_bnsd = g.transpose(1, 2) if g is not None else None

        batch, _, _, _ = q.shape
        device, dtype = q.device, q.dtype
        if initial_state is None:
            state_in = _zeros_state(layer, batch, device, dtype)
        else:
            state_in = initial_state.to(device=device, dtype=dtype)
        out_bnsd, state_out = _recurrent_call(
            layer, q, k, v, beta_bnsd, g_bnsd, state_in, opt_f2, scale_value)
        if not output_final_state:
            state_out = None
        return out_bnsd.transpose(1, 2), state_out

    return _fn


def _recurrent_call(layer, q, k, v, beta_bnsd, g_bnsd, state_in, opt_f2,
                    scale_value):
    """Run the single-token recurrent op (TND fast path) or its batched form."""
    batch, _, seq_len, _ = q.shape
    device = q.device
    actual_seq_lengths = torch.full((batch,), seq_len, dtype=torch.int32,
                                    device=device)
    if opt_f2 and seq_len == 1:
        return _recurrent_tnd(q, k, v, beta_bnsd, g_bnsd, state_in,
                              actual_seq_lengths, scale_value)
    ssm_state_indices = torch.arange(batch, dtype=torch.int32, device=device)
    gk = torch.zeros(batch, layer.num_v_heads, seq_len, layer.head_k_dim,
                     dtype=torch.float32, device=device)
    return recurrent_gated_delta_rule(
        q, k, v, beta_bnsd, state_in, actual_seq_lengths,
        ssm_state_indices, g_bnsd, gk, actual_seq_lengths,
        scale_value=scale_value,
    )


class _TndTensors(NamedTuple):
    """The recurrent decode op's operands flattened to TND."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    beta: object
    g: object


def _tnd_tensors(q, k, v, beta_bnsd, g_bnsd):
    """Flatten the BNSD decode operands to one TND row per sequence."""
    q_tnd = q.transpose(1, 2).reshape(-1, q.shape[1], q.shape[3])
    k_tnd = k.transpose(1, 2).reshape(-1, q.shape[1], q.shape[3])
    v_tnd = v.transpose(1, 2).reshape(-1, v.shape[1], v.shape[3])
    beta_tnd = (beta_bnsd.transpose(1, 2).reshape(-1, v.shape[1])
                if beta_bnsd is not None else None)
    g_tnd = (g_bnsd.transpose(1, 2).reshape(-1, v.shape[1])
             if g_bnsd is not None else None)
    return _TndTensors(q_tnd, k_tnd, v_tnd, beta_tnd, g_tnd)


def _recurrent_tnd(q, k, v, beta_bnsd, g_bnsd, state_in,
                   actual_seq_lengths, scale_value):
    """TND fast path for the 1-token decode step."""
    tnd = _tnd_tensors(q, k, v, beta_bnsd, g_bnsd)
    out_tnd, state_out_cann = torch.ops.lite_boost.recurrent_gated_delta_rule(
        tnd.q, tnd.k, tnd.v, tnd.beta,
        _gdn_op_layout_state(state_in), actual_seq_lengths.int(),
        torch.arange(q.shape[0], dtype=torch.int32, device=q.device),
        tnd.g,
        torch.zeros(q.shape[0], v.shape[1], q.shape[3],
                    dtype=torch.float32, device=q.device),
        actual_seq_lengths, scale_value,
    )
    return (out_tnd.reshape(q.shape[0], 1, v.shape[1], v.shape[3])
            .transpose(1, 2),
            state_out_cann.transpose(-1, -2).contiguous())


def torch_causal_conv1d_update_graph(hidden_states, conv_state, weight,
                                     bias=None, activation=None):
    """Depthwise causal_conv1d_update for the single-token decode step.

    HF's reference path calls ``F.conv1d`` for a kernel of four taps, which the
    300IDUO lowers to Conv2D plus a FRACTAL_Z round trip; on this board that costs
    ~1.3 ms per GDN layer, about a third of a decode step.  With T=1 the whole
    convolution is a dot product against the sliding window, so it is done here
    with element-wise ops on the same state buffer (updated in place, which is
    also what a captured graph needs).
    """
    from transformers.activations import ACT2FN

    w = weight.squeeze(1)
    hidden_d = hidden_states.to(weight.dtype)
    window = torch.cat([conv_state[:, :, 1:], hidden_d], dim=-1)
    conv_state.copy_(window)

    out = (window * w).sum(dim=-1, keepdim=True)
    if bias is not None:
        out = out + bias.view(1, -1, 1)
    if activation is not None:
        act = ACT2FN[activation] if isinstance(activation, str) else activation
        out = act(out)
    return out.to(hidden_states.dtype)


_GDN_PACKED_KWARGS = ("cu_seq_lens_q", "cu_seqlens", "cu_seqlens_q")


def _is_packed(kwargs) -> bool:
    """Whether HF passed packed-sequence lengths the fast paths do not model."""
    return any(kwargs.get(name) is not None for name in _GDN_PACKED_KWARGS)


def _gdn_custom() -> bool:
    """The custom-kernel switch, read per call so it can bisect a live setup."""
    return os.environ.get("LB_GDN_CUSTOM", "1") == "1"


def _gdn_op_layout_state(state):
    """Recurrent state re-laid out the way `recurrent_gated_delta_rule` reads it.

    The op indexes the state as ``[B, Nv, Dv, Dk]`` with ``Dk`` contiguous and
    rejects an internal-format tensor, so the state is forced to ND, while HF
    keeps ``[B, Nv, Dk, Dv]``.  Doing the conversion once per layer instead of
    once per step removes two transposes and a format cast from every GDN
    layer of every token.
    """
    import torch_npu
    state = state.transpose(-1, -2).contiguous()
    if torch_npu.get_npu_format(state) != _ND_FORMAT:
        state = torch_npu.npu_format_cast(state, _ND_FORMAT)
    return state


def _gdn_scalars(layer, device, batch: int = 1):
    """Per-layer constants for one single-token step of ``batch`` sequences.

    One token per sequence, so ``actual_seq_lengths`` is ``batch`` ones (the op
    asks for per-sequence lengths whose sum is the token count) and
    ``ssm_state_indices`` names the state slot of each of the ``batch`` tokens.
    Rebuilt when the batch changes, together with the state that follows it.
    """
    scalars = getattr(layer, "lb_gdn_scalars", None)
    if scalars is None or scalars["batch"] != batch:
        v_heads = layer.num_v_heads
        scalars = {
            "batch": batch,
            "lens": torch.ones(batch, dtype=torch.int32, device=device),
            "indices": torch.arange(batch, dtype=torch.int32, device=device),
            "gk": torch.zeros(batch, v_heads, layer.head_k_dim,
                              dtype=torch.float32, device=device),
            "neg_a": (-layer.A_log.float().exp()).contiguous(),
            "scale": float(1.0 / math.sqrt(layer.head_k_dim)),
        }
        layer.lb_gdn_scalars = scalars
        layer.lb_state = None
        layer.lb_state_cache = None
    return scalars


def _gdn_seed_state(layer, cache_params):
    """The layer's persistent op-layout state, adopted from this cache once."""
    state = getattr(layer, "lb_state", None)
    if state is not None and \
            getattr(layer, "lb_state_cache", None) is cache_params:
        return state
    state = _gdn_op_layout_state(
        cache_params.layers[layer.layer_idx].recurrent_states[0])
    layer.lb_state = state
    layer.lb_state_cache = cache_params
    return state


def _gdn_projections(layer, hidden_states):
    """The four GDN input projections, from one fused matmul when available."""
    proj = getattr(layer, "lb_gdn_proj", None)
    if proj is None:
        return (layer.in_proj_qkv(hidden_states), layer.in_proj_z(hidden_states),
                layer.in_proj_b(hidden_states), layer.in_proj_a(hidden_states))
    return proj(hidden_states).split(layer.lb_gdn_split, dim=-1)


class _DecodeOperands(NamedTuple):
    """The recurrent decode op's operands, plus the norm's gate."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    z: torch.Tensor
    beta: torch.Tensor
    gate: torch.Tensor


def _gdn_decode_conv(layer, hidden_states, cache_layer):
    """Projections and the short-conv update of one decode token."""
    probs = _gdn_projections(layer, hidden_states)
    mixed = probs[0].transpose(1, 2)
    mixed = torch_causal_conv1d_update_graph(
        mixed, cache_layer.conv_states[0], layer.conv1d.weight.squeeze(1),
        layer.conv1d.bias, layer.activation)
    return probs, mixed.transpose(1, 2)


def _gdn_decode_operands(layer, probs, mixed, scalars):
    """Normalise q/k, split v, and build the z, beta and gate of one token."""
    k_heads, head_k, head_v = layer.num_k_heads, layer.head_k_dim, \
        layer.head_v_dim
    kd_r = k_heads * head_k
    # The recurrent op does no in-kernel normalization and q/k are adjacent in
    # the conv output, so one l2norm over both halves replaces two.
    qk = l2norm(mixed[:, :, :2 * kd_r].reshape(-1, 2 * k_heads, head_k),
                dim=-1)
    # The op rejects non-contiguous operands, and the head slices below are
    # views of one fused tensor: at a single token the size-1 leading dim makes
    # their strides irrelevant, above one row they are not contiguous.
    q_t = qk[:, :k_heads].contiguous()
    k_t = qk[:, k_heads:].contiguous()
    v_t = mixed[:, :, 2 * kd_r:].reshape(
        -1, layer.num_v_heads, head_v).contiguous()
    # `probs` is a split of the fused projection, so each piece is a view with
    # the fusion's strides: contiguous at one token, not once the batch grows.
    z = probs[1].reshape(-1, layer.num_v_heads, head_v).contiguous()
    beta = probs[2].sigmoid().reshape(-1, layer.num_v_heads)
    gate = probs[3].float()
    gate = (scalars["neg_a"] * torch.nn.functional.softplus(
        gate + layer.dt_bias)).reshape(-1, layer.num_v_heads)
    return _DecodeOperands(q_t, k_t, v_t, z, beta, gate)


def _gdn_decode_step(layer, hidden_states, cache_params):
    """One cached decode token through a GatedDeltaNet layer.

    Same math as ``Qwen3_5MoeGatedDeltaNet.forward`` for ``T == 1`` with a
    ready cache, minus the pieces that only exist for the generic path: the
    q/k repeat to the value-head count (the recurrent op handles GQA), the
    per-step state re-layout, and the per-call tensor setup.
    """
    cache_layer = cache_params.layers[layer.layer_idx]
    batch = hidden_states.shape[0]
    scalars = _gdn_scalars(layer, hidden_states.device, batch)
    state = _gdn_seed_state(layer, cache_params)
    probs, mixed = _gdn_decode_conv(layer, hidden_states, cache_layer)
    ops = _gdn_decode_operands(layer, probs, mixed, scalars)
    out, state_out = torch.ops.lite_boost.recurrent_gated_delta_rule(
        ops.q, ops.k, ops.v, ops.beta, state, scalars["lens"],
        scalars["indices"], ops.gate, scalars["gk"], scalars["lens"],
        scalars["scale"])
    # The op updates its own copy of the state in place and keeps the input
    # format, so adopting it is the state update; copying it back into `state`
    # would move 512 KB per layer for nothing.
    #
    # A captured step cannot rebind anything (replay runs no Python), so there
    # the op would keep reading the pre-capture buffer: copy the result back
    # instead, which turns the state update into a graph node.
    if getattr(cache_params, "graph_mode", False):
        state.copy_(state_out)
    else:
        layer.lb_state = state_out
    core = layer.norm(out.reshape(-1, layer.head_v_dim),
                      ops.z.reshape(-1, layer.head_v_dim))
    return layer.out_proj(core.reshape(batch, 1, -1))


def _gdn_flush_state(layer, cache_params):
    """Hand the fast path's state back to HF's cache layout before a fallback."""
    state = getattr(layer, "lb_state", None)
    if state is None or getattr(layer, "lb_state_cache", None) is not \
            cache_params:
        return
    target = cache_params.layers[layer.layer_idx].recurrent_states[0]
    if target is not None:
        target.copy_(state.transpose(-1, -2))
    layer.lb_state = None
    layer.lb_state_cache = None


def _gdn_decode_applicable(layer, hidden_states, cache_params, attention_mask):
    """Whether this call is the plain cached single-token decode shape.

    One token per row is the shape the recurrent op takes; the number of rows
    is free, since the op reads one token per sequence and the state slabs are
    indexed per token.
    """
    # The fast path is the custom recurrent op on a custom conv update; either
    # switch being off has to send the call back to HF's reference kernels.
    if not _gdn_custom() or os.environ.get("LB_GDN_CONV_UPDATE", "1") != "1" \
            or cache_params is None:
        return False
    if attention_mask is not None or hidden_states.shape[1] != 1:
        return False
    cache_layer = cache_params.layers[layer.layer_idx]
    return bool(cache_layer.has_previous_state[0]
                and not cache_layer.record_past
                and cache_layer.conv_states[0] is not None
                and cache_layer.recurrent_states[0] is not None)


def _trim_conv_state(cache_layer, raw, full, lengths, had_state):
    """Move each row's conv window from the padded end to its real last token.

    Right padding is causally invisible to the real tokens, but HF's
    ``update_conv_state`` keeps the last ``kernel`` columns of the whole
    rectangle, so a short row would hand a pad window to the decode step.
    ``raw`` is this pass's pre-conv input and ``full`` what the cache returned:
    ``raw`` itself, or the previous window concatenated in front of it.  The
    window HF keeps is the last ``kernel`` inputs, i.e. the last real token
    and the ``kernel - 1`` before it, so both branches take the row's tokens
    ending at ``lengths[b] - 1``.  The window width *is* the kernel size, so
    the cache's conv state carries it.
    """
    kernel = int(cache_layer.conv_states[0].shape[-1])
    taps = torch.arange(kernel, device=raw.device).view(1, 1, kernel)
    length = lengths.to(raw.device).view(-1, 1, 1)
    if had_state:
        # ``full`` starts with the previous window, so token ``j`` of the row
        # sits at column ``kernel + j``: its last ``kernel`` inputs, ending at
        # ``lengths[b] - 1``, are columns ``length .. length + kernel - 1``.
        index = (length + taps).expand(-1, raw.shape[1], -1)
        window = torch.gather(full, 2, index)
    else:
        position = length - kernel + taps
        index = position.clamp(min=0).expand(-1, raw.shape[1], -1)
        window = torch.gather(raw, 2, index)
        window = window * (position >= 0).to(window.dtype)
    cache_layer.conv_states[0].copy_(window)


def _gdn_prefill_step(layer, hidden_states, cache_params, **kwargs):
    """Full-prompt GatedDeltaNet pass without HF's q/k head expansion.

    Same math as ``Qwen3_5MoeGatedDeltaNet.forward`` for a multi-token prompt
    with no padding mask, minus the two ``repeat_interleave`` calls that expand
    query and key to the value-head count: the 300IDUO chunk kernel maps V head
    ``i`` to Q/K head ``i // (num_v_heads / num_k_heads)`` itself, so the
    expansion only ever copies 12.6 MB into 25 MB per layer.  On a 3072-token
    prefill that is 92 ms of the 1376 ms kernel time, measured over 30 layers.

    A right-padded batch carries one real token count per row on the cache
    (``lb_lengths``): the chunk op then stops each row's recurrence at its own
    last token, and the conv window is rewound the same way.  Real rows cannot
    see the tail either way, so only these two stored states need the counts.

    The four input projections come from the fused one when the boost step
    built it (the same weights, one matmul instead of four).
    """
    lengths = (getattr(cache_params, "lb_lengths", None)
               if cache_params is not None else None)
    # HF's four projections, not the fused one: the fused GEMM saves 90
    # launches but tiles worse at prompt shapes, where the matmuls are
    # cube-bound rather than launch-bound (1047 -> 1009 ms measured).
    probs = (layer.in_proj_qkv(hidden_states), layer.in_proj_z(hidden_states),
             layer.in_proj_b(hidden_states), layer.in_proj_a(hidden_states))
    mixed = _gdn_prefill_conv(layer, probs[0], cache_params, lengths, kwargs)
    operands = _gdn_prefill_operands(layer, probs, mixed)
    use_cache = cache_params is not None
    state_in = _gdn_prefill_state(cache_params, layer.layer_idx)
    chunk_kwargs = {} if lengths is None else {"actual_seq_lengths": lengths}
    core, state_out = layer.chunk_gated_delta_rule(
        operands.query, operands.key, operands.value, g=operands.g,
        beta=probs[2].sigmoid(), initial_state=state_in,
        output_final_state=use_cache, use_qk_l2norm_in_kernel=True,
        **chunk_kwargs,
    )
    if use_cache:
        cache_params.update_recurrent_state(state_out, layer.layer_idx)
    core = layer.norm(core.reshape(-1, layer.head_v_dim),
                      probs[1].reshape(-1, layer.head_v_dim))
    return layer.out_proj(
        core.reshape(hidden_states.shape[0], hidden_states.shape[1], -1))


class _PrefillOperands(NamedTuple):
    """The chunk op's prefill operands, after the conv and the split."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    g: torch.Tensor


def _gdn_prefill_conv(layer, proj_qkv, cache_params, lengths, kwargs):
    """Short conv with HF's cache window, rewound to the real length per row."""
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as modeling

    mixed = proj_qkv.transpose(1, 2)
    # The short conv is unchanged; it still has to go through HF's depthwise
    # path (the fused custom op is an A2-only aclnn symbol on this CANN).
    if cache_params is not None:
        had_state = bool(cache_params.has_previous_state(
            layer.layer_idx, state_idx=0))
        full = cache_params.update_conv_state(
            mixed, layer.layer_idx, conv_kernel_size=layer.conv_kernel_size)
        if lengths is not None:
            _trim_conv_state(cache_params.layers[layer.layer_idx], mixed, full,
                             lengths, had_state)
        mixed = full
    mixed = modeling.causal_conv1d_fn(
        mixed, layer.conv1d.weight.squeeze(1), layer.conv1d.bias,
        activation=layer.activation, **kwargs)
    return mixed.transpose(1, 2)[:, -proj_qkv.shape[1]:]


def _gdn_prefill_operands(layer, probs, mixed):
    """Split the conv output and the A projection into chunk-op operands."""
    batch_size, seq_len, _ = mixed.shape
    query, key, value = mixed.split(
        (layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)
    g = -layer.A_log.float().exp() * torch.nn.functional.softplus(
        probs[3].float() + layer.dt_bias)
    return _PrefillOperands(query, key, value, g)


def _gdn_prefill_state(cache_params, layer_idx):
    """The layer's cached recurrent state, when it has a previous one."""
    if cache_params is None or not cache_params.has_previous_state(
            layer_idx, state_idx=0):
        return None
    return cache_params.layers[layer_idx].recurrent_states[0]


def _gdn_prefill_applicable(layer, hidden_states, cache_params, attention_mask):
    """Whether this call is the un-padded prefill shape the fast path models."""
    if os.environ.get("LB_GDN_PREFILL", "1") != "1" \
            or hidden_states.dim() != 3:
        return False
    if attention_mask is not None or hidden_states.shape[1] < 2:
        return False
    if cache_params is not None and not hasattr(cache_params, "update_conv_state"):
        return False
    return getattr(layer, "chunk_gated_delta_rule", None) is not None


def _gdn_verify_applicable(hidden_states, cache_params, attention_mask):
    """Whether this call is a multi-row verify on a slot-indexed cache."""
    if attention_mask is not None or hidden_states.dim() != 3 \
            or hidden_states.shape[1] < 2:
        return False
    return getattr(cache_params, "spec_mode", False)


def _gdn_verify_step(layer, hidden_states, cache_params):
    """Multi-row GDN pass whose tokens each own a recurrent-state slot.

    The recurrent op writes the running state after every token into that
    token's slot, so a speculative verify needs no snapshot or replay: the
    caller reads the accepted row's slot and points the next pass at it, and
    the rejected rows' slots are simply overwritten next time.  One call per
    layer covers the whole row block, chained in the kernel.
    """
    cache_layer = cache_params.layers[layer.layer_idx]
    batch, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    probs = _gdn_projections(layer, hidden_states)
    mixed = _gdn_verify_conv(layer, cache_layer, probs[0], seq_len)
    out = _gdn_verify_call(layer, cache_layer, cache_params, probs, mixed,
                           batch, seq_len)
    core = layer.norm(out.reshape(-1, layer.head_v_dim),
                      probs[1].reshape(-1, layer.head_v_dim))
    return layer.out_proj(core.reshape(batch, seq_len, -1))


def _gdn_verify_call(layer, cache_layer, cache_params, probs, mixed,
                     batch, seq_len):
    """Run the slot-indexed recurrent op and commit its output state pool."""
    q_t, k_t, v_t = _gdn_verify_qkv(layer, mixed, batch, seq_len)
    device = mixed.device
    v_heads = layer.num_v_heads
    out, pool = torch.ops.lite_boost.recurrent_gated_delta_rule(
        q_t, k_t, v_t, probs[2].sigmoid().reshape(-1, v_heads),
        cache_layer.recurrent_states[0],
        torch.full((batch,), seq_len, dtype=torch.int32, device=device),
        _gdn_slot_indices(cache_layer.cursor, seq_len, cache_params.slots,
                          device),
        _gdn_verify_gate(layer, probs[3], batch, seq_len),
        # The raw op takes token-major [T, Nv, Dk]; gk is the no-op gate the
        # decode path also passes there.
        torch.zeros(batch * seq_len, v_heads, layer.head_k_dim,
                    dtype=torch.float32, device=device),
        torch.ones(batch, dtype=torch.int32, device=device),
        1.0 / math.sqrt(layer.head_k_dim),
    )
    # The output pool keeps every slot; each batch's cursor slot is rewritten
    # by its first row, and that is the only slot the next pass reads.
    #
    # A captured verify cannot rebind the slot the graph reads (replay runs no
    # Python), so there the op's output goes back into the input buffer as a
    # graph node, the same trade the single-token path makes.
    if getattr(cache_params, "graph_mode", False):
        cache_layer.recurrent_states[0].copy_(pool)
    else:
        cache_layer.recurrent_states[0] = pool
    return out


def _gdn_verify_conv(layer, cache_layer, proj_qkv, seq_len):
    """Depthwise causal conv over a row block, keeping the window for rewind.

    Same arithmetic as the single-token update extended to ``seq_len`` rows:
    row ``i`` is the dot product of the four taps against inputs ``i-3..i``,
    and the tail of the accepted rows becomes the next conv state.
    """
    from transformers.activations import ACT2FN

    conv_state = cache_layer.conv_states[0]
    window = torch.cat(
        [conv_state, proj_qkv.transpose(1, 2).to(conv_state.dtype)], dim=-1)
    cache_layer.window = window
    weight = layer.conv1d.weight.squeeze(1)
    acc = None
    for tap in range(weight.shape[-1]):
        term = window[:, :, 1 + tap:1 + tap + seq_len] * \
            weight[:, tap].view(1, -1, 1)
        acc = term if acc is None else acc + term
    act = ACT2FN[layer.activation] if isinstance(layer.activation, str) \
        else layer.activation
    # This checkpoint's conv is bias-free; the decode and prefill kernels take
    # the same None, so the verify must not assume a bias either.
    if layer.conv1d.bias is not None:
        acc = acc + layer.conv1d.bias.view(1, -1, 1)
    return act(acc).transpose(1, 2)


def _gdn_verify_qkv(layer, mixed, batch, seq_len):
    """q/k/v in the recurrent op's token-major layout, q/k L2-normalised."""
    k_heads, head_k, head_v = layer.num_k_heads, layer.head_k_dim, \
        layer.head_v_dim
    kd_r = k_heads * head_k
    qk = l2norm(mixed[:, :, :2 * kd_r].reshape(
        batch * seq_len, 2 * k_heads, head_k), dim=-1)
    v_t = mixed[:, :, 2 * kd_r:].reshape(
        batch * seq_len, layer.num_v_heads, head_v)
    return (qk[:, :k_heads].contiguous(), qk[:, k_heads:].contiguous(),
            v_t.contiguous())


def _gdn_verify_gate(layer, proj_a, batch, seq_len):
    """The decay gate for every row, ``-exp(A_log) * softplus(a + dt_bias)``."""
    gate = proj_a.float() + layer.dt_bias
    gate = -layer.A_log.float().exp() * torch.nn.functional.softplus(gate)
    return gate.reshape(batch * seq_len, layer.num_v_heads)


def _gdn_slot_indices(cursor, seq_len, slots, device):
    """State-slot index of every row: batch-major, ``slots`` slots per row-owner.

    ``cursor`` is a device tensor of one ring position per sequence, so the
    index is built on the device: a captured verify could not read host values
    to build it, and the eager path would pay a sync for the same result.
    """
    batch = cursor.shape[0]
    rows = torch.arange(seq_len, dtype=cursor.dtype, device=device)
    per_batch = (cursor.view(batch, 1) + rows) % slots
    base = torch.arange(batch, dtype=cursor.dtype,
                        device=device).view(batch, 1) * slots
    return (base + per_batch).reshape(-1).to(torch.int32)


_CAUSAL_MASK_CACHE: dict = {}
# Prefill masks run to ``n ** 2`` bytes -- 120 MB at an 11k prompt -- so the
# cache holds a handful of shapes rather than every length ever seen.
_CAUSAL_MASK_ENTRIES = 4


def _pfa_prompt_mask(n, pad, device):
    """Cached bool mask `[1, 1, n, n]` for a front-padded prompt.

    ``True`` means masked, which is the convention
    `npu_prompt_flash_attention` expects for ``sparse_mode=0``.  Query row
    ``i`` sees key rows ``[pad, i]``: the ``pad`` alignment rows in front are
    never attended, and neither is the future.  With ``pad == 0`` this is the
    plain causal mask of a 128-aligned prompt.
    """
    key = (n, pad, str(device))
    mask = _CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        rows = torch.arange(n, device=device).view(-1, 1)
        cols = torch.arange(n, device=device).view(1, -1)
        mask = ((cols > rows) | (cols < pad)).unsqueeze(0).unsqueeze(0)
        if len(_CAUSAL_MASK_CACHE) >= _CAUSAL_MASK_ENTRIES:
            _CAUSAL_MASK_CACHE.pop(next(iter(_CAUSAL_MASK_CACHE)))
        _CAUSAL_MASK_CACHE[key] = mask
    return mask


# Small masks, but kv_len grows every speculative round; keep a handful of
# recent geometries for concurrent requests without retaining every round.
# Users can override the cap with LB_SPEC_MASK_CACHE_ENTRIES.
_SPEC_MASK_CACHE_ENTRIES = 8
_SPEC_MASK_CACHE: dict = collections.OrderedDict()


def _spec_causal_mask(seq_len, kv_len, device, dtype):
    """Cached additive causal mask `[1, 1, seq_len, kv_len]` for the verify.

    The same geometry as `_pfa_prompt_mask`, in the additive form HF's eager
    attention uses: visible entries are 0 and masked ones are the dtype's
    minimum.  Query row ``i`` sees the cached prefix plus its own key row.
    Bounded LRU: kv_len grows every speculative round, so an unbounded cache
    would retain one mask per round.

    Captured verify/draft rounds call ``set_write_start`` before each forward,
    so ``_attn_spec`` receives ``starts`` and builds a fresh per-sequence
    ``_spec_batch_mask`` inside the graph instead of reading this LRU.  Only
    eager forwards with ``starts=None`` use this cache, so eviction cannot
    release a mask baked into a captured graph.
    """
    key = (seq_len, kv_len, str(device), str(dtype))
    mask = _SPEC_MASK_CACHE.get(key)
    if mask is not None:
        _SPEC_MASK_CACHE.move_to_end(key)
        return mask
    prefix = kv_len - seq_len
    masked = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
        diagonal=1,
    )
    if prefix > 0:
        masked = torch.cat(
            (torch.zeros(seq_len, prefix, dtype=torch.bool, device=device),
             masked), dim=1)
    mask = torch.zeros(1, 1, seq_len, kv_len, dtype=dtype, device=device)
    mask.masked_fill_(masked.unsqueeze(0).unsqueeze(0),
                      torch.finfo(dtype).min)
    _SPEC_MASK_CACHE[key] = mask
    limit = cache_limit_from_env(
        "LB_SPEC_MASK_CACHE_ENTRIES", _SPEC_MASK_CACHE_ENTRIES)
    while len(_SPEC_MASK_CACHE) > limit:
        _SPEC_MASK_CACHE.popitem(last=False)
    return mask


def _spec_batch_mask(seq_len, kv_len, starts, device, dtype):
    """Additive mask `[B, 1, seq_len, kv_len]` with a per-sequence start.

    A verify block writes its rows at each sequence's own position, and the
    sequences may sit at different positions after a round that accepted
    different draft prefixes.  Row ``i`` of sequence ``b`` therefore sees
    columns ``[0, starts[b] + i]``: its cached prefix, its own row, and the
    rows of the block it has already reached -- never another sequence's tail.
    """
    batch = starts.shape[0]
    last = starts.view(batch, 1) + torch.arange(
        seq_len, device=device).view(1, -1)
    cols = torch.arange(kv_len, device=device).view(1, 1, -1)
    visible = cols <= last.unsqueeze(2)
    mask = torch.zeros(batch, 1, seq_len, kv_len, dtype=dtype, device=device)
    mask.masked_fill_(~visible.unsqueeze(1), torch.finfo(dtype).min)
    return mask


def _attn_spec(self, query_states, key_states, value_states, starts=None):
    """Dense-cache attention over several verify rows, eager matmul form.

    Neither NPU attention kernel on this SoC serves a masked, multi-row query:
    IFA refuses ``q_len > 1`` at ``head_dim`` 256 and PFA refuses a mask unless
    ``Qs == Kvs``.  The verify therefore runs the reference arithmetic HF's
    eager path would -- fp16 scores, additive fp16 causal mask, fp32 softmax --
    over an *unexpanded* KV cache.  With one KV head per rank at TP-2 the
    score matmul broadcasts it across the query heads for free.
    """
    q_len = query_states.shape[2]
    kv_len = key_states.shape[2]
    num_heads = query_states.shape[1]
    if key_states.shape[1] not in (1, num_heads):
        rep = num_heads // key_states.shape[1]
        key_states = key_states.repeat_interleave(rep, dim=1)
        value_states = value_states.repeat_interleave(rep, dim=1)
    scores = torch.matmul(query_states, key_states.transpose(2, 3))
    scores = scores * self.scaling
    if starts is None:
        mask = _spec_causal_mask(q_len, kv_len, query_states.device,
                                 scores.dtype)
    else:
        mask = _spec_batch_mask(q_len, kv_len, starts, query_states.device,
                                scores.dtype)
    scores = scores + mask
    probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
    attn_out = torch.matmul(probs, value_states)
    return attn_out.transpose(1, 2).reshape(
        query_states.shape[0], q_len, num_heads * query_states.shape[3])


def _attn_project(self, hidden_states):
    """q/k/v projections plus the output gate, pre-norm, in [B, T, H, D] form.

    The checkpoint packs (query, gate) per head along q_proj's output dim, so
    the split is per head rather than per tensor half.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    qkv_proj = getattr(self, "qkv_proj", None)
    if qkv_proj is not None:
        q_out, k_out, v_out = qkv_proj(hidden_states).split(
            self.qkv_split, dim=-1)
    else:
        q_out = self.q_proj(hidden_states)
        k_out = self.k_proj(hidden_states)
        v_out = self.v_proj(hidden_states)
    query_states, gate = torch.chunk(
        q_out.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape))
    key_states = self.k_norm(k_out.view(hidden_shape))
    value_states = v_out.view(hidden_shape)
    return query_states, gate, key_states, value_states


def _apply_rope(query_states, key_states, position_embeddings):
    """Apply partial rotary embeddings, fusing the 1-token form on 300IDUO."""
    import torch_npu
    cos, sin = position_embeddings
    head_dim = query_states.shape[-1]
    rotary_dim = cos.shape[-1]
    if (query_states.shape[2] == 1 and rotary_dim in (64, 128)
            and os.environ.get("LB_FUSED_ROPE", "1") == "1"):
        # One ApplyRotaryPosEmbV2 call for q and k together, instead of the
        # eager form's ~18 kernels per layer (slice/neg/cat/mul per tensor).
        # The op takes BSND and only D == 64 or 128, which is why a 256-wide
        # head with partial rotary goes in as its 64-wide slice: the slice is
        # made contiguous for the call and the pass-through half is put back
        # by the concat, so the rotated values are the same ones the eager
        # form computes (verified bit-exact at decode shapes).
        if rotary_dim == head_dim:
            q_in = query_states.transpose(1, 2)
            k_in = key_states.transpose(1, 2)
        else:
            q_in = query_states[..., :rotary_dim].contiguous().transpose(1, 2)
            k_in = key_states[..., :rotary_dim].contiguous().transpose(1, 2)
        q_out, k_out = torch_npu.npu_apply_rotary_pos_emb(
            q_in, k_in, cos.unsqueeze(2), sin.unsqueeze(2), rotary_mode="half")
        q_out, k_out = q_out.transpose(1, 2), k_out.transpose(1, 2)
        if rotary_dim != head_dim:
            q_out = torch.cat([q_out, query_states[..., rotary_dim:]], dim=-1)
            k_out = torch.cat([k_out, key_states[..., rotary_dim:]], dim=-1)
        return q_out, k_out
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        apply_rotary_pos_emb,
    )
    return apply_rotary_pos_emb(query_states, key_states, cos, sin)


def _batch_full_len() -> bool:
    """Opt-in: accept a caller-derived mask when every row is a full prompt.

    The loader pins ``_attn_implementation = "eager"``, whose mask interface
    materialises a causal mask even with no padding; the 300IDUO forward builds
    that same causal mask itself, so at batch 1 the incoming one is ignored.
    With several rows the mask could also carry padding, which this forward
    does not apply, so batches above 1 stay refused unless the caller states
    that every row is full length — the only case where the two masks agree.
    """
    return os.environ.get("LB_BATCH_FULL_LEN", "0") == "1"


def qwen3_5_moe_full_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    **kwargs,
):
    """300IDUO full attention: PFA for prefill, IFA for decode.

    The SoC has neither ``aclnnFlashAttentionScore`` nor
    ``aclnnFusedInferAttentionScore``, so ``npu_fusion_attention`` is not an
    option.  ``npu_prompt_flash_attention`` (BNSD in, BSND out, bool causal
    mask) covers prefill and ``npu_incre_flash_attention`` (BNSD, dense KV)
    covers decode, which PFA would otherwise serve at 3x the cost.  Both take
    the heads-major layout the projections and RoPE already produce, so no
    transposes are needed either side.
    """
    del kwargs  # HF may pass cache kwargs this forward does not model
    if attention_mask is not None and hidden_states.shape[0] > 1 \
            and not _batch_full_len():
        raise NotImplementedError(
            "the 300IDUO attention forward builds its own causal mask and does "
            "not apply a padding mask; run one sequence at a time, or set "
            "LB_BATCH_FULL_LEN=1 to batch full-length prompts")
    query_states, gate, key_states, value_states = _attn_project(
        self, hidden_states)
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)
    query_states, key_states = _apply_rope(
        query_states, key_states, position_embeddings)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx)

    attn_output = _attn_npu(
        self, query_states, key_states, value_states, past_key_values)
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def _attn_npu(self, query_states, key_states, value_states, past_key_values):
    """Dispatch one attention call to IFA (decode) or PFA (prefill)."""
    import torch_npu
    bsz, num_heads, q_len, head_dim = query_states.shape
    num_kv_heads = key_states.shape[1]
    if getattr(past_key_values, "spec_mode", False):
        return _attn_spec(self, query_states, key_states, value_states,
                          getattr(past_key_values, "attn_starts", None))
    # A graph-captured decode passes the whole padded KV buffer; the bool mask
    # says which slots are real and which are still padding.
    static_mask = getattr(past_key_values, "graph_mask", None)
    if q_len > 1 and static_mask is not None:
        return _attn_npu_rows(self, query_states, key_states, value_states,
                              num_heads, num_kv_heads, head_dim, bsz,
                              static_mask)
    # IFA tops out at head_dim 128 while gqa > 1 on this SoC; Qwen3.5's
    # 256-wide heads have to run the prompt kernel for a *sliced* decode.  The
    # padded cache a captured step needs cannot use PFA (it rejects any mask
    # unless Qs == Kvs), so there the KV heads are repeated to the query-head
    # count instead: gqa == 1 is exactly the case IFA skips the width check on.
    if q_len == 1 and (head_dim in (64, 128) or static_mask is not None):
        # The static cache PFA cannot serve already stores one KV head per
        # query head, so a 256-wide decode there arrives with gqa == 1.
        if head_dim not in (64, 128) and num_kv_heads != num_heads:
            rep = num_heads // num_kv_heads
            key_states = key_states.repeat_interleave(rep, dim=1)
            value_states = value_states.repeat_interleave(rep, dim=1)
            num_kv_heads = num_heads
        attn_out = torch_npu.npu_incre_flash_attention(
            query_states, key_states, value_states,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="BNSD",
            scale_value=self.scaling,
            inner_precise=0,
            atten_mask=static_mask,
        )
        return attn_out.transpose(1, 2).reshape(bsz, q_len,
                                                num_heads * head_dim)
    if q_len > 1:
        return _attn_prefill(self, query_states, key_states, value_states)
    # A single query token already sees every cached key, and the kernel's
    # tiling rejects an S1=1 mask, so the decode call passes none.
    attn_out = torch_npu.npu_prompt_flash_attention(
        query_states, key_states, value_states,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="BNSD_BSND",
        scale_value=self.scaling,
        atten_mask=None,
        sparse_mode=0,
    )
    return attn_out.reshape(bsz, q_len, num_heads * head_dim)


_PREFILL_ALIGN = 128
# Score rows per eager chunk when PFA cannot serve the prefill.  512 keeps the
# fp32 softmax workspace of a 11k-token prompt near 200 MB while staying large
# enough to amortise the per-chunk mask.
_PREFILL_CHUNK = 512


def _attn_prefill(self, query_states, key_states, value_states):
    """Full-attention prefill, including a request continued from a prefix.

    PFA is the fast path, but it serves a masked prompt only when ``Qs ==
    Kvs`` and the length is 128-aligned; a cached prefix makes the two differ
    and a prompt tail is rarely aligned.  ``_attn_prefill_padded`` recovers
    both, so it takes every plain prefill and every request whose suffix is
    long enough to amortise its quadratic shape.  A short suffix over a long
    prefix is the one shape where the padded kernel does more work than the
    eager one, and there the chunked matmul wins.
    """
    q_len = query_states.shape[2]
    prefix = key_states.shape[2] - q_len
    if 2 * q_len >= prefix:
        return _attn_prefill_padded(self, query_states, key_states,
                                    value_states)
    return _attn_prefill_chunks(self, query_states, key_states, value_states,
                                prefix)


def _attn_prefill_padded(self, query_states, key_states, value_states):
    """PFA over a prompt padded at the front to ``Qs == Kvs``.

    The query block and the KV block both get the same leading padding, so the
    real rows stay last and every real row still sees exactly the rows before
    it.  The padding columns are masked out of the attention -- an unmasked
    zero row would take softmax weight -- and the query rows that stand in for
    the prefix and the alignment slack are computed and dropped.  Cost is one
    kernel over ``n**2`` scores against the eager form's ``q_len * kv_len``,
    which on this SoC makes it ~3x faster from a 9k suffix and exact for any
    prompt length.
    """
    import torch_npu
    bsz, num_heads, q_len, head_dim = query_states.shape
    kv_len = key_states.shape[2]
    n = (kv_len + _PREFILL_ALIGN - 1) // _PREFILL_ALIGN * _PREFILL_ALIGN
    pad = n - kv_len
    if pad:
        zeros_kv = torch.zeros(
            key_states.shape[0], key_states.shape[1], pad, head_dim,
            dtype=key_states.dtype, device=key_states.device)
        key_states = torch.cat([zeros_kv, key_states], dim=2)
        value_states = torch.cat([zeros_kv, value_states], dim=2)
    if n > q_len:
        zeros_q = torch.zeros(
            bsz, num_heads, n - q_len, head_dim,
            dtype=query_states.dtype, device=query_states.device)
        query_states = torch.cat([zeros_q, query_states], dim=2)
    attn_out = torch_npu.npu_prompt_flash_attention(
        query_states.contiguous(), key_states, value_states,
        num_heads=num_heads,
        num_key_value_heads=key_states.shape[1],
        input_layout="BNSD_BSND",
        scale_value=self.scaling,
        atten_mask=_pfa_prompt_mask(n, pad, query_states.device),
        sparse_mode=0,
    )
    return attn_out[:, n - q_len:].reshape(
        bsz, q_len, num_heads * head_dim)


def _attn_prefill_chunks(self, query_states, key_states, value_states,
                         prefix):
    """Eager attention over ``prefix`` cached rows plus the query's own rows.

    Same arithmetic as ``_attn_spec`` -- fp16 scores, additive fp16 mask, fp32
    softmax -- chunked along the query axis so the score block stays bounded.
    The KV head is repeated to the query-head count first: the score matmul
    then runs as a plain batched GEMM, while the single-head broadcast form
    measures an order of magnitude slower on this SoC.
    """
    num_heads = query_states.shape[1]
    keys, values = _repeat_kv_heads(key_states, value_states, num_heads)
    keys_t = keys.transpose(2, 3)
    outs = []
    for lo in range(0, query_states.shape[2], _PREFILL_CHUNK):
        hi = min(query_states.shape[2], lo + _PREFILL_CHUNK)
        outs.append(_prefill_chunk_attn(
            query_states, keys_t, values, lo, hi, prefix, self.scaling))
    attn_out = torch.cat(outs, dim=2)
    return attn_out.transpose(1, 2).reshape(
        query_states.shape[0], query_states.shape[2],
        num_heads * query_states.shape[3])


def _repeat_kv_heads(keys, values, num_heads):
    """Replicate KV heads to the query-head count, when the cache stores GQA."""
    if keys.shape[1] == num_heads:
        return keys, values
    rep = num_heads // keys.shape[1]
    return (keys.repeat_interleave(rep, dim=1),
            values.repeat_interleave(rep, dim=1))


def _prefill_chunk_attn(query_states, keys_t, values, lo, hi, prefix,
                        scaling):
    """Attention of query rows ``lo..hi`` over the prefix and their own rows."""
    kv_len = prefix + hi
    scores = torch.matmul(query_states[:, :, lo:hi],
                          keys_t[:, :, :, :kv_len]) * scaling
    scores = scores + _prefill_chunk_mask(
        hi - lo, kv_len, prefix + lo, query_states.device, scores.dtype)
    probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
    return torch.matmul(probs, values[:, :, :kv_len])


def _prefill_chunk_mask(q_len, kv_len, start, device, dtype):
    """Additive mask for query rows ``start .. start + q_len - 1``.

    Row ``i`` sees columns ``[0, start + i]``: the cached prefix, its own key
    row, and the rows of its chunk it has already reached.
    """
    rows = torch.arange(q_len, device=device).view(-1, 1)
    cols = torch.arange(kv_len, device=device).view(1, -1)
    visible = cols <= (start + rows)
    mask = torch.zeros(1, 1, q_len, kv_len, dtype=dtype, device=device)
    mask.masked_fill_(~visible, torch.finfo(dtype).min)
    return mask


def _attn_npu_rows(self, query_states, key_states, value_states, num_heads,
                   num_kv_heads, head_dim, bsz, static_mask):
    """Cached attention over several query rows, one IFA call per row.

    IFA on this SoC refuses ``head_dim`` 256 whenever ``q_len > 1`` and PFA
    refuses a mask unless ``Qs == Kvs``, so a speculative verify against a
    padded dense cache has no batched kernel.  Each row nevertheless is the
    1-token shape the decode path already serves, so it runs there with its
    own slice of the mask.
    """
    import torch_npu
    # The dense cache stores one KV copy per query head, so the width check is
    # already out of the way; this guard only covers a caller with real GQA.
    if head_dim not in (64, 128) and num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        key_states = key_states.repeat_interleave(rep, dim=1)
        value_states = value_states.repeat_interleave(rep, dim=1)
        num_kv_heads = num_heads
    q_len = query_states.shape[2]
    rows = []
    for row in range(q_len):
        rows.append(torch_npu.npu_incre_flash_attention(
            query_states[:, :, row:row + 1], key_states, value_states,
            num_heads=num_heads, num_key_value_heads=num_kv_heads,
            input_layout="BNSD", scale_value=self.scaling,
            inner_precise=0,
            atten_mask=static_mask[:, :, row:row + 1, :].contiguous(),
        ))
    attn_out = torch.cat(rows, dim=2)
    return attn_out.transpose(1, 2).reshape(bsz, q_len,
                                            num_heads * head_dim)


def qwen3_5_moe_eager_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    **kwargs,
):
    """Debug forward: HF's eager attention, for accuracy bisection."""
    del kwargs  # HF may pass cache kwargs this forward does not model
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        eager_attention_forward,
    )

    input_shape = hidden_states.shape[:-1]
    query_states, gate, key_states, value_states = _attn_project(
        self, hidden_states)
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)
    query_states, key_states = _apply_rope(
        query_states, key_states, position_embeddings)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx)

    attn_output, _ = eager_attention_forward(
        self, query_states, key_states, value_states, attention_mask,
        scaling=self.scaling, dropout=0.0)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return self.o_proj(attn_output), None


def _own_storage(local, original):
    """`local` with a storage of its own, so `original` can be freed.

    A replicated tensor comes back as the very same object, and ``narrow``
    hands back a view of the original storage even when the slice is
    contiguous (dim 0), which `.contiguous()` would return unchanged.
    """
    if local is original:
        return original
    if local.untyped_storage().data_ptr() == \
            original.untyped_storage().data_ptr():
        return local.clone()
    return local


def _shard_linear_attrs(module):
    """Update the shape attributes of a sharded `nn.Linear`."""
    module.out_features = module.weight.shape[0]
    module.in_features = module.weight.shape[1]


def shard_qwen3_5_moe_tp(model, rank: int, world: int):
    """In-place tensor-parallel shard of a `Qwen3_5MoeForCausalLM`.

    The slicing rules live in ``hf_loader`` so that the streaming loader and
    this in-place path cannot drift apart.  Only shapes that depend on the
    shard (head counts, dims, conv channels) are rewritten afterwards.
    """
    text_model = _get_text_model(model)
    dims = ShardDims.from_config(text_model.config)
    for name, param in model.named_parameters():
        local = _slice_tensor(name, param.data, rank, world, dims)
        param.data = _own_storage(local, param.data)
    # The cache and the graph size their buffers from the config, so it has to
    # shrink with the weights.
    _shrink_config(text_model.config, world)

    for layer in text_model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _shard_linear_attrs(getattr(attn, name))
        la = getattr(layer, "linear_attn", None)
        if la is not None:
            _shrink_linear_attn(la, world)
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b",
                         "in_proj_a", "out_proj"):
                _shard_linear_attrs(getattr(la, name))
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(layer.mlp.shared_expert, name)
            _shard_linear_attrs(proj)
        layer.mlp.experts.intermediate_dim = dims.moe_inter // world
    return model


def _shrink_linear_attn(la, world):
    """Rewrite GDN head counts and dims after the weights were sliced."""
    n_v, n_k = la.num_v_heads, la.num_k_heads
    la.num_v_heads = n_v // world
    la.num_k_heads = n_k // world
    la.key_dim = la.head_k_dim * la.num_k_heads
    la.value_dim = la.head_v_dim * la.num_v_heads
    la.conv_dim = la.key_dim * 2 + la.value_dim
    la.conv1d.in_channels = la.conv_dim
    la.conv1d.out_channels = la.conv_dim
    la.conv1d.groups = la.conv_dim


def wrap_sharded_qwen3_5_moe_tp(model, rank: int, world: int):
    """Install the TP communication wrappers on already-sharded weights.

    The checkpoint is normally loaded pre-sliced (``load_qwen3_5_moe_tp``)
    because one full fp16 copy per rank does not fit next to the checkpoint on
    the host.  In that case the weights must not be sliced again, but the two
    all-reduce points still have to be installed: the row-parallel output
    projections and every MoE block.
    """
    text_model = _get_text_model(model)
    for layer in text_model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and not isinstance(attn.o_proj, _RowParallelLinear):
            attn.o_proj = _RowParallelLinear(attn.o_proj, rank, world)
        la = getattr(layer, "linear_attn", None)
        if la is not None and not isinstance(la.out_proj, _RowParallelLinear):
            la.out_proj = _RowParallelLinear(la.out_proj, rank, world)
        mlp = layer.mlp
        if isinstance(mlp, _MoEAllReduce):
            continue
        inner = getattr(mlp, "_moe", mlp)
        if not (hasattr(inner, "experts") and hasattr(inner, "gate")):
            raise TypeError(
                f"Unexpected MLP at layer {layer}: {type(mlp).__name__}")
        layer.mlp = _MoEAllReduce(inner, rank, world)
    return model


def fuse_qkv_projections(model):
    """Merge the three column-parallel full-attention projections into one.

    A 1-token matmul is launch bound, so three consecutive projections of the
    same activation cost three kernel launches per layer where one suffices.
    The merged weight is also a single NZ operand for the matmul kernel.  Run
    this *after* the TP shard step: it concatenates this rank's local row
    slices, and the attention forward splits the result back with
    ``self.qkv_split``.  q_proj's rows still pack (query, gate) per head, so
    the gate split inside the forward is unchanged.

    Returns the number of fused layers.
    """
    text_model = _get_text_model(model)
    fused = 0
    for layer in text_model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or getattr(attn, "qkv_proj", None) is not None:
            continue
        q_proj, k_proj, v_proj = attn.q_proj, attn.k_proj, attn.v_proj
        if any(getattr(p, "bias", None) is not None
               for p in (q_proj, k_proj, v_proj)):
            continue  # a fused bias would have to be split again
        # A fresh concat under no_grad, so dropping the three projections below
        # actually frees their weights.
        with torch.no_grad():
            weight = torch.cat(
                [q_proj.weight, k_proj.weight, v_proj.weight], dim=0)
        proj = nn.Linear(q_proj.in_features, weight.shape[0], bias=False,
                         dtype=weight.dtype, device=weight.device)
        proj.weight = nn.Parameter(weight, requires_grad=False)
        attn.qkv_proj = proj
        attn.qkv_split = (q_proj.out_features, k_proj.out_features,
                          v_proj.out_features)
        attn.q_proj = attn.k_proj = attn.v_proj = None
        fused += 1
    return fused


def fuse_gdn_projections(model):
    """Merge the four GDN input projections into one matmul.

    ``in_proj_qkv``, ``in_proj_z``, ``in_proj_b`` and ``in_proj_a`` all read the
    same normalized activation, so on a launch-bound 1-token step they cost four
    matmuls (plus the NZ conversion each one triggers) where one suffices.  The
    fused weight is the concatenation of this rank's row slices, so this runs
    *after* the TP shard step; the decode fast path splits the result back with
    ``lb_gdn_split``.  Layers that keep a bias are skipped — a fused bias would
    have to be split again.

    Returns the number of fused layers.
    """
    text_model = _get_text_model(model)
    fused = 0
    for layer in text_model.layers:
        la = getattr(layer, "linear_attn", None)
        if la is None or getattr(la, "lb_gdn_proj", None) is not None:
            continue
        projs = (la.in_proj_qkv, la.in_proj_z, la.in_proj_b, la.in_proj_a)
        if any(getattr(p, "bias", None) is not None for p in projs):
            continue
        with torch.no_grad():
            weight = torch.cat([p.weight for p in projs], dim=0)
        proj = nn.Linear(projs[0].in_features, weight.shape[0], bias=False,
                         dtype=weight.dtype, device=weight.device)
        proj.weight = nn.Parameter(weight, requires_grad=False)
        la.lb_gdn_proj = proj
        la.lb_gdn_split = tuple(p.out_features for p in projs)
        fused += 1
    return fused


def _moe_swiglu(x):
    """``silu(x1) * x2`` over the halves of the last dim, as one kernel when available."""
    import torch_npu
    if hasattr(torch_npu, "npu_swiglu"):
        return torch_npu.npu_swiglu(x, dim=-1)
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def _fused_moe_block_forward(self, hidden_states):
    """MoE block whose shared expert, router and shared gate share one matmul.

    ``shared_expert.gate_proj``/``up_proj``, ``gate`` and ``shared_expert_gate``
    all read the same block input, so ``fuse_moe_projections`` concatenates
    their rows and this forward splits the single result back apart: four
    matmuls (each preceded by its own NZ conversion) become one.  The shared
    expert's ``silu(gate) * up`` also becomes a single ``npu_swiglu``.
    """
    from lite_boost.layers.moe import gating_from_logits

    batch_size, sequence_length, hidden_dim = hidden_states.shape
    x = hidden_states.view(-1, hidden_dim)
    fused = torch.nn.functional.linear(x, self.lb_moe_in_proj.weight)
    # The three blocks are rows of one wider result, so each is a view with the
    # fused row stride.  A single-row decode slice already counts as
    # contiguous and this returns it unchanged; only the multi-token prefill
    # pays for the copy, and the gating op rejects anything else.
    gate_up, router_logits, shared_gate = torch.split(
        fused, self.lb_moe_in_proj_split, dim=-1)
    gate_up = gate_up.contiguous()
    router_logits = router_logits.contiguous()
    shared_gate = shared_gate.contiguous()
    weights, selected = gating_from_logits(
        router_logits, self.gate.top_k, True)
    shared_out = self.shared_expert.down_proj(_moe_swiglu(gate_up))
    out = self.experts(x, selected, weights)
    # sigmoid, then one `addcmul` for the multiply-and-add: 2 launches where
    # the explicit form took 3.
    out = torch.addcmul(out, torch.sigmoid(shared_gate), shared_out)
    return out.view(batch_size, sequence_length, hidden_dim)


def fuse_moe_projections(model):
    """Merge the linears that share the MoE block input into one matmul.

    On a launch-bound single-token step the shared expert's gate/up pair, the
    router and the shared-expert gate cost four launches plus four NZ
    conversions of the same activation row; one concatenated weight does the
    same arithmetic in a single call.  Runs after the TP shard step, since the
    fused weight holds this rank's slices.

    Returns the number of fused layers.
    """
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeSparseMoeBlock,
    )
    text_model = _get_text_model(model)
    fused = 0
    for layer in text_model.layers:
        block = getattr(layer.mlp, "_moe", layer.mlp)
        if not isinstance(block, Qwen3_5MoeSparseMoeBlock) or \
                getattr(block, "lb_moe_in_proj", None) is not None:
            continue
        parts = (block.shared_expert.gate_proj.weight,
                 block.shared_expert.up_proj.weight,
                 block.gate.weight, block.shared_expert_gate.weight)
        if any(p.dim() != 2 for p in parts):
            continue
        with torch.no_grad():
            weight = torch.cat([p.detach() for p in parts], dim=0)
        proj = nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                         dtype=weight.dtype, device=weight.device)
        proj.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        block.lb_moe_in_proj = proj
        # The shared expert's gate and up rows stay adjacent: they come out of
        # the fused matmul as one block and go straight into one npu_swiglu.
        block.lb_moe_in_proj_split = (parts[0].shape[0] + parts[1].shape[0],
                                       parts[2].shape[0], parts[3].shape[0])
        block.forward = types.MethodType(_fused_moe_block_forward, block)
        fused += 1
    return fused


def _nz_targets(text_model, model, extra=()):
    """Modules whose weights should be stored as FRACTAL_NZ on the NPU."""
    targets = []
    for layer in text_model.layers:
        attn = getattr(layer, "self_attn", None)
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
            targets.append(getattr(attn, attr, None))
        la = getattr(layer, "linear_attn", None)
        for attr in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                     "out_proj", "lb_gdn_proj"):
            targets.append(getattr(la, attr, None))
        inner = getattr(layer.mlp, "_moe", layer.mlp)
        targets.append(getattr(inner, "gate", None))
        targets.append(getattr(inner, "lb_moe_in_proj", None))
        shared = getattr(inner, "shared_expert", None)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            targets.append(getattr(shared, attr, None))
    targets.append(getattr(model, "lm_head", None))
    targets.extend(extra)
    return targets


def _allow_internal_format(enable: bool) -> bool:
    """Set the NPU internal-format flag and return the value it had.

    The attribute is write-only on this torch_npu build, so a failed read falls
    back to the documented default (off).
    """
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = enable
    return previous


def convert_linear_weights_to_nz(model, extra=()):
    """Convert attention / GDN / router / lm_head weights to FRACTAL_NZ.

    With ND weights every ``MatMulV2`` call converts its weight operand to NZ
    first: on the 300IDUO decode shape that is a ``TransData`` of the whole
    weight per token, which profiles at ~14 ms/token on a 48-layer model.
    Weights with n==1 or k==1 cannot use the NZ matmul kernel on this SoC and
    stay ND.  ``extra`` names modules outside the text model (the MTP head).

    Returns the number of converted weights.
    """
    text_model = _get_text_model(model)
    return convert_modules_to_nz(_nz_targets(text_model, model, extra))


def convert_modules_to_nz(modules):
    """Convert the weights of an explicit module list to FRACTAL_NZ.

    Returns the number of converted weights.
    """
    import torch_npu
    converted = 0
    previous = _allow_internal_format(True)
    try:
        for module in modules:
            weight = getattr(module, "weight", None)
            if weight is None or weight.dim() < 2:
                continue
            if weight.shape[-1] == 1 or weight.shape[-2] == 1:
                continue
            if torch_npu.get_npu_format(weight.data) == _NZ_FORMAT:
                continue
            weight.data = torch_npu.npu_format_cast(weight.data, _NZ_FORMAT)
            converted += 1
    finally:
        torch.npu.config.allow_internal_format = previous
    return converted


def convert_moe_weights_to_nz(model):
    """Convert packed expert weights to FRACTAL_NZ on the NPU.

    300IDUO's ``aclnnGroupedMatmulWeightNz`` is ~19x faster than the ND path for
    the 1-token decode shape and ~2.9x faster for 1024-token prefill.  The
    activations stay ND; only the weights are converted.  NZ tensors require
    ``allow_internal_format=True`` while being created, so flip it only for
    the conversion and restore it afterwards.
    """
    import torch_npu
    text_model = _get_text_model(model)
    converted = 0
    previous = _allow_internal_format(True)
    try:
        for layer in text_model.layers:
            inner = getattr(layer.mlp, "_moe", layer.mlp)
            experts = getattr(inner, "experts", None)
            if experts is None:
                continue
            for attr in ("gate_up_proj", "down_proj"):
                weight = getattr(experts, attr, None)
                if weight is None:
                    continue
                if torch_npu.get_npu_format(weight.data) == _NZ_FORMAT:
                    continue
                weight.data = torch_npu.npu_format_cast(weight.data, _NZ_FORMAT)
                converted += 1
    finally:
        torch.npu.config.allow_internal_format = previous
    return converted


def _shard_vocab_parallel(model, rank: int, world: int):
    """Vocab-parallel embed_tokens + lm_head (LB_TP_VOCAB_PARALLEL=1)."""
    text_model = _get_text_model(model)
    emb = text_model.embed_tokens
    lm = getattr(model, "lm_head", None)
    vocab_size = emb.weight.shape[0]
    if vocab_size % world:
        raise ValueError(
            f"vocab_size {vocab_size} not divisible by TP world {world}")
    v_per = vocab_size // world
    v_lo, v_hi = v_per * rank, v_per * (rank + 1)
    logger.info("%s", f"  vocab_parallel=True (embed+lm_head vocab rows "
                      f"[{v_lo}:{v_hi}] of {vocab_size})")
    _shard_embed_vocab(emb, v_lo, v_hi, v_per)
    if lm is not None:
        _shard_lm_head_vocab(lm, v_lo, v_hi, world)
    return model


def _shard_embed_vocab(emb, v_lo, v_hi, v_per):
    """Keep rows [v_lo:v_hi) of the embedding; all-reduce the gathered rows."""
    emb.weight = nn.Parameter(
        emb.weight.data[v_lo:v_hi, :].contiguous(), requires_grad=False)
    emb.vp_offset = v_lo
    emb.vp_size = v_per
    pidx = getattr(emb, "padding_idx", None)
    emb.vp_padding_idx = (pidx - v_lo
                           if (pidx is not None and v_lo <= pidx < v_hi)
                           else None)

    def _vp_embed_forward(self, input_ids):
        local = (input_ids - self.vp_offset).clamp_(0, self.vp_size - 1)
        own = ((input_ids >= self.vp_offset)
               & (input_ids < self.vp_offset + self.vp_size))
        out = F.embedding(local, self.weight, padding_idx=self.vp_padding_idx)
        out = out * own.to(out.dtype).unsqueeze(-1)
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out

    emb.forward = types.MethodType(_vp_embed_forward, emb)


def _shard_lm_head_vocab(lm, v_lo, v_hi, world):
    """Keep rows [v_lo:v_hi) of lm_head; all-gather the partial logits."""
    lm.weight = nn.Parameter(
        lm.weight.data[v_lo:v_hi, :].contiguous(), requires_grad=False)
    if lm.bias is not None:
        lm.bias = nn.Parameter(
            lm.bias.data[v_lo:v_hi].contiguous(), requires_grad=False)
    lm.vp_world = world

    def _vp_lm_head_forward(self, hidden):
        part = F.linear(hidden, self.weight, self.bias)
        if self.vp_world <= 1:
            return part
        parts = [torch.empty_like(part) for _ in range(self.vp_world)]
        dist.all_gather(parts, part)
        return torch.cat(parts, dim=-1)

    lm.forward = types.MethodType(_vp_lm_head_forward, lm)


def _transpose_param_1_2(module, attr):
    """Physically transpose a [E, a, b] parameter to [E, b, a] in place."""
    w = getattr(module, attr)
    try:
        new_w = w.data.transpose(1, 2).contiguous()
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
        # The device copy of the transpose does not fit next to the original.
        # Park the parameter on the host while the device copy is freed, and
        # move it back only after the new device tensor exists, so a second
        # OOM leaves a usable (host) weight behind instead of no attribute.
        dev = w.device
        w_cpu = w.data.to("cpu")
        setattr(module, attr, nn.Parameter(w_cpu, requires_grad=False))
        del w
        try:
            new_w = w_cpu.transpose(1, 2).contiguous().to(dev)
        finally:
            del w_cpu
    setattr(module, attr, nn.Parameter(new_w, requires_grad=False))


def patch_fused_moe(text_model, *, mode="cann", decode_grouped=True,
                    fuse_router=False, owner="boost"):
    """Patch every MoE experts module (and optionally its router) in place."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeExperts,
        Qwen3_5MoeTopKRouter,
    )
    from lite_boost.layers.moe import (
        install_fused_experts_forward, install_fused_router_forward,
    )
    import torch_npu

    repack = os.environ.get("LB_MOE_PACKED_LAYOUT", "0") == "1"
    repacked = 0

    patched = routers = 0
    for layer in text_model.layers:
        inner_mlp = getattr(layer.mlp, "_moe", layer.mlp)
        experts = getattr(inner_mlp, "experts", None)
        if experts is not None and isinstance(experts, Qwen3_5MoeExperts):
            if repack and not getattr(experts, "lb_moe_weights_x_in_out", False):
                _transpose_param_1_2(experts, "gate_up_proj")
                _transpose_param_1_2(experts, "down_proj")
                experts.lb_moe_weights_x_in_out = True
                repacked += 1
            if install_fused_experts_forward(
                experts, mode=mode, decode_grouped=decode_grouped, owner=owner,
            ):
                patched += 1
        if fuse_router:
            gate = getattr(inner_mlp, "gate", None)
            if gate is not None and isinstance(gate, Qwen3_5MoeTopKRouter):
                # Qwen3.5's router always renormalises the top-k probabilities
                # but has no such attribute; the fused forward reads one.
                if not hasattr(gate, "norm_topk_prob"):
                    gate.norm_topk_prob = True
                if install_fused_router_forward(gate, owner=owner):
                    routers += 1
    if repacked:
        torch_npu.npu.empty_cache()
        logger.info("%s", f"  patch_fused_moe: repacked {repacked} layers to "
                          f"[E, in, out]")
    return patched, routers


def _get_text_model(model):
    """Locate the `Qwen3_5MoeTextModel` inside a CausalLM / ConditionalGeneration."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model"):
            return inner.language_model
        if hasattr(inner, "layers"):
            return inner
    if hasattr(model, "layers"):
        return model
    raise AttributeError(
        f"Could not locate the text decoder on {type(model).__name__}; "
        f"expected .model.layers (ForCausalLM) or "
        f".model.language_model.layers (ForConditionalGeneration)."
    )
