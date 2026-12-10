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
"""Reusable fused-MoE forward paths for Ascend NPUs (CANN 9.x aclnn MoE ops)."""
from __future__ import annotations

import logging
import types

import torch
import torch_npu

logger = logging.getLogger(__name__)

__all__ = [
    "cann_moe_forward",
    "sort_moe_forward",
    "bmm_moe_forward",
    "fused_router_forward",
    "gating_from_logits",
    "make_fused_experts_forward",
    "install_fused_experts_forward",
    "restore_experts_forward",
    "install_fused_router_forward",
    "restore_fused_router_forward",
]

_TRIU_CACHE: dict = {}
_IS_310P = None


def _is_310p() -> bool:
    """True on Atlas 300I Duo (Ascend 300IDUO).  Cached; the query is best-effort."""
    global _IS_310P
    if _IS_310P is None:
        try:
            name = torch_npu.npu.get_device_name(torch_npu.npu.current_device())
        except (AttributeError, RuntimeError):
            # Do not cache: the query can fail before the device is set up.
            return False
        _IS_310P = "310P" in name
    return _IS_310P


def _glist_cumsum() -> bool:
    """Legacy cumsum-mode group_list (LB_MOE_GLIST_CUMSUM=1); default count mode."""
    import os
    return os.environ.get("LB_MOE_GLIST_CUMSUM", "0") == "1"


def _fast_cumsum_int64(cnt: torch.Tensor) -> torch.Tensor:
    """Bit-exact int64 prefix sum of int tensor `cnt` via fp32 cube matmul."""
    num_experts = cnt.shape[0]
    key = (str(cnt.device), num_experts)
    tri = _TRIU_CACHE.get(key)
    if tri is None:
        tri = torch.triu(torch.ones(num_experts, num_experts, dtype=torch.float32, device=cnt.device))
        _TRIU_CACHE[key] = tri
    return (cnt.to(torch.float32).unsqueeze(0) @ tri).to(torch.int64).squeeze(0)


def _cann_moe_route(hidden_states, top_k_index, num_experts):
    """Permute the routed tokens and build the grouped-matmul group_list."""
    num_tokens = hidden_states.shape[0]
    top_k = top_k_index.shape[-1]
    permuted, slot_to_pos, expert_cnt, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states, top_k_index.to(torch.int32),
        active_num=num_tokens * top_k, expert_capacity=0, expert_num=num_experts,
        drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        quant_mode=-1, active_expert_range=[0, num_experts], row_idx_type=0,
    )
    if _is_310p():
        # 300IDUO returns the counts already cumulative-summed (last element ==
        # active_num) even when the flag asks for per-expert counts.  Using it
        # as a cumsum group_list is exact; treating it as counts makes
        # GroupedMatmul read past the permuted activation and trap.
        gl = expert_cnt.to(torch.int64)
        glt = 0
    elif _glist_cumsum():
        gl = _fast_cumsum_int64(expert_cnt)
        glt = 0
    else:
        gl = expert_cnt.to(torch.int64) if expert_cnt.dtype != torch.int64 else expert_cnt
        glt = 1
    return permuted, slot_to_pos, gl, glt


def _swiglu(x, act_fn):
    """Fused SwiGLU when torch_npu has it, the explicit form otherwise."""
    if hasattr(torch_npu, "npu_swiglu"):
        return torch_npu.npu_swiglu(x, dim=-1)
    gate, up = x.chunk(2, dim=-1)
    return act_fn(gate) * up


def cann_moe_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, *,
                     act_fn=None, weights_x_in_out=False, tuning_config=None):
    """Fully-fused CANN MoE flow (aclnnMoeInitRoutingV2 + GroupedMatmul + MoeTokenUnpermute)."""
    num_experts = gate_up_proj.shape[0]
    permuted, slot_to_pos, gl, glt = _cann_moe_route(
        hidden_states, top_k_index, num_experts)
    gu_w = gate_up_proj if weights_x_in_out else gate_up_proj.transpose(1, 2)
    dn_w = down_proj if weights_x_in_out else down_proj.transpose(1, 2)
    gu_out = torch.ops.npu.npu_grouped_matmul(
        [permuted], [gu_w],
        group_list=gl, group_type=0, split_item=3, group_list_type=glt,
        tuning_config=tuning_config,
    )[0]
    inter = _swiglu(gu_out, act_fn)
    dn_out = torch.ops.npu.npu_grouped_matmul(
        [inter], [dn_w],
        group_list=gl, group_type=0, split_item=3, group_list_type=glt,
        tuning_config=tuning_config,
    )[0]
    return torch_npu.npu_moe_token_unpermute(
        dn_out, slot_to_pos, probs=top_k_weights,
    )


def sort_moe_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, *,
                     act_fn=None, weights_x_in_out=False):
    """torch.sort-routed fused MoE (graph-safe, static shapes)."""
    _ = hidden_states.shape[0]
    top_k = top_k_index.shape[-1]
    num_experts = gate_up_proj.shape[0]
    flat_experts = top_k_index.reshape(-1).long()
    sorted_experts, perm = torch.sort(flat_experts, stable=True)
    token_of_sorted_slot = perm // top_k
    gathered = hidden_states.index_select(0, token_of_sorted_slot)
    counts = (sorted_experts.unsqueeze(-1) == torch.arange(num_experts, device=sorted_experts.device)).sum(0)
    if _glist_cumsum() or _is_310p():
        gl = _fast_cumsum_int64(counts)
        glt = 0
    else:
        gl = counts.to(torch.int64)
        glt = 1
    gu_w = gate_up_proj if weights_x_in_out else gate_up_proj.transpose(1, 2)
    dn_w = down_proj if weights_x_in_out else down_proj.transpose(1, 2)
    gu_out = torch.ops.npu.npu_grouped_matmul(
        [gathered], [gu_w],
        group_list=gl, group_type=0, split_item=3, group_list_type=glt,
    )[0]
    gate, up = gu_out.chunk(2, dim=-1)
    inter = act_fn(gate) * up
    dn_out = torch.ops.npu.npu_grouped_matmul(
        [inter], [dn_w],
        group_list=gl, group_type=0, split_item=3, group_list_type=glt,
    )[0]
    w_sorted = top_k_weights.reshape(-1).index_select(0, perm).unsqueeze(-1)
    weighted = dn_out * w_sorted
    return torch.zeros_like(hidden_states).index_add_(0, token_of_sorted_slot, weighted)


def bmm_moe_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, *,
                    act_fn=None, weights_x_in_out=False):
    """Slot-major batched-matmul MoE (dtype-agnostic, incl."""
    num_tokens = hidden_states.shape[0]
    top_k = top_k_index.shape[-1]
    flat_idx = top_k_index.reshape(-1).long()
    expert_gu = torch.index_select(gate_up_proj, 0, flat_idx)
    expert_dp = torch.index_select(down_proj, 0, flat_idx)

    hidden_expanded = hidden_states.unsqueeze(1).expand(-1, top_k, -1).reshape(
        -1, hidden_states.shape[-1]
    )
    if weights_x_in_out:
        gate_up = torch.bmm(hidden_expanded.unsqueeze(1), expert_gu)
    else:
        gate_up = torch.bmm(hidden_expanded.unsqueeze(1), expert_gu.transpose(1, 2))
    gate, up = gate_up.chunk(2, dim=-1)
    current_hidden = act_fn(gate) * up
    if weights_x_in_out:
        expert_out = torch.bmm(current_hidden, expert_dp)
    else:
        expert_out = torch.bmm(current_hidden, expert_dp.transpose(1, 2))
    expert_out = expert_out.squeeze(1)

    weights_flat = top_k_weights.reshape(-1, 1)
    weighted = expert_out * weights_flat
    return weighted.reshape(num_tokens, top_k, -1).sum(dim=1)


_CUSTOM_GATING = None
_CUSTOM_GATING_TRIED = False


def _custom_gating_op():
    """lite_boost InnerMoeGatingTopKSoftmax, or None when it is not built in."""
    global _CUSTOM_GATING, _CUSTOM_GATING_TRIED
    if _CUSTOM_GATING_TRIED:
        return _CUSTOM_GATING
    try:
        from lite_boost.ops import inner_moe_gating_top_k_softmax as op
    except ImportError:
        op = None
    _CUSTOM_GATING = op
    _CUSTOM_GATING_TRIED = True
    return _CUSTOM_GATING


def _custom_gating_ok(logits, top_k: int) -> bool:
    """The kernel takes fp16 logits with 32B-aligned expert rows, 2-D in."""
    return (_custom_gating_op() is not None
            and logits.dtype == torch.float16
            and logits.dim() == 2
            and logits.shape[-1] % 16 == 0
            and 0 < top_k <= logits.shape[-1])


def _router_impl() -> str:
    """Gating implementation for the router.

    ``LB_ROUTER_IMPL`` overrides the choice.  The default defers to
    ``gating_from_logits``, which picks CANN's ``MoeGatingTopKSoftmax`` or the
    top-k + softmax chain by row count.  ``"custom"`` selects the lite_boost
    fused kernel when a build provides one (one launch of softmax + top-k +
    renormalise against the chain's four, 6.9x at one row and 1.5x at 4096).
    """
    import os
    return os.environ.get("LB_ROUTER_IMPL", "cann")


def _gating_softmax_chunked(router_logits, top_k):
    """CANN MoeGatingTopKSoftmax, in 1024-row chunks.

    300IDUO has no aclnnMoeGatingTopK, only MoeGatingTopKSoftmax, and that one
    returns invalid routing above 1024 rows, so chunk the batch the same way
    vllm-ascend does.
    """
    if router_logits.shape[0] <= 1024:
        y_out, idx_out, _ = torch_npu.npu_moe_gating_top_k_softmax(
            router_logits, k=top_k)
        return y_out, idx_out
    chunks = router_logits.split(1024, dim=0)
    outs = [torch_npu.npu_moe_gating_top_k_softmax(chunk, k=top_k)
            for chunk in chunks]
    y_out = torch.cat([out[0] for out in outs], dim=0)
    idx_out = torch.cat([out[1] for out in outs], dim=0)
    return y_out, idx_out


def _gating_topk_softmax(router_logits, top_k):
    """Top-k on the raw logits, then a softmax over just those k.

    Softmax over every expert followed by a renormalise over the selected ones
    is the same weight vector as a softmax over the selected logits, and
    ranking the raw logits gives the same indices because softmax is monotonic
    - so the full-width softmax is pure waste.  It is expensive waste on 300IDUO:
    CANN's ``MoeGatingTopKSoftmax`` costs ~1.7 us per row whatever the chunking
    (5.4 ms per layer at 3072 tokens), while top-k plus an 8-way softmax costs
    0.17 us per row.
    """
    top_logits, top_idx = torch.topk(router_logits, top_k, dim=-1)
    weights = torch.softmax(top_logits.float(), dim=-1)
    return weights.to(router_logits.dtype), top_idx.to(torch.int32)


# Below this many rows the CANN gating op is the cheaper of the two: it is one
# launch against the chain's four, and its 1.7 us per row has not been reached
# yet.  Decode (one row) keeps it; prefill and chunked prefill take the top-k.
_TOPK_SOFTMAX_MIN_ROWS = 128


def gating_from_logits(router_logits, top_k, norm_topk_prob):
    """Softmax+topk(+renorm) over already-computed router logits.

    Split out of ``fused_router_forward`` so a caller that produced the logits
    with another matmul (the fused MoE in-projection) does not pay for a second
    one.  Returns ``(router_scores, router_indices)``.
    """
    import os
    renorm = 1 if norm_topk_prob else 0
    impl = _router_impl()
    if impl == "custom" and _custom_gating_ok(router_logits, top_k):
        return _custom_gating_op()(router_logits, top_k, bool(renorm))
    if impl == "softmax_topk":
        # Same math as the gating ops, in fp32: the top-k weights are the
        # softmax over all experts (renormalised over the selected ones).
        probs = torch.softmax(router_logits.float(), dim=-1)
        top_w, top_i = torch.topk(probs, top_k, dim=-1)
        if renorm:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        return top_w.to(router_logits.dtype), top_i
    if (_is_310p() or os.environ.get("LB_ROUTER_SOFTMAX", "0") == "1") \
            and hasattr(torch_npu, "npu_moe_gating_top_k_softmax"):
        # Only the renormalised form (what Qwen uses) is expressible as a
        # top-k softmax; the plain one needs the full-width normaliser.
        if renorm and router_logits.dim() == 2 \
                and router_logits.shape[0] >= _TOPK_SOFTMAX_MIN_ROWS:
            return _gating_topk_softmax(router_logits, top_k)
        y_out, idx_out = _gating_softmax_chunked(router_logits, top_k)
        if renorm:
            # 300IDUO has no MoeGatingTopKSoftmaxV2, which would carry the
            # renormalise inside the gating kernel, so it is done here in fp32
            # like the reference.  Doing the sum and divide in fp16 instead
            # would save two launches per layer but was not measurably faster
            # at decode shapes, so it is not worth the rounding difference.
            y32 = y_out.float()
            y_out = (y32 / y32.sum(dim=-1, keepdim=True)).to(router_logits.dtype)
        return y_out.to(router_logits.dtype), idx_out
    if renorm and os.environ.get("LB_ROUTER_RENORM", "1") == "0":
        y_out, idx_out, _ = torch_npu.npu_moe_gating_top_k(router_logits, top_k)
        y32 = y_out.float()
        return (y32 / y32.sum(dim=-1, keepdim=True)).to(router_logits.dtype), idx_out
    y_out, idx_out, _ = torch_npu.npu_moe_gating_top_k(
        router_logits, top_k, renorm=renorm)
    return y_out.to(router_logits.dtype), idx_out


def fused_router_forward(hidden_states, weight, top_k, norm_topk_prob, hidden_dim):
    """Softmax+topk(+renorm) router: lite_boost kernel, CANN op or chain per ``_router_impl``."""
    router_logits = torch.nn.functional.linear(
        hidden_states.reshape(-1, hidden_dim), weight,
    )
    scores, idx_out = gating_from_logits(router_logits, top_k, norm_topk_prob)
    return router_logits, scores, idx_out


def make_fused_experts_forward(*, mode="cann", decode_grouped=False):
    """Build a bound-able ``forward(self, hidden_states, top_k_index, top_k_weights)``."""
    has_cann_ops = (
        hasattr(torch_npu, "npu_moe_init_routing_v2")
        and hasattr(torch_npu, "npu_moe_token_unpermute")
    )
    fallback_logged = []

    def forward(self, hidden_states, top_k_index, top_k_weights):
        import os
        grouped_decode = decode_grouped or os.environ.get("LB_MOE_DECODE_GROUPED", "0") == "1"
        num_tokens = hidden_states.shape[0]
        weights_x_in_out = getattr(self, "_lb_moe_weights_x_in_out", False)
        use_cann = (
            mode == "cann"
            and has_cann_ops
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and (num_tokens > 1 or grouped_decode)
        )
        if use_cann:
            tuning = None
            if os.environ.get("LB_MOE_TUNING", "0") == "1":
                tuning = [max(1, num_tokens * top_k_index.shape[-1]
                              // self.gate_up_proj.shape[0])]
            try:
                return cann_moe_forward(
                    hidden_states, top_k_index, top_k_weights,
                    self.gate_up_proj, self.down_proj, act_fn=self.act_fn,
                    weights_x_in_out=weights_x_in_out,
                    tuning_config=tuning,
                )
            except (AttributeError, RuntimeError) as exc:
                # The fused op is a performance path, not the definition of
                # the result; say so once instead of failing the forward, but
                # do not fall back silently for every layer and token.
                if not fallback_logged:
                    logger.warning("fused MoE unavailable, using sort path: %s",
                                   exc)
                    fallback_logged.append(True)
        if num_tokens > 1 and mode in ("cann", "sort"):
            return sort_moe_forward(
                hidden_states, top_k_index, top_k_weights,
                self.gate_up_proj, self.down_proj, act_fn=self.act_fn,
                weights_x_in_out=weights_x_in_out,
            )
        return bmm_moe_forward(
            hidden_states, top_k_index, top_k_weights,
            self.gate_up_proj, self.down_proj, act_fn=self.act_fn,
            weights_x_in_out=weights_x_in_out,
        )

    return forward


def install_fused_experts_forward(experts, *, mode="cann", decode_grouped=False, owner="boost"):
    """Patch an HF experts module in place to the fused forward."""
    if getattr(experts, "_lb_moe_fuse_owner", None) is not None:
        return False
    if not hasattr(experts, "_original_forward"):
        setattr(experts, "_original_forward", experts.forward)
    setattr(experts, "_lb_moe_fuse_owner", owner)
    experts.forward = types.MethodType(
        make_fused_experts_forward(mode=mode, decode_grouped=decode_grouped),
        experts,
    )
    return True


def restore_experts_forward(experts, *, owner=None):
    """Restore the original experts forward (revert ``install_fused_experts_forward``)."""
    if getattr(experts, "_lb_moe_fuse_owner", None) is None:
        return False
    if owner is not None and getattr(experts, "_lb_moe_fuse_owner") != owner:
        return False
    if hasattr(experts, "_original_forward"):
        experts.forward = getattr(experts, "_original_forward")
        delattr(experts, "_original_forward")
    delattr(experts, "_lb_moe_fuse_owner")
    return True


def _fused_router_method(self, hidden_states):
    return fused_router_forward(
        hidden_states, self.weight, self.top_k,
        self.norm_topk_prob, self.hidden_dim,
    )


def install_fused_router_forward(router, *, owner="boost"):
    """Patch an HF MoE router module to the fused gating forward."""
    if not (_custom_gating_op() is not None
            or hasattr(torch_npu, "npu_moe_gating_top_k")
            or hasattr(torch_npu, "npu_moe_gating_top_k_softmax")):
        return False
    if getattr(router, "_lb_moe_router_fuse_owner", None) is not None:
        return False
    if not hasattr(router, "_original_forward"):
        setattr(router, "_original_forward", router.forward)
    setattr(router, "_lb_moe_router_fuse_owner", owner)
    router.forward = types.MethodType(_fused_router_method, router)
    return True


def restore_fused_router_forward(router, *, owner=None):
    """Restore the original router forward (revert ``install_fused_router_forward``)."""
    if getattr(router, "_lb_moe_router_fuse_owner", None) is None:
        return False
    if owner is not None and getattr(router, "_lb_moe_router_fuse_owner") != owner:
        return False
    if hasattr(router, "_original_forward"):
        router.forward = getattr(router, "_original_forward")
        delattr(router, "_original_forward")
    delattr(router, "_lb_moe_router_fuse_owner")
    return True
