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
"""MTP draft head for Qwen3.5-35B-A3B speculative decoding on 300IDUO.

The checkpoint carries one multi-token-prediction layer (``mtp.*``) that the
plain text model never loads.  It fuses the current token's embedding with the
main model's post-norm hidden state of the previous position, runs one
full-attention decoder layer, and shares the embedding table and the lm_head
with the text model — the layout vLLM's ``Qwen3_5MultiTokenPredictor``
implements.

The head is loaded from the same safetensors shards as the text model so the
two never need a second copy of the 72 GB checkpoint on the host, and it gets
the same LiteBoost treatment (fused QKV projection, fused MoE flow, fused
norms, NZ weight packing) because a draft step costs the same kernel structure
as a one-token decode step of the big model.
"""
from __future__ import annotations

__all__ = ["MtpHead", "load_mtp_head", "boost_mtp_head", "mtp_nz_modules"]

import copy
import logging
import types

import torch
from torch import nn

from .hf_loader import (
    ShardDims,
    _read_weight_map,
    _ShardCursor,
    _slice_tensor,
)
from .model import (
    _MoEAllReduce,
    _RowParallelLinear,
    _get_text_model,
    _patch_residual_layer_forward,
    convert_modules_to_nz,
    convert_moe_weights_to_nz,
    fuse_moe_projections,
    fuse_qkv_projections,
    qwen3_5_moe_full_attn_forward,
)

logger = logging.getLogger(__name__)


class MtpHead(nn.Module):
    """One MTP decoder layer with the Eagle-style input fusion.

    ``embed_tokens``, ``lm_head`` and ``rotary_emb`` are bound to the text
    model's modules after construction, so the head owns only what is unique to
    it: the two pre-fusion norms, the ``fc`` matmul and the decoder layer.
    """

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm,
        )
        self.config = config
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.pre_fc_norm_embedding = Qwen3_5MoeRMSNorm(hidden, eps=eps)
        self.pre_fc_norm_hidden = Qwen3_5MoeRMSNorm(hidden, eps=eps)
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        # Exactly one layer, always full attention: the checkpoint stores one
        # ``mtp.layers.0`` and vLLM builds it with layer_type full_attention.
        self.layers = nn.ModuleList([Qwen3_5MoeDecoderLayer(config, 0)])
        self.norm = Qwen3_5MoeRMSNorm(hidden, eps=eps)
        # Bound by load_mtp_head; they are the text model's own modules.
        self.embed_tokens = None
        self.lm_head = None
        self.rotary_emb = None

    def forward(self, input_ids, prev_hidden, positions, kv_cache):
        """Draft forward over ``input_ids`` rows using the previous hidden.

        ``input_ids`` and ``prev_hidden`` are the shifted pair the MTP was
        trained on: token ``u``'s embedding next to the hidden state of position
        ``u - 1``, with ``positions == u - 1``.  The KV rows written are the
        same positions, which is what lets the caller index the draft cache by
        absolute position.
        """
        embeds = self.embed_tokens(input_ids)
        fused = torch.cat(
            [self.pre_fc_norm_embedding(embeds),
             self.pre_fc_norm_hidden(prev_hidden)], dim=-1)
        hidden = self.fc(fused)
        position_embeddings = self.rotary_emb(hidden, position_ids=positions)
        hidden = self.layers[0](
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=positions,
            past_key_values=kv_cache,
            use_cache=True,
        )
        return self.norm(hidden)

    def draft_tokens(self, hidden):
        """Greedy draft ids; accepts the whole row block or just its last row."""
        if hidden.dim() == 3:
            hidden = hidden[:, -1, :]
        return self.lm_head(hidden).argmax(dim=-1)


def load_mtp_head(model_dir, model, rank, world, dtype=torch.float16):
    """Build and fill this rank's MTP head, sharing the text model's modules.

    The weights are streamed from the text checkpoint's shards exactly like
    ``load_qwen3_5_moe_tp`` does: attention and expert weights are sliced for
    this rank, norms and ``fc`` are replicated.  The head is left on the host;
    the caller moves it to the device after ``boost_mtp_head``.
    """
    from transformers import Qwen3_5MoeConfig
    from transformers.initialization import no_init_weights

    full = Qwen3_5MoeConfig.from_pretrained(model_dir).text_config
    dims = ShardDims.from_config(full)
    text_model = _get_text_model(model)
    cfg = copy.deepcopy(text_model.config)
    cfg.layer_types = ["full_attention"]
    cfg.num_hidden_layers = 1
    setattr(cfg, "_attn_implementation", "eager")

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            head = MtpHead(cfg)
    finally:
        torch.set_default_dtype(old_dtype)
    head.embed_tokens = text_model.embed_tokens
    head.lm_head = model.lm_head
    head.rotary_emb = text_model.rotary_emb

    copied = _copy_mtp_checkpoint(head, model_dir, rank, world, dims, dtype)
    head.eval()
    logger.info("%s", f"  MTP head: rank {rank}/{world}, {copied} tensors "
                      f"copied, {dtype}")
    return head


def _copy_mtp_checkpoint(head, model_dir, rank, world, dims, dtype):
    """Stream every ``mtp.*`` tensor into the head; returns the count.

    Expert weights come per expert in the checkpoint and are assembled into the
    packed ``[E, ...]`` tensors HF's fused MoE flow expects, narrowed on the
    intermediate dimension for this rank (gate/up rows, down columns).
    """
    weight_map = _read_weight_map(model_dir)
    params = dict(head.named_parameters())
    cursor = _ShardCursor(model_dir)
    inter = dims.moe_inter // world
    copied = 0
    try:
        for name, file_name in weight_map.items():
            if not name.startswith("mtp."):
                continue
            local = name[len("mtp."):]
            raw = cursor.get(name, file_name)
            if ".mlp.experts." in local:
                _copy_expert(params, local, raw, rank, inter, dtype)
            else:
                params[local].data.copy_(
                    _slice_tensor(local, raw, rank, world, dims).to(dtype))
            copied += 1
    finally:
        cursor.handle = None
    return copied


def _copy_expert(params, local, raw, rank, inter, dtype):
    """Copy one checkpoint expert tensor into the packed expert buffers."""
    # layers.0.mlp.experts.<id>.<gate_proj|up_proj|down_proj>.weight
    parts = local.split(".")
    expert, proj = int(parts[4]), parts[5]
    lo, hi = rank * inter, (rank + 1) * inter
    if proj == "down_proj":
        params["layers.0.mlp.experts.down_proj"].data[expert].copy_(
            raw[:, lo:hi].to(dtype))
        return
    target = params["layers.0.mlp.experts.gate_up_proj"].data[expert]
    offset = 0 if proj == "gate_proj" else inter
    target[offset:offset + inter].copy_(raw[lo:hi].to(dtype))


def boost_mtp_head(head, rank, world):
    """Apply the same LiteBoost treatment the text decoder gets.

    Runs on the host before the head moves to the device, like the text model's
    boost step, so the fusions can concatenate CPU weights.  Returns the head.
    """
    from .boost import _patch_moe

    attn = head.layers[0].self_attn
    attn.forward = types.MethodType(qwen3_5_moe_full_attn_forward, attn)
    if world > 1:
        if not isinstance(attn.o_proj, _RowParallelLinear):
            attn.o_proj = _RowParallelLinear(attn.o_proj, rank, world)
        layer = head.layers[0]
        if not isinstance(layer.mlp, _MoEAllReduce):
            layer.mlp = _MoEAllReduce(layer.mlp, rank, world)
    shim = _LayerShim([head.layers[0]])
    fuse_qkv_projections(shim)
    _patch_mtp_norms(head)
    _patch_residual_layer_forward(head.layers[0])
    _patch_moe(shim, fuse_moe_router=False)
    fuse_moe_projections(shim)
    return head


def _patch_mtp_norms(head):
    """Fuse the MTP norms (the two pre-fusion ones and the shared norm)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeRMSNorm,
    )
    from .boost import _patch_one_norm
    layer = head.layers[0]
    modules = [head.pre_fc_norm_embedding, head.pre_fc_norm_hidden, head.norm,
               layer.input_layernorm, layer.post_attention_layernorm,
               layer.self_attn.q_norm, layer.self_attn.k_norm]
    for module in modules:
        _patch_one_norm(module, Qwen3_5MoeRMSNorm)


class _LayerShim:
    """Minimal ``text_model`` for the fusion helpers, which only read layers."""

    def __init__(self, layers):
        self.layers = layers


def mtp_nz_modules(head):
    """The MTP modules whose weights should become FRACTAL_NZ on the NPU."""
    layer = head.layers[0]
    attn = layer.self_attn
    inner = getattr(layer.mlp, "_moe", layer.mlp)
    shared = getattr(inner, "shared_expert", None)
    modules = [head.fc, attn.qkv_proj, attn.o_proj, getattr(inner, "gate", None),
               getattr(inner, "lb_moe_in_proj", None)]
    if shared is not None:
        modules += [shared.gate_proj, shared.up_proj, shared.down_proj]
    return [m for m in modules if m is not None]


def convert_mtp_weights_to_nz(head):
    """Pack the dense MTP weights and its packed experts to NZ; returns count."""
    shim = _LayerShim([head.layers[0]])
    return (convert_modules_to_nz(mtp_nz_modules(head))
            + convert_moe_weights_to_nz(shim))
