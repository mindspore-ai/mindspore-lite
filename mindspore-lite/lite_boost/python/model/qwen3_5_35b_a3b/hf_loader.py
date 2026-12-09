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
"""Tensor-parallel checkpoint loader for Qwen3.5-35B-A3B.

The checkpoint is a full-precision (bf16) Hugging Face directory of 14
safetensors shards (~72 GB).  Two 300I Duo dies cannot hold one full copy on
the 187 GB host, so the model is built from a TP-shrunk text config and each
tensor is read from its shard, sliced for this rank, and copied into its
parameter.  Only the language model is instantiated: the vision tower and the
MTP layer in the checkpoint are never loaded, because text-only inference does
not use them and they would cost ~2 GB per rank.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

# Checkpoint prefix of the text decoder inside Qwen3_5MoeForConditionalGeneration;
# the adapter builds Qwen3_5MoeForCausalLM, whose decoder lives directly under
# ``model.``.
_CFG_PREFIX = "model.language_model."
_MODEL_PREFIX = "model."


@dataclass(frozen=True)
class ShardDims:
    """Head/intermediate sizes the slicing rules need, from the full config."""

    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    key_heads: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    moe_inter: int
    shared_inter: int

    @classmethod
    def from_config(cls, cfg) -> "ShardDims":
        """Read every head and intermediate size the slicing rules use."""
        return cls(
            head_dim=cfg.head_dim,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            key_heads=cfg.linear_num_key_heads,
            value_heads=cfg.linear_num_value_heads,
            key_head_dim=cfg.linear_key_head_dim,
            value_head_dim=cfg.linear_value_head_dim,
            moe_inter=cfg.moe_intermediate_size,
            shared_inter=cfg.shared_expert_intermediate_size,
        )


def _narrow(tensor: torch.Tensor, dim: int, rank: int, world: int):
    """Return a view of ``rank``'s slice of ``dim``, which must divide evenly."""
    size = tensor.shape[dim]
    if size % world:
        raise ValueError(f"cannot split dim {dim} of size {size} over {world} ranks")
    chunk = size // world
    return tensor.narrow(dim, rank * chunk, chunk)


def _slice_q_proj(tensor, rank, world, dims):
    """Column-shard q_proj, which packs (query, gate) per head along dim 0."""
    heads = dims.num_q_heads // world
    view = tensor.view(dims.num_q_heads, 2 * dims.head_dim, -1)
    local = view[rank * heads:(rank + 1) * heads]
    return local.reshape(heads * 2 * dims.head_dim, -1)


def _slice_in_proj_qkv(tensor, rank, world, dims):
    """Head-structured slice of ``in_proj_qkv`` (channels [q | k | v] × heads)."""
    kd = dims.key_heads * dims.key_head_dim
    vd = dims.value_heads * dims.value_head_dim
    if tensor.shape[0] != 2 * kd + vd:
        raise ValueError(
            f"in_proj_qkv has {tensor.shape[0]} rows, expected {2 * kd + vd}")
    kd_r, vd_r = kd // world, vd // world
    qs = rank * kd_r
    q_part = tensor[qs:qs + kd_r]
    k_part = tensor[kd + qs:kd + qs + kd_r]
    v_part = tensor[2 * kd + rank * vd_r:2 * kd + (rank + 1) * vd_r]
    return torch.cat([q_part, k_part, v_part], dim=0)


def _slice_conv(tensor, rank, world, dims):
    """Depthwise conv weight/bias uses the same channel order as in_proj_qkv."""
    return _slice_in_proj_qkv(tensor, rank, world, dims)


def _slice_experts(name, tensor, rank, world, dims):
    """MoE expert weights: split the intermediate dim of gate/up and down."""
    inter = dims.moe_inter
    if name.endswith("gate_up_proj"):
        gate = tensor[:, :inter, :]
        up = tensor[:, inter:, :]
        return torch.cat(
            [_narrow(gate, 1, rank, world), _narrow(up, 1, rank, world)], dim=1)
    return _narrow(tensor, 2, rank, world)


def _slice_tensor(name, tensor, rank, world, dims: ShardDims):
    """Return this rank's slice of one checkpoint tensor (no copy if replicated)."""
    if tensor.dim() == 0:
        return tensor
    if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
        return _narrow(tensor, 0, rank, world)
    if name.endswith(".self_attn.q_proj.weight"):
        return _slice_q_proj(tensor, rank, world, dims)
    if name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
        return _narrow(tensor, 0, rank, world)
    if name.endswith(".self_attn.o_proj.weight"):
        return _narrow(tensor, 1, rank, world)
    if name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.conv1d.weight",
                      ".linear_attn.conv1d.bias")):
        return _slice_conv(tensor, rank, world, dims)
    if name.endswith((".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_b.weight",
                      ".linear_attn.in_proj_a.weight")):
        return _narrow(tensor, 0, rank, world)
    if name.endswith(".linear_attn.out_proj.weight"):
        return _narrow(tensor, 1, rank, world)
    if ".mlp.experts." in name:
        return _slice_experts(name, tensor, rank, world, dims)
    if name.endswith((".mlp.shared_expert.gate_proj.weight",
                      ".mlp.shared_expert.up_proj.weight")):
        return _narrow(tensor, 0, rank, world)
    if name.endswith(".mlp.shared_expert.down_proj.weight"):
        return _narrow(tensor, 1, rank, world)
    return tensor


def _shrink_config(cfg, world: int):
    """Shrink the config's per-rank dimensions in place."""
    if cfg.num_key_value_heads < world:
        raise ValueError(
            f"{cfg.num_key_value_heads} KV heads cannot be split over {world} ranks")
    for field in ("num_attention_heads", "num_key_value_heads",
                  "moe_intermediate_size", "shared_expert_intermediate_size",
                  "linear_num_key_heads", "linear_num_value_heads"):
        value = getattr(cfg, field)
        if value % world:
            raise ValueError(f"{field}={value} is not divisible by world={world}")
        setattr(cfg, field, value // world)


def load_qwen3_5_moe_tp(model_dir: str, rank: int, world: int, *,
                        dtype: torch.dtype = torch.float16):
    """Load one rank's TP slice of a Qwen3.5-35B-A3B checkpoint.

    The model is built with ``Qwen3_5MoeForCausalLM`` (text decoder + lm_head,
    no vision tower), from a config whose head counts and MoE intermediate
    sizes are divided by ``world``.  Every checkpoint tensor is then read from
    its safetensors shard, sliced, cast to ``dtype`` and copied into the
    parameter.  Call ``boost_qwen3_5_35b_a3b`` with ``shard_tp=False`` in its
    ``BoostOptions`` afterwards: the weights are already sliced, but the
    communication wrappers and the custom-op forwards still have to be
    installed.
    """
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForCausalLM
    from transformers.initialization import no_init_weights

    full = Qwen3_5MoeConfig.from_pretrained(model_dir)
    cfg = copy.deepcopy(full.text_config)
    dims = ShardDims.from_config(cfg)
    _shrink_config(cfg, world)
    setattr(cfg, "_attn_implementation", "eager")

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            model = Qwen3_5MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(old_dtype)

    copied, skipped = _copy_checkpoint(model, model_dir, rank, world, dims,
                                      dtype)
    model.eval()
    logger.info("%s", f"  TP slice loader: rank {rank}/{world}, "
                      f"{copied} tensors copied, {skipped} skipped "
                      f"(vision/MTP/tied lm_head), {dtype}")
    return model


class _ShardCursor:
    """Lazily open one shard file at a time and drop the previous mapping."""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.file = None
        self.handle = None

    def get(self, name, file_name):
        """Return tensor ``name`` from ``file_name``, reusing an open handle."""
        if file_name != self.file:
            # Drop the previous shard's mapping before opening the next one:
            # the index orders tensors by file, so one handle at a time is all
            # that is ever needed (the checkpoint is ~70 GB on disk).
            self.handle = None
            self.file = file_name
            self.handle = safe_open(os.path.join(self.model_dir, file_name),
                                    framework="pt", device="cpu")
        return self.handle.get_tensor(name)


def _read_weight_map(model_dir):
    """Return the tensor-name to shard-file map of the checkpoint index."""
    path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(path, encoding="utf-8") as index_file:
        return json.load(index_file)["weight_map"]


def _warn_unexpected(names):
    """Warn about checkpoint tensors that have no parameter on this rank."""
    if not names:
        return
    # A skip is expected only for the vision tower, the MTP layer and the tied
    # lm_head; anything else would leave a parameter uninitialised.
    logger.warning("%s", "  TP slice loader: uninitialised parameters, "
                         f"{len(names)} tensor(s), first 8: {names[:8]}")


def _copy_checkpoint(model, model_dir, rank, world, dims, dtype):
    """Copy every checkpoint tensor into this rank's slice; (copied, skipped)."""
    weight_map = _read_weight_map(model_dir)
    params = dict(model.named_parameters())
    cursor = _ShardCursor(model_dir)
    stats = {"copied": 0, "skipped": 0}
    unexpected = []
    try:
        for name, file_name in weight_map.items():
            local_name = _local_name(name)
            param = params.get(local_name) if local_name is not None else None
            if param is None:
                stats["skipped"] += 1
                if not _is_known_skip(name):
                    unexpected.append(name)
                continue
            with torch.no_grad():
                param.data.copy_(
                    _slice_tensor(local_name, cursor.get(name, file_name),
                                  rank, world, dims).to(dtype))
            stats["copied"] += 1
    finally:
        cursor.handle = None
    _warn_unexpected(unexpected)
    return stats["copied"], stats["skipped"]


# Checkpoint tensors that deliberately have no parameter of their own.
_KNOWN_SKIP_PREFIXES = ("model.visual.", "model.mtp.", "mtp.")
_KNOWN_SKIP_NAMES = frozenset({"lm_head.weight"})


def _is_known_skip(name: str) -> bool:
    """True for the tensors the text model does not load on purpose."""
    return name in _KNOWN_SKIP_NAMES or name.startswith(_KNOWN_SKIP_PREFIXES)


def _local_name(name: str):
    """Map a checkpoint key to the adapter's parameter name (None = unused)."""
    if name.startswith(_CFG_PREFIX):
        return _MODEL_PREFIX + name[len(_CFG_PREFIX):]
    if name == "lm_head.weight":
        return name
    return None
