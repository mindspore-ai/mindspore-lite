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
"""LiteBoost adaptation entry point for Qwen3.5-35B-A3B on Atlas 300I Duo."""

from __future__ import annotations

import importlib
import logging
import os
import types
from dataclasses import dataclass

import torch
import torch.distributed as dist

from lite_boost.parallel._initializer import get_rank, get_world_size

from .model import (
    _chunk_wrapper,
    _get_text_model,
    _is_310p,
    _patch_residual_layer_forward,
    _patch_rms_norm,
    _patch_rms_norm_gated,
    _recurrent_wrapper,
    _shard_vocab_parallel,
    fuse_gdn_projections,
    fuse_moe_projections,
    fuse_qkv_projections,
    install_layer_scoped_kernels,
    patch_fused_moe,
    qwen3_5_moe_eager_attn_forward,
    qwen3_5_moe_full_attn_forward,
    shard_qwen3_5_moe_tp,
    torch_causal_conv1d_update_graph,
    wrap_sharded_qwen3_5_moe_tp,
)

logger = logging.getLogger(__name__)

# torch_npu falls back to submitting every op synchronously unless this is in
# the environment when ACL initialises, and on 300IDUO a decode step is one long
# stretch of submissions: the async task queue takes the same 64-token step
# from 121.6 to 94.9 ms/token.  A launcher that exports it before starting
# Python always wins; setting it here only covers callers that import this
# adapter before their first device op, and setting it after ACL has already
# initialised is a silent no-op rather than an error.
os.environ.setdefault("TASK_QUEUE_ENABLE", "2")


def _pin_compile_mode():
    """Use the cheaper op-execute path on 300IDUO.

    A one-token decode step here is host-dispatch bound (2676 launches, ~131 ms
    of queueing against ~50 ms of device time), so the per-launch host cost is
    what the step pays for.  Measured at decode shapes, the non-jit path costs
    29 us per matmul against 65 us, and 20 us per element-wise op against 26,
    which removes ~5 ms from every token.
    """
    importlib.import_module("torch_npu")
    mode = os.environ.get("LB_JIT_COMPILE")
    if mode is None:
        mode = "0" if _is_310p() else None
    if mode is not None:
        torch.npu.set_compile_mode(jit_compile=mode == "1")


def _require_custom_ops(op_names):
    """Fail fast when an AscendC op this configuration needs is not registered.

    The adapter has no stock fallback: a missing op means the wheel was built
    without it or ``liblite_boost_ops.so`` never loaded, and running on the
    reference kernels would silently change both latency and numerics.
    """
    # Importing .model above loads lite_boost.ops, which registers the ops.
    missing = [name for name in op_names
               if not hasattr(torch.ops.lite_boost, name)]
    if not missing:
        return
    raise RuntimeError(
        "Qwen3.5-35B-A3B LiteBoost requires the AscendC ops "
        f"{', '.join(missing)}, but they are not registered. Rebuild/install "
        "the wheel from mindspore-lite/lite_boost with `bash build.sh` and "
        "source the matching CANN set_env.sh before running."
    )


def _install_gdn_kernels(text_model):
    """Point each GatedDeltaNet layer at the custom chunk/recurrent ops."""
    # HF calls the GDN kernels through module globals; redirect them to the
    # per-layer replacements installed here (see install_layer_scoped_kernels).
    install_layer_scoped_kernels()
    # LB_GDN_CUSTOM=0 keeps HuggingFace's reference GDN kernels, for accuracy
    # bisection against the custom ops.
    use_custom = os.environ.get("LB_GDN_CUSTOM", "1") == "1"
    use_conv_update = os.environ.get("LB_GDN_CONV_UPDATE", "1") == "1"
    patched = 0
    for layer in text_model.layers:
        la = getattr(layer, "linear_attn", None)
        if la is None:
            continue
        la.causal_conv1d_fn = None
        if use_custom:
            if use_conv_update:
                la.causal_conv1d_update = torch_causal_conv1d_update_graph
            la.chunk_gated_delta_rule = _chunk_wrapper(la)
            la.recurrent_gated_delta_rule = _recurrent_wrapper(la)
            patched += 1
    return patched


def _install_attn_forwards(text_model, attn_fwd):
    """Swap the full-attention forward on every full-attention layer."""
    patched = 0
    for layer in text_model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        attn.forward = types.MethodType(attn_fwd, attn)
        patched += 1
    return patched


def _patch_norms(text_model, fuse_gated):
    """Fuse the RMSNorm layers onto `npu_rms_norm`."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeRMSNorm, Qwen3_5MoeRMSNormGated,
    )
    patched = 0
    for layer in text_model.layers:
        patched += _patch_one_norm(layer.input_layernorm, Qwen3_5MoeRMSNorm)
        patched += _patch_one_norm(layer.post_attention_layernorm,
                                   Qwen3_5MoeRMSNorm)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            patched += _patch_one_norm(attn.q_norm, Qwen3_5MoeRMSNorm)
            patched += _patch_one_norm(attn.k_norm, Qwen3_5MoeRMSNorm)
        la = getattr(layer, "linear_attn", None)
        if fuse_gated and la is not None:
            patched += _patch_one_norm(la.norm, Qwen3_5MoeRMSNormGated,
                                       gated=True)
    patched += _patch_one_norm(getattr(text_model, "norm", None),
                               Qwen3_5MoeRMSNorm)
    return patched


def _patch_one_norm(module, norm_cls, gated=False):
    """Patch one norm instance if it is of the expected class; 0 or 1."""
    if module is None or not isinstance(module, norm_cls):
        return 0
    if getattr(module, "fused_gamma", None) is not None:
        return 0
    if gated:
        _patch_rms_norm_gated(module)
    else:
        _patch_rms_norm(module)
    return 1


def _patch_add_rms_norm(text_model):
    """Fuse the residual add + post-attention norm on every decoder layer."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
    )
    patched = 0
    for layer in text_model.layers:
        if isinstance(layer, Qwen3_5MoeDecoderLayer) and \
                _patch_residual_layer_forward(layer):
            patched += 1
    return patched


def _shard_or_wrap(model, *, world_size, shard_tp):
    """Slice the weights (or adopt pre-sliced ones) and add the AR wrappers."""
    if world_size <= 1:
        return
    rank = get_rank() if (dist is not None and dist.is_initialized()) else 0
    if shard_tp:
        shard_qwen3_5_moe_tp(model, rank, world_size)
    else:
        # The pre-sliced loader keeps the full vocab on every rank; decode
        # streams the lm_head weight once per token, so splitting the vocab
        # rows halves that traffic (and the embedding table with it).  On by
        # default on 300IDUO; LB_TP_VOCAB_PARALLEL forces it either way.
        env_vp = os.environ.get("LB_TP_VOCAB_PARALLEL")
        use_vp = (_is_310p() if env_vp is None else env_vp == "1")
        if use_vp:
            _shard_vocab_parallel(model, rank, world_size)
    # Both paths need the all-reduce points: the in-place shard slices weights
    # but installs no wrapper, and the wrappers are idempotent.
    wrap_sharded_qwen3_5_moe_tp(model, rank, world_size)


def _check_world_size(world_size):
    """Refuse a planned shard count that differs from the live group size."""
    if world_size is None or dist is None or not dist.is_initialized():
        return
    # The sharding is planned from this value while the all-reduces run over
    # the real process group; a mismatch would split weights into a different
    # number of ranks than the collectives sum.
    if world_size != dist.get_world_size():
        raise ValueError(
            f"opts.world_size {world_size} does not match the process "
            f"group ({dist.get_world_size()})")


@dataclass(frozen=True)
class BoostOptions:
    """Optimisation switches for `boost_qwen3_5_35b_a3b`.

    Every fusion flag defaults to ``False``; the 300IDUO launch scripts pass the
    tuned set explicitly.  ``shard_tp=True`` slices a full checkpoint in place;
    a pre-sliced one (``load_qwen3_5_moe_tp``) needs ``shard_tp=False``.
    ``use_310p_attn`` picks the SoC-dependent default of ``fuse_qkv``.
    """

    world_size: int | None = None
    fuse_rms_norm: bool = False
    fuse_rms_norm_gated: bool = False
    fuse_moe: bool = False
    fuse_moe_router: bool = False
    use_eager: bool = False
    use_310p_attn: bool | None = None
    shard_tp: bool = True
    fuse_qkv: bool | None = None


def boost_qwen3_5_35b_a3b(model, config: dict | None = None, *,
                          options: BoostOptions | None = None,
                          mode: str = "tp"):
    """Patch a Qwen3.5-35B-A3B model in place for LiteBoost NPU inference.

    ``config`` exists so BoostManager can dispatch here like it does for other
    adapters; this model selects its optimizations through ``options`` instead
    of YAML sections, so the dict is not read.  See ``BoostOptions`` for what
    each switch does.

    ``fuse_qkv`` defaults to the detected SoC (on for 300IDUO, off elsewhere);
    ``use_310p_attn`` overrides the SoC that default is based on.
    ``shard_tp=False`` is for a checkpoint already
    loaded pre-sliced (``load_qwen3_5_moe_tp``); the communication wrappers are
    still installed.  NZ weight packing is a separate call
    (``convert_*_weights_to_nz``) because it needs the weights on the NPU.
    """
    del config  # BoostManager dispatch contract only; options carries the switches
    if mode != "tp":
        raise ValueError(f"mode must be 'tp', got {mode!r}")
    opts = options or BoostOptions()
    _check_world_size(opts.world_size)
    _pin_compile_mode()
    if os.environ.get("LB_GDN_CUSTOM", "1") == "1":
        _require_custom_ops(["chunk_gated_delta_rule",
                             "recurrent_gated_delta_rule"])

    fuse_qkv = _resolve_fuse_qkv(opts)
    text_model = _install_attention(model, opts)
    _shard_or_wrap(model,
                   world_size=(get_world_size() if opts.world_size is None
                               else opts.world_size),
                   shard_tp=opts.shard_tp)

    if fuse_qkv:
        # After sharding: the fused weight concatenates this rank's slices.
        _install_projection_fusions(model)
    if opts.fuse_rms_norm:
        _install_norm_fusions(text_model, opts.fuse_rms_norm_gated)
    if opts.fuse_moe:
        _install_moe_fusions(model, text_model, opts.fuse_moe_router)
    return model


def _resolve_fuse_qkv(opts: "BoostOptions") -> bool:
    """Fused qkv projection: explicit option, else on where it wins (300IDUO)."""
    if opts.fuse_qkv is not None:
        return opts.fuse_qkv
    use_310p_attn = _is_310p() if opts.use_310p_attn is None \
        else opts.use_310p_attn
    env_fuse_qkv = os.environ.get("LB_FUSED_QKV")
    return use_310p_attn if env_fuse_qkv is None else env_fuse_qkv == "1"


def _install_attention(model, opts: "BoostOptions"):
    """Point every layer at the GDN custom ops and the chosen attention."""
    text_model = _get_text_model(model)
    n_gdn = _install_gdn_kernels(text_model)
    attn_fwd = (qwen3_5_moe_eager_attn_forward if opts.use_eager
                else qwen3_5_moe_full_attn_forward)
    n_attn = _install_attn_forwards(text_model, attn_fwd)
    logger.info("%s", f"  boost: {n_gdn} GDN layers on custom ops, "
                      f"{n_attn} full-attn layers on "
                      f"{'eager' if opts.use_eager else 'PFA/IFA'}")
    return text_model


def _install_projection_fusions(model):
    """Merge q/k/v (and the GDN input projections) into one matmul each."""
    fused = fuse_qkv_projections(model)
    if fused:
        logger.info("%s", f"  fuse_qkv=True ({fused} layers → "
                          f"single qkv_proj)")
    gdn_fused = fuse_gdn_projections(model)
    if gdn_fused:
        logger.info("%s", f"  fuse_gdn_proj=True ({gdn_fused} layers → "
                          f"single GDN in-proj)")


def _install_norm_fusions(text_model, fuse_gated):
    """Route the norms through `npu_rms_norm` and fuse add + post-norm."""
    patched = _patch_norms(text_model, fuse_gated)
    logger.info("%s", f"  fuse_rms_norm=True ({patched} norms → npu_rms_norm)")
    if os.environ.get("LB_ADD_RMSNORM", "1") == "1":
        layers = _patch_add_rms_norm(text_model)
        logger.info("%s", f"  fuse_add_rmsnorm=True ({layers} layers → "
                          f"npu_add_rms_norm)")


def _install_moe_fusions(model, text_model, fuse_router):
    """Install the fused expert flow, and the shared/router/gate matmul."""
    moe_enabled = os.environ.get("LB_MOE_FUSED", "2") != "0"
    _patch_moe(text_model, fuse_router)
    if moe_enabled and os.environ.get("LB_MOE_IN_PROJ", "1") == "1":
        layers = fuse_moe_projections(model)
        # The fused in-projection computes the routing itself, so an installed
        # router forward is not reached on these layers.
        router_note = " (router folded into the fused projection)" \
            if fuse_router else ""
        logger.info("%s", f"  fuse_moe_in_proj=True ({layers} layers → "
                          f"one shared/router/gate matmul){router_note}")


def _patch_moe(text_model, fuse_moe_router):
    """Install the fused expert flow (and optionally the fused router)."""
    moe_mode_env = os.environ.get("LB_MOE_FUSED", "2")
    if moe_mode_env == "0":
        return
    moe_mode = {"2": "cann", "1": "sort"}.get(moe_mode_env, "cann")
    decode_grouped = os.environ.get("LB_MOE_DECODE_GROUPED", "1") == "1"
    patched_moe, patched_router = patch_fused_moe(
        text_model, mode=moe_mode, decode_grouped=decode_grouped,
        fuse_router=fuse_moe_router, owner="boost",
    )
    router_msg = f", {patched_router} routers fused" if fuse_moe_router else ""
    logger.info("%s", f"  fuse_moe=True ({patched_moe} experts modules → "
                      f"{moe_mode} flow, decode_grouped={decode_grouped}"
                      f"{router_msg})")
