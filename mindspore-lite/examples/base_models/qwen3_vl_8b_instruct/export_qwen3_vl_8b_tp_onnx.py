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
# pylint: disable=not-callable
"""Qwen3-VL-8B-Instruct TP=2 ONNX export (vision stays 1p).

Shards the LLM decoder with tensor parallelism (one process per rank at
runtime, HCCL AllReduce between them):

  * full attention: q/k/v column-parallel (16 q heads / 4 kv heads per rank),
    o_proj row-parallel + AllReduce;
  * MLP: gate/up column-parallel, down row-parallel + AllReduce;
  * embedding / q_norm / k_norm / layernorms / lm_head / vision tower
    replicated (both ranks therefore produce identical logits).

Graph split:

  * Vision Tower  -- 1p, converted with ``--optimize=ascend_oriented``;
  * LLM Prefill   -- dynamic seq, additive causal mask as an input;
  * LLM Decode    -- one static graph per KV capacity bucket.

The TP graphs are converted with ``--optimize=none`` and compiled online by
GE (``provider=ge``), which is why every custom-op node carries explicit
shape/type attributes.

Smoke test: ``--num-layers 2`` keeps only the first two decoder layers.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import torch._dynamo

    torch._dynamo.disable()
except Exception:
    pass

try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError:
    print("Error: transformers package not found or version too low.")
    sys.exit(1)


TP_SIZE = 2
TP_RANK = 0

# InnerBatchMatMul is a 310P custom op that beats the built-in BatchMatMulV3 on
# the prefill GEMMs (M = seq, large N).  At decode (M = 1) the built-in path
# wins, so only the prefill graph uses it.
USE_INNER_BMM = True
TP_INNER_BMM_TAGS = {"q", "k", "v", "o", "gate", "up", "down"}

# Prefill attention as one fused PromptFlashAttention node (GQA native) instead
# of materialising the S×S score matrix.  Off by default; the mask-consuming
# path differs, so validate it with the accuracy harness before enabling.
USE_PREFILL_PFA = False

# Qwen3-VL-8B-Instruct text dimensions (defaults; ``_apply_text_config`` reads
# the model's config.json before export).
HIDDEN = 4096
NUM_LAYERS = 36
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
MLP_INTER = 12288
VOCAB = 151936
NUM_DEEPSTACK = 3

# Fixed width of the padded image-embedding inputs.  The gather inside the
# graph only consumes the first ``num_image_tokens`` rows, so one graph serves
# every image resolution up to this many tokens (512px = 256).
IMAGE_TOKENS_MAX = 1024


def _apply_text_config(model_id):
    """Sync the module-level dimension constants with the model's config.json."""
    global HIDDEN, NUM_LAYERS, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, MLP_INTER
    global VOCAB, NUM_DEEPSTACK
    cfg_path = Path(model_id) / "config.json"
    if not cfg_path.exists():
        print(f"{cfg_path} not found; assuming Qwen3-VL-8B text dimensions.")
        return
    cfg = json.loads(cfg_path.read_text())
    tc = cfg.get("text_config", cfg)
    HIDDEN = int(tc["hidden_size"])
    NUM_LAYERS = int(tc["num_hidden_layers"])
    NUM_Q_HEADS = int(tc["num_attention_heads"])
    NUM_KV_HEADS = int(tc["num_key_value_heads"])
    HEAD_DIM = int(tc.get("head_dim", HIDDEN // NUM_Q_HEADS))
    MLP_INTER = int(tc["intermediate_size"])
    VOCAB = int(tc["vocab_size"])
    NUM_DEEPSTACK = len(cfg.get("vision_config", {}).get(
        "deepstack_visual_indexes", []) or [])
    print(f"text config: hidden={HIDDEN} mlp={MLP_INTER} layers={NUM_LAYERS} "
          f"q_heads={NUM_Q_HEADS} kv_heads={NUM_KV_HEADS} head_dim={HEAD_DIM} "
          f"vocab={VOCAB} deepstack={NUM_DEEPSTACK}")


# ---------------------------------------------------------------------------
# Vision Tower (1p, exported once per image resolution)
# ---------------------------------------------------------------------------
class VisionTowerWrapper(torch.nn.Module):
    """
    Wrapper for Qwen3-VL Vision Tower to cache position embeddings.
    """

    def __init__(self, vision_tower, dummy_grid_thw):
        """
        Initialize Qwen3-VL Vision Tower wrapper.
        """
        super().__init__()
        self.vision_tower = vision_tower
        self.dummy_grid_thw = dummy_grid_thw
        with torch.no_grad():
            cached_pos_embeds = vision_tower.fast_pos_embed_interpolate(dummy_grid_thw)
            cached_rot_pos_emb = vision_tower.rot_pos_emb(dummy_grid_thw)
        vision_tower.fast_pos_embed_interpolate = lambda x: cached_pos_embeds
        vision_tower.rot_pos_emb = lambda x: cached_rot_pos_emb

    def forward(self, pixel_values):
        """
        Forward pass for Qwen3-VL Vision Tower wrapper.
        """
        outputs = self.vision_tower(
            pixel_values, grid_thw=self.dummy_grid_thw, return_dict=True
        )
        image_embeds = outputs.pooler_output
        deepstack = outputs.deepstack_features
        if isinstance(deepstack, (list, tuple)):
            if len(deepstack) == 0:
                deepstack = image_embeds.new_zeros(
                    (0, image_embeds.shape[0], image_embeds.shape[1])
                )
            else:
                deepstack = torch.stack(deepstack, dim=0)
        return image_embeds, deepstack


def export_vision_tower(model, output_path, device="cpu", vision_image_size=128):
    """
    Export Qwen3-VL Vision Tower to ONNX.
    """
    print(f"Exporting Vision Tower to {output_path}...")

    vision_tower = model.model.visual
    vision_tower.eval()
    vision_tower.to(device)

    patch_size = model.config.vision_config.patch_size
    grid_h = int(vision_image_size) // int(patch_size)
    grid_w = int(vision_image_size) // int(patch_size)
    dummy_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.int64).to(device)
    dummy_seq_len = int(
        dummy_grid_thw[0, 0].item()
        * dummy_grid_thw[0, 1].item()
        * dummy_grid_thw[0, 2].item()
    )
    dummy_pixel_values = torch.randn(
        dummy_seq_len, 1536, device=device, dtype=torch.float16
    )

    wrapper = VisionTowerWrapper(vision_tower, dummy_grid_thw)

    try:
        print("Exporting Vision Tower with legacy exporter...")

        from torch.onnx import utils as onnx_utils

        vision_tower.eval()
        wrapper.eval()

        with torch.no_grad():
            onnx_utils.export(
                wrapper,
                (dummy_pixel_values,),
                output_path,
                input_names=["pixel_values"],
                output_names=["image_embeds", "deepstack_embeds"],
                opset_version=14,
                do_constant_folding=True,
            )
        print("Vision Tower exported successfully.")
    except (RuntimeError, ValueError, TypeError, OSError) as e:
        print(f"Failed to export Vision Tower with trace, trying direct export: {e}")
        try:
            print(f"Exporting Vision Tower to {output_path}...")
            vision_tower.eval()
            wrapper.eval()
            with torch.no_grad():
                torch.onnx.export(
                    wrapper,
                    (dummy_pixel_values,),
                    output_path,
                    input_names=["pixel_values"],
                    output_names=["image_embeds", "deepstack_embeds"],
                    opset_version=18,
                    do_constant_folding=True,
                )
            print("Vision Tower exported successfully.")
        except (RuntimeError, ValueError, TypeError, OSError) as e2:
            print(f"Failed to export Vision Tower: {e2}")
            import traceback

            traceback.print_exc()


# ---------------------------------------------------------------------------
# Custom nodes consumed by the Ascend GE plugin (optimize=none + HCCL)
# ---------------------------------------------------------------------------
class AllReduceSum(torch.autograd.Function):
    """AllReduce(sum) across the TP group; GE lowers it to HcomAllReduce."""

    @staticmethod
    def forward(ctx, x):
        del ctx
        return x

    @staticmethod
    def symbolic(graph, x):
        """Emit the AllReduce Custom node consumed by the Ascend backend."""
        y = graph.op(
            "Custom", x,
            type_s="AllReduce",
            input_names_s=["x"],
            optional_input_names_s=[],
            output_names_s=["y"],
            output_num_i=1,
            input_index_i=[0],
            op_s="sum",
            group_s="hccl_world_group",
            rank_size_i=int(TP_SIZE),
            fusion_i=0,
        )
        y.setType(x.type())
        return y


def allreduce_sum(x):
    """Sum ``x`` across ranks (identity when TP is disabled)."""
    if TP_SIZE <= 1:
        return x
    return AllReduceSum.apply(x)


class InnerBatchMatMulTP(torch.autograd.Function):
    """Export ``y = x1 @ x2`` as the 310P InnerBatchMatMul Custom operator."""

    @staticmethod
    def forward(ctx, x1, x2):
        """Reference implementation used while tracing."""
        del ctx
        if torch.onnx.is_in_onnx_export():
            batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
            return x1.new_empty(tuple(batch_shape) + (x1.shape[-2], x2.shape[-1]))
        return torch.matmul(x1, x2)

    @staticmethod
    def symbolic(graph, x1, x2):
        """Emit the InnerBatchMatMul Custom node."""
        x1_sizes = x1.type().sizes()
        x2_sizes = x2.type().sizes()
        x1_dim = x1.type().dim()
        x2_dim = x2.type().dim()
        if x1_dim is None or x2_dim is None or x1_dim < 2 or x2_dim < 2:
            raise ValueError("InnerBatchMatMul requires rank >= 2 tensors")
        batch_rank = max(x1_dim, x2_dim) - 2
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
            # No bias: the two-input encoding is the one the ONNX converter
            # handles; the optional bias slot breaks GE inference.
            input_names_s=["x1", "x2"],
            output_names_s=["y"],
            outputs_shape_s=",".join(str(v) for v in [len(attr_dims)] + attr_dims),
            output_num_i=1,
            dtype_i=10,
        )
        out.setType(x1.type().with_sizes(out_sizes))
        return out


class PromptFlashAttentionTP(torch.autograd.Function):
    """Prefill attention as one PromptFlashAttention Custom node (BNSD, GQA)."""

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, scale_value,
                num_kv_heads):
        """Reference forward used while tracing."""
        del ctx
        rep = num_heads // num_kv_heads if 0 < num_kv_heads < num_heads else 1
        key_ref = (key.repeat_interleave(rep, dim=1) if rep > 1 else key)
        value_ref = (value.repeat_interleave(rep, dim=1) if rep > 1 else value)
        scores = torch.matmul(query, key_ref.transpose(2, 3)) * float(scale_value)
        if atten_mask is not None:
            scores = scores.masked_fill(atten_mask, torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(probs, value_ref)

    @staticmethod
    def symbolic(graph, query, key, value, atten_mask, num_heads, scale_value,
                 num_kv_heads):
        """Emit the PromptFlashAttention Custom node."""
        inputs = [query, key, value]
        idx = [0, 1, 2]
        if atten_mask is not None:
            inputs.append(atten_mask)
            idx.append(3)
        out = graph.op(
            "Custom", *inputs,
            type_s="PromptFlashAttention",
            input_names_s=["query", "key", "value", "atten_mask"],
            optional_input_names_s=["atten_mask"],
            output_names_s=["attention_out"],
            output_num_i=1,
            input_index_i=idx,
            num_heads_i=int(num_heads),
            num_key_value_heads_i=int(num_kv_heads),
            scale_value_f=float(scale_value),
            input_layout_s="BNSD",
            inner_precise_i=1,
        )
        out.setType(query.type())
        return out


class ScatterUpdateTP(torch.autograd.Function):
    """Scatter update writing one position of the KV cache."""

    @staticmethod
    def forward(ctx, var, indices, updates, axis):
        """Torch reference used while tracing."""
        del ctx
        axis = int(axis)
        result = var.clone()
        positions = indices.to(torch.int64).reshape(-1)
        index = positions.reshape(-1, 1, 1, 1).expand(
            updates.size(0), updates.size(1), 1, updates.size(3))
        result.scatter_(axis, index, updates.to(var.dtype))
        return result

    @staticmethod
    def symbolic(graph, var, indices, updates, axis):
        """Emit the Scatter Custom node."""
        out = graph.op(
            "Custom", var, indices, updates,
            input_index_i=[0, 1, 2],
            input_names_s=["var", "indices", "updates"],
            optional_input_names_s=[],
            output_names_s=["var"],
            type_s="Scatter",
            reduce_s="update",
            axis_i=int(axis),
        )
        out.setType(var.type())
        return out


class IncreFlashAttentionTP(torch.autograd.Function):
    """IncreFlashAttention Custom node (BNSD, GQA expanded before the call)."""

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, scale_value,
                num_kv_heads):
        """Reference forward used while tracing the IFA Custom node."""
        del ctx
        key_ref, value_ref = key, value
        if 0 < num_kv_heads < num_heads:
            rep = num_heads // num_kv_heads
            key_ref = key_ref.repeat_interleave(rep, dim=1)
            value_ref = value_ref.repeat_interleave(rep, dim=1)
        attn = torch.matmul(query, key_ref.transpose(2, 3)) * float(scale_value)
        if atten_mask is not None:
            mask = atten_mask.to(torch.bool)
            if mask.dim() == 4 and mask.shape[1] == 1:
                mask = mask.expand(attn.shape[0], attn.shape[1], mask.shape[2],
                                   mask.shape[3])
            attn = attn.masked_fill(mask, torch.finfo(attn.dtype).min)
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(attn, value_ref)

    @staticmethod
    def symbolic(graph, query, key, value, atten_mask, num_heads, scale_value,
                 num_kv_heads):
        """Emit the IncreFlashAttention Custom node."""
        inputs = [query, key, value]
        idx = [0, 1, 2]
        if atten_mask is not None:
            inputs.append(atten_mask)
            idx.append(3)
        out = graph.op(
            "Custom", *inputs,
            type_s="IncreFlashAttention",
            input_names_s=["query", "key", "value", "atten_mask"],
            optional_input_names_s=["atten_mask"],
            output_names_s=["attention_out"],
            output_num_i=1,
            input_index_i=idx,
            num_heads_i=int(num_heads),
            scale_value_f=float(scale_value),
            input_layout_s="BNSD",
            num_key_value_heads_i=int(num_kv_heads),
            block_size_i=0,
            inner_precise_i=1,
        )
        out.setType(query.type())
        return out


# ---------------------------------------------------------------------------
# Weight sharding
# ---------------------------------------------------------------------------
def _rows(w, start, n):
    return w[start:start + n].detach().contiguous().half()


def _cols(w, start, n):
    return w[:, start:start + n].detach().contiguous().half()


def shard_weights(text_model, rank):
    """Return {(layer_idx, tag): tensor} for this rank (weights stored [in, out])."""
    shards = {}
    q_per = NUM_Q_HEADS // TP_SIZE * HEAD_DIM        # 2048 rows per rank
    kv_per = NUM_KV_HEADS // TP_SIZE * HEAD_DIM      # 512 rows per rank
    inter_per = MLP_INTER // TP_SIZE                 # 6144
    for i, layer in enumerate(text_model.layers):
        sa = layer.self_attn
        shards[(i, "q")] = _rows(sa.q_proj.weight, rank * q_per, q_per)
        shards[(i, "k")] = _rows(sa.k_proj.weight, rank * kv_per, kv_per)
        shards[(i, "v")] = _rows(sa.v_proj.weight, rank * kv_per, kv_per)
        shards[(i, "o")] = _cols(sa.o_proj.weight, rank * q_per, q_per)
        mlp = layer.mlp
        shards[(i, "gate")] = _rows(mlp.gate_proj.weight, rank * inter_per, inter_per)
        shards[(i, "up")] = _rows(mlp.up_proj.weight, rank * inter_per, inter_per)
        shards[(i, "down")] = _cols(mlp.down_proj.weight, rank * inter_per, inter_per)
    return shards


# ---------------------------------------------------------------------------
# TP-sharded helpers shared by prefill and decode
# ---------------------------------------------------------------------------
class _TPLayerMixin:
    """Weight accessors shared by the prefill and decode wrappers."""

    def _w(self, i, tag):
        return getattr(self, self._names[(i, tag)])

    @staticmethod
    def _lin(x, w):
        # F.linear dispatches to an optimized CPU kernel while tracing; a plain
        # fp16 torch.matmul on CPU is emulated and thousands of times slower.
        return F.linear(x, w)

    def _lin_bmm(self, i, tag, x):
        """Linear via InnerBatchMatMul when the sharded shape benefits."""
        if (i, tag) in self._bmm_names and x.dtype == torch.float16:
            return InnerBatchMatMulTP.apply(
                x, getattr(self, self._bmm_names[(i, tag)]))
        return self._lin(x, self._w(i, tag))

    def _register_shards(self, text_model, prefix, with_bmm=False):
        """Register this rank's shards.

        When a projection goes through InnerBatchMatMul only the *transposed*
        copy is ever traced, so the [in, out] copy is dropped: registering both
        doubles the prefill graph (21GB vs 12GB external data at 36 layers).
        """
        shards = shard_weights(text_model, TP_RANK)
        self._names = {}
        self._bmm_names = {}
        for (i, tag), tensor in shards.items():
            use_bmm = with_bmm and tag in TP_INNER_BMM_TAGS
            if not use_bmm:
                name = f"{prefix}_{i}_{tag}"
                self.register_buffer(name, tensor, persistent=False)
                self._names[(i, tag)] = name
            if use_bmm:
                bname = f"bt{prefix}_{i}_{tag}"
                self.register_buffer(bname, tensor.t().contiguous(),
                                     persistent=False)
                self._bmm_names[(i, tag)] = bname
        del shards


def _rms_norm(norm_mod, x):
    """RMSNorm with a reduce-free sum-of-squares.

    The sum-of-squares is computed as a matmul against a ones vector instead
    of a ReduceSum: under GE-online the hidden-axis reduction is unreliable
    for some rows (measured at 8 layers: layer 7 token 0 got a stale scale, so
    its un-normalised v projection came out 22.5x too large while the
    normalisation-insensitive k looked fine).  The matmul runs on the cube.
    """
    eps = float(getattr(norm_mod, "variance_epsilon",
                        getattr(norm_mod, "eps", 1e-6)))
    k_dim = int(x.shape[-1])
    chunk = 128 if k_dim % 128 == 0 else k_dim
    xs = x * 0.03125                                   # fp16, |xs| <= ~0.1
    xs2 = (xs * xs).reshape(*x.shape[:-1], k_dim // chunk, chunk)
    ones = torch.ones(chunk, 1, dtype=torch.float16, device=x.device)
    part = torch.matmul(xs2, ones)                     # [B, S, n, 1] fp16
    var = part.float().sum(dim=-2) * (1024.0 / float(k_dim))
    scale = torch.rsqrt(var + eps).to(x.dtype)
    return x * scale * norm_mod.weight


def _mlp_tp(self, i, layer, hidden):
    """TP MLP: gate/up column-parallel, down row-parallel (+AllReduce)."""
    gate = self._lin_bmm(i, "gate", hidden) if (
        (i, "gate") in self._bmm_names) else self._lin(hidden, self._w(i, "gate"))
    up = self._lin_bmm(i, "up", hidden) if (
        (i, "up") in self._bmm_names) else self._lin(hidden, self._w(i, "up"))
    act = layer.mlp.act_fn(gate) * up
    if (i, "down") in self._bmm_names:
        return self._lin_bmm(i, "down", act)
    return self._lin(act, self._w(i, "down"))


def _qkv_proj_tp(self, layer, i, hidden, use_bmm):
    """Column-parallel q/k/v with the per-head q_norm/k_norm applied in place.

    ``self`` is the TP wrapper (weight accessors), ``layer`` the HF decoder
    layer (norms only -- its *_proj weights are never traced).
    """
    sa = layer.self_attn
    batch = hidden.shape[0]
    q_heads = NUM_Q_HEADS // TP_SIZE
    kv_heads = NUM_KV_HEADS // TP_SIZE
    if use_bmm:
        q = self._lin_bmm(i, "q", hidden)
        k = self._lin_bmm(i, "k", hidden)
        v = self._lin_bmm(i, "v", hidden)
    else:
        q = self._lin(hidden, self._w(i, "q"))
        k = self._lin(hidden, self._w(i, "k"))
        v = self._lin(hidden, self._w(i, "v"))
    query = _rms_norm(sa.q_norm, q.view(batch, -1, q_heads, HEAD_DIM)).transpose(1, 2)
    key = _rms_norm(sa.k_norm, k.view(batch, -1, kv_heads, HEAD_DIM)).transpose(1, 2)
    value = v.view(batch, -1, kv_heads, HEAD_DIM).transpose(1, 2)
    return query, key, value


def _apply_rotary(query, key, cos, sin):
    """Rotate q/k with the HF helper (interleaved mrope cos/sin)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    return apply_rotary_pos_emb(query, key, cos, sin)


def _expand_kv(cache, num_heads, num_kv_heads):
    """GQA repeat of a KV cache to ``num_heads`` (matches the 1p IFA call)."""
    rep = num_heads // num_kv_heads
    b, _, cap, d = cache.shape
    return cache.unsqueeze(2).expand(b, num_kv_heads, rep, cap, d).reshape(
        b, num_heads, cap, d)


# ---------------------------------------------------------------------------
# Sharded prefill model
# ---------------------------------------------------------------------------
class Qwen3VLPrefillTP(_TPLayerMixin, torch.nn.Module):
    """TP-sharded Qwen3-VL prefill graph for one rank."""

    def __init__(self, text_model, lm_head, image_token_id, num_deepstack):
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.image_token_id = int(image_token_id)
        self.num_deepstack = int(num_deepstack)
        self.config = text_model.config
        self._register_shards(text_model, "w", with_bmm=USE_INNER_BMM)

    def forward(self, input_ids, position_ids, image_embeds, deepstack_embeds,
                attn_mask, last_index):
        """Build the per-rank prefill outputs from the traced inputs.

        ``last_index`` selects the last real prompt token: only that row's
        logits are needed, and computing the lm_head for the whole sequence
        would cost ~8% of the prefill FLOPs plus a 1.2 GB host copy at seq=4096.
        """
        inputs_embeds = self.text_model.embed_tokens(input_ids)
        image_mask = input_ids == self.image_token_id
        image_values = image_embeds.to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        image_indices = image_mask.long().cumsum(dim=1).clamp(min=1) - 1
        image_values = image_values[image_indices]
        inputs_embeds = torch.where(
            image_mask.unsqueeze(-1), image_values, inputs_embeds)

        deepstack_dense = []
        for d in range(self.num_deepstack):
            ds = deepstack_embeds[d].to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            ds = ds[image_indices]
            deepstack_dense.append(torch.where(
                image_mask.unsqueeze(-1), ds,
                torch.zeros_like(inputs_embeds)))

        mm_position_ids = position_ids[1:] if position_ids.shape[0] == 4 else position_ids
        cos, sin = self.text_model.rotary_emb(inputs_embeds, mm_position_ids)

        q_heads = NUM_Q_HEADS // TP_SIZE
        kv_heads = NUM_KV_HEADS // TP_SIZE
        hidden = inputs_embeds
        present = []
        for i, layer in enumerate(self.text_model.layers):
            residual = hidden
            hidden = _rms_norm(layer.input_layernorm, hidden)
            query, key, value = _qkv_proj_tp(self, layer, i, hidden, use_bmm=True)
            query, key = _apply_rotary(query, key, cos, sin)
            scaling = float(getattr(layer.self_attn, "scaling",
                                    1.0 / (HEAD_DIM ** 0.5)))
            if USE_PREFILL_PFA:
                # No KV repeat: GQA is native to the fused node.  The additive
                # fp16 mask turns into the bool mask the op takes.
                attn = PromptFlashAttentionTP.apply(
                    query.contiguous(), key.contiguous(), value.contiguous(),
                    attn_mask < 0, q_heads, scaling, kv_heads)
            else:
                key_rep = key.repeat_interleave(q_heads // kv_heads, dim=1)
                value_rep = value.repeat_interleave(q_heads // kv_heads, dim=1)
                scores = torch.matmul(query, key_rep.transpose(2, 3)) * scaling
                scores = scores + attn_mask
                probs = F.softmax(scores, dim=-1,
                                  dtype=torch.float32).to(query.dtype)
                attn = torch.matmul(probs, value_rep)
            attn = attn.transpose(1, 2).reshape(
                hidden.shape[0], -1, q_heads * HEAD_DIM).contiguous()
            partial = self._lin_bmm(i, "o", attn)
            hidden = residual + allreduce_sum(partial)

            residual = hidden
            hidden = _rms_norm(layer.post_attention_layernorm, hidden)
            down = _mlp_tp(self, i, layer, hidden)
            hidden = residual + allreduce_sum(down)

            if i < self.num_deepstack:
                hidden = hidden + deepstack_dense[i]
            present.append(key)
            present.append(value)

        hidden = _rms_norm(self.text_model.norm, hidden)
        # lm_head on the last real token only (see the docstring).  Gather on
        # axis 1 keeps the output shape statically known (1, 1, vocab), which
        # GE's dynamic-gear shape inference requires.
        idx = last_index.reshape(1).to(torch.int64)
        last_hidden = hidden.index_select(1, idx)
        logits = self.lm_head(last_hidden)
        return logits, torch.stack(present, dim=0)


def export_prefill_rank(model, rank, out_dir, seq_len, dynamic_seq=True,
                        const_fold=True, image_tokens=IMAGE_TOKENS_MAX):
    """Export one TP rank's prefill ONNX graph."""
    global TP_RANK
    TP_RANK = rank
    text_model = model.model.language_model
    lm_head = model.lm_head
    text_model.eval()
    lm_head.eval()
    wrapper = Qwen3VLPrefillTP(
        text_model, lm_head, model.config.image_token_id, NUM_DEEPSTACK)
    wrapper.eval()

    torch.manual_seed(0)
    input_ids = torch.randint(0, 1000, (1, seq_len), dtype=torch.int64)
    n_img = min(8, max(seq_len - 4, 0))
    input_ids[0, 4:4 + n_img] = int(model.config.image_token_id)
    base = torch.arange(seq_len, dtype=torch.int64).view(1, -1)
    position_ids = base.unsqueeze(0).expand(4, 1, seq_len).contiguous()
    image_embeds = torch.randn(int(image_tokens), HIDDEN, dtype=torch.float16)
    deepstack_embeds = torch.randn(
        NUM_DEEPSTACK, int(image_tokens), HIDDEN, dtype=torch.float16)
    neg = torch.finfo(torch.float16).min
    ar = torch.arange(seq_len)
    attn_mask = torch.where(
        ar[None, :] > ar[:, None],
        torch.full((seq_len, seq_len), neg, dtype=torch.float16),
        torch.zeros((seq_len, seq_len), dtype=torch.float16),
    )[None, None]
    last_index = torch.tensor([seq_len - 1], dtype=torch.int32)

    # Prefill and decode each get their own subdirectory: both graphs
    # externalize their Constant weights as `_Constant_<idx>_attr__value`, so a
    # shared directory makes the second export overwrite the first one's data.
    rank_dir = Path(out_dir) / f"rank{rank}" / "prefill"
    rank_dir.mkdir(parents=True, exist_ok=True)
    path = rank_dir / f"qwen3_vl_llm_prefill_rank{rank}.onnx"
    print(f"Exporting rank{rank} prefill seq={seq_len} image_tokens={image_tokens} "
          f"-> {path} ...", flush=True)
    with torch.no_grad():
        from torch.onnx import utils as onnx_utils
        dynamic_axes = None
        if dynamic_seq:
            dynamic_axes = {
                "input_ids": {1: "seq_len"},
                "position_ids": {2: "seq_len"},
                "attn_mask": {2: "q_seq", 3: "k_seq"},
                "present_kv_cache": {3: "kv_seq"},
            }
        onnx_utils.export(
            wrapper,
            (input_ids, position_ids, image_embeds, deepstack_embeds,
             attn_mask, last_index),
            str(path),
            input_names=["input_ids", "position_ids", "image_embeds",
                         "deepstack_embeds", "attn_mask", "last_index"],
            output_names=["logits", "present_kv_cache"],
            opset_version=14,
            do_constant_folding=const_fold,
            dynamic_axes=dynamic_axes,
        )
    # GE's dynamic-gear infershape rejects symbolic dims on graph outputs, and
    # the exporter leaves logits' leading dims symbolic after the Gather.
    _set_graph_output_shapes(path, {
        "logits": [1, 1, VOCAB],
        "present_kv_cache": [2 * NUM_LAYERS, 1, NUM_KV_HEADS // TP_SIZE, -1,
                             HEAD_DIM],
    })
    _constants_to_initializers(path)
    if USE_INNER_BMM:
        _add_inner_bmm_value_info(path)
    _consolidate_external_data(path)
    print(f"rank{rank} prefill exported.", flush=True)
    del wrapper
    gc.collect()


def _constants_to_initializers(onnx_path):
    """Rewrite `Constant` nodes holding a tensor into graph initializers.

    torch's legacy exporter emits the InnerBatchMatMul weight operands as
    `Constant` *attributes* (external tensors).  The mslite ONNX parser then
    re-reads the whole external-data file once per attribute (measured: 1.2 TB
    read for a 12 GB graph, >15 min per graph).  As initializers the same
    tensors load in one pass.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph
    keep, promoted = [], []
    for node in graph.node:
        attrs = list(node.attribute)
        is_tensor_const = (
            node.op_type == "Constant" and len(attrs) == 1
            and attrs[0].type == onnx.AttributeProto.TENSOR)
        if not is_tensor_const:
            keep.append(node)
            continue
        tensor = attrs[0].t
        tensor.name = node.output[0]
        promoted.append(tensor)
    if not promoted:
        return
    del graph.node[:]
    graph.node.extend(keep)
    graph.initializer.extend(promoted)
    onnx.save(model, str(onnx_path))
    print(f"promoted {len(promoted)} Constant tensors to initializers")


def _consolidate_external_data(onnx_path):
    """Merge per-tensor external data files into a single ``<stem>.data``.

    The TP graphs externalize every initializer (shard buffers and the fused
    Constant weights), so one file per tensor would clutter the run directory.
    Each subgraph lives in its own directory, so every non-``.onnx``/``.data``
    file there is a stale external-data chunk and can be removed afterwards.
    """
    import onnx
    from onnx.external_data_helper import convert_model_to_external_data

    onnx_path = Path(str(onnx_path))
    if not onnx_path.exists():
        return
    model = onnx.load(str(onnx_path), load_external_data=True)
    data_name = onnx_path.stem + ".data"
    # convert_attribute must be on: the exporter keeps a large part of the
    # weights in Constant *attributes*, and leaving those inline pushes the
    # 36-layer proto past protobuf's 2GB limit (EncodeError on save).
    convert_model_to_external_data(
        model, all_tensors_to_one_file=True, location=data_name,
        size_threshold=1024, convert_attribute=True)
    onnx.save_model(model, str(onnx_path))
    for stale in onnx_path.parent.iterdir():
        if stale.name in (onnx_path.name, data_name):
            continue
        if stale.suffix in (".onnx", ".data", ".mindir"):
            continue
        stale.unlink(missing_ok=True)


def _set_graph_output_shapes(onnx_path, shapes):
    """Pin the declared shape of selected graph outputs (-1 keeps a dynamic dim)."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    changed = False
    for out in model.graph.output:
        dims = shapes.get(out.name)
        if dims is None:
            continue
        tensor_type = out.type.tensor_type
        tensor_type.elem_type = 10  # ONNX TensorProto.FLOAT16
        del tensor_type.shape.dim[:]
        for dim in dims:
            od = tensor_type.shape.dim.add()
            if int(dim) < 0:
                od.dim_param = "dyn"
            else:
                od.dim_value = int(dim)
        changed = True
    if changed:
        onnx.save(model, str(onnx_path))


def _add_inner_bmm_value_info(onnx_path):
    """Record FP16 outputs for the InnerBatchMatMul Custom nodes.

    The ONNX exporter emits no value_info for Custom outputs.  Without it the
    converter defaults those tensors to FP32, which breaks same-dtype Concat
    nodes (e.g. the KV-cache stack).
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


# ---------------------------------------------------------------------------
# Sharded decode model
# ---------------------------------------------------------------------------
class Qwen3VLDecodeTP(_TPLayerMixin, torch.nn.Module):
    """TP-sharded Qwen3-VL decode graph for one rank."""

    def __init__(self, text_model, lm_head, max_seq_len=4608):
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.max_seq_len = int(max_seq_len)
        self.config = text_model.config
        self._register_shards(text_model, "d")

    def forward(self, input_ids, attention_mask, position_ids, past_key_values,
                cache_pos):
        """Build the per-rank decode outputs from the traced inputs."""
        inputs_embeds = self.text_model.embed_tokens(input_ids)
        bsz = input_ids.shape[0]
        cache_pos = cache_pos.view(bsz).to(dtype=torch.int64)

        mm_position_ids = position_ids[1:] if position_ids.shape[0] == 4 else position_ids
        cos, sin = self.text_model.rotary_emb(inputs_embeds, mm_position_ids)

        mask_value = torch.finfo(torch.float16).min
        ar_k = torch.arange(self.max_seq_len, device=attention_mask.device).view(1, -1)
        causal = ar_k > cache_pos.view(bsz, 1)
        causal = causal.to(torch.float16) * mask_value
        causal = causal[:, None, None, :].expand(bsz, 1, 1, self.max_seq_len)
        padding = (1.0 - attention_mask.to(torch.float16)) * mask_value
        attn_mask = causal + padding[:, None, None, :]
        atten_bool = attn_mask < 0

        q_heads = NUM_Q_HEADS // TP_SIZE
        kv_heads = NUM_KV_HEADS // TP_SIZE
        hidden = inputs_embeds
        present = []
        for i, layer in enumerate(self.text_model.layers):
            pk_cache = past_key_values[2 * i]
            pv_cache = past_key_values[2 * i + 1]
            residual = hidden
            hidden = _rms_norm(layer.input_layernorm, hidden)
            query, key, value = _qkv_proj_tp(self, layer, i, hidden, use_bmm=False)
            query, key = _apply_rotary(query, key, cos, sin)
            indices = cache_pos.reshape(-1)
            key_cache = ScatterUpdateTP.apply(pk_cache, indices, key, 2)
            value_cache = ScatterUpdateTP.apply(pv_cache, indices, value, 2)
            key_attn = _expand_kv(key_cache, q_heads, kv_heads)
            value_attn = _expand_kv(value_cache, q_heads, kv_heads)
            scaling = float(getattr(layer.self_attn, "scaling",
                                    1.0 / (HEAD_DIM ** 0.5)))
            attn = IncreFlashAttentionTP.apply(
                query.contiguous(), key_attn.contiguous(),
                value_attn.contiguous(), atten_bool, q_heads, scaling,
                q_heads)
            attn = attn.to(hidden.dtype).transpose(1, 2).reshape(
                bsz, -1, q_heads * HEAD_DIM).contiguous()
            partial = self._lin(attn, self._w(i, "o"))
            hidden = residual + allreduce_sum(partial)

            residual = hidden
            hidden = _rms_norm(layer.post_attention_layernorm, hidden)
            down = _mlp_tp(self, i, layer, hidden)
            hidden = residual + allreduce_sum(down)
            present.append(key_cache)
            present.append(value_cache)

        hidden = _rms_norm(self.text_model.norm, hidden)
        logits = self.lm_head(hidden)
        return logits, torch.stack(present, dim=0)


def export_decode_rank(model, rank, out_dir, cap=4608, const_fold=True,
                       tagged=None):
    """Export one TP rank's decode ONNX graph.

    ``tagged`` names the graph ``..._kv<cap>`` and keeps it in its own
    ``decode_kv<cap>`` directory, so several KV-capacity buckets can coexist.
    """
    global TP_RANK
    TP_RANK = rank
    text_model = model.model.language_model
    lm_head = model.lm_head
    text_model.eval()
    lm_head.eval()
    wrapper = Qwen3VLDecodeTP(text_model, lm_head, max_seq_len=cap)
    wrapper.eval()

    ids = torch.randint(0, 1000, (1, 1), dtype=torch.int64)
    mask = torch.zeros(1, cap, dtype=torch.int64)
    mask[0, :min(512, cap)] = 1
    pos = torch.arange(min(512, cap - 1), min(512, cap - 1) + 1,
                       dtype=torch.int64).view(1, 1)
    position_ids = pos.unsqueeze(0).expand(4, 1, 1).contiguous()
    cache_pos = torch.tensor([min(512, cap - 1)], dtype=torch.int64)
    past_kv = torch.zeros(2 * NUM_LAYERS, 1, NUM_KV_HEADS // TP_SIZE, cap,
                          HEAD_DIM, dtype=torch.float16)

    use_tag = tagged if tagged is not None else (cap != 4608)
    sub = f"decode_kv{cap}" if use_tag else "decode"
    suffix = f"_kv{cap}" if use_tag else ""
    rank_dir = Path(out_dir) / f"rank{rank}" / sub
    rank_dir.mkdir(parents=True, exist_ok=True)
    path = rank_dir / f"qwen3_vl_llm_decode_rank{rank}{suffix}.onnx"
    print(f"Exporting decode rank{rank} cap={cap} -> {path}", flush=True)
    with torch.no_grad():
        from torch.onnx import utils as onnx_utils
        onnx_utils.export(
            wrapper,
            (ids, mask, position_ids, past_kv, cache_pos),
            str(path),
            input_names=["input_ids", "attention_mask", "position_ids",
                         "past_key_values", "cache_pos"],
            output_names=["logits", "present_kv_cache"],
            opset_version=14,
            do_constant_folding=const_fold,
        )
    _constants_to_initializers(path)
    _consolidate_external_data(path)
    print(f"decode rank{rank} exported.", flush=True)
    del wrapper
    gc.collect()


# ---------------------------------------------------------------------------
# Layer truncation / entry point
# ---------------------------------------------------------------------------
def _truncate_layers(model, num_layers):
    """Keep only the first ``num_layers`` decoder layers (0 = full model)."""
    if num_layers <= 0:
        return
    global NUM_LAYERS
    text_model = model.model.language_model
    if num_layers > len(text_model.layers):
        raise ValueError(f"--num-layers {num_layers} exceeds model depth "
                         f"{len(text_model.layers)}")
    removed = list(text_model.layers[num_layers:])
    text_model.layers = text_model.layers[:num_layers]
    text_model.config.num_hidden_layers = num_layers
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.num_hidden_layers = num_layers
    NUM_LAYERS = num_layers
    del removed
    gc.collect()
    print(f"Truncated decoder to {num_layers} layers", flush=True)


def main():
    """Export the TP=2 Qwen3-VL-8B-Instruct sub-graphs."""
    parser = argparse.ArgumentParser(
        description="Export Qwen3-VL-8B-Instruct TP2 models")
    parser.add_argument("--model-id", type=str, default="./Qwen3-VL-8B-Instruct")
    parser.add_argument("--output-dir", type=str, default="./qwen3_vl_8b_tp2_onnx")
    parser.add_argument("--seq-len", type=int, default=512,
                        help="dummy sequence length used while tracing prefill")
    parser.add_argument("--max-seq-len", type=int, default=4608)
    parser.add_argument("--max-seq-lens", type=str, default="",
                        help="comma-separated decode KV capacities, e.g. "
                             "512,1024,2048,4608 (overrides --max-seq-len)")
    parser.add_argument("--vision-image-size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=-1)
    parser.add_argument("--component", type=str, default="all",
                        choices=["all", "vision", "prefill", "decode"])
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--dynamic-seq", action="store_true", default=True)
    parser.add_argument("--static-seq", dest="dynamic_seq", action="store_false")
    parser.add_argument("--no-const-fold", action="store_true")
    parser.add_argument("--image-tokens", type=int, default=IMAGE_TOKENS_MAX,
                        help="padded width of image_embeds in the prefill graph")
    parser.add_argument("--enable-inner-bmm", dest="enable_inner_bmm",
                        action="store_true", default=True)
    parser.add_argument("--disable-inner-bmm", dest="enable_inner_bmm",
                        action="store_false")
    parser.add_argument("--prefill-pfa", action="store_true",
                        help="prefill attention as one PromptFlashAttention node")
    parser.add_argument("--num-layers", type=int, default=0,
                        help="keep only the first N decoder layers (0 = full)")
    parser.add_argument("--torch-dtype", type=str, default="float16",
                        choices=["float16", "bfloat16"])
    args = parser.parse_args()

    global USE_INNER_BMM, USE_PREFILL_PFA
    USE_INNER_BMM = args.enable_inner_bmm
    USE_PREFILL_PFA = args.prefill_pfa
    _apply_text_config(args.model_id)

    dtype = torch.float16 if args.torch_dtype == "float16" else torch.bfloat16
    print(f"Loading model {args.model_id} ({args.torch_dtype}, cpu) ...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=dtype, device_map="cpu",
        low_cpu_mem_usage=True, attn_implementation="eager")
    model.eval()
    _truncate_layers(model, args.num_layers)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.component in ("all", "vision") and not args.no_vision:
        vision_dir = output_dir / "vision"
        vision_dir.mkdir(parents=True, exist_ok=True)
        # One vision graph per resolution (grid_thw is baked in at trace time),
        # so the size is part of the filename.
        name = f"qwen3_vl_vision_{int(args.vision_image_size)}.onnx"
        export_vision_tower(model, str(vision_dir / name), "cpu",
                            args.vision_image_size)

    ranks = [0, 1] if args.rank < 0 else [args.rank]
    const_fold = not args.no_const_fold
    if args.component in ("all", "prefill"):
        for rank in ranks:
            export_prefill_rank(model, rank, args.output_dir, args.seq_len,
                                args.dynamic_seq, const_fold, args.image_tokens)
    if args.component in ("all", "decode"):
        caps = ([int(x) for x in args.max_seq_lens.split(",") if x.strip()]
                if args.max_seq_lens else [args.max_seq_len])
        tagged = len(caps) > 1
        for rank in ranks:
            for cap in caps:
                export_decode_rank(model, rank, args.output_dir, cap=cap,
                                   const_fold=const_fold, tagged=tagged)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
