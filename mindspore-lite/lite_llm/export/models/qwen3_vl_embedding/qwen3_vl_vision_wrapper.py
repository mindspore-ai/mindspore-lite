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
"""Qwen3-VL vision-tower NNRT wrapper (fixed single-image grid).

Exports ``Qwen3VLVisionModel`` (patch Conv3d embed + interpolated position
embedding + window-free per-frame attention + patch merger + deepstack
mergers) as its own ONNX graph with a **fixed** ``grid_thw``:

* ``--vision-image-size`` fixes H and W, so ``grid_thw = [[1, H/P, W/P]]`` and
  every derived quantity (interpolated pos embeds, vision rotary cos/sin,
  window boundaries) is precomputed once in ``__init__`` and baked as graph
  constants — the equivalent of the legacy monkey-patch approach without
  touching transformers.
* With a single image (``t=1``) HF runs one attention window over all
  ``h*w`` patch tokens (non-causal), so the wrapper needs no ``cu_seqlens``
  splitting — the attention math is re-implemented here reading only the HF
  ``qkv`` / ``proj`` weights (version-decoupled, like the decoder adapters).
* ``merger`` / ``deepstack_merger_list`` / ``norm1`` / ``norm2`` / ``mlp``
  are plain LayerNorm/Linear compositions held as-is.  Three constructs that
  the NPU stores reject (3-D broadcast rope Mul, Erf-GELU, patch Conv3D +
  5-D reshapes — each would fragment the graph into >9 NPUCL partitions and
  trigger omg's wholesale CPU rollback) are rewritten onto NPU-supported
  equivalents: rope uses the ``MsRotaryPosEmb`` custom op, merger GELU uses
  the tanh approximation, and the non-overlapping patch Conv3D (kernel ==
  stride) becomes a per-patch ``Linear`` — all numerically equivalent.

Graph I/O (fixed shapes, fp16):

    input :  pixel_values                 [t*h*w, C*tp*P*P]
    output:  image_embeds                 [h*w/merge^2, out_hidden]
             deepstack_embeds             [K, h*w/merge^2, out_hidden]

Node scopes mirror the HF ``visual.*`` layout (``/visual/blocks.{i}/attn/qkv/
MatMul``, ``/visual/merger/linear_fc1/MatMul``, …) so the GGUF loader maps
the llama.cpp ``v.*`` tensors by node name; the folded ``visual.pos_embeds``
constant is recomputed by the loader from the raw ``v.position_embd`` table.
"""

import copy

import torch
from torch import nn

# Torch adapters ship in the mslite_llm_ops wheel (migrated out of the old
# vendored custom_ops/torch_custom by master d0b35ee899393).
from mslite_llm_ops import MsAddSoftmax, MsGroupMatmul, MsRotaryPosEmb


class NnrtVisionPatchEmbed(nn.Module):
    """Per-patch projection replacing the HF non-overlapping Conv3d.

    HF's ``Qwen3VLVisionPatchEmbed`` runs ``Conv3d(kernel == stride ==
    (T, P, P))`` on ``[N, C, T, P, P]`` patches, i.e. exactly one output per
    patch: ``out[n, o] = sum W[o, c, t, p, p] * x[n, (c, t, p, p)] + b[o]``.
    Flattening the weight once to ``[O, C*T*P*P]`` makes it a plain
    ``Linear`` — numerically identical, and both the Conv3D node and the
    5-D reshapes around it (rejected by every NPU store) disappear from the
    graph.  The submodule keeps the ``proj`` name so node scopes stay
    ``/visual/patch_embed/proj/*`` for the GGUF loader.
    """

    def __init__(self, patch_embed):
        super().__init__()
        conv = patch_embed.proj
        out_channels, in_features = conv.weight.shape[0], conv.weight[0].numel()
        self.proj = nn.Linear(
            in_features, out_channels, bias=conv.bias is not None
        ).to(conv.weight.dtype)
        with torch.no_grad():
            self.proj.weight.copy_(conv.weight.reshape(out_channels, in_features))
            if conv.bias is not None:
                self.proj.bias.copy_(conv.bias)

    def forward(self, pixel_values):
        """``[N, C*T*P*P] @ W.T + b`` — the Conv3d with kernel == stride."""
        return self.proj(pixel_values)


class NnrtVisionAttention(nn.Module):
    """Single-window (all patches, non-causal) vision attention adapter.

    Reads only the HF fused ``qkv`` / ``proj`` Linears; RoPE applies the
    precomputed fixed-grid cos/sin tables through the ``MsRotaryPosEmb``
    custom op (fp16 BNSD q/k, fp16 ``[1, seq, head_dim]`` tables; the kernel
    computes in fp32 like the HF eager path).  A hand-written rope would
    trace to 3-D broadcast Muls that every NPU store rejects.
    """

    def __init__(self, attn, config):
        super().__init__()
        self.qkv = attn.qkv
        self.proj = attn.proj
        self.num_heads = int(config.num_heads)
        self.head_dim = config.hidden_size // self.num_heads
        self.scaling = self.head_dim ** -0.5

    def forward(self, hidden_states, rotary_cos, rotary_sin, zero_mask):
        """Project → heads → RoPE → single-window softmax attention → proj."""
        seq_length = hidden_states.shape[0]
        query, key, value = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )

        query = query.transpose(0, 1).unsqueeze(0)  # [1, heads, seq, head_dim]
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        query, key = MsRotaryPosEmb.apply(query, key, rotary_cos, rotary_sin)

        # Attention products run as Ms* kernels: kirin9030's partitioner
        # rejects groups mixing ascendc_lib/elementary_lib stores (plain
        # BatchMatMul/Softmax next to the custom rope op cannot be legally
        # split); validated on kirin9020 as well (single-window MHA shapes).
        attn_weights = MsGroupMatmul.apply(query, key, True) * self.scaling
        attn_weights = MsAddSoftmax.apply(attn_weights, zero_mask)
        attn_output = MsGroupMatmul.apply(attn_weights, value, False)

        attn_output = attn_output.transpose(1, 2).reshape(seq_length, -1)
        return self.proj(attn_output)


class NnrtVisionBlock(nn.Module):
    """Vision block: pre-norm residual wiring around attention + MLP."""

    def __init__(self, block, config):
        super().__init__()
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attn = NnrtVisionAttention(block.attn, config)
        self.mlp = block.mlp  # plain Linear/GELU composition, called as-is

    def forward(self, hidden_states, rotary_cos, rotary_sin, zero_mask):
        """x + attn(norm1(x)), then x + mlp(norm2(x)) (HF block math)."""
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), rotary_cos, rotary_sin, zero_mask)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class NnrtVisionCore(nn.Module):
    """Mirror of ``Qwen3VLVisionModel`` for a fixed grid (held as ``visual.*``)."""

    def __init__(self, visual, config, grid_thw):
        """Bake the fixed-grid constants and hold the HF submodules.

        ``grid_thw`` is ``[[t, h, w]]`` in *patch* units (single image, t=1
        for the still-image contract).  ``fast_pos_embed_interpolate`` and
        ``rot_pos_emb`` are read-only position helpers evaluated once here
        (same exemption as the text ``rotary_emb`` precompute in exporters).
        """
        super().__init__()
        self.patch_embed = NnrtVisionPatchEmbed(visual.patch_embed)
        self.blocks = nn.ModuleList(
            [NnrtVisionBlock(block, config) for block in visual.blocks]
        )
        # Deep-copied so swapping act_fn never leaks into the shared HF model
        # (numerical tests forward the HF reference afterwards).  Erf-GELU
        # traces to an ``Erf`` node no NPU store accepts; the block-MLP tanh
        # approximation is the in-family replacement.
        self.merger = copy.deepcopy(visual.merger)
        self.merger.act_fn = nn.GELU(approximate="tanh")
        self.deepstack_merger_list = nn.ModuleList(
            [copy.deepcopy(m) for m in visual.deepstack_merger_list]
        )
        for merger in self.deepstack_merger_list:
            merger.act_fn = nn.GELU(approximate="tanh")
        self.deepstack_visual_indexes = list(config.deepstack_visual_indexes)

        with torch.no_grad():
            # persistent=True so the traced constant lands as a *named*
            # initializer (``visual.pos_embeds``) instead of an anonymous
            # Constant node — the GGUF loader recomputes it from the raw
            # ``v.position_embd`` table and rewrites the initializer.
            pos_embeds = visual.fast_pos_embed_interpolate(grid_thw).detach().to(torch.float16)
            self.register_buffer("pos_embeds", pos_embeds, persistent=True)

            rotary = visual.rot_pos_emb(grid_thw).detach().to(torch.float32)
            rotary = torch.cat((rotary, rotary), dim=-1)
            # MsRotaryPosEmb takes fp16 [1, seq, head_dim] tables; the kernel
            # upcasts to fp32 internally (matching the HF eager rope math).
            self.register_buffer(
                "rotary_cos", rotary.cos().to(torch.float16).unsqueeze(0), persistent=False
            )
            self.register_buffer(
                "rotary_sin", rotary.sin().to(torch.float16).unsqueeze(0), persistent=False
            )
            # Zero additive mask [1, 1, seq, seq]: MsAddSoftmax is a plain
            # softmax for vision's maskless single window (all-keep).
            n_seq = int(grid_thw[0][1]) * int(grid_thw[0][2])
            self.register_buffer(
                "attn_zero_mask",
                torch.zeros(1, 1, n_seq, n_seq, dtype=torch.float16),
                persistent=False,
            )

    def forward(self, pixel_values):
        """Fixed-grid vision forward; returns (image_embeds, deepstack_embeds)."""
        hidden_states = self.patch_embed(pixel_values)
        hidden_states = hidden_states + self.pos_embeds

        deepstack_features = []
        for layer_num, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states, self.rotary_cos, self.rotary_sin, self.attn_zero_mask)
            if layer_num in self.deepstack_visual_indexes:
                merger = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)]
                deepstack_features.append(merger(hidden_states))

        image_embeds = self.merger(hidden_states)
        deepstack_embeds = torch.stack(deepstack_features, dim=0)
        return image_embeds, deepstack_embeds


class Qwen3VlVisionWrapper(nn.Module):
    """Top-level wrapper holding the vision core at ``visual`` (scope keeper)."""

    def __init__(self, hf_model, vision_config, grid_thw):
        """Build the fixed-grid vision core over the HF ``model.visual``."""
        super().__init__()
        self.visual = NnrtVisionCore(
            hf_model.model.visual, vision_config, grid_thw)

    def forward(self, pixel_values):
        """Delegate to the vision core (keeps ``/visual/...`` node scopes)."""
        return self.visual(pixel_values)
