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
"""Qwen-Image-2.1 exporter: TP=2/4 ONNX and MindIR conversion.

Stage 1 (``--stage export``) writes fixed-shape ONNX for the three components,
sharded across ``--tp`` ranks for the text tower and the DiT:

* ``qwen_image_2_1_text_encoder_rank{r}.onnx`` Qwen3-VL-8B language tower,
  fp16 weights, padded to ``--text-encoder-seq-len`` (default 64).
* ``qwen_image_2_1_transformer_rank{r}.onnx`` 7B single-stream DiT, fp32
  weights, ``--height``/``--width`` 1024 (4096 image tokens), padded to
  ``--text-seq-len`` (default 32).
* ``vae_combined2d_r{0..3}.onnx`` four overlapping 512x512 quadrant graphs of
  the VAE decoder (one graph per quadrant, shared weights, fp32 weights).

Stage 2 (``--stage convert``) turns them into MindIR with the MindSpore Lite
converter (``optimize=none`` so GE compiles the graphs online) and writes the
runtime/ACL configs next to the output.  ``--stage all`` runs both.

Every fused operator path (InnerPromptFlashAttention, FusedModulatedResidualLayerNormNz,
FusedQkProjNormRopeNdSplit, InnerBatchMatMul, InnerBatchMatMulSwiGLU,
FusedRmsNormSilu, FusedDuplicateUpsample with mode 0/1/2) is enabled by
default for both 2p and 4p; the vendor built from
``tools/custom_kernels/ascend_ops`` must be installed.  ``--tp`` selects the
parallel rank count and the corresponding head/weight slicing.

This file is self-contained (helpers, wrappers, TP sharding, VAE combined-2D
export and conversion) so the example ships one export script plus the infer
script.
"""

# The ``torch.autograd.Function`` shims below override ``forward`` with the
# symbolic signature and intentionally omit the abstract backward/jvp/vmap
# hooks (the graphs are export-only), and the TP wrappers are parameter
# containers without a ``forward``; pylint cannot see through torch's C-level
# base classes, so these checks are false positives here.
# pylint: disable=abstract-method,arguments-differ

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import diffusers
from diffusers import AutoencoderKLQwenImage21, QwenImage21Transformer2DModel
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

import mindspore_lite as mslite  # only the convert stage needs it



# ---------------------------------------------------------------------------
# Model constants (mirrors transformer/config.json and vae/config.json)
# ---------------------------------------------------------------------------
VAE_SCALE_FACTOR = 16
ROPE_AXES_DIM = (16, 56, 56)
ROPE_THETA = 10000.0
ROPE_POS_RANGE = 8192
ROPE_NEG_RANGE = 1024

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


class ImageShape:
    """Fixed latent grid of a text-to-image request."""

    def __init__(self, height, width, text_seq_len):
        """Record the pixel size and the padded text length of one graph."""
        if height % (VAE_SCALE_FACTOR * 2) or width % (VAE_SCALE_FACTOR * 2):
            raise ValueError(
                f"height/width must be multiples of {VAE_SCALE_FACTOR * 2}, "
                f"got {height}x{width}"
            )
        self.height = int(height)
        self.width = int(width)
        self.text_seq_len = int(text_seq_len)

    @property
    def latent_height(self):
        """Latent grid height (pixels / 16)."""
        return self.height // VAE_SCALE_FACTOR

    @property
    def latent_width(self):
        """Latent grid width (pixels / 16)."""
        return self.width // VAE_SCALE_FACTOR

    @property
    def num_image_tokens(self):
        """Number of joint-sequence image tokens (unpatched latents)."""
        return self.latent_height * self.latent_width

    @property
    def joint_seq_len(self):
        """Length of the joint text + image sequence seen by the transformer."""
        return self.text_seq_len + self.num_image_tokens

    def as_dict(self):
        """Serialise into the export metadata file."""
        return {
            "height": self.height,
            "width": self.width,
            "text_seq_len": self.text_seq_len,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "num_image_tokens": self.num_image_tokens,
            "joint_seq_len": self.joint_seq_len,
        }


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def _rope_params(index, dim, theta=ROPE_THETA):
    """Return (cos, sin) of ``polar(1, index * theta^(-2i/dim))`` like QwenImage21Rope."""
    inv_freq = 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float32) / float(dim))
    angles = np.outer(index.astype(np.float64), inv_freq.astype(np.float64))
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _rope_tables(axes_dim=ROPE_AXES_DIM, theta=ROPE_THETA):
    """Precompute the positive and negative frequency tables per axis."""
    pos_index = np.arange(ROPE_POS_RANGE)
    neg_index = -np.arange(1, ROPE_NEG_RANGE + 1)[::-1]
    tables = []
    for dim in axes_dim:
        pos_cos, pos_sin = _rope_params(pos_index, dim, theta)
        neg_cos, neg_sin = _rope_params(neg_index, dim, theta)
        tables.append(
            (
                np.concatenate([pos_cos, neg_cos], axis=0),
                np.concatenate([pos_sin, neg_sin], axis=0),
            )
        )
    return tables


def build_rope_cos_sin(text_len, latent_height, latent_width, text_seq_len,
                       axes_dim=ROPE_AXES_DIM, theta=ROPE_THETA):
    """Build the joint-sequence rotary tables for [text..., image...] token order.

    Text tokens advance a shared position on all three axes; the image block
    freezes the frame axis at the position reached by the text and lays its
    tokens on a height/width grid centred on zero.  This mirrors
    ``QwenImage21Rope.forward`` for a T2I request with no condition images.

    Args:
        text_len: number of real (unpadded) text tokens.
        latent_height: latent grid height.
        latent_width: latent grid width.
        text_seq_len: padded text length used by the exported graph.
        axes_dim: rotary width per (frame, height, width) axis.
        theta: rotary base frequency.

    Returns:
        ``(cos, sin)`` float32 arrays of shape ``(text_seq_len + h * w, sum(axes_dim) // 2)``.
    """
    tables = _rope_tables(tuple(axes_dim), theta)
    height, width = latent_height, latent_width
    total = text_seq_len + height * width

    # Joint order is [real text..., padded text..., image...]; the image block
    # starts on the frame position reached by the real text.
    frame_index = list(range(text_len))
    frame_index.extend([text_len] * (text_seq_len - text_len))
    frame_index.extend([text_len] * (height * width))
    frame_index = np.asarray(frame_index, dtype=np.int64)

    height_index = frame_index.copy()
    width_index = frame_index.copy()
    image_height_index = [
        h for h in range(-(height - height // 2), height // 2) for _ in range(width)
    ]
    image_width_index = [
        w for _ in range(height) for w in range(-(width - width // 2), width // 2)
    ]
    # The image block starts at the padded text length; the frame index it uses
    # is the real text length (position reached by the text stream).
    image_slice = slice(text_seq_len, text_seq_len + height * width)
    height_index[image_slice] = image_height_index
    width_index[image_slice] = image_width_index

    cos = np.concatenate(
        [
            tables[0][0][frame_index],
            tables[1][0][height_index],
            tables[2][0][width_index],
        ],
        axis=-1,
    )
    sin = np.concatenate(
        [
            tables[0][1][frame_index],
            tables[1][1][height_index],
            tables[2][1][width_index],
        ],
        axis=-1,
    )
    assert cos.shape == (total, sum(axes_dim) // 2), cos.shape
    return cos.astype(np.float32), sin.astype(np.float32)


_OPSET = 18
_NEG_MASK = -30000.0
# InnerPromptFlashAttention precision mode (``inner_precise``): 1 = high
# performance and used for the text branch, 4 = approximate softmax and used
# for the image branch (see ``_pfa_text_precise``).
_PFA_PRECISE = 4


def _any_last(mask):
    """``mask.any(-1)``; a thin wrapper so every mask builder reads alike."""
    return mask.any(dim=-1, keepdim=True)


def _rms_variance(values):
    """``mean(x**2)`` (the RMSNorm variance, not ``var(x)``) over the last axis."""
    return values.pow(2).mean(-1, keepdim=True)


def _patch_zero_center_rmsnorm():
    """Route ``QwenImage21ZeroCenterRMSNorm`` through the same mean helper."""
    try:
        from diffusers.models.transformers.transformer_qwenimage21 import (
            QwenImage21ZeroCenterRMSNorm,
        )
    except ImportError:  # pragma: no cover - older diffusers
        return

    def _forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        rrms = torch.rsqrt(_rms_variance(values) + float(self.eps))
        return (values * rrms * (self.weight.float() + 1)).to(input_dtype)

    QwenImage21ZeroCenterRMSNorm.forward = _forward


def _patch_rmsnorm():
    """Compute ``diffusers`` RMSNorm in float32 and as plain elementwise ops."""

    def _forward(self, hidden_states):
        values = hidden_states.float()
        variance = _rms_variance(values)
        values = values * torch.rsqrt(variance + float(self.eps))
        if getattr(self, "weight", None) is not None:
            values = values * self.weight.float()
        if getattr(self, "bias", None) is not None:
            values = values + self.bias.float()
        return values.to(hidden_states.dtype)

    diffusers.models.normalization.RMSNorm.forward = _forward

    # The 8B text tower uses transformers' own RMSNorm class; patch it too so the
    # whole graph is plain elementwise math (no fused RMSNorm to infer).
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

        def _hf_forward(self, hidden_states):
            input_dtype = hidden_states.dtype
            values = hidden_states.float()
            variance = _rms_variance(values)
            values = values * torch.rsqrt(variance + float(self.variance_epsilon))
            return self.weight * values.to(input_dtype)

        Qwen3VLTextRMSNorm.forward = _hf_forward
    except ImportError:  # pragma: no cover - older transformers
        pass


def _patch_layernorm():
    """Decompose LayerNorm; the Atlas 300I Duo GE builder cannot infer the fused op."""

    def _forward(self, inputs):
        input_dtype = inputs.dtype
        values = inputs.float()
        axes = tuple(range(-len(self.normalized_shape), 0))
        mean = values.mean(axes, keepdim=True)
        centered = values - mean
        variance = (centered * centered).mean(axes, keepdim=True)
        values = centered * torch.rsqrt(variance + float(self.eps))
        if getattr(self, "weight", None) is not None:
            values = values * self.weight.float()
        if getattr(self, "bias", None) is not None:
            values = values + self.bias.float()
        return values.to(input_dtype)

    torch.nn.LayerNorm.forward = _forward


def _patch_sdpa():
    """Express every ``scaled_dot_product_attention`` as MatMul/Softmax/MatMul."""

    def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, enable_gqa=False, **kwargs):
        # ``**kwargs`` keeps the shim tolerant of keyword flags a newer torch
        # may add; the positional tail mirrors torch's own signature.
        del dropout_p, kwargs
        head_dim = int(value.shape[-1])
        if enable_gqa and key.shape[-3] != query.shape[-3]:
            repeats = query.shape[-3] // key.shape[-3]
            key = key.repeat_interleave(repeats, dim=-3)
            value = value.repeat_interleave(repeats, dim=-3)
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(query, key.transpose(-2, -1)) * float(scale)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores + torch.where(
                    attn_mask, torch.zeros((), dtype=scores.dtype, device=scores.device),
                    torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device))
            else:
                scores = scores + attn_mask
        if is_causal:
            length_q, length_k = query.shape[-2], key.shape[-2]
            causal = torch.tril(torch.ones(length_q, length_k, dtype=torch.bool, device=query.device))
            scores = scores + torch.where(
                causal, torch.zeros((), dtype=scores.dtype, device=scores.device),
                torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device))
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        return torch.matmul(probs, value)

    F.scaled_dot_product_attention = _sdpa
    torch.nn.functional.scaled_dot_product_attention = _sdpa


def _patch_vae_upsample():
    """Replace nearest-exact 2x upsampling with an exact integer repeat.

    With an integer scale of two, ``nearest-exact`` selects source pixel
    ``floor(i / 2)``, which ``repeat_interleave`` expresses with Tile ops.
    """

    def _forward(self, x):
        scale = self.scale_factor
        factor = int(scale[0] if isinstance(scale, (tuple, list)) else scale)
        return x.repeat_interleave(factor, dim=-2).repeat_interleave(factor, dim=-1)

    diffusers.models.autoencoders.autoencoder_kl_qwenimage21.QwenImage21Upsample.forward = _forward


def _patch_vae_causal_conv():
    """Replace the temporal squeeze with a static reshape.

    ``Tensor.squeeze(dim)`` makes the legacy ONNX exporter emit an ``If`` node,
    which the MindSpore Lite converter rejects; a ``reshape`` with the
    single-frame contract is equivalent and exports as a plain Reshape.
    """

    def _forward(self, x, cache_x=None):
        if cache_x is not None:
            raise ValueError("the image VAE has no temporal context to prepend")
        batch, channels, _, height, width = x.shape
        x = x.reshape(batch, channels, height, width)
        x = F.pad(x, list(self._padding))
        x = torch.conv2d(x, self.weight, self.bias, self.stride, (0, 0), self.dilation,
                         self.groups)
        return x.reshape(x.shape[0], x.shape[1], 1, x.shape[2], x.shape[3])

    module = diffusers.models.autoencoders.autoencoder_kl_qwenimage21.QwenImage21CausalConv3d
    module.forward = _forward


def _patch_vae_attention_block():
    """Rewrite the single-head VAE attention with static reshape targets.

    The stock forward derives every reshape size from ``x.shape`` at runtime,
    which makes the legacy exporter emit long ``Shape/Gather/Mul`` chains; with
    a fixed latent grid the sizes are constants and the graph stays static.
    """

    def _forward(self, x):
        identity = x
        batch, channels, frames, height, width = x.shape
        tokens = height * width
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.norm(x)
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch * frames, 1, channels * 3, tokens).permute(0, 1, 3, 2)
        query, key, value = qkv.chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(query, key, value)
        x = x.reshape(batch * frames, tokens, channels).permute(0, 2, 1)
        x = x.reshape(batch * frames, channels, height, width)
        x = self.proj(x)
        x = x.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
        return x + identity

    module = diffusers.models.autoencoders.autoencoder_kl_qwenimage21.QwenImage21AttentionBlock
    module.forward = _forward


def _apply_patches():
    """Install the torch-side shims needed by the fused FP16 export graph.

    Every fused op and graph optimisation of the optimised FP16 path is always
    enabled; there are no runtime switches.  The patched modules are the
    diffusers/transformers reference implementations, so the wrapper's custom
    autograd Functions and symbolic ops emit the final fused graph directly.
    """
    _patch_zero_center_rmsnorm()
    _patch_rmsnorm()
    _patch_layernorm()
    _patch_sdpa()
    _patch_vae_upsample()
    _patch_vae_causal_conv()
    _patch_vae_attention_block()


# ---------------------------------------------------------------------------
# CANN InnerPromptFlashAttention (300I Duo PFA port with GQA + bool mask)
# ---------------------------------------------------------------------------
class _CannInnerPromptFlashAttention(torch.autograd.Function):
    """QK^T + mask + softmax + V -> Custom(InnerPromptFlashAttention).

    The TorchScript ONNX exporter runs ``forward`` for numerics and ``symbolic``
    for the graph, so the emitted node is the CANN fused operator while the
    traced pass keeps a plain attention computation.
    """

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, num_heads, num_key_value_heads,
                scale_value, layout="BNSD", precise=None):
        """Cheap reference used while tracing.

        The legacy exporter runs ``forward`` eagerly; the real attention for the
        DiT shapes (16 heads x 4096 x 4608, 32 blocks) costs hours on CPU
        because torch has no fast FP16 GEMM there.  Only the shape *and the
        dataflow* of this pass matter -- G.op below emits the fused node -- so
        run the same math on an 8x8 corner (every input is still consumed, so
        the tracer keeps the q/k/v/mask edges) and broadcast the result back to
        the query shape.  Supported layouts: ``BNSD`` [B,N,S,D] and ``BSH``
        [B,S,N*D].
        """
        del ctx, num_heads, num_key_value_heads, scale_value, precise
        bnsd = layout == "BNSD"
        if bnsd:
            rows = min(8, int(query.shape[2]))
            cols = min(8, int(key.shape[2]))
            q8 = query[:, :, :rows, :]
            k8 = key[:, :, :cols, :]
            v8 = value[:, :, :cols, :]
        else:
            rows = min(8, int(query.shape[1]))
            cols = min(8, int(key.shape[1]))
            q8 = query[:, :rows, :].unsqueeze(1)
            k8 = key[:, :cols, :].unsqueeze(1)
            v8 = value[:, :cols, :].unsqueeze(1)
        ref = torch.matmul(q8, k8.transpose(2, 3))
        if atten_mask is not None:
            ref = ref + atten_mask[:, :, :rows, :cols].to(ref.dtype) * 0

        ref = torch.nn.functional.softmax(ref.float(), dim=-1).to(query.dtype)
        out = torch.matmul(ref, v8)
        if bnsd:
            seq = int(query.shape[2])
            reps = (seq + rows - 1) // rows
            return out.repeat(1, 1, reps, 1)[:, :, :seq, :].contiguous()
        out = out.squeeze(1)
        seq = int(query.shape[1])
        reps = (seq + rows - 1) // rows
        return out.repeat(1, reps, 1)[:, :seq, :].contiguous()

    @staticmethod
    def symbolic(g, query, key, value, atten_mask, num_heads, num_key_value_heads,
                 scale_value, layout="BNSD", precise=None):
        """Emit the ONNX Custom node mapped onto CANN InnerPromptFlashAttention."""
        # When the mask is omitted (all-valid key_valid) emit the 3-input
        # form; the optional slots stay
        # declared in input_names/optional_input_names so the converter maps
        # query/key/value to CANN slots 0/1/2.
        op_inputs = (query, key, value) if atten_mask is None else \
            (query, key, value, atten_mask)
        input_index = [0, 1, 2] if atten_mask is None else [0, 1, 2, 4]
        out = g.op(
            "Custom",
            *op_inputs,
            type_s="InnerPromptFlashAttention",
            input_names_s=["query", "key", "value", "pse_shift", "atten_mask"],
            optional_input_names_s=["atten_mask", "pse_shift"],
            output_names_s=["attention_out"],
            output_num_i=1,
            input_index_i=input_index,
            num_heads_i=int(num_heads),
            num_key_value_heads_i=int(num_key_value_heads),
            scale_value_f=float(scale_value),
            input_layout_s=str(layout),
            # ``inner_precise``: 1 = high performance (text branch), 4 =
            # approximate softmax (image branch).
            inner_precise_i=int(_PFA_PRECISE if precise is None else precise),
        )
        out.setType(query.type())
        return out


class _CannLayerNorm(torch.autograd.Function):
    """LayerNorm (no residual) -> Custom(LayerNorm) (310P built-in).

    ``img_norm1/2`` in the DiT are ``nn.LayerNorm(elementwise_affine=False)``:
    mean/variance normalisation with gamma=1, beta=0.  The registered op has
    three outputs (y, mean, variance); the statistics are unused downstream.
    """

    @staticmethod
    def forward(ctx, values, gamma, beta, epsilon):
        """Cheap reference used while tracing (graph comes from ``symbolic``)."""
        del ctx
        if torch.onnx.is_in_onnx_export():
            small = list(values.shape)
            small[-1] = 1
            return (values.new_empty(values.shape), values.new_empty(small),
                    values.new_empty(small))
        v = values.float()
        mean = v.mean(-1, keepdim=True)
        var = (v - mean).pow(2).mean(-1, keepdim=True)
        y = ((v - mean) * torch.rsqrt(var + float(epsilon))).to(values.dtype) * gamma + beta
        flat = mean.squeeze(-1)
        return y, flat, var.squeeze(-1)

    @staticmethod
    def symbolic(g, values, gamma, beta, epsilon):
        """Emit the ONNX Custom node mapped onto the 310P LayerNorm kernel."""
        sizes = list(values.type().sizes())
        rank = int(values.type().dim())
        small = list(sizes)
        small[-1] = 1
        shape_attr = ",".join(
            [str(rank)] + [str(v) for v in sizes]
            + [str(rank)] + [str(v) for v in small]
            + [str(rank)] + [str(v) for v in small]) + ","
        axis = max(rank - 1, 0)
        out, mean, var = g.op(
            "Custom",
            values,
            gamma,
            beta,
            type_s="LayerNorm",
            input_names_s=["x", "gamma", "beta"],
            output_names_s=["y", "mean", "variance"],
            output_num_i=3,
            outputs_shape_s=shape_attr,
            begin_norm_axis_i=axis,
            begin_params_axis_i=axis,
            epsilon_f=float(epsilon),
            outputs=3,
        )
        out.setType(values.type())
        mean.setType(values.type().with_sizes(small))
        var.setType(values.type().with_sizes(small))
        return out, mean, var


def _const_like(tensor, dim, value):
    """1-D constant (ones/zeros) used as the affine parameters of a fused norm.

    Follows ``tensor``'s dtype so an fp16 activation graph keeps one dtype.
    """
    return torch.full((int(dim),), float(value), dtype=tensor.dtype, device=tensor.device)


def _two_output_shapes(tensor):
    """``outputs_shape`` attr for a Custom node whose two outputs mirror ``tensor``."""
    sizes = [int(v) for v in tensor.type().sizes()]
    body = ",".join([str(len(sizes))] + [str(v) for v in sizes])
    return f"{body},{body},"


# ---------------------------------------------------------------------------
# Fused custom ops of the TP=2/TP=4 FP16 path (310P,
# tools/custom_kernels/ascend_300iduo).
# ---------------------------------------------------------------------------
#: Payload scale of the fused MLP AllReduce (1/16 keeps the fp16 sum in range).
_OPT_SW_SCALE = 1.0 / 16.0

class _CannInnerBatchMatMul(torch.autograd.Function):
    """``InnerBatchMatMul``: x1 (NZ at runtime) @ x2 constant (NZ) -> y ND."""

    @staticmethod
    def forward(ctx, x1, x2):
        """Reference evaluation (shape-only during ONNX export)."""
        del ctx
        if torch.onnx.is_in_onnx_export():
            batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
            return x1.new_empty(tuple(batch_shape) + (x1.shape[-2], x2.shape[-1]))
        return torch.matmul(x1, x2)

    @staticmethod
    def symbolic(g, x1, x2):
        """Emit the ONNX Custom node mapped onto the 310P InnerBatchMatMul."""
        x1_sizes = x1.type().sizes()
        x2_sizes = x2.type().sizes()
        x1_dim = x1.type().dim()
        x2_dim = x2.type().dim()
        if x1_dim is None or x2_dim is None or x1_dim < 2 or x2_dim < 2:
            raise ValueError("InnerBatchMatMul requires rank >= 2 tensors")
        if x1_sizes is None or len(x1_sizes) != x1_dim:
            raise ValueError("InnerBatchMatMul requires static x1 shape")
        if x2_sizes is None or len(x2_sizes) != x2_dim:
            raise ValueError("InnerBatchMatMul requires static x2 shape")
        batch_dims = list(x1_sizes[:-2])
        m_dim = int(x1_sizes[-2])
        n_dim = int(x2_sizes[-1])
        out_sizes = batch_dims + [m_dim, n_dim]
        shape_attr = ",".join([str(len(out_sizes))] + [str(v) for v in out_sizes])
        out = g.op(
            "Custom",
            x1,
            x2,
            type_s="InnerBatchMatMul",
            # No bias: the two-input encoding is the one the ONNX converter
            # handles; the optional bias slot breaks GE inference.
            input_names_s=["x1", "x2"],
            output_names_s=["y"],
            outputs_shape_s=shape_attr,
            output_num_i=1,
            dtype_i=10,
        )
        out.setType(x1.type().with_sizes(out_sizes))
        return out


class _CannInnerBatchMatMulSwiGLU(torch.autograd.Function):
    """``InnerBatchMatMulSwiGLU``: gate_up GEMM + SwiGLU epilogue -> NZ [.., N/2]."""

    @staticmethod
    def forward(ctx, x1, x2):
        """Shape-only placeholder during ONNX export (reference is 2x-wide GEMM)."""
        del ctx
        if torch.onnx.is_in_onnx_export():
            batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
            return x1.new_empty(tuple(batch_shape) + (x1.shape[-2], x2.shape[-1] // 2))
        gu = torch.matmul(x1, x2)
        gate, up = gu.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    @staticmethod
    def symbolic(g, x1, x2):
        """Emit the fused Custom node (interleaved 128-col weight layout)."""
        x1_sizes = x1.type().sizes()
        x2_sizes = x2.type().sizes()
        x1_dim = x1.type().dim()
        x2_dim = x2.type().dim()
        if x1_dim is None or x2_dim is None or x1_dim < 2 or x2_dim < 2:
            raise ValueError("InnerBatchMatMulSwiGLU requires rank >= 2 tensors")
        if x1_sizes is None or len(x1_sizes) != x1_dim:
            raise ValueError("InnerBatchMatMulSwiGLU requires static x1 shape")
        if x2_sizes is None or len(x2_sizes) != x2_dim:
            raise ValueError("InnerBatchMatMulSwiGLU requires static x2 shape")
        batch_dims = list(x1_sizes[:-2])
        m_dim = int(x1_sizes[-2])
        n_dim = int(x2_sizes[-1]) // 2
        out_sizes = batch_dims + [m_dim, n_dim]
        shape_attr = ",".join([str(len(out_sizes))] + [str(v) for v in out_sizes])
        out = g.op(
            "Custom",
            x1,
            x2,
            type_s="InnerBatchMatMulSwiGLU",
            input_names_s=["x1", "x2"],
            output_names_s=["y"],
            outputs_shape_s=shape_attr,
            output_num_i=1,
            dtype_i=10,
            adj_x1_i=0,
            adj_x2_i=0,
            base_m_i=0,
            base_n_i=0,
            out_scale_f=float(_OPT_SW_SCALE),
        )
        out.setType(x1.type().with_sizes(out_sizes))
        return out


class _CannFusedModulatedResidualLayerNormNz(torch.autograd.Function):
    """``FusedModulatedResidualLayerNormNz``: same math as FusedModResidualLN, y in NZ layout.

    The normalised + modulated output y is emitted in FRACTAL_NZ storage so the
    downstream NZ-input GEMMs (q/k/v BatchMatMul and gate_up InnerBatchMatMul)
    consume it directly; the ND->NZ TransData GE used to insert after every
    one of the 63 fused norms disappears.
    """

    @staticmethod
    def forward(ctx, x1, x2, gate, scale, epsilon, split_row, x2_scale=1.0):
        """Reference evaluation (the graph comes from ``symbolic``)."""
        del ctx
        if torch.onnx.is_in_onnx_export():
            return x1.new_empty(x1.shape), x1.new_empty(x1.shape)
        seq = int(x1.shape[1])
        pick = torch.arange(seq, device=x1.device).lt(int(split_row)).long()
        g = gate.float()[pick][None]
        s = scale.float()[pick][None]
        r = x1.float() + (torch.tanh(g) * float(x2_scale)) * x2.float()
        mean = r.mean(-1, keepdim=True)
        var = (r - mean).pow(2).mean(-1, keepdim=True)
        n = (r - mean) * torch.rsqrt(var + float(epsilon))
        y = n * (1.0 + s)
        return r.to(x1.dtype), y.to(x1.dtype)

    @staticmethod
    def symbolic(g, x1, x2, gate, scale, epsilon, split_row, x2_scale=1.0):
        """Emit the ONNX Custom node mapped onto the 310P NZ-output kernel."""
        r, y = g.op(
            "Custom",
            x1,
            x2,
            gate,
            scale,
            type_s="FusedModulatedResidualLayerNormNz",
            input_names_s=["x1", "x2", "gate", "scale"],
            output_names_s=["r", "y"],
            output_num_i=2,
            outputs=2,
            outputs_shape_s=_two_output_shapes(x1),
            epsilon_f=float(epsilon),
            split_row_i=int(split_row),
            x2_scale_f=float(x2_scale),
        )
        out_type = x1.type()
        r.setType(out_type)
        y.setType(out_type)
        return r, y


class _CannFusedQkProjNormRope(torch.autograd.Function):
    """``FusedQkProjNormRopeNdSplit``: fused Q/K GEMM + per-head RMSNorm + RoPE.

    Same fused kernel as ``OptFusedQkProjNormRopeNd``, but writes the leading
    ``text_len`` rows of q into ``q_txt`` separately from the image rows in
    ``q_img`` and duplicates the leading ``text_len`` rows of k into ``k_txt``.
    This removes the per-layer StridedSlice copies of the full-sequence q/k
    tensors before the text/image PFA branches.
    """

    @staticmethod
    def forward(ctx, x1, wq, wk, gamma_q, gamma_k, cos, sin,
                num_heads, head_dim, text_len, epsilon):
        """Reference evaluation (the graph comes from ``symbolic``)."""
        del ctx
        tl = int(text_len)
        if torch.onnx.is_in_onnx_export():
            n = int(wq.shape[1])
            b, s = int(x1.shape[0]), int(x1.shape[1])
            return (x1.new_empty((b, s - tl, n)), x1.new_empty((b, tl, n)),
                    x1.new_empty((b, s, n)), x1.new_empty((b, tl, n)))
        nh, d = int(num_heads), int(head_dim)

        def _chain(x, w, gamma):
            y = torch.matmul(x.float(), w.float()).to(torch.float16)
            yf = y.float().reshape(y.shape[0], y.shape[1], nh, d)
            rms = torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + float(epsilon))
            u = yf * rms * gamma.float()
            even, odd = u[..., 0::2], u[..., 1::2]
            c = cos.float()[None, :, None, :]
            sc = sin.float()[None, :, None, :]
            real = even * c - odd * sc
            imag = even * sc + odd * c
            return torch.cat([real, imag], dim=-1).reshape(y.shape).to(torch.float16)

        q, k = _chain(x1, wq, gamma_q), _chain(x1, wk, gamma_k)
        return q[:, tl:].contiguous(), q[:, :tl].contiguous(), k, k[:, :tl].contiguous()

    @staticmethod
    def symbolic(g, x1, wq, wk, gamma_q, gamma_k, cos, sin,
                 num_heads, head_dim, text_len, epsilon):
        """Emit the ONNX Custom node mapped onto the 310P split fused kernel."""
        tl = int(text_len)
        xs = [int(v) for v in x1.type().sizes()]
        ws = [int(v) for v in wq.type().sizes()]
        if len(xs) != 3 or len(ws) != 2:
            raise ValueError("FusedQkProjNormRopeNdSplit requires rank-3 x1 and rank-2 wq")
        b, s, n = xs[0], xs[1], ws[1]
        out_shapes = [[b, s - tl, n], [b, tl, n], [b, s, n], [b, tl, n]]

        def _body(sh):
            return ",".join([str(len(sh))] + [str(v) for v in sh])

        shape_attr = ",".join(_body(sh) for sh in out_shapes) + ","
        q_img, q_txt, k, k_txt = g.op(
            "Custom",
            x1,
            wq,
            wk,
            gamma_q,
            gamma_k,
            cos,
            sin,
            type_s="FusedQkProjNormRopeNdSplit",
            input_names_s=["x1", "wq", "wk", "gamma_q", "gamma_k", "cos", "sin"],
            output_names_s=["q_img", "q_txt", "k", "k_txt"],
            output_num_i=4,
            outputs=4,
            outputs_shape_s=shape_attr,
            num_heads_i=int(num_heads),
            head_dim_i=int(head_dim),
            text_len_i=tl,
            epsilon_f=float(epsilon),
        )
        for out, sh in zip((q_img, q_txt, k, k_txt), out_shapes):
            out.setType(x1.type().with_sizes(sh))
        return q_img, q_txt, k, k_txt

def _cann_layer_norm(values, gamma, beta, epsilon):
    """LayerNorm through the built-in Custom op."""
    return _CannLayerNorm.apply(values, gamma, beta, float(epsilon))[0]


def _inner_pfa(query, key, value, atten_mask, num_heads, num_key_value_heads, scale,
               layout="BNSD", precise=None):
    """Call the CANN InnerPromptFlashAttention fused operator."""
    return _CannInnerPromptFlashAttention.apply(
        query, key, value, atten_mask, int(num_heads), int(num_key_value_heads), float(scale),
        str(layout), precise)


def _pfa_text_precise(text_len):
    """Text-branch inner_precise override for short padded text lengths.

    ``inner_precise=4`` rejects an inner tile area below 2048, which a 32-token
    text branch (S1 = S2 = 32) violates; keep the 128-token default untouched
    and fall back to the high-performance mode for shorter text sequences.
    """
    if int(text_len) < 128 and _PFA_PRECISE == 4:
        return 1
    return None


# ---------------------------------------------------------------------------
# Component wrappers
# ---------------------------------------------------------------------------
def build_text_encoder(model_dir, dtype=torch.float32):
    """Load the Qwen3-VL text encoder."""
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(Path(model_dir) / "text_encoder"),
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_transformer(model_dir, dtype=torch.float32):
    """Load the Qwen-Image-2.1 DiT."""
    model = QwenImage21Transformer2DModel.from_pretrained(
        str(Path(model_dir) / "transformer"),
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_vae(model_dir, dtype=torch.float32):
    """Load the Qwen-Image-2.1 decoder."""
    vae = AutoencoderKLQwenImage21.from_pretrained(
        str(Path(model_dir) / "vae"),
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    vae.eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)
    return vae


# ---------------------------------------------------------------------------
# Export plumbing
# ---------------------------------------------------------------------------
def _clear_cache():
    """Release a component before the next (large) export."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _export(wrapper, inputs, input_names, output_names, path):
    """Export one fixed-shape graph and return the recorded input shapes.

    The caller frees the (large) PyTorch model before running
    :func:`_simplify_onnx`, so both never sit in host memory at once.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper.eval()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            tuple(inputs),
            str(path),
            input_names=input_names,
            output_names=output_names,
            opset_version=_OPSET,
            # torch 2.9 defaults to the dynamo exporter; the legacy TorchScript
            # path is required here because the InnerPromptFlashAttention custom
            # node is emitted by ``autograd.Function.symbolic`` (dynamo ignores
            # it) and the validated MindIRs were produced with this exporter.
            dynamo=False,
            external_data=True,
            # onnx-simplifier folds the static shape arithmetic afterwards; the
            # TorchScript pass itself is too memory hungry on the 7B/8B graphs.
            do_constant_folding=False,
            verify=False,
        )
    print(f"[export] saved {path}")
    return {name: list(value.shape) for name, value in zip(input_names, inputs)}


def _add_custom_output_shapes(path):
    """Record value_info for Custom node outputs (AllReduce / InnerPromptFlashAttention).

    The legacy exporter leaves the Custom node outputs without a shape, and the
    converter then fails to infer downstream shapes ("Shape is empty custom_0").
    Both custom ops mirror their first input, so copy that shape over.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    shapes = {}
    for value in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        shapes[value.name] = value
    added = 0
    for node in model.graph.node:
        if node.op_type != "Custom":
            continue
        attrs = {attr.name: attr for attr in node.attribute}
        if "outputs_shape" in attrs:
            dims = [int(x) for x in attrs["outputs_shape"].s.decode().rstrip(",").split(",")]
            src = shapes.get(node.input[0])
            source_elem = src.type.tensor_type.elem_type if src is not None \
                else onnx.TensorProto.FLOAT
            pos = 0
            for idx, out_name in enumerate(node.output):
                order = dims[pos]
                pos += 1
                shape = dims[pos:pos + order]
                pos += order
                # Every tensor in these exports is declared with the graph's
                # activation dtype (the fp32 ONNX; GE narrows to fp16 only inside
                # its mix-precision kernels), so output 0 mirrors the declared
                # input dtype and the trailing statistics outputs of the
                # LayerNorm/Attention ops stay fp32 by contract.
                elem = source_elem if idx == 0 else onnx.TensorProto.FLOAT
                info = onnx.helper.make_tensor_value_info(out_name, elem, shape)
                model.graph.value_info.append(info)
                added += 1
            continue
        source = shapes.get(node.input[0])
        if source is None:
            continue
        info = onnx.helper.make_tensor_value_info(
            node.output[0], source.type.tensor_type.elem_type,
            [d.dim_value for d in source.type.tensor_type.shape.dim])
        model.graph.value_info.append(info)
        added += 1
    if added:
        onnx.save(model, str(path))
        print(f"[export] recorded {added} PFA output shapes in {Path(path).name}")


def _pin_output_shapes(path, shapes):
    """Replace symbolic graph-output dims with the known static shape.

    The AllReduce Custom node hides its output shape from the legacy exporter,
    so the final output of a TP graph is emitted with ``dim_param`` dims.  The
    converter then loses a batch dim (e.g. text hidden states come back as
    ``[1, 1, seq, hidden]``).  The shapes are static by construction, so pin
    them explicitly.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    changed = 0
    for output in model.graph.output:
        target = shapes.get(output.name)
        if target is None:
            continue
        dims = output.type.tensor_type.shape.dim
        if len(dims) == len(target) and all(
                d.HasField("dim_value") and d.dim_value == int(v) for d, v in zip(dims, target)):
            continue
        output.type.tensor_type.shape.ClearField("dim")
        for value in target:
            output.type.tensor_type.shape.dim.add().dim_value = int(value)
        changed += 1
    if changed:
        onnx.save(model, str(path))
        print(f"[export] pinned {changed} output shape(s) in {Path(path).name}")


def _onnx_weight_bytes(path, model):
    """Total size of the external tensor files referenced by an ONNX graph."""
    total = 0
    for initializer in model.graph.initializer:
        for entry in initializer.external_data:
            if entry.key != "location":
                continue
            external = Path(path).parent / entry.value
            if external.is_file():
                total += external.stat().st_size
    return total


def _simplify_onnx(path, input_shapes, max_gb=4.0):
    """Fold the static shape arithmetic and drop dead branches with onnxsim.

    onnx-simplifier keeps several copies of the weights in host memory, which
    OOMs on the 8B/7B graphs; those are skipped and rely on GE constant folding
    during conversion instead.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    weight_gb = _onnx_weight_bytes(path, model) / 1e9
    if weight_gb > max_gb:
        print(f"[export] {path.name}: {weight_gb:.1f} GB weights, skipping onnxsim "
              f"(> {max_gb:.0f} GB); GE folds the static shapes during conversion")
        return
    import onnxsim

    model = onnx.load(str(path))
    simplified, ok = onnxsim.simplify(
        model, overwrite_input_shapes=input_shapes, check_n=0,
    )
    if not ok:
        print(f"[export] warning: onnxsim could not validate {path.name}; keeping the raw graph")
        return
    data_name = path.name + ".data"
    onnx.save_model(
        simplified,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    before = len(model.graph.node)
    print(f"[export] simplified {path.name}: {before} -> {len(simplified.graph.node)} nodes")


def export_text_encoder(args, shape, meta):
    """Export the Qwen3-VL language tower at the fixed padded sequence length."""
    del shape
    model = build_text_encoder(args.model_dir, torch.float16)
    _export_text_encoder_tp(args, meta, model, TpTextEncoderWrapper)
    del model
    _clear_cache()


def _export_text_encoder_tp(args, meta, model, tp_cls):
    """Export one ONNX per tensor-parallel rank for the text tower."""
    seq = args.text_encoder_seq_len
    hidden_size = int(model.config.text_config.hidden_size)
    ids = torch.zeros((1, seq), dtype=torch.int64)
    ids[0, -8:] = torch.arange(1, 9)
    mask = torch.zeros((1, seq), dtype=torch.int64)
    mask[0, -8:] = 1
    global STRICT_GRAPH
    # Always skip the mask.any() empty-row fix: torch.any lowers to an AICPU
    # ReduceSum in a multi-rank session.  Fully masked rows already stay finite
    # (softmax over a constant -NEG_MASK is uniform), and the fix only affects
    # padding rows that the pipeline discards.
    STRICT_GRAPH = True
    for rank in range(args.tp):
        wrapper = tp_cls(model.model.language_model, rank=rank, world=args.tp)
        # Each rank gets its own directory: the ONNX exporter names external
        # weight files after the module, so two ranks in one directory would
        # overwrite each other's shards (rank1's graph would load rank0's data).
        rank_dir = Path(args.output_dir) / f"rank{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        path = rank_dir / f"qwen_image_2_1_text_encoder_rank{rank}.onnx"
        shapes = _export(wrapper, (ids, mask), ["input_ids", "attention_mask"],
                         ["hidden_states"], path)
        del wrapper
        _simplify_onnx(path, shapes)
        # The AllReduce Custom outputs have no inferred shape; record it (same
        # shape as the input) or the converter leaves downstream dims symbolic
        # and the MindIR output loses/reshuffles dimensions.
        _add_custom_output_shapes(path)
        _pin_output_shapes(path, {"hidden_states": [1, seq, hidden_size]})
    meta["text_encoder"] = {"seq_len": seq, "hidden_size": hidden_size,
                            "dtype": "float16", "tp": int(args.tp)}
    _clear_cache()
    STRICT_GRAPH = False


def export_transformer(args, shape, meta):
    """Export the DiT denoiser at the configured latent grid."""
    model = build_transformer(args.model_dir, torch.float32)
    _export_transformer_tp(args, shape, meta, model)
    del model
    _clear_cache()


def _export_transformer_tp(args, shape, meta, model):
    """Export one ONNX per tensor-parallel rank for the DiT."""
    global STRICT_GRAPH
    # Always skip the mask.any() empty-row fix: see _export_text_encoder_tp.
    STRICT_GRAPH = True
    text_len = shape.text_seq_len
    latent_h, latent_w = shape.latent_height, shape.latent_width
    num_image_tokens = latent_h * latent_w
    context_dim = int(model.config.context_in_dim)
    channels = int(model.config.in_channels)
    joint = text_len + num_image_tokens
    axes_dim = tuple(model.config.axes_dims_rope)
    weight_dtype = torch.float32
    latents = torch.randn((1, num_image_tokens, channels), dtype=weight_dtype)
    text = torch.randn((1, text_len, context_dim), dtype=weight_dtype)
    key_valid = torch.ones((1, joint), dtype=torch.float32)
    timestep = torch.tensor([0.5], dtype=torch.float32)
    cos, sin = build_rope_cos_sin(text_len, latent_h, latent_w, text_len, axes_dim=axes_dim)
    for rank in range(args.tp):
        wrapper = TpTransformerWrapper(model, text_len, num_image_tokens, rank=rank,
                                       world=args.tp)
        rank_dir = Path(args.output_dir) / f"rank{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        path = rank_dir / f"qwen_image_2_1_transformer_rank{rank}.onnx"
        shapes = _export(
            wrapper,
            (latents, text, key_valid, timestep.to(weight_dtype),
             torch.from_numpy(cos).to(weight_dtype), torch.from_numpy(sin).to(weight_dtype)),
            ["latents", "text", "key_valid", "timestep", "rope_cos", "rope_sin"],
            ["noise_pred"], path,
        )
        del wrapper
        _simplify_onnx(path, shapes)
        # Record the AllReduce output shape (see _export_text_encoder_tp).
        _add_custom_output_shapes(path)
        _pin_output_shapes(path, {"noise_pred": [1, joint, channels]})
    meta["transformer"] = {
        "text_seq_len": text_len, "num_image_tokens": num_image_tokens,
        "latent_height": latent_h, "latent_width": latent_w,
        "channels": channels, "context_dim": context_dim,
        "joint_seq_len": joint, "rope_dim": sum(axes_dim) // 2,
        "axes_dim": list(axes_dim), "dtype": "float32", "tp": int(args.tp),
    }
    _clear_cache()
    STRICT_GRAPH = False


# ---------------------------------------------------------------------------
# VAE 2x2 tiled decoder export helpers
#
# The decoder is split into four overlapping 512x512 output quadrants (rank 0..3).
# Each quadrant ONNX graph contains the full decoder weights, computes only the
# minimal spatial window required for its quadrant (including the 12-latent-pixel
# halo of the convolutional receptive field), and takes the same
# ``latents: [1, 64, 1, 64, 64]`` input.  The halo makes every quadrant's interior
# identical to the corresponding crop of the full 1024x1024 decode.
#
# The norm+silu pairs use the ``FusedRmsNormSilu`` custom op and the 2x spatial
# nearest-neighbour upsamples use the unified ``FusedDuplicateUpsample`` custom op
# with ``mode`` = 0 (plain), 1 (odd-channel select) or 2 (channel-pair row
# interleave); all other operators stay standard ONNX.
# ---------------------------------------------------------------------------
class _CannFusedRmsNormSilu(torch.autograd.Function):
    """norm+silu -> Custom(FusedRmsNormSilu) (NC1HWC0, folded gamma in fp16)."""

    @staticmethod
    def forward(ctx, x, gamma):
        """Reference evaluation matching the kernel's fp16 rounding order."""
        del ctx
        x16 = x.to(torch.float16)
        xf = x16.float()
        # pylint: disable-next=not-callable
        denom = torch.linalg.vector_norm(xf, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
        div16 = (xf / denom).to(torch.float16).float()
        g = gamma.float()
        if x.dim() == 4:
            g = g.view(1, -1, 1, 1)
        mul16 = (div16 * g).to(torch.float16).float()
        sig16 = (-1.0 / (1.0 + torch.exp(mul16))).to(torch.float16).float()
        return (mul16 * sig16).to(torch.float16)

    @staticmethod
    def symbolic(g, x, gamma):
        """Emit the ONNX Custom node mapped onto the FusedRmsNormSilu kernel."""
        out = g.op(
            "Custom", x, gamma,
            type_s="FusedRmsNormSilu",
            input_names_s=["x", "gamma"],
            output_names_s=["y"],
            output_num_i=1,
        )
        out.setType(x.type())
        return out


def make_fused_norm_silu(vae):  # pylint: disable=unused-argument
    """Cache the negated folded fp16 gamma of every decoder norm module."""
    cache = {}

    def folded(norm_mod):
        key = id(norm_mod)
        if key not in cache:
            gamma = norm_mod.gamma.detach().float().reshape(-1)
            # The kernel folds the negated gamma to save one fp16 Muls.
            cache[key] = (-(gamma * float(norm_mod.scale)).to(torch.float16)).contiguous()
        return cache[key]

    def apply(norm_mod, x):
        x16 = x.to(torch.float16)
        y16 = _CannFusedRmsNormSilu.apply(x16, folded(norm_mod))
        return y16.to(torch.float32) if x.dtype == torch.float32 else y16

    return apply


def conv4d(module, x):
    """Run a decoder Conv2d on 4D NCHW activations."""
    padding = module.padding
    if hasattr(module, "_padding"):
        pads = tuple(module._padding)
        if any(value != 0 for value in pads):
            x = F.pad(x, list(pads))
        padding = (0, 0)
    return torch.conv2d(x, module.weight, module.bias, module.stride, padding,
                        module.dilation, module.groups)


def norm4d(norm_mod, x):
    """Explicit 4D RMSNorm used by the attention block and non-fused norms."""
    needs_fp32 = x.dtype in (torch.float16, torch.bfloat16)
    xf = x.float() if needs_fp32 else x
    # pylint: disable-next=not-callable
    denom = torch.linalg.vector_norm(xf, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
    normalized = (xf / denom).to(x.dtype)
    gamma = norm_mod.gamma.reshape(-1, 1, 1)
    out = normalized * norm_mod.scale * gamma
    if not isinstance(norm_mod.bias, float):
        out = out + norm_mod.bias.reshape(-1, 1, 1)
    return out


class Decoder4D:
    """Pure-4D traversal of the single-frame VAE decoder."""

    def __init__(self, vae, fused=True, fuse_max_c=None):
        """Bind the decoder modules and the fused norm+silu dispatcher."""
        self.vae = vae
        self.dec = vae.decoder
        self.fused = fused
        self.fuse_max_c = fuse_max_c
        self.fused_apply = make_fused_norm_silu(vae) if fused else None

    def norm_silu(self, norm_mod, x):
        """Run RMSNorm followed by SiLU, fused when the channel cap allows."""
        if self.fused and (self.fuse_max_c is None or int(x.shape[1]) <= self.fuse_max_c):
            return self.fused_apply(norm_mod, x)
        return F.silu(norm4d(norm_mod, x))

    def attention(self, attn, x):
        """Single-head spatial self-attention with a residual connection."""
        identity = x
        batch, channels, height, width = x.shape
        tokens = height * width
        xn = norm4d(attn.norm, x)
        qkv = conv4d(attn.to_qkv, xn)
        qkv = qkv.reshape(batch, 1, channels * 3, tokens).permute(0, 1, 3, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.reshape(batch, tokens, channels).permute(0, 2, 1)
        y = y.reshape(batch, channels, height, width)
        y = conv4d(attn.proj, y)
        return y + identity

    def resnet(self, resnet_block, x):
        """Run a VAE resnet block."""
        shortcut = x if isinstance(resnet_block.conv_shortcut, nn.Identity) \
            else conv4d(resnet_block.conv_shortcut, x)
        y = self.norm_silu(resnet_block.norm1, x)
        y = conv4d(resnet_block.conv1, y)
        y = self.norm_silu(resnet_block.norm2, y)
        y = conv4d(resnet_block.conv2, y)
        return y + shortcut

    def mid(self, mid_block, x):
        """Run the decoder mid block (resnets with optional attention)."""
        x = self.resnet(mid_block.resnets[0], x)
        for attn, resnet in zip(mid_block.attentions, mid_block.resnets[1:]):
            if attn is not None:
                x = self.attention(attn, x)
            x = self.resnet(resnet, x)
        return x

    def head(self, x):
        """Run the final norm+silu, conv_out and [-1, 1] clamp."""
        x = self.norm_silu(self.dec.norm_out, x)
        x = conv4d(self.dec.conv_out, x)
        return torch.clamp(x, min=-1.0, max=1.0)


# ---------------------------------------------------------------------------
# Spatial window planning for the 2x2 quadrants
# ---------------------------------------------------------------------------
def _axis_split(v0, v1):
    """Plan the latent/pixel window of one 512-pixel quadrant along an axis."""
    y0 = max(0, v0 - 12)
    y1 = min(256, v1 + 12)
    valid_off = (v0 - y0) * 4
    valid_rows = (v1 - v0) * 4
    a_min = max(0, y0 - 1)
    b_max = min(255, y1) + 1
    r0 = a_min // 2
    r1 = (b_max - 1) // 2 + 1
    s0 = max(0, r0 - 6)
    s1 = min(128, r1 + 6)
    return {"v0": v0, "v1": v1, "y0": y0, "y1": y1, "H_in": y1 - y0,
            "valid_off": valid_off, "valid_rows": valid_rows,
            "S0": s0, "S1": s1}


def plan_2d():
    """Return the four quadrant specs (rank = 2*row + col)."""
    specs = []
    for rank in range(4):
        row, col = divmod(rank, 2)
        sh = _axis_split(row * 128, (row + 1) * 128)
        sw = _axis_split(col * 128, (col + 1) * 128)
        specs.append({"rank": rank, "th": row, "tw": col, "h": sh, "w": sw})
    return specs


def _split64_from_spec(s0, s1):
    """Return the latent window needed to feed the 64x64 mid-block crop."""
    a_min = max(0, s0 - 1)
    b_max = min(127, s1)
    g0 = a_min // 2
    g1 = b_max // 2
    t0 = max(0, g0 - 6)
    t1 = min(64, g1 + 7)
    return t0, t1


def _expand2(rng, radius, limit_h, limit_w):
    """Expand a (lo_h, hi_h, lo_w, hi_w) range by ``radius`` within limits."""
    hl, hh, wl, wh = rng
    return (max(0, hl - radius), min(limit_h, hh + radius),
            max(0, wl - radius), min(limit_w, wh + radius))


def _expand3(rng, radius, limit_h, limit_w):
    """Expand a range three times (three 3x3 convolutions)."""
    for _ in range(3):
        rng = _expand2(rng, radius, limit_h, limit_w)
    return rng


def _resample_base_range(need, nh_in, nw_in):
    """Map an output window back to its 2x-downsampled conv-input window."""
    nh_out, nw_out = 2 * nh_in, 2 * nw_in
    hl, hh, wl, wh = need
    bhl = max(0, hl - 1) // 2
    bhh = min(nh_in, min(nh_out - 1, hh) // 2 + 1)
    bwl = max(0, wl - 1) // 2
    bwh = min(nw_in, min(nw_out - 1, wh) // 2 + 1)
    return (bhl, bhh, bwl, bwh)


def _conv_window(start, out_len, src_len):
    """Minimal even-aligned conv input window for an output range."""
    lo = max(0, start - 1)
    hi = min(src_len - 1, start + out_len)
    win_start = (lo // 2) * 2
    win_len = ((hi - win_start + 2) // 2) * 2
    assert win_start % 2 == 0 and win_len % 2 == 0
    assert win_start + win_len <= src_len, (win_start, win_len, src_len)
    out_off = start - win_start
    assert out_off >= 0 and out_off + out_len <= win_len, (out_off, out_len, win_len)
    return win_start, win_len, win_start // 2, win_len // 2, out_off


def _crop_to(x, origin, rng):
    """Crop ``x`` to the absolute range ``rng`` given its top-left ``origin``."""
    oh, ow = origin
    hl, hh, wl, wh = rng
    xh, xw = x.shape[2], x.shape[3]
    assert hl >= oh and hh <= oh + xh and wl >= ow and wh <= ow + xw, \
        f"crop {rng} not in tensor origin {(oh, ow)} size {(xh, xw)}"
    return x[:, :, hl - oh:hh - oh, wl - ow:wh - ow]


def _crop_cpu(x, oh, ow, lh, lw):
    """Crop a reference tensor; zero length means the full extent."""
    if lh == 0:
        lh = x.shape[2]
    if lw == 0:
        lw = x.shape[3]
    return x[:, :, oh:oh + lh, ow:ow + lw]


class _CannDupUp(torch.autograd.Function):
    """Plain 2x2 spatial duplication -> Custom(FusedDuplicateUpsample) (NC1HWC0)."""

    @staticmethod
    def forward(ctx, x, oh, ow, lh, lw):
        """Reference evaluation."""
        del ctx
        return _crop_cpu(x, oh, ow, lh, lw).repeat_interleave(2, dim=2) \
            .repeat_interleave(2, dim=3)

    @staticmethod
    def symbolic(g, x, oh, ow, lh, lw):
        """Emit the Custom node with optional source-crop attributes."""
        out = g.op("Custom", x,
                   type_s="FusedDuplicateUpsample",
                   input_names_s=["x"],
                   output_names_s=["y"],
                   output_num_i=1,
                   oh_i=int(oh), ow_i=int(ow), lh_i=int(lh), lw_i=int(lw),
                   mode_i=0)
        sizes = x.type().sizes()
        if sizes is not None and len(sizes) == 4:
            eh = int(lh) if int(lh) > 0 else sizes[2]
            ew = int(lw) if int(lw) > 0 else sizes[3]
            out.setType(x.type().with_sizes([sizes[0], sizes[1], eh * 2, ew * 2]))
        return out


def dupup_plain(x, crop=None):
    """Emit Custom(FusedDuplicateUpsample) with an optional source crop."""
    oh, ow, lh, lw = crop if crop is not None else (0, 0, 0, 0)
    oh, ow, lh, lw = int(oh), int(ow), int(lh), int(lw)
    if not torch.onnx.is_in_onnx_export():
        return _crop_cpu(x, oh, ow, lh, lw).repeat_interleave(2, dim=2) \
            .repeat_interleave(2, dim=3)
    dtype = x.dtype
    y16 = _CannDupUp.apply(x.to(torch.float16), oh, ow, lh, lw)
    return y16.to(dtype) if dtype != torch.float16 else y16


class _CannDupUpSel(torch.autograd.Function):
    """Odd-channel select (1::2) + 2x2 duplication -> Custom(FusedDuplicateUpsample, mode=1)."""

    @staticmethod
    def forward(ctx, x, oh, ow, lh, lw):
        """Reference evaluation."""
        del ctx
        return (_crop_cpu(x, oh, ow, lh, lw)[:, 1::2]
                .repeat_interleave(2, dim=2).repeat_interleave(2, dim=3))

    @staticmethod
    def symbolic(g, x, oh, ow, lh, lw):
        """Emit the Custom node."""
        out = g.op("Custom", x,
                   type_s="FusedDuplicateUpsample",
                   input_names_s=["x"],
                   output_names_s=["y"],
                   output_num_i=1,
                   oh_i=int(oh), ow_i=int(ow), lh_i=int(lh), lw_i=int(lw),
                   mode_i=1)
        sizes = x.type().sizes()
        if sizes is not None and len(sizes) == 4:
            eh = int(lh) if int(lh) > 0 else sizes[2]
            ew = int(lw) if int(lw) > 0 else sizes[3]
            out.setType(x.type().with_sizes([sizes[0], sizes[1] // 2, eh * 2, ew * 2]))
        return out


def dupup_sel(x, crop=None):
    """Emit Custom(FusedDuplicateUpsample, mode=1) with an optional source crop."""
    oh, ow, lh, lw = crop if crop is not None else (0, 0, 0, 0)
    oh, ow, lh, lw = int(oh), int(ow), int(lh), int(lw)
    if not torch.onnx.is_in_onnx_export():
        return (_crop_cpu(x, oh, ow, lh, lw)[:, 1::2]
                .repeat_interleave(2, dim=2).repeat_interleave(2, dim=3))
    dtype = x.dtype
    y16 = _CannDupUpSel.apply(x.to(torch.float16), oh, ow, lh, lw)
    return y16.to(dtype) if dtype != torch.float16 else y16


class _CannDupUpHalf(torch.autograd.Function):
    """Channel-pair row interleave + W duplication -> Custom(FusedDuplicateUpsample, mode=2)."""

    @staticmethod
    def forward(ctx, x, oh, ow, lh, lw):
        """Reference evaluation."""
        del ctx
        x = _crop_cpu(x, oh, ow, lh, lw)
        batch, channels, height, width = x.shape
        out_c = channels // 2
        even = x[:, 0::2]
        odd = x[:, 1::2]
        z = torch.cat((even.unsqueeze(3), odd.unsqueeze(3)), dim=3)
        z = z.reshape(batch, out_c, height * 2, width)
        zw = z.unsqueeze(4)
        y = torch.cat((zw, zw), dim=4)
        return y.reshape(batch, out_c, height * 2, width * 2)

    @staticmethod
    def symbolic(g, x, oh, ow, lh, lw):
        """Emit the Custom node."""
        out = g.op("Custom", x,
                   type_s="FusedDuplicateUpsample",
                   input_names_s=["x"],
                   output_names_s=["y"],
                   output_num_i=1,
                   oh_i=int(oh), ow_i=int(ow), lh_i=int(lh), lw_i=int(lw),
                   mode_i=2)
        sizes = x.type().sizes()
        if sizes is not None and len(sizes) == 4:
            eh = int(lh) if int(lh) > 0 else sizes[2]
            ew = int(lw) if int(lw) > 0 else sizes[3]
            out.setType(x.type().with_sizes([sizes[0], sizes[1] // 2, eh * 2, ew * 2]))
        return out


def dupup_half(x, crop=None):
    """Emit Custom(FusedDuplicateUpsample, mode=2) with an optional source crop."""
    oh, ow, lh, lw = crop if crop is not None else (0, 0, 0, 0)
    oh, ow, lh, lw = int(oh), int(ow), int(lh), int(lw)
    if not torch.onnx.is_in_onnx_export():
        x = _crop_cpu(x, oh, ow, lh, lw)
        batch, channels, height, width = x.shape
        out_c = channels // 2
        even = x[:, 0::2]
        odd = x[:, 1::2]
        z = torch.cat((even.unsqueeze(3), odd.unsqueeze(3)), dim=3)
        z = z.reshape(batch, out_c, height * 2, width)
        zw = z.unsqueeze(4)
        y = torch.cat((zw, zw), dim=4)
        return y.reshape(batch, out_c, height * 2, width * 2)
    dtype = x.dtype
    y16 = _CannDupUpHalf.apply(x.to(torch.float16), oh, ow, lh, lw)
    return y16.to(dtype) if dtype != torch.float16 else y16


def resample_plain(impl, module, x, crop=None):
    """Upsample block resample: Custom(FusedDuplicateUpsample) + resample Conv2d."""
    del impl
    y = dupup_plain(x, crop)
    conv = module.resample[1]
    return torch.conv2d(y, conv.weight, conv.bias, conv.stride, conv.padding,
                        conv.dilation, conv.groups)


class Combined2DWrapper(nn.Module):
    """Export wrapper for one quadrant of the 2x2 combined VAE decode."""

    def __init__(self, impl, spec):
        """Bind the decoder traversal and the quadrant window plan."""
        super().__init__()
        self.impl = impl
        self.sp = spec
        self.dec = impl.dec
        self.vae = impl.vae

    def late_hybrid(self, impl, y, height_in, width_in, off_h, off_w):
        """Decode the late blocks over the minimal window around the quadrant."""
        dec = self.dec
        blk2 = dec.up_blocks[2]
        blk3 = dec.up_blocks[3]
        blk4 = dec.up_blocks[4]
        n3h, n3w = 2 * height_in, 2 * width_in
        n4h, n4w = 4 * height_in, 4 * width_in
        valid = (off_h, off_h + 512, off_w, off_w + 512)
        head_in = _expand2(valid, 1, n4h, n4w)
        r3_need = _expand3(head_in, 2, n4h, n4w)
        b3 = _resample_base_range(r3_need, n3h, n3w)
        r3a = (2 * b3[0], 2 * b3[1], 2 * b3[2], 2 * b3[3])
        q3 = _expand3(b3, 2, n3h, n3w)

        b2_copy = y
        b2 = y
        for resnet_block in blk2.resnets:
            b2 = impl.resnet(resnet_block, b2)
        qh = _conv_window(q3[0], q3[1] - q3[0], n3h)
        qw = _conv_window(q3[2], q3[3] - q3[2], n3w)
        qcrop = (qh[2], qw[2], qh[3], qw[3])
        b2 = resample_plain(impl, blk2.upsampler, b2, qcrop)
        b2 = b2 + dupup_sel(b2_copy, qcrop)
        assert b2.shape[2] == qh[1] and b2.shape[3] == qw[1], b2.shape
        b2 = b2[:, :, qh[4]:qh[4] + (q3[1] - q3[0]),
                qw[4]:qw[4] + (q3[3] - q3[2])]
        b2o = (q3[0], q3[2])

        resnet_block = blk3.resnets[0]
        x_c = b2
        shortcut = x_c if isinstance(resnet_block.conv_shortcut, nn.Identity) \
            else conv4d(resnet_block.conv_shortcut, x_c)
        # Elementwise norm+silu commutes exactly with the spatial crop.
        n1_c = impl.norm_silu(resnet_block.norm1, x_c)
        y1 = conv4d(resnet_block.conv1, n1_c)
        y1 = impl.norm_silu(resnet_block.norm2, y1)
        y1 = conv4d(resnet_block.conv2, y1)
        res = y1 + shortcut
        cur_o = (q3[0], q3[2])
        for resnet_block in blk3.resnets[1:]:
            res = impl.resnet(resnet_block, res)
        b3crop = (b3[0] - cur_o[0], b3[2] - cur_o[1], b3[1] - b3[0], b3[3] - b3[2])
        res3o = dupup_plain(res, b3crop)
        rs3 = torch.conv2d(res3o, blk3.upsampler.resample[1].weight,
                           blk3.upsampler.resample[1].bias,
                           blk3.upsampler.resample[1].stride,
                           blk3.upsampler.resample[1].padding,
                           blk3.upsampler.resample[1].dilation,
                           blk3.upsampler.resample[1].groups)
        b2crop = (b3[0] - b2o[0], b3[2] - b2o[1], b3[1] - b3[0], b3[3] - b3[2])
        av3 = dupup_half(b2, b2crop)
        assert tuple(rs3.shape) == tuple(av3.shape), (rs3.shape, av3.shape)
        b3val = rs3 + av3
        b3o = (r3a[0], r3a[2])
        u4 = b3val
        for resnet_block in blk4.resnets:
            u4 = impl.resnet(resnet_block, u4)
        hd = impl.head(u4)
        return _crop_to(hd, b3o, valid)

    def forward(self, latents):
        """Decode the quadrant from the full latent grid."""
        impl = self.impl
        sh, sw = self.sp["h"], self.sp["w"]
        th0, th1 = _split64_from_spec(sh["S0"], sh["S1"])
        tw0, tw1 = _split64_from_spec(sw["S0"], sw["S1"])
        batch, channels, _, height, width = latents.shape
        x = latents.reshape(batch, channels, height, width)
        x = conv4d(self.vae.post_quant_conv, x)
        x = conv4d(self.dec.conv_in, x)
        x = impl.mid(self.dec.mid_block, x)
        ms = x[:, :, th0:th1, tw0:tw1]
        blk0 = self.dec.up_blocks[0]
        y64 = ms
        for resnet_block in blk0.resnets:
            y64 = impl.resnet(resnet_block, y64)
        s0h = sh["S0"] - 2 * th0
        s0w = sw["S0"] - 2 * tw0
        w0h = _conv_window(s0h, 77, 2 * (th1 - th0))
        w0w = _conv_window(s0w, 77, 2 * (tw1 - tw0))
        w0crop = (w0h[2], w0w[2], w0h[3], w0w[3])
        y128 = resample_plain(impl, blk0.upsampler, y64, w0crop)
        y128 = y128 + dupup_plain(ms, w0crop)
        assert y128.shape[2] == w0h[1] and y128.shape[3] == w0w[1], y128.shape
        xs = y128[:, :, w0h[4]:w0h[4] + 77, w0w[4]:w0w[4] + 77]
        blk1 = self.dec.up_blocks[1]
        x_copy = xs
        y = xs
        for resnet_block in blk1.resnets:
            y = impl.resnet(resnet_block, y)
        oh0 = sh["y0"] - 2 * sh["S0"]
        oh1 = sh["y1"] - 2 * sh["S0"]
        ow0 = sw["y0"] - 2 * sw["S0"]
        ow1 = sw["y1"] - 2 * sw["S0"]
        w1h = _conv_window(oh0, oh1 - oh0, 2 * (sh["S1"] - sh["S0"]))
        w1w = _conv_window(ow0, ow1 - ow0, 2 * (sw["S1"] - sw["S0"]))
        w1crop = (w1h[2], w1w[2], w1h[3], w1w[3])
        y = resample_plain(impl, blk1.upsampler, y, w1crop)
        y = y + dupup_plain(x_copy, w1crop)
        assert y.shape[2] == w1h[1] and y.shape[3] == w1w[1], y.shape
        height_in, width_in = sh["H_in"], sw["H_in"]
        y = y[:, :, w1h[4]:w1h[4] + height_in, w1w[4]:w1w[4] + width_in]
        assert y.shape[2] == height_in and y.shape[3] == width_in, y.shape
        out = self.late_hybrid(impl, y, height_in, width_in,
                               sh["valid_off"], sw["valid_off"])
        return out.unsqueeze(2)


# ---------------------------------------------------------------------------
# ONNX shape-inference repair (Custom nodes + chained Slices)
# ---------------------------------------------------------------------------
def _slice_param_vals(model, name, init_map, prod):  # pylint: disable=unused-argument
    """Read a small static Slice parameter as a flat list."""
    from onnx import numpy_helper
    if name in init_map:
        tensor = init_map[name]
        if len(tensor.external_data) > 0:
            return None
        try:
            return numpy_helper.to_array(tensor).reshape(-1).tolist()
        except Exception:
            return None
    node = prod.get(name)
    if node is not None and node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                try:
                    return numpy_helper.to_array(attr.t).reshape(-1).tolist()
                except Exception:
                    return None
    return None


def _merge_slices(model):
    # #lizard forgives
    """Merge chained static Slice nodes (A -> B where B is A's sole consumer)."""
    import onnx
    int_max = 9223372036854775807
    big = 1 << 60
    merged = 0
    while True:
        init_map = {t.name: t for t in model.graph.initializer}
        prod = {}
        for node in model.graph.node:
            for out in node.output:
                prod[out] = node
        graph_outputs = {out.name for out in model.graph.output}
        use_count = {}
        for node in model.graph.node:
            for name in node.input:
                use_count[name] = use_count.get(name, 0) + 1
        for out in model.graph.output:
            use_count[out.name] = use_count.get(out.name, 0) + 1

        did = False
        nodes = list(model.graph.node)
        idx_of = {id(node): idx for idx, node in enumerate(nodes)}
        for first in nodes:
            if first.op_type != "Slice" or len(first.input) < 5:
                continue
            mid = first.output[0]
            if use_count.get(mid, 0) != 1 or mid in graph_outputs:
                continue
            second = None
            for cand in nodes:
                if mid in cand.input:
                    second = cand
                    break
            if second is None or second.op_type != "Slice" or second.input[0] != mid \
                    or len(second.input) < 5:
                continue
            pa = [_slice_param_vals(model, x, init_map, prod) for x in first.input[1:5]]
            pb = [_slice_param_vals(model, x, init_map, prod) for x in second.input[1:5]]
            if any(value is None for value in pa + pb):
                continue
            sa, ea, axa, sta = pa
            sb, eb, axb, stb = pb
            if len(axa) != len(sa) or len(axa) != len(ea) or len(axa) != len(sta):
                continue
            if len(axb) != len(sb) or len(axb) != len(eb) or len(axb) != len(stb):
                continue
            if any(value < 0 for value in sa + ea + sb + eb + axa + axb):
                continue
            map_a = {int(ax): (int(s), int(e), int(st))
                     for s, e, ax, st in zip(sa, ea, axa, sta)}
            map_b = {int(ax): (int(s), int(e), int(st))
                     for s, e, ax, st in zip(sb, eb, axb, stb)}
            out = {}
            ok = True
            for ax in set(map_a) | set(map_b):
                if ax in map_a and ax in map_b:
                    s1, e1, st1 = map_a[ax]
                    s2, e2, st2 = map_b[ax]
                    if st1 != 1 or st2 != 1:
                        ok = False
                        break
                    e1c = big if e1 >= int_max // 2 else e1
                    e2c = big if e2 >= int_max // 2 else e2
                    ns = s1 + s2
                    ne = min(e1c, s1 + e2c)
                    if ne >= big:
                        ne = int_max
                    out[ax] = (ns, ne, 1)
                elif ax in map_a:
                    out[ax] = map_a[ax]
                else:
                    out[ax] = map_b[ax]
            if not ok:
                continue
            axes = sorted(out)
            starts = [out[ax][0] for ax in axes]
            ends = [out[ax][1] for ax in axes]
            steps = [out[ax][2] for ax in axes]
            tag = f"__v7_merged_slice_{id(first)}_{merged}"
            names = []
            for suffix, vals in (("s", starts), ("e", ends), ("a", axes), ("t", steps)):
                name = f"{tag}_{suffix}"
                model.graph.initializer.append(
                    onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(vals)], vals))
                names.append(name)
            old_y = first.output[0]
            new_y = second.output[0]
            del first.input[1:]
            first.input.extend(names)
            del first.output[:]
            first.output.append(new_y)
            del model.graph.node[idx_of[id(second)]]
            vi_keep = [v for v in model.graph.value_info if v.name != old_y]
            del model.graph.value_info[:]
            model.graph.value_info.extend(vi_keep)
            merged += 1
            did = True
            break
        if not did:
            break
    return merged


def _fix_shapes(path, out_shape):
    # #lizard forgives
    """Propagate static shapes across Custom nodes, then restore them."""
    import onnx

    model = onnx.load(str(path))
    del model.graph.value_info[:]
    records = {}
    temp_inits = []
    new_nodes = []
    int_max = 9223372036854775807
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "Custom":
            new_nodes.append(node)
            continue
        orig = onnx.NodeProto()
        orig.CopyFrom(node)
        attrs = {attr.name: attr for attr in node.attribute}
        typ = attrs["type"].s if "type" in attrs else b""
        out_name = orig.output[0]
        if typ == b"FusedRmsNormSilu":
            node.op_type = "Identity"
            node.domain = ""
            del node.input[1:]
            del node.attribute[:]
            new_nodes.append(node)
            records[out_name] = orig
        elif typ == b"FusedDuplicateUpsample":
            oh = attrs["oh"].i if "oh" in attrs else 0
            ow = attrs["ow"].i if "ow" in attrs else 0
            lh = attrs["lh"].i if "lh" in attrs else 0
            lw = attrs["lw"].i if "lw" in attrs else 0
            mode = attrs["mode"].i if "mode" in attrs else 0
            if mode not in (0, 1, 2):
                raise ValueError(f"FusedDuplicateUpsample unsupported mode {mode} at node {idx}")
            if mode == 0:
                st = f"__v7_du_st_{idx}"
                en = f"__v7_du_en_{idx}"
                ax = f"__v7_du_ax_{idx}"
                sp = f"__v7_du_sp_{idx}"
                rep = f"__v7_dupup_rep_{idx}"
                temp_inits.extend([
                    (st, [oh, ow]),
                    (en, [oh + lh if lh > 0 else int_max,
                          ow + lw if lw > 0 else int_max]),
                    (ax, [2, 3]), (sp, [1, 1]),
                    (rep, [1, 1, 2, 2]),
                ])
                mid = f"__v7_du_mid_{idx}"
                sl_node = onnx.helper.make_node(
                    "Slice", [node.input[0], st, en, ax, sp], [mid],
                    name=f"__v7_sslice_{idx}")
                tile_node = onnx.helper.make_node(
                    "Tile", [mid, rep], [out_name],
                    name=f"__v7_tile_{idx}")
                new_nodes.extend([sl_node, tile_node])
            else:
                # mode 1/2 both fold channels first (keep odd channels for
                # sel; channel pairs become rows for half), which is the same
                # Slice axis=1 step=2 rewrite on the reference graph.
                tag = "sel" if mode == 1 else "half"
                s0 = f"__v7_{tag}_s_{idx}"
                e0 = f"__v7_{tag}_e_{idx}"
                ax0 = f"__v7_{tag}_a_{idx}"
                st0 = f"__v7_{tag}_t_{idx}"
                st = f"__v7_{tag}_st_{idx}"
                en = f"__v7_{tag}_en_{idx}"
                ax = f"__v7_{tag}_ax_{idx}"
                sp = f"__v7_{tag}_sp_{idx}"
                rep = f"__v7_{tag}_rep_{idx}"
                temp_inits.extend([
                    (s0, [0]), (e0, [int_max]), (ax0, [1]), (st0, [2]),
                    (st, [oh, ow]),
                    (en, [oh + lh if lh > 0 else int_max,
                          ow + lw if lw > 0 else int_max]),
                    (ax, [2, 3]), (sp, [1, 1]),
                    (rep, [1, 1, 2, 2]),
                ])
                mid1 = f"__v7_{tag}_mid1_{idx}"
                mid2 = f"__v7_{tag}_mid2_{idx}"
                sl1 = onnx.helper.make_node(
                    "Slice", [node.input[0], s0, e0, ax0, st0], [mid1],
                    name=f"__v7_cslice_{tag}_{idx}")
                sl2 = onnx.helper.make_node(
                    "Slice", [mid1, st, en, ax, sp], [mid2],
                    name=f"__v7_sslice_{tag}_{idx}")
                tile_node = onnx.helper.make_node(
                    "Tile", [mid2, rep], [out_name],
                    name=f"__v7_tile_{tag}_{idx}")
                new_nodes.extend([sl1, sl2, tile_node])
            records[out_name] = orig
        else:
            print(f"[vae-export] warning: unknown Custom type {typ!r}, treating as Identity")
            node.op_type = "Identity"
            node.domain = ""
            del node.input[1:]
            del node.attribute[:]
            new_nodes.append(node)
            records[out_name] = orig

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    for name, vals in temp_inits:
        model.graph.initializer.append(
            onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(vals)], vals))

    model = onnx.shape_inference.infer_shapes(
        model, check_type=False, strict_mode=False, data_prop=True)

    temp_names = {name for name, _ in temp_inits}
    init_keep = [tensor for tensor in model.graph.initializer if tensor.name not in temp_names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(init_keep)

    restored_nodes = []
    for node in model.graph.node:
        out_name = node.output[0] if len(node.output) > 0 else ""
        if node.name.startswith("__v7_tile_"):
            restored_nodes.append(records[out_name])
            continue
        if node.name.startswith("__v7_sslice_") or node.name.startswith("__v7_cslice_"):
            continue
        if out_name in records and node.op_type == "Identity" and not node.name.startswith("__v7_"):
            restored_nodes.append(records[out_name])
            continue
        restored_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(restored_nodes)

    live = set()
    for node in model.graph.node:
        live.update(node.output)
        live.update(node.input)
    for vi in list(model.graph.input) + list(model.graph.output):
        live.add(vi.name)
    vi_keep = [value for value in model.graph.value_info if value.name in live]
    del model.graph.value_info[:]
    model.graph.value_info.extend(vi_keep)

    n_merged = _merge_slices(model)

    if out_shape is not None:
        for output in model.graph.output:
            if output.name == "image":
                elem = output.type.tensor_type.elem_type
                output.CopyFrom(onnx.helper.make_tensor_value_info(
                    output.name, elem, out_shape))
    data_path = str(path) + ".data"
    if os.path.exists(data_path):
        os.remove(data_path)
    onnx.save_model(
        model, str(path), save_as_external_data=True,
        all_tensors_to_one_file=True, location=path.name + ".data",
        size_threshold=1024, convert_attribute=False,
    )
    print(f"[vae-export] restored {len(records)} custom nodes, "
          f"merged {n_merged} slice pairs", flush=True)


def export_rank(vae, rank, out_dir, fuse_max_c=288):
    """Export one quadrant ONNX graph and return its metadata dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    impl = Decoder4D(vae, fused=True, fuse_max_c=fuse_max_c)
    spec = plan_2d()[rank]
    with torch.inference_mode():
        wrapper = Combined2DWrapper(impl, spec)
        latents = torch.randn((1, 64, 1, 64, 64), dtype=torch.float32)
        path = out / f"vae_combined2d_r{rank}.onnx"
        start = time.perf_counter()
        shapes = _export(wrapper, (latents,), ["latents"], ["image"], path)
        print(f"[vae-export] rank{rank} exported {path.name} "
              f"in {time.perf_counter() - start:.1f}s", flush=True)
        start = time.perf_counter()
        _simplify_onnx(path, shapes)
        print(f"[vae-export] rank{rank} simplified {path.name} "
              f"in {time.perf_counter() - start:.1f}s", flush=True)
        start = time.perf_counter()
        _fix_shapes(path, [1, 4, 1, 512, 512])
        print(f"[vae-export] rank{rank} fixed shapes {path.name} "
              f"in {time.perf_counter() - start:.1f}s", flush=True)
        del wrapper, latents
    return {"file": path.name, "spec": spec, "shapes": shapes}


def export_vae(args, shape, meta):
    """Export the four 2x2-tiled quadrant graphs of the VAE decoder."""
    vae = build_vae(args.model_dir, torch.float32)
    height, width = shape.latent_height, shape.latent_width
    channels = int(vae.config.z_dim)
    out_dir = Path(args.output_dir)
    tiles = []
    for rank in range(4):
        print(f"[export] starting vae rank {rank}")
        tiles.append(export_rank(vae, rank, out_dir))
    meta["vae_combined2d"] = {
        "latent_shape": [1, channels, 1, height, width],
        "tile_shape": [1, 4, 1, 512, 512],
        "out_channels": int(vae.config.out_channels),
        "dtype": "float32",
        "tiles": tiles,
    }
    del vae
    _clear_cache()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _prompt_metadata(model_dir):
    """Compute the number of leading system tokens the transformer must drop."""
    processor_dir = Path(model_dir) / "processor"
    tokenizer = AutoTokenizer.from_pretrained(str(processor_dir))
    if getattr(tokenizer, "chat_template", None) is None:
        # transformers 5.x keeps the template in a side-car file.
        template_file = processor_dir / "chat_template.jinja"
        if template_file.is_file():
            tokenizer.chat_template = template_file.read_text(encoding="utf-8")
    system_message = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    system_tokens = tokenizer.apply_chat_template(system_message, tokenize=True, return_dict=False)
    if isinstance(system_tokens[0], list):
        drop_idx = len(system_tokens[0])
    else:
        drop_idx = len(system_tokens)
    return {"drop_idx": int(drop_idx), "template": PROMPT_TEMPLATE_T2I}


STRICT_GRAPH = False


def _apply_rotary_pos_emb(query, key, cos, sin):
    """HF-compatible RoPE on BNSD tensors (``cos``/``sin`` are [B, S, D])."""
    return apply_rotary_pos_emb(query, key, cos, sin)


class AllReduceSum(torch.autograd.Function):
    """AllReduce(sum) across the TP group; GE lowers it to HcomAllReduce."""

    @staticmethod
    def forward(ctx, x, tp_size):
        del ctx, tp_size
        return x

    @staticmethod
    def symbolic(graph, x, tp_size):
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
            rank_size_i=int(tp_size),
            fusion_i=0,
        )
        y.setType(x.type())
        return y


# The FP16 carrier has a 65504 ceiling; the MLP residual reaches O(1e4) and the
# two rank partials sum on top of it, so the payload is pre-scaled by 1/16 and
# unscaled afterwards (exact, powers of two).
_AR_SCALE = 1.0 / 16.0


def allreduce_sum(x, tp_size):
    """Sum ``x`` across the TP group in FP16 (no-op for tp_size == 1).

    Ascend 310P HcomAllReduce only carries FP16; a fp32 AllReduce silently falls
    back to an AICPU ReduceSum kernel that fails at run time.
    """
    if int(tp_size) <= 1:
        return x
    original = x.dtype
    scaled = x * _AR_SCALE
    y = scaled if scaled.dtype == torch.float16 else scaled.to(torch.float16)
    y = AllReduceSum.apply(y, int(tp_size))
    # Multiply by 1/scale instead of dividing: RealDiv is in the FP32 mix list,
    # which would promote the residual stream (and the whole graph output) to
    # float32 and make the MindIR output dtype disagree with GE.
    y = y.to(original) * (1.0 / _AR_SCALE)
    return y


def allreduce_sum_raw(x, tp_size):
    """FP16 AllReduce with no payload pre-scale (the producer scaled it)."""
    if int(tp_size) <= 1:
        return x.to(torch.float16)
    y = x if x.dtype == torch.float16 else x.to(torch.float16)
    return AllReduceSum.apply(y, int(tp_size))


def allreduce_sum_deferred_pre(x, tp_size, payload_scale):
    """Deferred AllReduce for a payload already multiplied by ``payload_scale``.

    Emits no graph Mul; returns ``(raw_sum, 1/payload_scale)`` so the consumer
    (FusedModulatedResidualLayerNormNz.x2_scale) folds the unscale into its own math.
    """
    inv = 1.0 / float(payload_scale)
    if int(tp_size) <= 1:
        return x.to(torch.float16), inv
    return allreduce_sum_raw(x, tp_size), inv


def shard_rows(weight, rank, split):
    """Row-chunk a 2-D weight (column-parallel layout)."""
    rows = weight.shape[0] // split
    return weight[rank * rows:(rank + 1) * rows].contiguous()


def shard_cols(weight, rank, split):
    """Column-chunk a 2-D weight (row-parallel layout)."""
    cols = weight.shape[1] // split
    return weight[:, rank * cols:(rank + 1) * cols].contiguous()


class TpTransformerBlock(nn.Module):
    """One single-stream DiT block with attention/MLP sharded across ranks."""

    def __init__(self, block, rank, world):
        """Wrap ``block`` and keep only this rank's slice of every weight."""
        super().__init__()
        split = world
        self.rank = rank
        self.world = world
        self.heads_total = block.attn.heads
        self.head_dim = block.attn.inner_dim // block.attn.heads
        self.heads = self.heads_total // split

        self.img_norm1 = block.img_norm1
        self.img_norm2 = block.img_norm2
        self.norm_q = block.attn.norm_q
        self.norm_k = block.attn.norm_k

        q = shard_rows(block.attn.to_q.weight.detach(), rank, split)
        k = shard_rows(block.attn.to_k.weight.detach(), rank, split)
        v = shard_rows(block.attn.to_v.weight.detach(), rank, split)
        # InnerBatchMatMul x2 is [K, N] fp16: transpose of the Linear weight.
        self.register_buffer("to_q_t16", q.t().contiguous().to(torch.float16))
        self.register_buffer("to_k_t16", k.t().contiguous().to(torch.float16))
        self.register_buffer("to_v_t16", v.t().contiguous().to(torch.float16))
        self.to_v = nn.Linear(block.attn.to_v.in_features, v.shape[0], bias=False, dtype=v.dtype)
        self.to_v.weight.data.copy_(v)

        out_w = shard_cols(block.attn.to_out[0].weight.detach(), rank, split)
        self.register_buffer("to_out_t16", out_w.t().contiguous().to(torch.float16))

        gate = shard_rows(block.img_mlp.gate_layer.weight.detach(), rank, split)
        proj = shard_rows(block.img_mlp.proj.weight.detach(), rank, split)
        gate_up_t = torch.cat([gate, proj], dim=0).t().contiguous().to(torch.float16)
        # 128-col interleaved [gate block | up block] supertiles so the
        # L0C/UB drain sees gate/up halves of the same N tile.
        k_dim, n2 = int(gate_up_t.shape[0]), int(gate_up_t.shape[1])
        half = n2 // 2
        nb = half // 128
        gb = gate_up_t[:, :half].reshape(k_dim, nb, 128)
        ub = gate_up_t[:, half:].reshape(k_dim, nb, 128)
        inter = torch.cat([gb, ub], dim=2).reshape(k_dim, n2).contiguous()
        self.register_buffer("gate_up_swiglu_t16", inter)

        down = shard_cols(block.img_mlp.out.weight.detach(), rank, split)
        self.register_buffer("mlp_out_t16", down.t().contiguous().to(torch.float16))


class TpTransformerWrapper(nn.Module):
    """TP=``world`` Qwen-Image-2.1 denoiser (one rank)."""

    def __init__(self, model, text_seq_len, num_image_tokens, rank=0, world=2):
        """Shard ``model`` for ``rank`` and bind the fixed sequence layout."""
        super().__init__()
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.text_seq_len = int(text_seq_len)
        self.num_image_tokens = int(num_image_tokens)
        self.heads_total = model.config.num_attention_heads
        self.head_dim = model.config.attention_head_dim
        self.heads = self.heads_total // self.world
        self.blocks = nn.ModuleList(
            TpTransformerBlock(block, self.rank, self.world) for block in model.transformer_blocks
        )

    def _modulation_rows(self, modulation):
        """Split the shared modulation into (image row, text row) per stage."""
        rows = [stage.chunk(2, dim=-1) for stage in modulation.chunk(2, dim=-1)]
        (scale1, gate1), (scale2, gate2) = rows
        return ((scale1[0:1], gate1[0:1]), (scale1[1:2], gate1[1:2]),
                (scale2[0:1], gate2[0:1]), (scale2[1:2], gate2[1:2]))

    def _masks(self, hidden, key_valid):
        """Boolean (True = masked out) text / image masks for one step."""
        text_len = self.text_seq_len
        valid = key_valid.to(torch.bool)
        allowed_text = torch.tril(
            torch.ones(text_len, text_len, dtype=torch.bool, device=hidden.device)
        )[None, None] & valid[:, None, None, :text_len]
        joint = self.text_seq_len + self.num_image_tokens
        image_mask = (~valid)[:, None, None, :].expand(1, 1, self.num_image_tokens, joint)
        return ~allowed_text, image_mask

    def _attention(self, block, hidden, cos, sin, masks, defer_unscale=False):
        """Block-causal attention on this rank's head slice (fused QK + PFA)."""
        text_len = self.text_seq_len
        seq = self.text_seq_len + self.num_image_tokens
        stride = self.heads * self.head_dim
        eps_q = float(block.norm_q.eps)
        eps_k = float(block.norm_k.eps)
        if eps_q != eps_k:
            raise RuntimeError("FusedQkProjNormRopeNdSplit takes one epsilon; "
                               "norm_q.eps != norm_k.eps")
        # FusedQkProjNormRopeNdSplit: Q/K GEMM (fp16 NZ inputs, fp32 accum)
        # + per-head RMSNorm + RoPE in one kernel that emits q_img / q_txt and
        # full k plus its leading text rows directly, so the attention PFA
        # branches consume them without full-sequence StridedSlice copies.
        query_img, query_txt, key, key_txt = _CannFusedQkProjNormRope.apply(
            hidden.to(torch.float16), block.to_q_t16, block.to_k_t16,
            block.norm_q.weight.detach().to(torch.float16),
            block.norm_k.weight.detach().to(torch.float16),
            cos, sin, self.heads, self.head_dim, text_len, eps_q)
        value = block.to_v(hidden.to(torch.float32)).reshape(
            1, seq, stride).to(torch.float16)
        text_mask, image_mask = masks
        pfa_scale = 1.0 / math.sqrt(self.head_dim)
        text_out = _inner_pfa(
            query_txt, key_txt, value[:, :text_len], text_mask,
            self.heads, self.heads, pfa_scale, layout="BSH",
            precise=_pfa_text_precise(text_len))
        image_out = _inner_pfa(
            query_img, key, value, image_mask,
            self.heads, self.heads, pfa_scale, layout="BSH")
        out = torch.cat([text_out, image_out], dim=1)
        return self._out_proj(block, out, defer_unscale)

    def _out_proj(self, block, out, defer_unscale=False):
        """Attention output projection through InnerBatchMatMul ND out."""
        proj = _CannInnerBatchMatMul.apply(out.to(torch.float16), block.to_out_t16)
        if defer_unscale:
            # Raw fp16 sum: ResLN receives x2_scale 1.0.
            return allreduce_sum_deferred_pre(proj, self.world, 1.0)
        return allreduce_sum(proj, self.world)

    def _mod_rows(self, mods):
        """Pack the [1, 1, H] modulation rows into the op's [2, H] fp16 table.

        Row 0 = image tokens, row 1 = text tokens (``split_row`` = text length).
        """
        (s1_img, g1_img), (s1_txt, g1_txt), (s2_img, g2_img), (s2_txt, g2_txt) = mods

        def _pair(row_img, row_txt):
            return torch.cat([row_img.reshape(-1), row_txt.reshape(-1)], dim=0).reshape(2, -1) \
                .to(torch.float16)

        return _pair(g1_img, g1_txt), _pair(g2_img, g2_txt), _pair(s1_img, s1_txt), _pair(s2_img, s2_txt)

    def _blocks_fused(self, hidden, tables, cos, sin, masks):
        """Whole stack through the fused residual+norm, SwiGLU and AllReduce ops."""
        text_len = self.text_seq_len
        image_len = self.num_image_tokens
        table_g1, table_g2, table_s1, table_s2 = tables
        eps1 = float(self.blocks[0].img_norm1.eps)
        eps2 = float(self.blocks[0].img_norm2.eps)

        def _rows(table):
            """[2, H] -> [1, S, H], picking row 1 for text tokens (text first)."""
            idx = torch.arange(text_len + image_len, device=table.device)
            return table[idx.lt(int(text_len)).long()][None]

        hidden16 = hidden.to(torch.float16)
        norm = _cann_layer_norm(
            hidden16, _const_like(hidden16, hidden16.shape[-1], 1.0),
            _const_like(hidden16, hidden16.shape[-1], 0.0), eps1) * (1.0 + _rows(table_s1))
        norm = norm.to(torch.float16)

        last = len(self.blocks) - 1

        def _resln(x1, x2, gate, scale, eps, x2_scale):
            """Fused residual + LayerNorm + modulation with NZ y output."""
            return _CannFusedModulatedResidualLayerNormNz.apply(
                x1, x2, gate, scale, float(eps), int(text_len), float(x2_scale))

        for k, block in enumerate(self.blocks):
            attn_raw, attn_scale = self._attention(
                block, norm, cos, sin, masks, defer_unscale=True)
            hidden16, norm = _resln(hidden16, attn_raw, table_g1, table_s2, eps2,
                                    attn_scale)
            sw = _CannInnerBatchMatMulSwiGLU.apply(
                norm.to(torch.float16), block.gate_up_swiglu_t16)
            mlp = _CannInnerBatchMatMul.apply(sw, block.mlp_out_t16)
            if k < last:
                x2_raw, x2_scale = allreduce_sum_deferred_pre(
                    mlp, self.world, _OPT_SW_SCALE)
                hidden16, norm = _resln(hidden16, x2_raw, table_g2, table_s1, eps1,
                                        x2_scale)
            else:
                # Last residual is an explicit graph add: undo the 1/16 payload.
                x2 = allreduce_sum_raw(mlp, self.world) * float(1.0 / _OPT_SW_SCALE)
                hidden16 = hidden16 + torch.tanh(
                    _rows(table_g2).to(torch.float16)) * x2.to(torch.float16)
                break
        return hidden16

    def forward(self, latents, text, key_valid, timestep, rope_cos, rope_sin):
        """Predict the flow-matching velocity (sharded)."""
        model = self.model
        image = model.img_in(latents)
        text_hidden = model.txt_in(text)
        hidden = torch.cat([text_hidden, image], dim=1)

        rows = torch.cat([timestep.to(image.dtype), timestep.new_zeros(1).to(image.dtype)],
                         dim=0)
        temb = model.time_text_embed(rows, image)
        modulation = model.modulation(temb)
        mods = self._modulation_rows(modulation)

        masks = self._masks(hidden, key_valid)
        # The fused qk-norm+rope op is fp16-only: cast the shared tables once
        # here instead of once per block.
        rope_cos = rope_cos.to(torch.float16)
        rope_sin = rope_sin.to(torch.float16)
        hidden = self._blocks_fused(hidden, self._mod_rows(mods), rope_cos, rope_sin, masks)

        scale = model.norm_out.linear(model.norm_out.silu(temb))
        scale = torch.cat(
            [
                scale[1:2].expand(1, self.text_seq_len, -1),
                scale[0:1].expand(1, self.num_image_tokens, -1),
            ],
            dim=1,
        )
        hidden = model.norm_out.norm(hidden) * (1.0 + scale)
        return model.proj_out(hidden)

class TpAttention(nn.Module):
    """Sharded Qwen3-VL attention: q/k/v column parallel, o_proj row parallel."""

    def __init__(self, attn, rank, world):
        """Keep this rank's head slice of the projections."""
        super().__init__()
        self.world = int(world)
        self.rank = int(rank)
        split = self.world
        heads_total = attn.q_proj.weight.shape[0] // attn.head_dim
        kv_total = attn.k_proj.weight.shape[0] // attn.head_dim
        self.heads = heads_total // split
        self.kv_heads = kv_total // split
        self.head_dim = attn.head_dim
        self.scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(attn.head_dim)))

        hidden = attn.q_proj.weight.shape[1]
        q = shard_rows(attn.q_proj.weight.detach(), rank, split)
        k = shard_rows(attn.k_proj.weight.detach(), rank, split)
        v = shard_rows(attn.v_proj.weight.detach(), rank, split)
        self.q_proj = nn.Linear(hidden, q.shape[0], bias=False, dtype=q.dtype)
        self.k_proj = nn.Linear(hidden, k.shape[0], bias=False, dtype=k.dtype)
        self.v_proj = nn.Linear(hidden, v.shape[0], bias=False, dtype=v.dtype)
        self.q_proj.weight.data.copy_(q)
        self.k_proj.weight.data.copy_(k)
        self.v_proj.weight.data.copy_(v)

        o = shard_cols(attn.o_proj.weight.detach(), rank, split)
        self.o_proj = nn.Linear(o.shape[1], o.shape[0], bias=False, dtype=o.dtype)
        self.o_proj.weight.data.copy_(o)

        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm


class TpMlp(nn.Module):
    """Sharded Qwen3-VL MLP: gate/up column parallel, down row parallel."""

    def __init__(self, mlp, rank, world):
        """Keep this rank's slice of every projection."""
        super().__init__()
        self.world = int(world)
        split = self.world
        hidden = mlp.gate_proj.weight.shape[1]
        gate = shard_rows(mlp.gate_proj.weight.detach(), rank, split)
        up = shard_rows(mlp.up_proj.weight.detach(), rank, split)
        self.gate_proj = nn.Linear(hidden, gate.shape[0], bias=False, dtype=gate.dtype)
        self.up_proj = nn.Linear(hidden, up.shape[0], bias=False, dtype=up.dtype)
        self.gate_proj.weight.data.copy_(gate)
        self.up_proj.weight.data.copy_(up)
        down = shard_cols(mlp.down_proj.weight.detach(), rank, split)
        self.down_proj = nn.Linear(down.shape[1], down.shape[0], bias=False, dtype=down.dtype)
        self.down_proj.weight.data.copy_(down)
        self.act = mlp.act_fn


class TpTextEncoderWrapper(nn.Module):
    """TP=``world`` Qwen3-VL language tower (one rank, pre-final-norm output)."""

    def __init__(self, language_model, rank=0, world=2):
        """Shard every layer of ``language_model`` for ``rank``."""
        super().__init__()
        self.model = language_model
        self.rank = int(rank)
        self.world = int(world)
        self.layers = nn.ModuleList()
        for layer in language_model.layers:
            holder = nn.Module()
            holder.input_layernorm = layer.input_layernorm
            holder.post_attention_layernorm = layer.post_attention_layernorm
            holder.self_attn = TpAttention(layer.self_attn, self.rank, self.world)
            holder.mlp = TpMlp(layer.mlp, self.rank, self.world)
            self.layers.append(holder)

    def forward(self, input_ids, attention_mask):
        """Encode left-padded ids; all-reduce the o_proj / down_proj outputs."""
        model = self.model
        hidden = model.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        dtype = hidden.dtype
        positions = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        position_embeddings = model.rotary_emb(
            hidden, positions[:, None, :].expand(3, positions.shape[0], seq_len)
        )
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden.device))
        allowed = causal[None, None] & attention_mask.to(torch.bool)[:, None, None, :]
        eye = torch.eye(seq_len, dtype=torch.bool, device=hidden.device)
        if not STRICT_GRAPH:
            empty_rows = ~_any_last(allowed)
            allowed = allowed | (empty_rows & eye)
        additive = torch.where(
            allowed,
            torch.zeros((), dtype=torch.float32, device=hidden.device),
            torch.full((), _NEG_MASK, dtype=torch.float32, device=hidden.device),
        ).to(dtype)

        for layer in self.layers:
            residual = hidden
            normed = layer.input_layernorm(hidden)
            attn = layer.self_attn
            batch, seq, _ = normed.shape
            q = attn.q_proj(normed).reshape(batch, seq, attn.heads, attn.head_dim)
            k = attn.k_proj(normed).reshape(batch, seq, attn.kv_heads, attn.head_dim)
            v = attn.v_proj(normed).reshape(batch, seq, attn.kv_heads, attn.head_dim)
            q = attn.q_norm(q).transpose(1, 2)
            k = attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            cos, sin = position_embeddings
            # HF's rotary_emb emits the full-width cos/sin; use its own
            # apply_rotary_pos_emb (rotate_half convention) rather than the DiT's
            # even/odd helper, which expects half-width tables.
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)
            if attn.kv_heads < attn.heads:
                repeats = attn.heads // attn.kv_heads
                k = k.repeat_interleave(repeats, dim=1)
                v = v.repeat_interleave(repeats, dim=1)
            scores = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling
            # ``additive`` is [1, 1, S, S]; it broadcasts over the head axis.
            scores = scores + additive
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(batch, seq, attn.heads * attn.head_dim)
            hidden = residual + allreduce_sum(attn.o_proj(out), self.world)

            residual = hidden
            normed = layer.post_attention_layernorm(hidden)
            mlp = layer.mlp
            out = mlp.down_proj(mlp.act(mlp.gate_proj(normed)) * mlp.up_proj(normed))
            hidden = residual + allreduce_sum(out, self.world)
        # Explicit float32 output: the FP32 mix-list promotes the norm RealDiv,
        # so the converter declares a float32 graph output while the fp16
        # carrier makes GE return float16 ("Output datatype error").  Pin it.
        return hidden.float()


FP32_OPS = {
    "black-list": {
        "to-add": [
            "RealDiv",
            "SquareSumV1",
            "Square",
            "Sqrt",
            "Rsqrt",
            "ReduceMean",
            "Pow",
        ]
    }
}

PARTS = {
    "text_encoder": "qwen_image_2_1_text_encoder",
    "transformer": "qwen_image_2_1_transformer",
    "vae": "vae_combined2d",
}


def _text_encoder_config(meta):
    """Build options for the Qwen3-VL language tower."""
    seq = meta["text_encoder"]["seq_len"]
    return (
        "[acl_build_options]\n"
        'input_format="ND"\n'
        f'input_shape="input_ids:1,{seq};attention_mask:1,{seq}"\n\n'
        "[acl_init_options]\n"
        "ge.exec.precision_mode=allow_mix_precision\n"
        "ge.exec.modify_mixlist=OP_FP32\n"
    )


def _transformer_config(meta):
    """Build options for the DiT denoiser."""
    info = meta["transformer"]
    text = info["text_seq_len"]
    tokens = info["num_image_tokens"]
    joint = info["joint_seq_len"]
    rope_dim = info["rope_dim"]
    shape = (
        f"latents:1,{tokens},{info['channels']};"
        f"text:1,{text},{info['context_dim']};"
        f"key_valid:1,{joint};timestep:1;"
        f"rope_cos:{joint},{rope_dim};rope_sin:{joint},{rope_dim}"
    )
    return (
        "[acl_build_options]\n"
        'input_format="ND"\n'
        f'input_shape="{shape}"\n\n'
        "[acl_init_options]\n"
        "ge.exec.precision_mode=allow_mix_precision\n"
        "ge.exec.modify_mixlist=OP_FP32\n"
    )


def _vae_config(meta):
    """Build options for the VAE combined-2D quadrant decoder graphs."""
    info = meta["vae_combined2d"]
    shape = ",".join(str(v) for v in info["latent_shape"])
    return (
        "[acl_build_options]\n"
        'input_format="ND"\n'
        f'input_shape="latents:{shape}"\n\n'
        "[acl_init_options]\n"
        "ge.exec.precision_mode=force_fp16\n"
    )


CONFIG_BUILDERS = {
    "text_encoder": _text_encoder_config,
    "transformer": _transformer_config,
    "vae": _vae_config,
}


def _write_configs(meta, config_dir, parts):
    """Materialise the ACL configs of the requested parts with absolute paths."""
    config_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = config_dir / "op_fp32.json"
    with open(fp32_path, "w", encoding="utf-8") as handle:
        json.dump(FP32_OPS, handle, indent=4)
        handle.write("\n")
    paths = {}
    for part in parts:
        builder = CONFIG_BUILDERS[part]
        path = config_dir / f"{part}.config"
        text = builder(meta).replace("OP_FP32", str(fp32_path.resolve()))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        paths[part] = path
    vae_runtime = config_dir / "vae_runtime.config"
    with open(vae_runtime, "w", encoding="utf-8") as handle:
        handle.write(
            "[ascend_context]\n\n"
            "[ge_session_options]\n"
            "ge.constLifecycle=session\n"
            "ge.exec.atomicCleanPolicy=1\n"
            "ge.event=notify\n"
            "ge.exec.staticMemoryPolicy=2\n"
            "ge.externalWeight=1\n"
            "ge.exec.precision_mode=force_fp16\n"
        )
    runtime_path = config_dir / "transformer_runtime.config"
    with open(runtime_path, "w", encoding="utf-8") as handle:
        handle.write(
            "[ascend_context]\n"
            "model_cache_mode=mem_opt\n"
            f"mixprecision_list_path={fp32_path.resolve()}\n\n"
            "[ge_session_options]\n"
            "ge.constLifecycle=session\n"
            "ge.exec.atomicCleanPolicy=1\n"
            "ge.event=notify\n"
            "ge.exec.staticMemoryPolicy=2\n"
            "ge.externalWeight=1\n"
        )
    return paths


def _resolve_onnx(onnx_dir, stem):
    """Find the ONNX file (the side-car ``.data`` keeps the weights)."""
    path = onnx_dir / f"{stem}.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"ONNX graph not found: {path}")
    return path


def _convert(part, onnx_path, output_path, config_path):
    """Convert one component and report the produced file size."""
    converter = mslite.Converter()
    converter.save_type = mslite.ModelType.MINDIR
    converter.optimize = "none"
    print(f"[convert] {part}: config={config_path.name}")
    start = time.perf_counter()
    converter.convert(
        mslite.FmkType.ONNX,
        str(onnx_path),
        str(output_path),
        config_file=str(config_path),
    )
    elapsed = time.perf_counter() - start
    produced = list(output_path.parent.glob(f"{output_path.name}*.mindir"))
    if not produced:
        raise RuntimeError(f"conversion of {part} produced no MindIR")
    total = sum(path.stat().st_size for path in produced)
    total += sum(
        file.stat().st_size
        for directory in output_path.parent.glob(f"{output_path.name}_variables")
        for file in directory.rglob("*")
        if file.is_file()
    )
    print(f"[convert] {part}: {total / 1e9:.2f} GB in {elapsed:.1f} s")


def convert_main(args):
    """Convert the exported ONNX graphs (``--output-dir``) into MindIR."""
    onnx_dir = Path(args.output_dir).resolve()
    output_dir = Path(args.mindir_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(args.config_dir).resolve() if args.config_dir else output_dir / "configs"
    # GE drops fusion_result.json into the working directory; keep the repo clean.
    os.chdir(output_dir)

    meta_path = onnx_dir / "export_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"export metadata not found: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    _copy_meta(meta_path, output_dir)

    parts = [part.strip() for part in args.parts.split(",") if part.strip()]
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown components: {', '.join(unknown)}")
    configs = _write_configs(meta, config_dir, parts)

    for part in parts:
        if part == "vae":
            for rank in range(4):
                stem = f"vae_combined2d_r{rank}"
                _convert("vae", _resolve_onnx(onnx_dir, stem),
                         output_dir / stem, configs["vae"])
            continue
        tp = int(meta.get(part, {}).get("tp", args.tp))
        # One graph per rank; the AllReduce nodes stitch them at run time.
        for rank in range(tp):
            stem = f"{PARTS[part]}_rank{rank}"
            _convert(part, _resolve_onnx(onnx_dir / f"rank{rank}", stem),
                     output_dir / stem, configs[part])
    print(f"[convert] done -> {output_dir}")
    print(f"[convert] runtime configs -> {config_dir}")


def _copy_meta(source, output_dir):
    """Keep export metadata next to the MindIR files for the inference script."""
    with open(source, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    with open(output_dir / "export_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


# ===========================================================================
# Command line
# ===========================================================================
def _parse_args():
    """Export / conversion options."""
    parser = argparse.ArgumentParser(
        description="Qwen-Image-2.1 ONNX export and MindIR conversion (TP=2/4, fused FP16 path)")
    parser.add_argument("--stage", default="all", choices=["export", "convert", "all"],
                        help="export ONNX, convert to MindIR, or both")
    parser.add_argument("--model-dir", required=True, help="local Qwen-Image-2.1 directory")
    parser.add_argument("--output-dir", default="./qwen_image_2_1_onnx",
                        help="ONNX output directory (stage export)")
    parser.add_argument("--mindir-dir", default="./qwen_image_2_1_mindir",
                        help="MindIR output directory (stage convert)")
    parser.add_argument("--parts", default="text_encoder,transformer,vae",
                        help="comma-separated subset: text_encoder,transformer,vae")
    parser.add_argument("--height", type=int, default=1024, help="fixed image height (1024)")
    parser.add_argument("--width", type=int, default=1024, help="fixed image width (1024)")
    parser.add_argument("--text-seq-len", type=int, default=32,
                        help="padding length of the DiT text prefix (32)")
    parser.add_argument("--text-encoder-seq-len", type=int, default=64,
                        help="padded sequence length of the text tower graph (64)")
    parser.add_argument("--tp", type=int, default=4, choices=[2, 4],
                        help="tensor-parallel world size (2 or 4)")
    parser.add_argument("--config-dir", default=None,
                        help="where to write the generated ACL configs "
                             "(default: <mindir-dir>/configs)")
    return parser.parse_args()


def main():
    """Run the requested stage(s)."""
    args = _parse_args()
    if args.height != 1024 or args.width != 1024:
        raise SystemExit("Qwen-Image-2.1 export supports only 1024x1024")
    if args.text_seq_len % 32 != 0 or args.text_encoder_seq_len % 32 != 0:
        raise SystemExit("--text-seq-len and --text-encoder-seq-len must be multiples of 32")
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown components: {', '.join(unknown)}")
    if args.stage in ("export", "all"):
        _apply_patches()
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        shape = ImageShape(args.height, args.width, args.text_seq_len)
        meta = {
            "tp": int(args.tp), "shape": shape.as_dict(),
            "text_encoder_seq_len": int(args.text_encoder_seq_len),
            "fused_ops": [
                "InnerPromptFlashAttention",
                "FusedModulatedResidualLayerNormNz",
                "FusedQkProjNormRopeNdSplit",
                "InnerBatchMatMul",
                "InnerBatchMatMulSwiGLU",
                "FusedRmsNormSilu",
                "FusedDuplicateUpsample",
            ],
            "diffusers": diffusers.__version__, "torch": torch.__version__,
        }
        meta.update(_prompt_metadata(args.model_dir))
        existing = output_dir / "export_meta.json"
        if existing.is_file():
            previous = json.loads(existing.read_text(encoding="utf-8"))
            previous.update(meta)
            meta = previous
        exporters = {"text_encoder": export_text_encoder,
                     "transformer": export_transformer, "vae": export_vae}
        print(f"[export] shape {shape.height}x{shape.width}, latent "
              f"{shape.latent_height}x{shape.latent_width}, image tokens "
              f"{shape.num_image_tokens}, DiT text tokens {shape.text_seq_len}, "
              f"text-encoder seq {args.text_encoder_seq_len}, tp {args.tp}")
        for part in parts:
            print(f"[export] starting {part}")
            exporters[part](args, shape, meta)
        with open(output_dir / "export_meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
            handle.write("\n")
        print(f"[export] metadata -> {output_dir / 'export_meta.json'}")
    if args.stage in ("convert", "all"):
        args.config_dir = args.config_dir or str(Path(args.mindir_dir) / "configs")
        convert_main(args)


if __name__ == "__main__":
    sys.exit(main())
