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
"""Qwen-Image-2.1 exporter: ONNX (1p or TP=2 sharded) and MindIR conversion.

Stage 1 (``--stage export``) writes fixed-shape standard-op ONNX for the three
components, optionally sharded across ``--tp`` ranks:

* ``qwen_image_2_1_text_encoder[_rankN].onnx`` Qwen3-VL-8B language tower
* ``qwen_image_2_1_transformer[_rankN].onnx``  7B single-stream DiT
* ``qwen_image_2_1_vae_decoder.onnx``          3D-causal VAE decoder (always 1p)

Stage 2 (``--stage convert``) turns them into MindIR with the MindSpore Lite
converter (``ascend_oriented`` for the small parts, plain MindIR for the 7B/8B
graphs so GE compiles them online).  ``--stage all`` runs both.

Attention head reshaping is emitted with static ints, never through the
``Shape -> Slice -> Concat -> Reshape`` chain GE mis-folds.

Optional switches for the fused path (all need the vendor in
``tools/custom_kernels/ascend_ops``; the 2p DiT example uses
``--pfa --pfa-precise 4 --fused-resln``):

* ``--pfa``: emit ``Custom(InnerPromptFlashAttention)`` nodes instead of the
  materialised attention chain (4.39 -> 2.93 s per step at the default
  ``--pfa-precise 1``; 10-step image PSNR 49.3 dB vs the decomposed graph).
* ``--pfa-precise``: ``1`` high performance (default), ``4`` approximate softmax
  (-16% per step, 41.9 dB over 10 steps).
* ``--fused-resln``: fuse the gated residual add + LayerNorm + modulation chain
  into ``Custom(FusedModulatedResidualLayerNorm)`` -- -264 ms per step, and the
  GE result matches the unfused graph bit for bit.

This file is self-contained (helpers, wrappers, TP sharding and conversion all
live here) so the example ships exactly one export script.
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
# InnerPromptFlashAttention precision mode (``inner_precise``): 0 = high
# precision (untested on this model), 1 = high performance (10-step image PSNR
# 49.3 dB) and the CLI default, 4 = approximate softmax (-16% per step vs 1,
# 41.9 dB over 10 steps) which the 2p DiT example uses (--pfa-precise 4).
_PFA_PRECISE = 1                  # default; CLI override --pfa-precise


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


def _apply_patches(pfa_precise=1, fused_resln=False, fused_qk_rope=False):
    """Install every decomposition patch before building a component."""
    global _PFA_PRECISE, _FUSED_RESLN, _FUSED_QK_ROPE
    _PFA_PRECISE = int(pfa_precise)
    _FUSED_RESLN = bool(fused_resln)
    _FUSED_QK_ROPE = bool(fused_qk_rope)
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
                scale_value, layout="BNSD"):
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
        del ctx, num_heads, num_key_value_heads, scale_value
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
                 scale_value, layout="BNSD"):
        """Emit the ONNX Custom node mapped onto CANN InnerPromptFlashAttention."""
        out = g.op(
            "Custom",
            query,
            key,
            value,
            atten_mask,
            type_s="InnerPromptFlashAttention",
            input_names_s=["query", "key", "value", "pse_shift", "atten_mask"],
            optional_input_names_s=["atten_mask", "pse_shift"],
            output_names_s=["attention_out"],
            output_num_i=1,
            input_index_i=[0, 1, 2, 4],
            num_heads_i=int(num_heads),
            num_key_value_heads_i=int(num_key_value_heads),
            scale_value_f=float(scale_value),
            input_layout_s=str(layout),
            # ``inner_precise``: 1 = high performance (CLI default, 10-step
            # 49.3 dB), 4 = approximate softmax (all-FP16 bmm1/softmax/max/sum,
            # -16% per step, 41.9 dB over 10 steps).  4 is the delivered setting
            # under the user's "approximation allowed" decision; 0 = high
            # precision (untested here).  Set via --pfa-precise.
            inner_precise_i=int(_PFA_PRECISE),
        )
        out.setType(query.type())
        return out


class _CannRmsNorm(torch.autograd.Function):
    """RMSNorm -> Custom(RmsNorm) (310P built-in, fp16/fp32).

    The registered op has two outputs (``y`` and the fp32 ``rstd``); the second
    one is unused downstream but must exist for the GE op signature.
    """

    @staticmethod
    def forward(ctx, values, gamma, epsilon):
        """Cheap reference used while tracing (graph comes from ``symbolic``)."""
        del ctx
        inv = torch.rsqrt(values.float().pow(2).mean(-1, keepdim=True) + float(epsilon))
        return (values.float() * inv).to(values.dtype) * gamma, inv.to(torch.float32)

    @staticmethod
    def symbolic(g, values, gamma, epsilon):
        """Emit the ONNX Custom node mapped onto the 310P RmsNorm kernel."""
        sizes = list(values.type().sizes())
        rank = int(values.type().dim())
        rstd_sizes = list(sizes)
        rstd_sizes[-1] = 1
        shape_attr = ",".join(
            [str(rank)] + [str(v) for v in sizes]
            + [str(rank)] + [str(v) for v in rstd_sizes]) + ","
        out, rstd = g.op(
            "Custom",
            values,
            gamma,
            type_s="RmsNorm",
            input_names_s=["x", "gamma"],
            output_names_s=["y", "rstd"],
            output_num_i=2,
            outputs_shape_s=shape_attr,
            epsilon_f=float(epsilon),
            outputs=2,
        )
        out.setType(values.type())
        rstd.setType(values.type().with_sizes(rstd_sizes))
        return out, rstd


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


def _permuted_output_shape(tensor, num_heads, head_dim):
    """``outputs_shape`` attr for the BSH -> BNSD fused qk-norm+rope output."""
    sizes = [int(v) for v in tensor.type().sizes()]
    shape = [sizes[0], int(num_heads), sizes[1], int(head_dim)]
    return ",".join([str(len(shape))] + [str(v) for v in shape]) + ","


# ---------------------------------------------------------------------------
# Fourth-round fused custom ops (310P, tools/custom_kernels/ascend_300iduo).
# Both are opt-in (``--fused-resln`` / ``--fused-qk-rope``) and only wired into
# the TP wrapper path; the plain exports stay byte-for-byte unchanged.
# ---------------------------------------------------------------------------
_FUSED_RESLN = False       # --fused-resln: FusedModulatedResidualLayerNorm
_FUSED_QK_ROPE = False     # --fused-qk-rope: FusedQKNormRopeInterleaved


class _CannFusedModResidualLN(torch.autograd.Function):
    """``FusedModulatedResidualLayerNorm``: gated residual add + LayerNorm + modulation.

    Replaces the chain ``r = x1 + tanh(gate_row)*x2``, ``y = LN(r)*(1+scale_row)``
    where the [2,H] modulation table holds row 0 = image, row 1 = text tokens.
    Both tensors are fp16 in the deployed graph (the op is fp16/NZ only).
    """

    @staticmethod
    def forward(ctx, x1, x2, gate, scale, epsilon, split_row):
        """Reference evaluation (the graph comes from ``symbolic``)."""
        del ctx
        seq = int(x1.shape[1])
        pick = torch.arange(seq, device=x1.device).lt(int(split_row)).long()
        g = gate.float()[pick][None]
        s = scale.float()[pick][None]
        r = x1.float() + torch.tanh(g) * x2.float()
        mean = r.mean(-1, keepdim=True)
        var = (r - mean).pow(2).mean(-1, keepdim=True)
        n = (r - mean) * torch.rsqrt(var + float(epsilon))
        y = n * (1.0 + s)
        return r.to(x1.dtype), y.to(x1.dtype)

    @staticmethod
    def symbolic(g, x1, x2, gate, scale, epsilon, split_row):
        """Emit the ONNX Custom node mapped onto the 310P fused kernel."""
        r, y = g.op(
            "Custom",
            x1,
            x2,
            gate,
            scale,
            type_s="FusedModulatedResidualLayerNorm",
            input_names_s=["x1", "x2", "gate", "scale"],
            output_names_s=["r", "y"],
            output_num_i=2,
            outputs=2,
            outputs_shape_s=_two_output_shapes(x1),
            epsilon_f=float(epsilon),
            split_row_i=int(split_row),
            x2_scale_f=1.0,
        )
        out_type = x1.type()
        r.setType(out_type)
        y.setType(out_type)
        return r, y


class _CannFusedQKNormRope(torch.autograd.Function):
    """``FusedQKNormRopeInterleaved``: per-head RMSNorm + interleaved RoPE + BSH->BNSD."""

    @staticmethod
    def forward(ctx, x, gamma, cos, sin, num_heads, head_dim, epsilon):
        """Reference evaluation (the graph comes from ``symbolic``)."""
        del ctx
        nh, d = int(num_heads), int(head_dim)
        xf = x.float().reshape(x.shape[0], x.shape[1], nh, d)
        rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(epsilon))
        u = xf * rms * gamma.float()
        even, odd = u[..., 0::2], u[..., 1::2]
        c = cos.float()[None, :, None, :]
        s = sin.float()[None, :, None, :]
        y = torch.stack([even * c - odd * s, even * s + odd * c], dim=-1).flatten(-2)
        return y.permute(0, 2, 1, 3).to(x.dtype)

    @staticmethod
    def symbolic(g, x, gamma, cos, sin, num_heads, head_dim, epsilon):
        """Emit the ONNX Custom node mapped onto the 310P fused kernel."""
        out = g.op(
            "Custom",
            x,
            gamma,
            cos,
            sin,
            type_s="FusedQKNormRopeInterleaved",
            input_names_s=["x", "gamma", "cos", "sin"],
            output_names_s=["y"],
            output_num_i=1,
            outputs_shape_s=_permuted_output_shape(x, num_heads, head_dim),
            head_dim_i=int(head_dim),
            epsilon_f=float(epsilon),
            interleaved_i=1,
        )
        sizes = list(x.type().sizes())
        # The op has a single fp16 dtype combo; callers hand it fp16 tensors, so
        # the output dtype follows the input (fp16 in the delivered graph).
        out.setType(x.type().with_dtype(x.type().dtype()).with_sizes(
            [sizes[0], int(num_heads), sizes[1], int(head_dim)]))
        return out


def _cann_layer_norm(values, gamma, beta, epsilon):
    """LayerNorm through the built-in Custom op."""
    return _CannLayerNorm.apply(values, gamma, beta, float(epsilon))[0]


def _cann_rms_norm(values, weight, epsilon, zero_center=False):
    """RMSNorm through the built-in Custom op (``zero_center`` adds 1 to gamma).

    ``weight`` may be ``None`` (elementwise_affine=False in the checkpoint); the
    zero-center variant then degenerates to a ones gamma.
    """
    if weight is None:
        gamma = torch.ones(int(values.shape[-1]), dtype=values.dtype)
    elif zero_center:
        gamma = (weight.detach().float() + 1.0).to(values.dtype)
    else:
        gamma = weight.detach().to(values.dtype)
    return _CannRmsNorm.apply(values, gamma, float(epsilon))[0]



def _inner_pfa(query, key, value, atten_mask, num_heads, num_key_value_heads, scale,
               layout="BNSD"):
    """Call the CANN InnerPromptFlashAttention fused operator."""
    return _CannInnerPromptFlashAttention.apply(
        query, key, value, atten_mask, int(num_heads), int(num_key_value_heads), float(scale),
        str(layout))


def _enable_text_encoder_pfa():
    """Route the Qwen3-VL text attention through CANN InnerPromptFlashAttention.

    The HF eager attention receives an additive float mask; InnerPFA takes a
    boolean mask where ``True`` means masked out, so the additive mask is
    thresholded inside the graph.
    """
    import transformers.models.qwen3_vl.modeling_qwen3_vl as qwen3vl

    def _pfa_attention_forward(module, query, key, value, attention_mask, scaling,
                               dropout=0.0, **kwargs):
        del module, dropout, kwargs
        if attention_mask is None:
            mask = torch.zeros((query.shape[0], 1, query.shape[2], key.shape[2]),
                               dtype=torch.bool, device=query.device)
        else:
            mask = attention_mask < -1.0
        out = _inner_pfa(query, key, value, mask, query.shape[1], key.shape[1], scaling)
        return out.transpose(1, 2).contiguous(), None

    qwen3vl.eager_attention_forward = _pfa_attention_forward


# ---------------------------------------------------------------------------
# Component wrappers
# ---------------------------------------------------------------------------
def _apply_rope(x, cos, sin):
    """Apply the complex RoPE tables to ``x`` of shape [B, S, H, D]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    real = x_even * cos - x_odd * sin
    imag = x_even * sin + x_odd * cos
    return torch.stack([real, imag], dim=-1).flatten(-2).to(x.dtype)


class TextEncoderWrapper(nn.Module):
    """Qwen3-VL language tower returning the last decoder layer's output.

    The DiT was trained on ``hidden_states[-1]`` of the text encoder, i.e. the
    output *before* the final RMSNorm, so the norm is skipped here.
    """

    def __init__(self, language_model, pfa=False):
        """Wrap the language tower of a ``Qwen3VLForConditionalGeneration``."""
        super().__init__()
        self.language_model = language_model
        self.language_model.config._attn_implementation = "eager"
        if pfa:
            _enable_text_encoder_pfa()

    def forward(self, input_ids, attention_mask):
        """Encode left-padded token ids and return ``[1, T, hidden]``."""
        model = self.language_model
        hidden = model.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        dtype = hidden.dtype

        positions = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        position_embeddings = model.rotary_emb(
            hidden, positions[:, None, :].expand(3, positions.shape[0], seq_len)
        )

        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden.device))
        allowed = causal[None, None] & attention_mask.to(torch.bool)[:, None, None, :]
        # Keep fully masked (padding) rows finite so the softmax never sees all -inf.
        eye = torch.eye(seq_len, dtype=torch.bool, device=hidden.device)
        empty_rows = ~_any_last(allowed)
        allowed = allowed | (empty_rows & eye)
        additive = torch.where(
            allowed,
            torch.zeros((), dtype=torch.float32, device=hidden.device),
            torch.full((), _NEG_MASK, dtype=torch.float32, device=hidden.device),
        ).to(dtype)

        for layer in model.layers:
            hidden = layer(
                hidden,
                attention_mask=additive,
                position_ids=positions,
                position_embeddings=position_embeddings,
            )
        return hidden


class TransformerWrapper(nn.Module):
    """Qwen-Image-2.1 denoiser specialised for text-to-image.

    The joint sequence is ``[padded text tokens, image latents]``.  Text tokens
    attend causally to the unmasked text prefix, image tokens attend to the
    whole sequence; both read different rows of the shared modulation tensor
    (text from ``t = 0``, image from the sampled timestep).
    """

    def __init__(self, model, text_seq_len, num_image_tokens, pfa=False):
        """Bind the model and the fixed sequence layout."""
        super().__init__()
        self.model = model
        self.text_seq_len = int(text_seq_len)
        self.num_image_tokens = int(num_image_tokens)
        self.pfa = bool(pfa)
        self.heads = model.config.num_attention_heads
        self.head_dim = model.config.attention_head_dim

    def _attention(self, attn, hidden, cos, sin, key_valid):
        """Block-causal attention over the joint ``[text..., image...]`` sequence."""
        text_len = self.text_seq_len
        head_dim = attn.inner_dim // attn.heads
        seq = self.text_seq_len + self.num_image_tokens
        query = attn.to_q(hidden).reshape(1, seq, attn.heads, head_dim)
        key = attn.to_k(hidden).reshape(1, seq, attn.heads, head_dim)
        value = attn.to_v(hidden).reshape(1, seq, attn.heads, head_dim)
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = _apply_rope(query, cos, sin).transpose(1, 2)
        key = _apply_rope(key, cos, sin).transpose(1, 2)
        value = value.transpose(1, 2)
        scale = 1.0 / math.sqrt(head_dim)

        if self.pfa:
            # InnerPromptFlashAttention: q/k/v stay BNSD, the mask is boolean and
            # the op is FP16-only, so cast at the boundary (graph stays FP32).
            allowed_text = torch.tril(
                torch.ones(text_len, text_len, dtype=torch.bool, device=hidden.device)
            )[None, None] & key_valid.to(torch.bool)[:, None, None, :text_len]
            query16 = query.to(torch.float16)
            key16 = key.to(torch.float16)
            value16 = value.to(torch.float16)
            text_out = _inner_pfa(query16[:, :, :text_len], key16[:, :, :text_len],
                                  value16[:, :, :text_len], ~allowed_text,
                                  attn.heads, attn.heads, scale).to(query.dtype)
            # Image queries attend to every valid key (no causality); the padding
            # columns of the text prefix are still masked out via key_valid, the
            # same mask the TP path builds in ``_masks``.
            image_mask = (~key_valid.to(torch.bool))[:, None, None, :].expand(
                1, 1, self.num_image_tokens, text_len + self.num_image_tokens)
            image_out = _inner_pfa(query16[:, :, text_len:], key16, value16, image_mask,
                                   attn.heads, attn.heads, scale).to(query.dtype)
            out = torch.cat([text_out, image_out], dim=2)
            out = out.transpose(1, 2).reshape(1, seq, attn.inner_dim)
            return attn.to_out[0](out)

        # Text queries: causal over the text prefix, padded keys removed.
        causal = torch.tril(torch.ones(text_len, text_len, dtype=torch.bool, device=hidden.device))
        allowed = causal[None, None] & key_valid.to(torch.bool)[:, None, None, :text_len]
        eye = torch.eye(text_len, dtype=torch.bool, device=hidden.device)
        empty_rows = ~_any_last(allowed)
        allowed = allowed | (empty_rows & eye)
        scores = torch.matmul(query[:, :, :text_len], key[:, :, :text_len].transpose(-1, -2)) * scale
        scores = scores + torch.where(
            allowed,
            torch.zeros((), dtype=scores.dtype, device=scores.device),
            torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device),
        )
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        text_out = torch.matmul(probs, value[:, :, :text_len])

        # Image queries: full attention over the joint sequence.
        scores = torch.matmul(query[:, :, text_len:], key.transpose(-1, -2)) * scale
        scores = scores + torch.where(
            key_valid.to(torch.bool)[:, None, None, :],
            torch.zeros((), dtype=scores.dtype, device=scores.device),
            torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device),
        )
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        image_out = torch.matmul(probs, value)

        out = torch.cat([text_out, image_out], dim=2)
        out = out.transpose(1, 2).reshape(1, seq, attn.inner_dim)
        return attn.to_out[0](out)

    def _block(self, block, hidden, mods, cos, sin, key_valid):
        """Run one single-stream block with per-section modulation."""
        mod1_img, mod1_txt, mod2_img, mod2_txt = mods
        text_len = self.text_seq_len
        image_len = self.num_image_tokens

        def _join(row_txt, row_img):
            return torch.cat([row_txt.expand(1, text_len, -1), row_img.expand(1, image_len, -1)], dim=1)

        scale1 = _join(mod1_txt[0], mod1_img[0])
        gate1 = _join(mod1_txt[1], mod1_img[1])
        normalized = _cann_layer_norm(
            hidden, _const_like(hidden, hidden.shape[-1], 1.0),
            _const_like(hidden, hidden.shape[-1], 0.0), block.img_norm1.eps) * (1.0 + scale1)
        hidden = hidden + torch.tanh(gate1) * self._attention(block.attn, normalized, cos, sin, key_valid)

        scale2 = _join(mod2_txt[0], mod2_img[0])
        gate2 = _join(mod2_txt[1], mod2_img[1])
        normalized = _cann_layer_norm(
            hidden, _const_like(hidden, hidden.shape[-1], 1.0),
            _const_like(hidden, hidden.shape[-1], 0.0), block.img_norm2.eps) * (1.0 + scale2)
        return hidden + torch.tanh(gate2) * block.img_mlp(normalized)

    def _modulation_rows(self, modulation):
        """Split the shared modulation into (image row, text row) per stage."""
        rows = [stage.chunk(2, dim=-1) for stage in modulation.chunk(2, dim=-1)]
        # Image tokens read row 0 (sampled timestep), text tokens row 1 (t = 0).
        (scale1, gate1), (scale2, gate2) = rows
        return ((scale1[0:1], gate1[0:1]), (scale1[1:2], gate1[1:2]),
                (scale2[0:1], gate2[0:1]), (scale2[1:2], gate2[1:2]))

    def forward(self, latents, text, key_valid, timestep, rope_cos, rope_sin):
        """Predict the flow-matching velocity for the image latents."""
        model = self.model
        image = model.img_in(latents)
        text_hidden = model.txt_in(text)
        hidden = torch.cat([text_hidden, image], dim=1)

        rows = torch.cat([timestep.to(image.dtype), timestep.new_zeros(1).to(image.dtype)],
                         dim=0)
        temb = model.time_text_embed(rows, image)
        modulation = model.modulation(temb)
        mods = self._modulation_rows(modulation)

        for block in model.transformer_blocks:
            hidden = self._block(block, hidden, mods, rope_cos, rope_sin, key_valid)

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


class VaeDecoderWrapper(nn.Module):
    """Expose only the decoded image of the Qwen-Image-2.1 VAE."""

    def __init__(self, vae):
        """Wrap the auto-encoder."""
        super().__init__()
        self.vae = vae

    def forward(self, latents):
        """Decode ``[1, z_dim, 1, h, w]`` into ``[1, out_channels, 1, H, W]``."""
        return self.vae.decode(latents, return_dict=False)[0]


# ---------------------------------------------------------------------------
# Model construction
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
    """Export the Qwen3-VL language tower at a fixed padded sequence length."""
    model = build_text_encoder(args.model_dir, _torch_dtype(args))
    if args.tp > 1:
        _export_text_encoder_tp(args, shape, meta, model, TpTextEncoderWrapper)
        return
    wrapper = TextEncoderWrapper(model.model.language_model, pfa=args.pfa)
    seq = shape.text_seq_len
    ids = torch.zeros((1, seq), dtype=torch.int64)
    ids[0, -8:] = torch.arange(1, 9)
    mask = torch.zeros((1, seq), dtype=torch.int64)
    mask[0, -8:] = 1
    path = Path(args.output_dir) / "qwen_image_2_1_text_encoder.onnx"
    shapes = _export(
        wrapper, (ids, mask), ["input_ids", "attention_mask"], ["hidden_states"], path,
    )
    meta["text_encoder"] = {"seq_len": seq, "hidden_size": int(model.config.text_config.hidden_size)}
    del wrapper, model
    _clear_cache()
    if not args.no_simplify:
        _simplify_onnx(path, shapes)
    _add_custom_output_shapes(path)


def _export_text_encoder_tp(args, shape, meta, model, tp_cls):
    """Export one ONNX per tensor-parallel rank for the text tower."""
    seq = shape.text_seq_len
    ids = torch.zeros((1, seq), dtype=torch.int64)
    ids[0, -8:] = torch.arange(1, 9)
    mask = torch.zeros((1, seq), dtype=torch.int64)
    mask[0, -8:] = 1
    global STRICT_GRAPH
    # Always skip the mask.any() empty-row fix: torch.any lowers to an AICPU
    # ReduceSum in a two-rank session.  Fully masked rows already stay finite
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
        if not args.no_simplify:
            _simplify_onnx(path, shapes)
        # The AllReduce Custom outputs have no inferred shape; record it (same
        # shape as the input) or the converter leaves downstream dims symbolic
        # and the MindIR output loses/reshuffles dimensions.
        _add_custom_output_shapes(path)
        _pin_output_shapes(path, {"hidden_states": [1, seq,
                                                    int(model.config.text_config.hidden_size)]})
    meta["text_encoder"] = {"seq_len": seq,
                            "hidden_size": int(model.config.text_config.hidden_size),
                            "tp": int(args.tp)}
    del model
    _clear_cache()
    STRICT_GRAPH = False


def export_transformer(args, shape, meta):
    """Export the denoiser at the configured latent grid."""
    model = build_transformer(args.model_dir, _torch_dtype(args))
    text_len = shape.text_seq_len
    latent_h, latent_w = shape.latent_height, shape.latent_width
    num_image_tokens = latent_h * latent_w
    if args.tp > 1:
        _export_transformer_tp(args, meta, model, text_len, latent_h, latent_w)
        return
    wrapper = TransformerWrapper(model, text_len, num_image_tokens, pfa=args.pfa)

    context_dim = int(model.config.context_in_dim)
    channels = int(model.config.in_channels)
    joint = text_len + num_image_tokens
    axes_dim = tuple(model.config.axes_dims_rope)

    weight_dtype = _torch_dtype(args)
    latents = torch.randn((1, num_image_tokens, channels), dtype=weight_dtype)
    text = torch.randn((1, text_len, context_dim), dtype=weight_dtype)
    key_valid = torch.ones((1, joint), dtype=torch.float32)
    timestep = torch.tensor([0.5], dtype=torch.float32)
    cos, sin = build_rope_cos_sin(
        text_len=text_len,
        latent_height=latent_h,
        latent_width=latent_w,
        text_seq_len=text_len,
        axes_dim=axes_dim,
    )
    path = Path(args.output_dir) / "qwen_image_2_1_transformer.onnx"
    shapes = _export(
        wrapper,
        (latents, text, key_valid, timestep, torch.from_numpy(cos), torch.from_numpy(sin)),
        ["latents", "text", "key_valid", "timestep", "rope_cos", "rope_sin"],
        ["noise_pred"], path,
    )
    meta["transformer"] = {
        "text_seq_len": text_len,
        "num_image_tokens": num_image_tokens,
        "latent_height": latent_h,
        "latent_width": latent_w,
        "channels": channels,
        "context_dim": context_dim,
        "joint_seq_len": joint,
        "rope_dim": sum(axes_dim) // 2,
        "axes_dim": list(axes_dim),
    }
    del wrapper, model
    _clear_cache()
    if not args.no_simplify:
        _simplify_onnx(path, shapes)
    _add_custom_output_shapes(path)


def _export_transformer_tp(args, meta, model, text_len, latent_h, latent_w):
    """Export one ONNX per tensor-parallel rank for the DiT."""
    global STRICT_GRAPH
    # Always skip the mask.any() empty-row fix: torch.any lowers to an AICPU
    # ReduceSum in a two-rank session.  Fully masked rows already stay finite
    # (softmax over a constant -NEG_MASK is uniform), and the fix only affects
    # padding rows that the pipeline discards.
    STRICT_GRAPH = True
    num_image_tokens = latent_h * latent_w
    context_dim = int(model.config.context_in_dim)
    channels = int(model.config.in_channels)
    joint = text_len + num_image_tokens
    axes_dim = tuple(model.config.axes_dims_rope)
    weight_dtype = _torch_dtype(args)
    latents = torch.randn((1, num_image_tokens, channels), dtype=weight_dtype)
    text = torch.randn((1, text_len, context_dim), dtype=weight_dtype)
    key_valid = torch.ones((1, joint), dtype=torch.float32)
    timestep = torch.tensor([0.5], dtype=torch.float32)
    cos, sin = build_rope_cos_sin(text_len, latent_h, latent_w, text_len, axes_dim=axes_dim)
    for rank in range(args.tp):
        wrapper = TpTransformerWrapper(model, text_len, num_image_tokens, rank=rank,
                                       world=args.tp, pfa=args.pfa)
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
        if not args.no_simplify:
            _simplify_onnx(path, shapes)
        # Record the AllReduce output shape (see _export_text_encoder_tp).
        _add_custom_output_shapes(path)
        _pin_output_shapes(path, {"noise_pred": [1, joint, channels]})
    meta["transformer"] = {
        "text_seq_len": text_len, "num_image_tokens": num_image_tokens,
        "latent_height": latent_h, "latent_width": latent_w,
        "channels": channels, "context_dim": context_dim,
        "joint_seq_len": joint, "rope_dim": sum(axes_dim) // 2,
        "axes_dim": list(axes_dim), "tp": int(args.tp),
    }
    del model
    _clear_cache()
    STRICT_GRAPH = False


def export_vae(args, shape, meta):
    """Export the decoder for a single latent frame."""
    vae = build_vae(args.model_dir, _torch_dtype(args))
    wrapper = VaeDecoderWrapper(vae)
    height, width = shape.latent_height, shape.latent_width
    channels = int(vae.config.z_dim)
    latents = torch.randn((1, channels, 1, height, width), dtype=_torch_dtype(args))
    path = Path(args.output_dir) / "qwen_image_2_1_vae_decoder.onnx"
    shapes = _export(wrapper, (latents,), ["latents"], ["image"], path)
    meta["vae_decoder"] = {
        "latent_height": height,
        "latent_width": width,
        "z_dim": channels,
        "out_channels": int(vae.config.out_channels),
    }
    del wrapper, vae
    _clear_cache()
    if not args.no_simplify:
        _simplify_onnx(path, shapes)
    _add_custom_output_shapes(path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _torch_dtype(args):
    """Map the CLI dtype name to a torch dtype."""
    return {"float32": torch.float32, "float16": torch.float16}[args.dtype]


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
        self.to_q = nn.Linear(block.attn.to_q.in_features, q.shape[0], bias=False, dtype=q.dtype)
        self.to_k = nn.Linear(block.attn.to_k.in_features, k.shape[0], bias=False, dtype=k.dtype)
        self.to_v = nn.Linear(block.attn.to_v.in_features, v.shape[0], bias=False, dtype=v.dtype)
        self.to_q.weight.data.copy_(q)
        self.to_k.weight.data.copy_(k)
        self.to_v.weight.data.copy_(v)

        out_w = shard_cols(block.attn.to_out[0].weight.detach(), rank, split)
        self.to_out = nn.Linear(out_w.shape[1], out_w.shape[0], bias=False, dtype=out_w.dtype)
        self.to_out.weight.data.copy_(out_w)

        gate = shard_rows(block.img_mlp.gate_layer.weight.detach(), rank, split)
        proj = shard_rows(block.img_mlp.proj.weight.detach(), rank, split)
        self.gate_layer = nn.Linear(gate.shape[1], gate.shape[0], bias=False, dtype=gate.dtype)
        self.proj = nn.Linear(proj.shape[1], proj.shape[0], bias=False, dtype=proj.dtype)
        self.gate_layer.weight.data.copy_(gate)
        self.proj.weight.data.copy_(proj)

        down = shard_cols(block.img_mlp.out.weight.detach(), rank, split)
        self.mlp_out = nn.Linear(down.shape[1], down.shape[0], bias=False, dtype=down.dtype)
        self.mlp_out.weight.data.copy_(down)

        self.act = block.img_mlp.activation_fn


class TpTransformerWrapper(nn.Module):
    """TP=``world`` Qwen-Image-2.1 denoiser (one rank)."""

    def __init__(self, model, text_seq_len, num_image_tokens, rank=0, world=2, pfa=False):
        """Shard ``model`` for ``rank`` and bind the fixed sequence layout."""
        super().__init__()
        self.pfa = bool(pfa)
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
        """Build the boolean (=masked out) text / image masks once per step."""
        text_len = self.text_seq_len
        valid = key_valid.to(torch.bool)
        allowed_text = torch.tril(
            torch.ones(text_len, text_len, dtype=torch.bool, device=hidden.device)
        )[None, None] & valid[:, None, None, :text_len]
        joint = self.text_seq_len + self.num_image_tokens
        image_mask = (~valid)[:, None, None, :].expand(1, 1, self.num_image_tokens, joint)
        return ~allowed_text, image_mask

    def _attention(self, block, hidden, cos, sin, masks):
        """Block-causal attention on this rank's head slice."""
        text_len = self.text_seq_len
        # Static ints on purpose: ``unflatten(-1, ...)`` would export a
        # Shape -> Slice -> Concat -> Reshape chain that GE mis-folds inside a
        # two-rank session ("Infer shape failed ... 4608 vs 9437184").
        seq = self.text_seq_len + self.num_image_tokens
        stride = self.heads * self.head_dim
        if _FUSED_QK_ROPE:
            # FusedQKNormRopeInterleaved: rms_norm -> interleaved rope -> BNSD, fp16.
            # It emits [1, heads, seq, head_dim] directly, so the reshape/transpose
            # and the fp16 boundary cast of the decomposed chain disappear.
            # The op is fp16-only (single dtype combo), so hand it fp16 tensors:
            # at run time the GEMM output / rope tables are already fp16, so
            # these casts fold away.
            cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
            query16 = _CannFusedQKNormRope.apply(
                block.to_q(hidden).to(torch.float16), block.norm_q.weight, cos16, sin16,
                self.heads, self.head_dim, block.norm_q.eps)
            key16 = _CannFusedQKNormRope.apply(
                block.to_k(hidden).to(torch.float16), block.norm_k.weight, cos16, sin16,
                self.heads, self.head_dim, block.norm_k.eps)
            value16 = block.to_v(hidden).reshape(1, seq, self.heads, self.head_dim)
            value16 = value16.transpose(1, 2).to(torch.float16)
            if self.pfa:
                text_mask, image_mask = masks
                scale = 1.0 / math.sqrt(self.head_dim)
                text_out = _inner_pfa(query16[:, :, :text_len], key16[:, :, :text_len],
                                      value16[:, :, :text_len], text_mask,
                                      self.heads, self.heads, scale).to(torch.float32)
                image_out = _inner_pfa(query16[:, :, text_len:], key16, value16, image_mask,
                                       self.heads, self.heads, scale).to(torch.float32)
                out = torch.cat([text_out, image_out], dim=2)
                out = out.transpose(1, 2).reshape(1, seq, stride)
                return allreduce_sum(block.to_out(out), self.world)
        query = block.to_q(hidden).reshape(1, seq, self.heads, self.head_dim)
        key = block.to_k(hidden).reshape(1, seq, self.heads, self.head_dim)
        value = block.to_v(hidden).reshape(1, seq, self.heads, self.head_dim)
        query = _cann_rms_norm(query, block.norm_q.weight, block.norm_q.eps)
        key = _cann_rms_norm(key, block.norm_k.weight, block.norm_k.eps)
        query = _apply_rope(query, cos, sin).transpose(1, 2)
        key = _apply_rope(key, cos, sin).transpose(1, 2)
        value = value.transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)

        if self.pfa:
            # InnerPromptFlashAttention is FP16-only; the graph itself stays FP32
            # (mix precision) so cast at the boundary and back.  BSH was tried
            # (PERF doc P6) and rolled back: no measurable gain.
            text_mask, image_mask = masks
            query16, key16, value16 = query.to(torch.float16), key.to(torch.float16), value.to(torch.float16)
            text_out = _inner_pfa(query16[:, :, :text_len], key16[:, :, :text_len],
                                  value16[:, :, :text_len], text_mask,
                                  self.heads, self.heads, scale).to(query.dtype)
            image_out = _inner_pfa(query16[:, :, text_len:], key16, value16, image_mask,
                                   self.heads, self.heads, scale).to(query.dtype)
            out = torch.cat([text_out, image_out], dim=2)
            out = out.transpose(1, 2).reshape(1, seq, stride)
            return allreduce_sum(block.to_out(out), self.world)

        key_valid = masks
        causal = torch.tril(torch.ones(text_len, text_len, dtype=torch.bool, device=hidden.device))
        allowed = causal[None, None] & key_valid.to(torch.bool)[:, None, None, :text_len]
        eye = torch.eye(text_len, dtype=torch.bool, device=hidden.device)
        if not STRICT_GRAPH:
            empty_rows = ~_any_last(allowed)
            allowed = allowed | (empty_rows & eye)
        scores = torch.matmul(query[:, :, :text_len], key[:, :, :text_len].transpose(-1, -2)) * scale
        scores = scores + torch.where(
            allowed,
            torch.zeros((), dtype=scores.dtype, device=scores.device),
            torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device),
        )
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        text_out = torch.matmul(probs, value[:, :, :text_len])

        scores = torch.matmul(query[:, :, text_len:], key.transpose(-1, -2)) * scale
        scores = scores + torch.where(
            key_valid.to(torch.bool)[:, None, None, :],
            torch.zeros((), dtype=scores.dtype, device=scores.device),
            torch.full((), _NEG_MASK, dtype=scores.dtype, device=scores.device),
        )
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        image_out = torch.matmul(probs, value)

        out = torch.cat([text_out, image_out], dim=2)
        out = out.transpose(1, 2).reshape(1, seq, stride)
        return allreduce_sum(block.to_out(out), self.world)

    def _mod_rows(self, mods):
        """Pack the [1, 1, H] modulation rows into the op's [2, H] fp16 table.

        Row 0 = image tokens, row 1 = text tokens (``split_row`` = text length).
        """
        (s1_img, g1_img), (s1_txt, g1_txt), (s2_img, g2_img), (s2_txt, g2_txt) = mods

        def _pair(row_img, row_txt):
            return torch.cat([row_img.reshape(-1), row_txt.reshape(-1)], dim=0).reshape(2, -1) \
                .to(torch.float16)

        return _pair(g1_img, g1_txt), _pair(g2_img, g2_txt), _pair(s1_img, s1_txt), _pair(s2_img, s2_txt)

    def _block(self, block, hidden, mods, cos, sin, masks):
        """Run one sharded block."""
        mod1_img, mod1_txt, mod2_img, mod2_txt = mods
        text_len = self.text_seq_len
        image_len = self.num_image_tokens

        def _join(row_txt, row_img):
            return torch.cat([row_txt.expand(1, text_len, -1), row_img.expand(1, image_len, -1)], dim=1)

        scale1 = _join(mod1_txt[0], mod1_img[0])
        gate1 = _join(mod1_txt[1], mod1_img[1])
        normalized = _cann_layer_norm(
            hidden, _const_like(hidden, hidden.shape[-1], 1.0),
            _const_like(hidden, hidden.shape[-1], 0.0), block.img_norm1.eps) * (1.0 + scale1)
        attn = self._attention(block, normalized, cos, sin, masks)

        # Unfused chain.  --fused-resln never reaches this method: ``forward``
        # dispatches the whole stack to ``_blocks_fused`` instead.
        hidden = hidden + torch.tanh(gate1) * attn
        scale2 = _join(mod2_txt[0], mod2_img[0])
        normalized = _cann_layer_norm(
            hidden, _const_like(hidden, hidden.shape[-1], 1.0),
            _const_like(hidden, hidden.shape[-1], 0.0), block.img_norm2.eps) * (1.0 + scale2)

        gate2 = _join(mod2_txt[1], mod2_img[1])
        gate, up = block.gate_layer(normalized), block.proj(normalized)
        mlp = block.mlp_out(block.act(gate) * up)
        return hidden + torch.tanh(gate2) * allreduce_sum(mlp, self.world)

    def _blocks_fused(self, hidden, tables, cos, sin, masks):
        """Whole stack through 63 ``FusedModulatedResidualLayerNorm`` calls.

        Only block 0's first norm (no residual add yet) and the last block's MLP
        residual stay as explicit graph ops, so every other ``add + LayerNorm +
        modulation`` chain becomes one kernel (32 attention-side + 31 MLP-side).
        """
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
        for k, block in enumerate(self.blocks):
            attn = self._attention(block, norm.to(torch.float32), cos, sin, masks)
            r, norm = _CannFusedModResidualLN.apply(
                hidden16, attn.to(torch.float16), table_g1, table_s2, eps2, int(text_len))
            hidden16 = r
            norm32 = norm.to(torch.float32)
            gate, up = block.gate_layer(norm32), block.proj(norm32)
            mlp = block.mlp_out(block.act(gate) * up)
            x2 = allreduce_sum(mlp, self.world)
            if k < last:
                hidden16, norm = _CannFusedModResidualLN.apply(
                    hidden16, x2.to(torch.float16), table_g2, table_s1, eps1, int(text_len))
            else:
                hidden16 = hidden16 + torch.tanh(_rows(table_g2).to(torch.float16)) * x2.to(torch.float16)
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

        masks = self._masks(hidden, key_valid) if self.pfa else key_valid
        # The [2, H] modulation tables are timestep-only, so build them once and
        # share them across all blocks (the fused op picks the row per token).
        if _FUSED_RESLN:
            hidden = self._blocks_fused(hidden, self._mod_rows(mods), rope_cos, rope_sin, masks)
        else:
            for block in self.blocks:
                hidden = self._block(block, hidden, mods, rope_cos, rope_sin, masks)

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
    "vae": "qwen_image_2_1_vae_decoder",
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
    """Build options for the VAE decoder."""
    info = meta["vae_decoder"]
    return (
        "[acl_build_options]\n"
        'input_format="ND"\n'
        f'input_shape="latents:1,{info["z_dim"]},1,{info["latent_height"]},{info["latent_width"]}"\n\n'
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


def _convert(part, onnx_path, output_path, config_path, optimize):
    """Convert one component and report the produced file size."""
    converter = mslite.Converter()
    converter.save_type = mslite.ModelType.MINDIR
    converter.optimize = optimize
    print(f"[convert] {part}: optimize={optimize}, config={config_path.name}")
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
        if args.tp > 1 and part != "vae":
            # One graph per rank; the AllReduce nodes stitch them at run time.
            for rank in range(args.tp):
                stem = f"{PARTS[part]}_rank{rank}"
                _convert(part, _resolve_onnx(onnx_dir / f"rank{rank}", stem),
                         output_dir / stem, configs[part], args.optimize)
            continue
        _convert(
            part,
            _resolve_onnx(onnx_dir, PARTS[part]),
            output_dir / PARTS[part],
            configs[part],
            args.optimize,
        )
    print(f"[convert] done -> {output_dir}")
    if args.optimize == "none":
        # Plain MindIR: the inference script lets GE compile the graphs online.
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
        description="Qwen-Image-2.1 ONNX export and MindIR conversion")
    parser.add_argument("--stage", default="all", choices=["export", "convert", "all"],
                        help="export ONNX, convert to MindIR, or both")
    parser.add_argument("--model-dir", required=True, help="local Qwen-Image-2.1 directory")
    parser.add_argument("--output-dir", default="./qwen_image_2_1_onnx",
                        help="ONNX output directory (stage export)")
    parser.add_argument("--mindir-dir", default="./qwen_image_2_1_mindir",
                        help="MindIR output directory (stage convert)")
    parser.add_argument("--parts", default="text_encoder,transformer,vae",
                        help="comma-separated subset: text_encoder,transformer,vae")
    parser.add_argument("--height", type=int, default=1024, help="fixed image height")
    parser.add_argument("--width", type=int, default=1024, help="fixed image width")
    parser.add_argument("--text-seq-len", type=int, default=512, help="fixed padded text length")
    parser.add_argument("--tp", type=int, default=1,
                        help="tensor-parallel world size; >1 writes one graph per rank "
                             "(_rank0/_rank1) with AllReduce between them")
    parser.add_argument("--pfa", action="store_true",
                        help="emit CANN InnerPromptFlashAttention custom nodes instead of "
                             "materialised attention chains; validated on the 2p DiT "
                             "(4.39->2.93 s/step), needs the custom-op vendor installed")
    parser.add_argument("--fused-resln", action="store_true",
                        help="TP DiT: fuse gated residual add + LayerNorm + modulation "
                             "into Custom(FusedModulatedResidualLayerNorm); needs the "
                             "custom-op vendor (see README section 5)")
    parser.add_argument("--fused-qk-rope", action="store_true",
                        help="TP DiT: fuse q/k per-head RMSNorm + interleaved RoPE + "
                             "BSH->BNSD into Custom(FusedQKNormRopeInterleaved); "
                             "accuracy-neutral but +30~55 ms/step in-graph, not "
                             "recommended")
    parser.add_argument("--pfa-precise", type=int, default=1, choices=[0, 1, 4],
                        help="InnerPromptFlashAttention inner_precise: 1 = high "
                             "performance (CLI default, 10-step 49.3 dB); 4 = "
                             "approximate softmax (-16%/step, 41.9 dB over 10 steps; "
                             "the delivered 2p DiT uses 4 together with --fused-resln)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"],
                        help="weight dtype of the exported graph")
    parser.add_argument("--optimize", default="ascend_oriented",
                        choices=["ascend_oriented", "none"],
                        help="conversion mode (stage convert); large graphs need 'none'")
    parser.add_argument("--config-dir", default=None,
                        help="where to write the generated ACL configs "
                             "(default: <mindir-dir>/configs)")
    parser.add_argument("--no-simplify", action="store_true",
                        help="skip the onnxsim constant-folding pass")
    return parser.parse_args()


def main():
    """Run the requested stage(s)."""
    args = _parse_args()
    if args.fused_resln or args.fused_qk_rope:
        # Both flags are only wired into the TP wrapper; a 1p export would
        # silently ignore them.
        if args.tp <= 1:
            raise SystemExit("--fused-resln / --fused-qk-rope need --tp 2")
        if "transformer" not in [p.strip() for p in args.parts.split(",")]:
            raise SystemExit("--fused-resln / --fused-qk-rope only apply to the transformer")
        if args.fused_qk_rope and not args.pfa:
            raise SystemExit("--fused-qk-rope is wired into the PFA attention path; add --pfa")
    if args.stage in ("export", "all"):
        _apply_patches(pfa_precise=args.pfa_precise, fused_resln=args.fused_resln,
                       fused_qk_rope=args.fused_qk_rope)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        shape = ImageShape(args.height, args.width, args.text_seq_len)
        meta = {
            "pfa": bool(args.pfa), "pfa_precise": int(args.pfa_precise) if args.pfa else None,
            "tp": int(args.tp), "shape": shape.as_dict(),
            "diffusers": diffusers.__version__, "torch": torch.__version__,
            "dtype": args.dtype,
        }
        meta.update(_prompt_metadata(args.model_dir))
        existing = output_dir / "export_meta.json"
        if existing.is_file():
            previous = json.loads(existing.read_text(encoding="utf-8"))
            previous.update(meta)
            meta = previous
        exporters = {"text_encoder": export_text_encoder, "transformer": export_transformer,
                     "vae": export_vae}
        parts = [p.strip() for p in args.parts.split(",") if p.strip()]
        unknown = sorted(set(parts) - set(exporters))
        if unknown:
            raise ValueError(f"unknown components: {', '.join(unknown)}")
        print(f"[export] shape {shape.height}x{shape.width}, latent "
              f"{shape.latent_height}x{shape.latent_width}, image tokens "
              f"{shape.num_image_tokens}, text tokens {shape.text_seq_len}, tp {args.tp}")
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
