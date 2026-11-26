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
"""Qwen3-VL-Embedding-2B exporter for the mslite-llm NNRT (Kirin NPU) runtime.

Dual-graph export of the multimodal embedding model (task contract, not
generation):

* **text graph** — the ``language_model`` decoder under the *embedding* NNRT
  contract: inputs ``[valid_seq_len, lmhead_idx, rope_cos, rope_sin,
  inputs_embeds, attention_mask, deepstack_embeds_0..{K-1}]`` + interleaved
  ``past_key_i``/``past_val_i``; outputs ``[embedding, out_key_i,
  out_val_i]``.  ``embedding`` is the pooled hidden row picked by
  ``lmhead_idx`` (last-token pooling; L2 normalization stays host-side).
  ``rope_cos``/``rope_sin`` keep the ``[1, chunk, head_dim]`` shape but carry
  per-token MRoPE slices (the host computes them from the 4D position ids;
  the ``rope_cos.bin``/``rope_sin.bin`` assets store the text-only canonical
  tables).
* **vision graph** — the ``visual`` tower for one fixed image size
  (``--vision-image-size`` → ``grid_thw = [[1, H/P, W/P]]``): input
  ``pixel_values`` ``[h*w, C*tp*P*P]`` fp16, outputs ``image_embeds``
  ``[h*w/merge^2, hidden]`` and ``deepstack_embeds`` ``[K, h*w/merge^2,
  hidden]``.  The host scatters ``image_embeds`` into ``inputs_embeds`` and
  zero-fills ``deepstack_embeds_{k}`` at non-image rows.

There is no in-graph ``lm_head``: quantization runs with
``require_lm_head=False`` (no tied-weight ``embedding_weight`` input; the
CPU-side embedding table still quantizes into its ``.bin`` asset).

HF loading uses only public transformers API (``Qwen3VLForConditionalGeneration``,
fp16, eager).  GGUF inputs cannot go through ``gguf_file=`` (transformers has
no ``qwen3_vl`` GGUF support): the entry point builds a metadata-driven
random-weight skeleton (see ``qwen3_vl_embedding_gguf_loader``) and passes it
in via ``load(skeleton_model=...)``; real weights are injected into the traced
graphs afterwards.
"""

import json
import logging
import os
from posixpath import join as join_node_scope
from collections import namedtuple

import numpy as np
import onnx
import torch
from onnxslim import slim
from torch.onnx import OperatorExportTypes
from transformers import AutoConfig

from utils import load_custom_op
from utils.onnx_postprocess import (
    _save_onnx,
    duplicate_shared_initializers,
    fuse_add_rmsnorm,
)
from utils.export_quant import LiteTurboConfig, ModelConfig, QuantizationConfig
from utils.quantization import QuantType
from utils.export_quant import (
    apply_quant,
    quantize_weight_g128_4bit_nz,
)

from .config import EmbeddingExportOptions
from .qwen3_vl_embedding_wrapper import Qwen3VlEmbeddingNnrtWrapper
from .export_helpers import validate_embedding_contract
from .qwen3_vl_vision_wrapper import Qwen3VlVisionWrapper

logger = logging.getLogger(__name__)

DEVICE = "cpu"
DTYPE = torch.float16
TextDummyInputs = namedtuple("TextDummyInputs", (
    "input_ids", "valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin",
    "inputs_embeds", "attention_mask", "past_key_values", "deepstack_embeds",
))


def _known_tensor_shapes(graph):
    """Collect concrete tensor shapes from graph annotations."""
    shapes = {}
    for collection in (graph.input, graph.value_info, graph.output):
        for value_info in collection:
            tensor_type = value_info.type.tensor_type
            if tensor_type.shape.dim and all(d.HasField("dim_value") for d in tensor_type.shape.dim):
                shapes[value_info.name] = [d.dim_value for d in tensor_type.shape.dim]
    return shapes


def _reorder_graph_inputs(model_path, names):
    """Save graph inputs in the order required by the NNRT runtime."""
    model = onnx.load(model_path)
    by_name = {value.name: value for value in model.graph.input}
    ordered = [by_name[name] for name in names]
    del model.graph.input[:]
    model.graph.input.extend(ordered)
    _save_onnx(model, model_path)


def _parse_image_size(raw):
    """``448``/``"448"`` → (448, 448); ``"224x448"`` → (224, 448) (H×W)."""
    text = str(raw).strip().lower()
    if "x" in text:
        h, w = text.split("x", 1)
        parsed = (int(h), int(w))
    else:
        parsed = (int(text), int(text))
    if parsed[0] <= 0 or parsed[1] <= 0:
        raise ValueError(f"invalid image size: {raw!r}")
    return parsed


def _pin_custom_op_outputs_with_reshape(model):
    """Insert a constant-shape Reshape after every shape-known MsQuant output.

    omg's graph inference cannot derive custom-op (MsQuant) outputs; value_info
    annotations are not consulted.  A Reshape whose target shape is a constant
    initializer re-anchors the chain: omg derives concrete dims from the
    constant onwards.  Mathematically an identity (each pinned shape equals
    the annotated output shape).
    """
    from onnx import helper as onnx_helper
    from onnx import numpy_helper

    graph = model.graph
    shapes = _known_tensor_shapes(graph)

    pinned = {}
    new_nodes = []
    for node in graph.node:
        new_nodes.append(node)
        if node.op_type != "MsQuant4N0Group32" or node.output[0] not in shapes:
            continue
        shape = shapes[node.output[0]]
        const_name = node.output[0] + "_pin_shape"
        graph.initializer.append(
            numpy_helper.from_array(np.array(shape, dtype=np.int64), const_name))
        pinned_name = node.output[0] + "_pinned"
        new_nodes.append(onnx_helper.make_node(
            "Reshape", [node.output[0], const_name], [pinned_name],
            name=join_node_scope(node.name or "/", "PinShape")))
        pinned[node.output[0]] = pinned_name
    if not pinned:
        return model
    del graph.node[:]
    graph.node.extend(new_nodes)
    for node in graph.node:
        if node.name.endswith("/PinShape"):
            continue  # rewiring it would self-reference its own output
        for idx, name in enumerate(node.input):
            if name in pinned:
                node.input[idx] = pinned[name]
    for output in graph.output:
        if output.name in pinned:
            output.name = pinned[output.name]
    return model


def _fuse_layer_norm(model):
    """Rewrite ONNX LayerNormalization into the fused MsLayerNorm custom op.

    omg's LayerNormalization support check cannot resolve inputs whose
    producer chains cross custom (MsQuant) ops, and the decomposed-op form
    of LN triggers an omg mis-fusion around the deepstack mergers (measured
    on kirin9020: deepstack norms blow up ~1e4x unless Add barriers break
    the fusion).  The fused custom op carries its own NPU kernel
    (hmos-op-dev MsLayerNorm), so omg neither runs its LN support check nor
    re-fuses the chain — barriers become unnecessary.  The fp16 scale/bias
    initializers are consumed as-is; the kernel upcasts internally.
    """
    from onnx import helper as onnx_helper

    graph = model.graph
    new_nodes = []
    for node in graph.node:
        if node.op_type != "LayerNormalization":
            new_nodes.append(node)
            continue
        base = (node.name or "layer_norm").rsplit("/", 1)[0]
        eps = 1e-6
        for attr in node.attribute:
            if attr.name == "epsilon":
                eps = attr.f
        new_nodes.append(onnx_helper.make_node(
            "MsLayerNorm", [node.input[0], node.input[1], node.input[2]],
            [node.output[0]], name=f"{base}/msln", domain="custom",
            epsilon=eps))
    del graph.node[:]
    graph.node.extend(new_nodes)
    return model


def _validate_gemm_attributes(node):
    """Require the standard Linear Gemm layout before rewriting it."""
    attrs = {attr.name: attr for attr in node.attribute}
    alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
    beta = attrs["beta"].f if "beta" in attrs else 1.0
    trans_a = attrs["transA"].i == 1 if "transA" in attrs else False
    trans_b = attrs["transB"].i == 1 if "transB" in attrs else False
    if (alpha, beta, trans_a, trans_b) != (1.0, 1.0, False, True):
        raise ValueError(f"unsupported Gemm attrs on {node.name}: "
                         f"alpha={alpha}, beta={beta}, transA={trans_a}, transB={trans_b}")


def _rewrite_gemm_to_matmul_add(model):
    """Rewrite vision ``Gemm`` nodes into ``MatMul`` + ``Add`` for W4A16.

    torch ``Linear`` traces as ``Gemm(A, W, b)`` with ``transB=1`` (i.e.
    ``A @ W.T + b``).  The W4A16 graph rewrite (``quantize_linear_ops``) only
    covers ``MatMul`` nodes, so each Gemm becomes a plain ``MatMul`` — the
    weight initializer is transposed once to ``[in, out]`` (matching the text
    graph's folded layout) — plus an explicit bias ``Add``.  Purely a graph
    transform: numerically exact.
    """
    from onnx import helper as onnx_helper
    from onnx import numpy_helper

    graph = model.graph
    initializers = {init.name: idx for idx, init in enumerate(graph.initializer)}
    new_nodes = []
    for node in graph.node:
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue
        _validate_gemm_attributes(node)

        weight_name = node.input[1]
        if weight_name not in initializers:
            raise ValueError(f"Gemm weight {weight_name} is not an initializer")
        weight = numpy_helper.to_array(graph.initializer[initializers[weight_name]])
        transposed = np.ascontiguousarray(weight.T)
        graph.initializer[initializers[weight_name]].CopyFrom(
            numpy_helper.from_array(transposed, weight_name)
        )

        base_name = node.name.replace("/Gemm", "/MatMul")
        if len(node.input) >= 3:
            mm_output = node.output[0] + "_mm"
            new_nodes.append(onnx_helper.make_node(
                "MatMul", [node.input[0], weight_name], [mm_output], name=base_name))
            new_nodes.append(onnx_helper.make_node(
                "Add", [mm_output, node.input[2]], [node.output[0]],
                name=node.name.replace("/Gemm", "/Add_bias")))
        else:
            new_nodes.append(onnx_helper.make_node(
                "MatMul", [node.input[0], weight_name], [node.output[0]], name=base_name))
    del graph.node[:]
    graph.node.extend(new_nodes)
    return model


class Qwen3VlEmbeddingOnnx:
    """Export a Qwen3-VL-Embedding model to the NNRT embedding contract (dual graph)."""

    def __init__(self):
        self.model = None
        self.config = None
        self.num_layers = 0
        self.hidden_size = 0
        self.num_kv_heads = 0
        self.num_deepstack = 0

    def load(self, model_path: str, skeleton_model=None):
        """Load the model in fp16/eager (HF directory), or adopt a GGUF skeleton.

        ``skeleton_model`` is a random-weight ``Qwen3VLForConditionalGeneration``
        built from GGUF metadata by the entry point (transformers cannot load
        ``qwen3_vl`` GGUFs); its structure matches the real checkpoint, so the
        traced node names are identical and the GGUF loader can inject weights.
        """
        if skeleton_model is not None:
            self.model = skeleton_model.eval()
            self.config = skeleton_model.config
        else:
            self.config = AutoConfig.from_pretrained(model_path)
            # pylint: disable=protected-access  # public-ish eager switch, mirrors qwen3 exporter
            self.config.text_config._attn_implementation = "eager"
            self.config.vision_config._attn_implementation = "eager"
            from transformers import Qwen3VLForConditionalGeneration

            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                config=self.config,
                device_map=DEVICE,
                dtype=DTYPE,
                attn_implementation="eager",
            ).eval()

        if self.config.model_type != "qwen3_vl":
            raise ValueError(
                f"Model type must be qwen3_vl, got {self.config.model_type}"
            )
        text_config = self.config.text_config
        self.num_layers = int(text_config.num_hidden_layers)
        self.hidden_size = int(text_config.hidden_size)
        self.num_kv_heads = int(text_config.num_key_value_heads)
        self.num_deepstack = len(self.config.vision_config.deepstack_visual_indexes)
        logger.info("model loaded: %s (%d text layers, K=%d deepstack)",
                    model_path, self.num_layers, self.num_deepstack)

    # ── text graph ────────────────────────────────────────────────────────────

    def text_dummy_inputs(self, max_seq_len, chunk_size):
        """Build dummy tensors in the wrapper's positional input order."""
        text_config = self.config.text_config
        head_dim = int(getattr(text_config, "head_dim", None)
                       or text_config.hidden_size // text_config.num_attention_heads)
        valid_seq_len = torch.tensor([1], dtype=torch.int32).to(DEVICE)
        lmhead_idx = torch.tensor([0], dtype=torch.int32).to(DEVICE)
        rope_cos = torch.zeros((1, chunk_size, head_dim), device=DEVICE, dtype=DTYPE)
        rope_sin = torch.zeros((1, chunk_size, head_dim), device=DEVICE, dtype=DTYPE)
        past_key_or_value = torch.zeros(
            (1, self.num_kv_heads, max_seq_len, head_dim), device=DEVICE, dtype=DTYPE
        )
        past_key_values = [[past_key_or_value] * 2] * self.num_layers
        inputs_embeds = torch.zeros((1, chunk_size, self.hidden_size), device=DEVICE, dtype=DTYPE)
        attention_mask = torch.zeros(1, 1, chunk_size, max_seq_len, dtype=DTYPE)
        deepstack_embeds = [
            torch.zeros((1, chunk_size, self.hidden_size), device=DEVICE, dtype=DTYPE)
            for _ in range(self.num_deepstack)
        ]

        return TextDummyInputs(
            None,  # input_ids (not an input: embedding lookup is CPU-side)
            valid_seq_len,
            lmhead_idx,
            rope_cos,
            rope_sin,
            inputs_embeds,
            attention_mask,
            past_key_values,
            deepstack_embeds,
        )

    def export_text(self, model_path, max_seq_len=1024, chunk_size=64):
        """Export the text-decoder ONNX (embedding contract + interleaved KV)."""
        text_config = self.config.text_config
        kv_names = [(f"past_key_{i}", f"past_val_{i}") for i in range(self.num_layers)]
        kv_names = [name for kv in kv_names for name in kv]
        deepstack_names = [f"deepstack_embeds_{j}" for j in range(self.num_deepstack)]
        # The legacy exporter binds input_names POSITIONALLY to the flattened
        # dummy tuple, whose order is [base(6), KV..., deepstack...] (the
        # wrapper signature takes past_key_values before deepstack_embeds).
        # The NNRT contract order is [base(6), deepstack..., KV...], so the
        # graph inputs are reordered right after the export below.
        input_names = [
            "valid_seq_len",
            "lmhead_idx",
            "rope_cos",
            "rope_sin",
            "inputs_embeds",
            "attention_mask",
        ] + kv_names + deepstack_names
        out_kv_names = [(f"out_key_{i}", f"out_val_{i}") for i in range(self.num_layers)]
        out_kv_names = [name for kv in out_kv_names for name in kv]

        inputs = self.text_dummy_inputs(max_seq_len, chunk_size)
        wrapper = Qwen3VlEmbeddingNnrtWrapper(
            self.model, text_config, num_deepstack=self.num_deepstack
        )
        torch.onnx.export(
            wrapper,
            tuple(inputs),
            model_path,
            input_names=input_names,
            do_constant_folding=True,
            output_names=["embedding", *out_kv_names],
            opset_version=18,
            operator_export_type=OperatorExportTypes.ONNX_FALLTHROUGH,
            dynamo=False,  # legacy TorchScript exporter: required for Ms* custom symbolic ops
        )

        # Reorder graph inputs into the NNRT contract order
        # ([base(6), deepstack..., KV...]); names themselves are correct.
        _reorder_graph_inputs(model_path, input_names[:6] + deepstack_names + kv_names)

        new_model = slim(model_path, skip_fusion_patterns=["FusionGemm"])
        _save_onnx(new_model, model_path)
        fuse_add_rmsnorm(model_path, model_path)
        new_model = onnx.load(model_path)
        duplicate_shared_initializers(new_model)
        _save_onnx(new_model, model_path)
        # No shape inference here: the >2 GB fp16 text graph cannot be
        # serialized (protobuf hard limit) and inference on oversized
        # in-memory protos corrupts them.  ``apply_quant`` runs full
        # inference on the small quantized graph instead — same recipe as the
        # proven Qwen2.5 pipeline.
        logger.info("Text graph export + slim + add-rmsnorm fusion done: %s", model_path)

    # ── vision graph ──────────────────────────────────────────────────────────

    def export_vision(self, model_path, image_size):
        """Export the fixed-grid vision-tower ONNX (image_embeds + deepstack).

        ``image_size`` is the square side (int) or an ``"HxW"`` string for a
        rectangular grid (e.g. ``"224x448"`` → ``grid_thw = [[1, 14, 28]]``).
        Attention products run as MsGroupMatmul/MsAddSoftmax custom ops
        (kirin9030's partitioner rejects mixed-store groups; validated on
        kirin9020 as well).
        """
        vision_config = self.config.vision_config
        image_h, image_w = _parse_image_size(image_size)
        grid_h = image_h // vision_config.patch_size
        grid_w = image_w // vision_config.patch_size
        grid_thw = torch.tensor([[1, grid_h, grid_w]])

        patch_embed = self.model.model.visual.patch_embed
        n_patches = grid_h * grid_w
        dummy_pixels = torch.zeros(
            n_patches,
            patch_embed.in_channels * patch_embed.temporal_patch_size
            * patch_embed.patch_size * patch_embed.patch_size,
            device=DEVICE,
            dtype=DTYPE,
        )

        wrapper = Qwen3VlVisionWrapper(self.model, vision_config, grid_thw)
        torch.onnx.export(
            wrapper,
            (dummy_pixels,),
            model_path,
            input_names=["pixel_values"],
            do_constant_folding=True,
            output_names=["image_embeds", "deepstack_embeds"],
            opset_version=18,
            operator_export_type=OperatorExportTypes.ONNX_FALLTHROUGH,
            dynamo=False,
        )
        new_model = slim(model_path, skip_fusion_patterns=["FusionGemm"])
        _save_onnx(new_model, model_path)
        new_model = onnx.load(model_path)
        duplicate_shared_initializers(new_model)
        _save_onnx(new_model, model_path)
        logger.info("Vision graph export done: %s", model_path)

    # ── assets ────────────────────────────────────────────────────────────────

    def embedding_weight_save(self, embedding_weight_save_path=None, embedding_quantize_config=None):
        """Save the input embedding weight (fp16 raw / W4A8 / W4A16 quantized)."""
        quant_type = QuantType.parse(embedding_quantize_config)
        if quant_type not in (None, QuantType.W4A8, QuantType.Q4_0):
            raise ValueError(f"unsupported Qwen3-VL embedding quantization: {embedding_quantize_config}")
        embedding_layer = self.model.get_input_embeddings()
        weight = embedding_layer.weight.detach().numpy().astype(np.float16)
        if quant_type is QuantType.W4A8:
            weight_4bit = quantize_weight_g128_4bit_nz(weight.T)
            weight_4bit.tofile(embedding_weight_save_path)
        elif quant_type is QuantType.Q4_0:
            quant_op = load_custom_op("MsQuant4N0Group32")
            weight_4bit_gp32 = quant_op.quantize_weight_g32_4bit(weight.T)
            weight_4bit_gp32.tofile(embedding_weight_save_path)
        else:
            weight.flatten().tofile(embedding_weight_save_path)
        logger.info("Saved embedding weight to %s", embedding_weight_save_path)

    def rope_sin_cos_save(self, cos_path, sin_path, seq_len):
        """Save the text-only canonical MRoPE cos/sin tables (fp16, flattened).

        The text rotary takes [3, batch, seq] position ids; the canonical
        text-only tables use the same arange in all three sections.  For
        multimodal input the host recomputes per-token slices from the 4D
        position ids at runtime.
        """
        language_model = self.model.model.language_model
        input_embed = torch.rand(1, seq_len, self.hidden_size, dtype=torch.float16).to(DEVICE)
        position_ids = (
            torch.arange(0, seq_len).view(1, 1, -1).expand(3, 1, seq_len).to(DEVICE)
        )
        rope_cos, rope_sin = language_model.rotary_emb(input_embed, position_ids)
        rope_cos = rope_cos[0].detach().numpy().astype(np.float16)
        rope_sin = rope_sin[0].detach().numpy().astype(np.float16)
        rope_cos.flatten().tofile(cos_path)
        rope_sin.flatten().tofile(sin_path)
        logger.info("Saved mrope cos/sin to %s / %s", cos_path, sin_path)

    @staticmethod
    def attention_mask_save(attention_mask_path, max_seq_len):
        """Save the causal attention mask (fp16, [1,1,max_seq_len,max_seq_len])."""
        mask = torch.full((max_seq_len, max_seq_len), torch.finfo(DTYPE).min)
        mask_cond = torch.arange(mask.size(-1))
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(DTYPE)
        attention_mask = mask[None, None, :, :].expand(1, 1, max_seq_len, max_seq_len)
        attention_mask.to(torch.float16).detach().numpy().tofile(attention_mask_path)
        logger.info("Saved attention mask to %s", attention_mask_path)

    # ── config ────────────────────────────────────────────────────────────────

    def build_vision_config(self, vision_image_size):
        """Describe fixed image geometry and vision token identifiers."""
        vision_config = self.config.vision_config
        image_h, image_w = _parse_image_size(vision_image_size)
        return {
            "image_size": int(image_h),
            "image_width": int(image_w),
            "patch_size": int(vision_config.patch_size),
            "temporal_patch_size": int(vision_config.temporal_patch_size),
            "spatial_merge_size": int(vision_config.spatial_merge_size),
            "in_channels": int(getattr(vision_config, "in_channels", 3)),
            "image_token_id": int(self.config.image_token_id),
            "vision_start_token_id": int(self.config.vision_start_token_id),
            "vision_end_token_id": int(self.config.vision_end_token_id),
            "hidden_size": int(vision_config.hidden_size),
            "depth": int(vision_config.depth),
            "num_heads": int(vision_config.num_heads),
            "out_hidden_size": int(vision_config.out_hidden_size),
            "num_position_embeddings": int(vision_config.num_position_embeddings),
            "deepstack_visual_indexes": list(vision_config.deepstack_visual_indexes),
        }

    def build_architecture(self, vision_image_size):
        """Describe text geometry, rotary positions and the vision contract."""
        text_config = self.config.text_config
        head_dim = int(getattr(text_config, "head_dim", None)
                       or text_config.hidden_size // text_config.num_attention_heads)
        return {
            "name": "qwen3_vl",
            "task": "embedding",
            "l2_normalize_host": True,
            "num_layers": int(text_config.num_hidden_layers),
            "hidden_size": int(text_config.hidden_size),
            "intermediate_size": int(text_config.intermediate_size),
            "num_heads": int(text_config.num_attention_heads),
            "num_kv_heads": int(text_config.num_key_value_heads),
            "head_dim": head_dim,
            "vocab_size": int(text_config.vocab_size),
            "max_position_embeddings": int(text_config.max_position_embeddings),
            "rope_theta": float(getattr(text_config, "rope_theta", 10000.0)),
            "norm_eps": float(text_config.rms_norm_eps),
            "num_deepstack": int(self.num_deepstack),
            "mrope_section": list(
                (getattr(text_config, "rope_scaling", None) or {}).get(
                    "mrope_section", [])
            ),
            "vision": self.build_vision_config(vision_image_size),
        }

    def build_config(self, max_length, chunk_size, embedding_quant_config,
                     decoder_quant_config, model_name, vision_image_size,
                     vision_quant_config=None):
        """Build the packager-consumable model config (embedding task, dual graph)."""
        text_config = self.config.text_config
        return {
            "model_name": model_name,
            "task": "embedding",
            "architecture": self.build_architecture(vision_image_size),
            "generation": {
                "stop_token_ids": [],
                "suppress_token_ids": [],
            },
            "npu": {
                "max_length": int(max_length),
                "chunk_size": int(chunk_size),
                "embedding_quant": embedding_quant_config.asdict() if embedding_quant_config.is_quant else None,
                "decoder_quant": decoder_quant_config.asdict() if decoder_quant_config.is_quant else None,
                # Both HF and GGUF CLI exports use W4A16 vision linears.
                "vision_quant": (
                    vision_quant_config.asdict()
                    if vision_quant_config and vision_quant_config.is_quant
                    else None
                ),
            },
            "sampling": LiteTurboConfig(
                max_length=max_length,
                chunk_size=chunk_size,
                vocab_size=int(text_config.vocab_size),
                hidden_size=int(text_config.hidden_size),
                num_attention_heads=int(text_config.num_attention_heads),
                num_key_value_heads=int(text_config.num_key_value_heads),
                eos_id=-1,
                scale_gp_size=embedding_quant_config.group_size if embedding_quant_config.is_quant else 32,
                embedding_quant=bool(embedding_quant_config.is_quant),
            ).asdict(),
        }


def _quantize_embedding_text(exporter, onnx_path, quant_configs, max_length, chunk_size):
    """Quantize the text graph without requiring an LM head."""
    embedding_quant_config, decoder_quant_config = quant_configs
    if decoder_quant_config.is_quant or embedding_quant_config.is_quant:
        text_config = exporter.config.text_config
        head_dim = int(
            getattr(text_config, "head_dim", None)
            or text_config.hidden_size // text_config.num_attention_heads
        )
        model_config = ModelConfig(
            max_length=max_length,
            chunk_size=chunk_size,
            vocab_size=exporter.config.text_config.vocab_size,
            hidden_size=exporter.hidden_size,
            num_attention_heads=exporter.config.text_config.num_attention_heads,
            num_key_value_heads=exporter.num_kv_heads,
            eos_id=-1,
            embedding_quant=embedding_quant_config,
            decoder_quant=decoder_quant_config,
            require_lm_head=False,  # embedding task: no in-graph lm_head
            head_dim=head_dim,
        )
        path, name = os.path.split(onnx_path)
        name, ext = os.path.splitext(name)
        quant_model_path = os.path.join(path, name + "_quant" + ext)
        apply_quant(onnx_path, quant_model_path, model_config)
        onnx_path = quant_model_path  # the .omc is compiled from the quantized graph
    return onnx_path


def _quantize_embedding_vision(exporter, vision_onnx_path, vision_quant_config, max_length, chunk_size):
    """Normalize vision operators before optional weight quantization."""
    # Normalize the vision graph for omg on BOTH print paths: Gemm(transB=1)
    # -> MatMul(transposed weight) + Add(bias) and LayerNormalization ->
    # fused MsLayerNorm are exact graph transforms, and the NPU stores
    # otherwise strand the 5-D merger LayerNormalizations as a CPU island
    # (partition NPU:2, CPU:1) — an offline .omc the device NNRT then refuses
    # to Build.
    rewritten = _rewrite_gemm_to_matmul_add(onnx.load(vision_onnx_path))
    rewritten = _fuse_layer_norm(rewritten)
    _save_onnx(rewritten, vision_onnx_path)
    if vision_quant_config.is_quant:
        # The shared W4A16 chain quantizes every MatMul (exactness of the
        # rewrite above is what makes this safe; only the quantization loses
        # precision).
        vision_model_config = ModelConfig(
            max_length=max_length,
            chunk_size=chunk_size,
            vocab_size=exporter.config.text_config.vocab_size,
            hidden_size=exporter.hidden_size,
            num_attention_heads=exporter.config.text_config.num_attention_heads,
            num_key_value_heads=exporter.num_kv_heads,
            eos_id=-1,
            embedding_quant=QuantizationConfig(None),
            decoder_quant=vision_quant_config,
            require_lm_head=False,  # the vision tower has no lm_head
        )
        path, name = os.path.split(vision_onnx_path)
        name, ext = os.path.splitext(name)
        vision_quant_path = os.path.join(path, name + "_quant" + ext)
        apply_quant(vision_onnx_path, vision_quant_path, vision_model_config)
        # Anchor concrete dims after each custom MsQuant so omg's own
        # inference engine can resolve downstream vision ops.
        pinned = _pin_custom_op_outputs_with_reshape(onnx.load(vision_quant_path))
        _save_onnx(pinned, vision_quant_path)
        vision_onnx_path = vision_quant_path  # the .omc is compiled from the quantized graph

    return vision_onnx_path


def _save_embedding_assets(exporter, output_dir, config, embedding_quant, max_length):
    """Write standalone metadata and binary assets consumed by the packager."""
    # Standalone packager-consumable fragments (same content as the config json).
    with open(os.path.join(output_dir, "architecture.json"), "w", encoding="utf-8") as f:
        json.dump(config["architecture"], f, indent=2)
    with open(os.path.join(output_dir, "generation_policy.json"), "w", encoding="utf-8") as f:
        json.dump(config["generation"], f, indent=2)

    embedding_bin = os.path.join(
        output_dir, "embedding_quant.bin" if embedding_quant else "embedding.bin"
    )
    exporter.embedding_weight_save(embedding_bin, embedding_quant)

    cos_path = os.path.join(output_dir, "rope_cos.bin")
    sin_path = os.path.join(output_dir, "rope_sin.bin")
    exporter.rope_sin_cos_save(cos_path, sin_path, max_length)

    mask_path = os.path.join(output_dir, "attention_mask.bin")
    exporter.attention_mask_save(mask_path, max_length)

    config["assets"] = {
        "embedding": os.path.basename(embedding_bin),
        "rope_sin": os.path.basename(sin_path),
        "rope_cos": os.path.basename(cos_path),
        "attention_mask": os.path.basename(mask_path),
    }


def export_qwen3_vl_embedding(model_dir: str, output_dir: str, options=None, skeleton_model=None):
    """Export a Qwen3-VL-Embedding model to the mslite-llm NNRT embedding contract.

    Produces, under ``output_dir``:
      * ``<onnx_name>`` — the text-decoder ONNX (embedding contract)
      * ``<vision_onnx_name>`` — the fixed-grid vision-tower ONNX
      * ``embedding.bin`` / ``embedding_quant.bin`` — embedding weight
      * ``rope_cos.bin`` / ``rope_sin.bin`` — text-only canonical MRoPE tables
      * ``attention_mask.bin`` — precomputed causal mask
      * ``qwen3_vl_embedding_config.json`` — packager-consumable config

    Returns the path to ``qwen3_vl_embedding_config.json``.
    """
    options = options or EmbeddingExportOptions()
    if options.max_length <= 0 or options.chunk_size <= 0 or options.max_length % options.chunk_size != 0:
        raise ValueError(
            f"max_length {options.max_length} must be a positive multiple of chunk_size {options.chunk_size}"
        )

    os.makedirs(output_dir, exist_ok=True)

    exporter = Qwen3VlEmbeddingOnnx()
    exporter.load(model_dir, skeleton_model=skeleton_model)

    onnx_path = os.path.join(output_dir, options.onnx_name)
    exporter.export_text(onnx_path, max_seq_len=options.max_length, chunk_size=options.chunk_size)

    embedding_quant_config = QuantizationConfig(options.embedding_quant)
    decoder_quant_config = QuantizationConfig(options.decoder_quant)
    num_deepstack = exporter.num_deepstack

    onnx_path = _quantize_embedding_text(
        exporter, onnx_path, (embedding_quant_config, decoder_quant_config), options.max_length, options.chunk_size,
    )
    # fp16 path: no apply_shared_weight — the embedding task has no tied lm_head input.

    validate_embedding_contract(onnx_path, exporter.num_layers, num_deepstack)

    vision_onnx_path = os.path.join(output_dir, options.vision_onnx_name)
    exporter.export_vision(vision_onnx_path, image_size=options.vision_image_size)

    vision_quant_config = QuantizationConfig(options.vision_quant)
    vision_onnx_path = _quantize_embedding_vision(
        exporter, vision_onnx_path, vision_quant_config, options.max_length, options.chunk_size,
    )

    config = exporter.build_config(
        options.max_length, options.chunk_size, embedding_quant_config, decoder_quant_config,
        options.model_name, options.vision_image_size, vision_quant_config=vision_quant_config,
    )

    _save_embedding_assets(exporter, output_dir, config, options.embedding_quant, options.max_length)
    config["onnx"] = os.path.basename(onnx_path)
    config["vision_onnx"] = os.path.basename(vision_onnx_path)

    config_path = os.path.join(output_dir, "qwen3_vl_embedding_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Qwen3-VL-Embedding export complete. Config: %s", config_path)
    return config_path
