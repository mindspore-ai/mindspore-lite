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
"""GGUF weight injection + metadata skeleton for Qwen3-VL-Embedding.

Two responsibilities:

* ``gguf_loader`` — inject the real weights of a Qwen3-VL GGUF **pair**
  (text ``.gguf`` + ``mmproj`` vision file) into the traced skeletons:

  - *text graph*: identical node scopes to the Qwen3 dense skeleton
    (``/model/layers.{i}/…``), so ``models/qwen3/qwen3_gguf_loader``'s
    ``load_weight`` and its three maps are reused as-is;
  - *vision graph*: llama.cpp ``v.*`` / ``mm.*`` tensors mapped by node name
    (verified scopes: ``/visual/blocks.{i}/attn/qkv/Gemm``, ``/visual/merger/
    linear_fc1/Gemm``, ``/visual/deepstack_merger_list.{k}/…``).  The folded
    ``visual.pos_embeds`` initializer is *recomputed* from the raw
    ``v.position_embd.weight`` table with the numpy port of
    ``Qwen3VLVisionModel.fast_pos_embed_interpolate`` (fixed grid, t=1);
    the Conv3d patch weight is reassembled from the two temporal Conv2d
    slices llama.cpp stores (``v.patch_embd.weight`` + ``.weight.1``).

* ``build_skeleton_from_gguf`` — transformers cannot load ``qwen3_vl`` GGUFs
  (no ``gguf_file=`` support), so the skeleton is a random-weight
  ``Qwen3VLForConditionalGeneration`` built from the GGUF metadata (text
  ``qwen3vl.*`` hparams + mmproj ``clip.vision.*`` hparams, deepstack layer
  indexes from ``clip.vision.is_deepstack_layers``).  Structure matches the
  real checkpoint, so traced node names are identical and this module's
  injection applies unchanged.
"""

import logging
from dataclasses import dataclass
from posixpath import join as join_node_scope
from collections import namedtuple

import numpy as np
import onnx
from gguf import GGUFReader
from onnxslim import slim

from utils import load_custom_op
from utils.onnx_postprocess import duplicate_shared_initializers
from utils.gguf_mapping import create_new_initializer, load_file_from_tensors, load_vision_file_from_tensors
from utils.quantization import QuantType
from models.qwen3.qwen3_gguf_loader import load_weight as load_text_weight

logger = logging.getLogger(__name__)

# Vision node scope -> (gguf weight stem, gguf bias stem).  {i} is the vision
# block index; deepstack entries use the ModuleList index {k} on the ONNX side
# and the absolute vision-layer index on the GGUF side (caller formats both).
VISION_GEMM_MAP = {
    "/visual/blocks.{i}/attn/qkv/Gemm": "v.blk.{i}.attn_qkv",
    "/visual/blocks.{i}/attn/proj/Gemm": "v.blk.{i}.attn_out",
    "/visual/blocks.{i}/mlp/linear_fc1/Gemm": "v.blk.{i}.ffn_up",
    "/visual/blocks.{i}/mlp/linear_fc2/Gemm": "v.blk.{i}.ffn_down",
    "/visual/merger/linear_fc1/Gemm": "mm.0",
    "/visual/merger/linear_fc2/Gemm": "mm.2",
    "/visual/deepstack_merger_list.{k}/linear_fc1/Gemm": "v.deepstack.{idx}.fc1",
    "/visual/deepstack_merger_list.{k}/linear_fc2/Gemm": "v.deepstack.{idx}.fc2",
}

VISION_LAYERNORM_MAP = {
    "/visual/blocks.{i}/norm1/LayerNormalization": "v.blk.{i}.ln1",
    "/visual/blocks.{i}/norm2/LayerNormalization": "v.blk.{i}.ln2",
    "/visual/merger/norm/LayerNormalization": "v.post_ln",
    "/visual/deepstack_merger_list.{k}/norm/LayerNormalization": "v.deepstack.{idx}.norm",
}

# Input index of (weight, bias) inside Gemm / LayerNormalization / Conv nodes.
_W, _B = 1, 2
AxisInterpolation = namedtuple("AxisInterpolation", ("floor", "ceil", "fraction"))


def _interpolation_axis(size, table_size):
    """Locate adjacent table entries and interpolation fractions for one axis."""
    positions = np.linspace(0, table_size - 1, size)
    floor = positions.astype(np.int64)
    return AxisInterpolation(floor, np.clip(floor + 1, 0, table_size - 1), positions - floor)


def _quant_blob(node, weight):
    """Build the NZF blob for a ``MatMul_quant`` node from a vision weight.

    ``weight`` is either the fp16 [n, k] linear weight (F16/Q8_0 mmproj
    sources, already dequantized by the mapping layer) or the already-packed
    NZF bytes of a Q4_0 mmproj — the group-32 layout matches what
    ``quantize_weight_g32_4bit`` produces, so those pass through unchanged.
    """
    shape_attribute = next(attribute for attribute in node.attribute if attribute.name == "input1_shape")
    k, n = map(int, shape_attribute.s.decode().split(","))
    if isinstance(weight, np.ndarray) and weight.dtype == np.uint8:
        if weight.size != k * n // 2 + (k // 32) * n * 2:
            raise ValueError(f"packed blob size {weight.size} != NZF expectation for ({k},{n})")
        return weight
    if weight.shape != (n, k):
        raise ValueError(f"quant shape mismatch: weight {weight.shape} vs ({n},{k})")
    quant_op_class = load_custom_op("MsQuant4N0Group32")
    return quant_op_class.quantize_weight_g32_4bit(
        np.ascontiguousarray(weight.T).astype(np.float32))


def interpolate_pos_embeds(pos_table, grid_h, grid_w, merge_size, num_grid_per_side):
    """Numpy port of ``fast_pos_embed_interpolate`` for one fixed image grid.

    Bilinear-interpolates the [N*N, hidden] position table onto the
    (grid_h, grid_w) patch grid, then reorders rows into the merge-grouped
    (H', W', mh, mw) layout HF uses (t=1).  Returns [grid_h*grid_w, hidden].
    """
    table = np.asarray(pos_table, dtype=np.float32)
    height = _interpolation_axis(grid_h, num_grid_per_side)
    width = _interpolation_axis(grid_w, num_grid_per_side)
    dh, dw = height.fraction, width.fraction

    corners = (
        (height.floor[:, None] * num_grid_per_side + width.floor[None, :]).ravel(),
        (height.floor[:, None] * num_grid_per_side + width.ceil[None, :]).ravel(),
        (height.ceil[:, None] * num_grid_per_side + width.floor[None, :]).ravel(),
        (height.ceil[:, None] * num_grid_per_side + width.ceil[None, :]).ravel(),
    )
    weights = (
        (((1 - dh)[:, None]) * (1 - dw)[None, :]).ravel(),
        (((1 - dh)[:, None]) * dw[None, :]).ravel(),
        ((dh[:, None]) * (1 - dw)[None, :]).ravel(),
        ((dh[:, None]) * dw[None, :]).ravel(),
    )
    embeds = sum(table[idx] * w[:, None] for idx, w in zip(corners, weights))

    return (
        embeds.reshape(grid_h // merge_size, merge_size, grid_w // merge_size, merge_size, -1)
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, embeds.shape[-1])
    ).astype(np.float16)


def _replace_initializer(new_initializers, node, index, weight):
    """Append an initializer replacing ``node.input[index]`` with ``weight``."""
    new_initializers.append(create_new_initializer(node.input[index], weight))


def _unique_tensor_name(model, initializers, prefix):
    """Choose a tensor name without colliding with graph or pending tensors."""
    used = set()
    for node in model.graph.node:
        used.update(node.input)
        used.update(node.output)
    graph = model.graph
    for values in (graph.input, graph.output, graph.value_info, graph.initializer, initializers):
        used.update(value.name for value in values)
    name = prefix
    suffix = 0
    while name in used:
        suffix += 1
        name = f"{prefix}_{suffix}"
    return name


def _inject_linear_bias(model, node, bias, initializers):
    """Replace a linear bias, restoring its Add if a zero placeholder was folded."""
    if node.op_type == "MsQuant4N0Group32":
        shape = next(attribute for attribute in node.attribute if attribute.name == "input1_shape")
        output_width = int(shape.s.decode().split(",")[1])
    else:
        weight = next(value for value in initializers if value.name == node.input[1])
        output_width = weight.dims[1]
    if np.asarray(bias).shape != (output_width,):
        raise ValueError(f"vision bias shape mismatch for {node.name}: {np.asarray(bias).shape}")
    scope = join_node_scope(node.name.rsplit("/", 1)[0] or "/", "Add_bias")
    add = next((candidate for candidate in model.graph.node if candidate.name == scope), None)
    if add is None:
        # Preserve the old output name for every consumer (including PinShape
        # and graph outputs). Only the MatMul's output gets a fresh name.
        output = node.output[0]
        intermediate = _unique_tensor_name(model, initializers, output + "_gguf_matmul")
        bias_name = _unique_tensor_name(model, initializers, output + "_gguf_bias")
        add = onnx.helper.make_node("Add", [intermediate, bias_name], [output], name=scope)
        index = next(index for index, candidate in enumerate(model.graph.node) if candidate is node)
        node.output[0] = intermediate
        model.graph.node.insert(index + 1, add)
    _replace_initializer(initializers, add, 1, bias)


def _inject_patch_projection(model, nodes, weights, new_initializers):
    """Reassemble temporal patch slices and inject the graph's projection form."""
    def lookup(scope):
        if scope not in nodes:
            raise KeyError(f"vision skeleton node missing: {scope}")
        return nodes[scope]

    # Patch embed: llama.cpp splits the temporal Conv3D into two Conv2D slices;
    # reassemble [Co, Ci, 2, P, P] by stacking them along the temporal axis,
    # then flatten to the per-patch Linear layout [Co, Ci*T*P*P].  The wrapper
    # exports the patch projection as a Linear, so the node is a Gemm (fp16
    # graph), a MatMul_quant NZF blob (W4A16 graph), or MatMul + Add_bias with
    # the weight transposed [in, out] (normalized fp16 graph).
    patch_w = np.stack(
        [weights["v.patch_embd.weight"], weights["v.patch_embd.weight.1"]], axis=2
    ).astype(np.float16).reshape(weights["v.patch_embd.weight"].shape[0], -1)
    patch_b = weights.get("v.patch_embd.bias")
    if "/visual/patch_embed/proj/Gemm" in nodes:
        patch_node = lookup("/visual/patch_embed/proj/Gemm")
        _replace_initializer(new_initializers, patch_node, _W, patch_w)
        if patch_b is not None:
            _replace_initializer(new_initializers, patch_node, _B, patch_b)
    elif "/visual/patch_embed/proj/MatMul_quant" in nodes:
        mq_node = lookup("/visual/patch_embed/proj/MatMul_quant")
        _replace_initializer(new_initializers, mq_node, _W, _quant_blob(mq_node, patch_w))
        if patch_b is not None:
            _inject_linear_bias(model, mq_node, patch_b, new_initializers)
    else:
        patch_node = lookup("/visual/patch_embed/proj/MatMul")
        _replace_initializer(new_initializers, patch_node, _W, np.ascontiguousarray(patch_w.T))
        if patch_b is not None:
            _inject_linear_bias(model, patch_node, patch_b, new_initializers)


@dataclass
class VisionWeightInjector:
    """Replace vision linear and normalization parameters in a skeleton graph."""
    model: object
    nodes: dict
    weights: dict
    initializers: list

    def inject(self, scope, stem):
        """Replace weight and bias initializers for a vision linear or normalization node.

        Handle packed weights in the W4A16 graph and transposed weights in
        the normalized fp16 graph, where Gemm becomes MatMul + Add_bias.
        The fused MsLayerNorm reads fp16 weights and bias at inputs 1 and 2.
        """
        node = self.nodes.get(scope)
        if node is not None:
            _replace_initializer(self.initializers, node, _W, self.weights[stem + ".weight"])
            if stem + ".bias" in self.weights:
                _replace_initializer(self.initializers, node, _B, self.weights[stem + ".bias"])
            return
        base = scope.rsplit("/", 1)[0] or "/"
        mq = self.nodes.get(join_node_scope(base, "MatMul_quant"))
        if mq is not None:
            _replace_initializer(self.initializers, mq, _W,
                                 _quant_blob(mq, self.weights[stem + ".weight"]))
            if stem + ".bias" in self.weights:
                _inject_linear_bias(self.model, mq, self.weights[stem + ".bias"], self.initializers)
            return
        if scope.endswith("/Gemm"):
            matmul = self.nodes.get(join_node_scope(base, "MatMul"))
            if matmul is None:
                raise KeyError(f"vision skeleton node missing: {scope}")
            _replace_initializer(self.initializers, matmul, _W,
                                 np.ascontiguousarray(self.weights[stem + ".weight"].T))
            if stem + ".bias" in self.weights:
                _inject_linear_bias(self.model, matmul, self.weights[stem + ".bias"], self.initializers)
            return
        msln = self.nodes.get(join_node_scope(base, "msln"))
        if msln is not None:
            _replace_initializer(self.initializers, msln, _W,
                                 self.weights[stem + ".weight"].astype(np.float16))
            if stem + ".bias" in self.weights:
                _replace_initializer(self.initializers, msln, _B,
                                     self.weights[stem + ".bias"].astype(np.float16))
            return
        raise KeyError(f"vision skeleton node missing: {scope}")


def _inject_vision_blocks(injector, depth, deepstack_indexes):
    """Map transformer blocks and DeepStack mergers to their GGUF stems."""
    all_maps = list(VISION_GEMM_MAP.items()) + list(VISION_LAYERNORM_MAP.items())
    for scope_fmt, gguf_fmt in all_maps:
        if "{k}" in scope_fmt:
            continue  # deepstack handled below (k ↔ absolute layer index)
        if "{i}" in scope_fmt:
            for i in range(depth):
                injector.inject(scope_fmt.format(i=i), gguf_fmt.format(i=i))
        else:
            injector.inject(scope_fmt, gguf_fmt)  # main merger (single instance)

    # Deepstack mergers: ModuleList index k on the ONNX side, absolute vision
    # layer index in the GGUF tensor name.
    for k, layer_idx in enumerate(deepstack_indexes):
        for scope_fmt, gguf_fmt in all_maps:
            if "{k}" not in scope_fmt:
                continue
            injector.inject(scope_fmt.format(k=k), gguf_fmt.format(idx=layer_idx))


def _inject_position_table(injector, grid_h, grid_w, merge_size, num_grid_per_side):
    """Recompute the folded position table for the fixed export image grid."""
    # Folded position-embedding constant, recomputed from the raw table.
    pos_table = injector.weights.get("v.position_embd.weight", injector.weights.get("v.position_embd"))
    if pos_table is not None:
        pos_embeds = interpolate_pos_embeds(
            pos_table, grid_h, grid_w, merge_size, num_grid_per_side
        )
        for init in injector.model.graph.initializer:
            if init.name.endswith("pos_embeds"):
                injector.initializers.append(create_new_initializer(init.name, pos_embeds))
                break
        else:
            raise KeyError("vision skeleton initializer 'pos_embeds' missing")


def load_vision_weight(model, weights, depth, deepstack_indexes, grid_h, grid_w,
                       merge_size, num_grid_per_side):
    """Inject the v.* / mm.* weights into the vision skeleton."""
    nodes = {node.name: node for node in model.graph.node}
    new_initializers = []
    injector = VisionWeightInjector(model, nodes, weights, new_initializers)
    _inject_patch_projection(model, nodes, weights, new_initializers)
    _inject_vision_blocks(injector, depth, deepstack_indexes)
    _inject_position_table(injector, grid_h, grid_w, merge_size, num_grid_per_side)

    for init in model.graph.initializer:
        if not any(init.name == new_init.name for new_init in new_initializers):
            new_initializers.append(init)

    # Keep custom opset imports and inferred tensor shapes from the traced graph.
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)
    # Skip FusionGemm like the exporter does: the vision graph's linears are
    # deliberately MatMul + Add_bias (island avoidance / W4A16 rewrite), and
    # slim would otherwise fuse them straight back into Gemm nodes.
    new_model = slim(model, skip_fusion_patterns=["FusionGemm"])
    duplicate_shared_initializers(new_model)
    return new_model


def gguf_loader(request):
    """Inject the GGUF pair's weights into both skeletons and save the results."""
    embedding_quantize_config = request.embedding_quantize_config
    decoder_quantize_config = request.decoder_quantize_config
    # The qwen3-vl CLI spells the group-32 4-bit mode "W4A16"; the shared
    # GGUF mapping normalizes on QuantType ("q4_0" == the same g32 contract).
    if embedding_quantize_config == "W4A16":
        embedding_quantize_config = QuantType.Q4_0
    if decoder_quantize_config == "W4A16":
        decoder_quantize_config = QuantType.Q4_0
    reader = GGUFReader(request.gguf_path)
    # Some writers emit per-layer rope_freqs; the NNRT tables cover positions.
    text_tensors = tuple(t for t in reader.tensors if not t.name.endswith("rope_freqs"))
    name2weight = load_file_from_tensors(
        text_tensors, request.embedding_weight_save_path, decoder_quantize_config, embedding_quantize_config
    )
    model = onnx.load(request.onnx_input_path)
    model = load_text_weight(model, name2weight, request.layers, decoder_quantize_config)
    onnx.save(model, request.onnx_output_path)
    logger.info("Saved text graph (GGUF weights) to %s", request.onnx_output_path)

    vision_reader = GGUFReader(request.mmproj_path)
    vision_model = onnx.load(request.vision_onnx_input_path)
    packed_linears = any(node.op_type == "MsQuant4N0Group32" for node in vision_model.graph.node)
    vision_weights = load_vision_file_from_tensors(vision_reader.tensors, packed_linears)
    depth = int(_field(vision_reader, "clip.vision.block_count"))
    vision_model = load_vision_weight(
        vision_model, vision_weights, depth, list(request.deepstack_visual_indexes),
        request.grid_h, request.grid_w, request.merge_size, request.num_grid_per_side,
    )
    onnx.save(vision_model, request.vision_onnx_output_path)
    logger.info("Saved vision graph (GGUF weights) to %s", request.vision_onnx_output_path)


# ─────────────────────────────────────────────────────────────────────────────
# Metadata-driven skeleton (transformers cannot load qwen3_vl GGUFs)
# ─────────────────────────────────────────────────────────────────────────────


def _field(reader, name, default=None):
    """Read a scalar GGUF field (int/float/str); ``default`` when absent."""
    field = reader.fields.get(name)
    if field is None:
        return default
    try:
        return field.parts[-1].item()
    except (AttributeError, ValueError):
        return field.parts[-1].tobytes().decode("utf-8")


def _mrope_section(head_dim):
    """MRoPE section split for ``head_dim`` (GGUFs may omit the field)."""
    half = head_dim // 2
    if head_dim == 128:
        return [24, 20, 20]  # Qwen3-VL family default (config rope_scaling)
    per = half // 3
    return [per, per, half - 2 * per]


def _vision_config_from_gguf(vision_reader, hidden):
    """Read vision geometry and DeepStack layer selection from mmproj metadata."""
    v_hidden = int(_field(vision_reader, "clip.vision.embedding_length"))
    depth = int(_field(vision_reader, "clip.vision.block_count"))
    v_heads = int(_field(vision_reader, "clip.vision.attention.head_count"))
    v_intermediate = int(_field(vision_reader, "clip.vision.feed_forward_length"))
    patch = int(_field(vision_reader, "clip.vision.patch_size", 16))
    merge = int(_field(vision_reader, "clip.vision.spatial_merge_size", 2))
    in_channels = int(_field(vision_reader, "clip.vision.in_channels", 3))

    deepstack_field = vision_reader.fields.get("clip.vision.is_deepstack_layers")
    if deepstack_field is not None:
        # Array fields store one value per part; ``field.data`` indexes them.
        flags = [bool(deepstack_field.parts[i]) for i in deepstack_field.data]
        deepstack_indexes = [i for i, flag in enumerate(flags) if flag]
    else:
        deepstack_indexes = sorted({int(t.name.split(".")[2]) for t in vision_reader.tensors
                                    if t.name.startswith("v.deepstack.")})
    if not deepstack_indexes or any(index >= depth or index < 0 for index in deepstack_indexes):
        raise ValueError(f"Invalid DeepStack layers {deepstack_indexes} for vision depth {depth}")

    num_position_embeddings = None
    for tensor_item in vision_reader.tensors:
        if tensor_item.name in ("v.position_embd.weight", "v.position_embd"):
            # ReaderTensor.shape is ggml ne-order (reversed); data keeps numpy
            # order, so the table is data[num_position_embeddings, hidden].
            num_position_embeddings = int(np.asarray(tensor_item.data).shape[0])
    if num_position_embeddings is None:
        raise ValueError("mmproj missing v.position_embd tensor")

    return {
        "hidden_size": v_hidden, "depth": depth, "num_heads": v_heads,
        "intermediate_size": v_intermediate, "patch_size": patch,
        "spatial_merge_size": merge, "out_hidden_size": hidden,
        "num_position_embeddings": num_position_embeddings,
        "in_channels": in_channels,
        "deepstack_visual_indexes": deepstack_indexes,
    }


def _text_config_from_gguf(reader):
    """Read decoder architecture and vocabulary size from GGUF metadata."""
    hidden = int(_field(reader, "qwen3vl.embedding_length"))
    num_layers = int(_field(reader, "qwen3vl.block_count"))
    num_heads = int(_field(reader, "qwen3vl.attention.head_count"))
    num_kv_heads = int(_field(reader, "qwen3vl.attention.head_count_kv", num_heads))
    intermediate = int(_field(reader, "qwen3vl.feed_forward_length"))
    head_dim = int(_field(reader, "qwen3vl.attention.key_length", hidden // num_heads))
    rope_theta = float(_field(reader, "qwen3vl.rope.freq_base", 5000000.0))
    max_position = int(_field(reader, "qwen3vl.context_length", 32768))
    tokens_field = reader.fields.get("tokenizer.ggml.tokens")
    # parts[-1] is the LAST token string, not the count (its len == len("<pad>")
    # corrupted vocab on single-token-list GGUFs); .data indexes every element.
    vocab_size = len(tokens_field.data) if tokens_field is not None else 151936

    return {
        "hidden_size": hidden, "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim, "intermediate_size": intermediate,
        "vocab_size": vocab_size, "max_position_embeddings": max_position,
        "rope_theta": rope_theta,
        "rope_scaling": {"mrope_section": _mrope_section(head_dim), "rope_type": "default"},
    }


def build_skeleton_from_gguf(gguf_path, mmproj_path, seed=7):
    """Build a random-weight Qwen3VL model from the GGUF pair's metadata.

    Returns ``(model, config)`` (fp16, eager) with the exact architecture of
    the real checkpoint; real weights enter via :func:`gguf_loader` afterwards.
    """
    import torch
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
    )

    reader = GGUFReader(gguf_path)
    vision_reader = GGUFReader(mmproj_path)

    text_config = _text_config_from_gguf(reader)
    config = Qwen3VLConfig(
        text_config=text_config,
        vision_config=_vision_config_from_gguf(vision_reader, text_config["hidden_size"]),
    )
    # pylint: disable=protected-access  # eager switch, mirrors the exporter
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen3VLForConditionalGeneration(config).to(torch.float16).eval()
    return model, config
