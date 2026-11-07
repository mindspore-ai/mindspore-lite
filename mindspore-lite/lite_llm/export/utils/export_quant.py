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
"""Export quantized model weights for the NNRT custom-op contract.

Merges the former ``quantize`` / ``packing`` / ``quant_config`` modules:

* ``QuantizationConfig`` / ``ModelConfig`` / ``LiteTurboConfig`` — quantization
  and model-shape configuration consumed by the exporters.
* Pure-Python (NumPy) weight packing kernels (bit-exact ports of the C++
  reference kernels for the Kirin NPU ``MsQuant*`` custom operators).
* ``apply_quant`` / ``quantize_linear_ops`` — graph-level quantization
  (weights + tied lm_head); exporters then expose shared embedding inputs.
"""

import os
from dataclasses import dataclass
import logging
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference

from utils import load_custom_op
from utils.onnx_postprocess import _save_onnx, duplicate_shared_initializers
from utils.quantization import EmbeddingFormat, QuantType, get_quant_preset
from mslite_llm_quant.q3_0 import quantize_q3_0_blocks

S16S4_ACTIVATION_SCALE = 1024.0

logger = logging.getLogger(__name__)


# ─── quantization configuration ────────────────────────────────────────────

class QuantizationConfig:
    """Quantization method configuration for embedding or decoder layers."""

    def __init__(self, quant_method, activation_scale=S16S4_ACTIVATION_SCALE):
        quant_method = QuantType.parse(quant_method)
        self.quant_method = quant_method
        self.activation_scale = activation_scale
        if quant_method is None:
            self.is_quant = False
            self.bits = 0
            self.group_size = 0
            return

        self.is_quant = True
        self.preset = get_quant_preset(quant_method)
        self.bits = self.preset.bits
        self.group_size = self.preset.group_size

    def asdict(self):
        """Return the quantization config as a plain dict (empty when quant is off)."""
        if self.is_quant:
            return {
                "quant_method": self.quant_method.value,
                "bits": self.bits,
                "group_size": self.group_size,
            }
        return {}

    def __repr__(self):
        config = f"<is_quant: {self.is_quant}"
        if self.is_quant:
            config += (
                f", quant_method: {self.quant_method}, bits: {self.bits}, "
                f"group_size: {self.group_size}"
            )
        config += ">"
        return config

    @property
    def embedding_format(self):
        """Identify packed storage independently of the quantization parameters."""
        return self.quant_method.embedding_format if self.is_quant else EmbeddingFormat.FP16


@dataclass
class ModelConfig:
    """Model shape + quantization context consumed by the quantizer."""

    max_length: int
    chunk_size: int
    vocab_size: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    eos_id: int
    embedding_quant: QuantizationConfig
    decoder_quant: QuantizationConfig
    #: Allow encoder graphs without lm_head. Their standalone embedding
    #: tables are quantized separately by the model exporter.
    require_lm_head: bool = True
    # Some architectures use a projected head width that differs from
    # hidden_size / num_attention_heads.
    head_dim: int = 0


@dataclass
class LiteTurboConfig:
    """Sampling / runtime defaults emitted alongside the exported graph.

    The current NNRT executor is greedy (argmax on device); these fields are kept
    for future sampling work and for parity with the reference exporter.
    """

    max_length: int
    chunk_size: int
    vocab_size: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    eos_id: int
    scale_gp_size: int = 32
    embedding_quant: bool = False
    do_sample: bool = True
    temperature: float = 0.3
    top_k: int = 50
    top_p: float = 0.9
    typical_p: float = 1.0
    diversity_penalty: float = 0.0
    repetition_penalty: float = 1.0
    length_penalty: float = 1.0
    random_seed: int = 42

    def asdict(self):
        """Return the sampling/runtime config as a plain dict."""
        return {
            "max_length": self.max_length,
            "chunk_size": self.chunk_size,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "eos_id": self.eos_id,
            "scale_gp_size": self.scale_gp_size,
            "embedding_quant": self.embedding_quant,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "typical_p": self.typical_p,
            "diversity_penalty": self.diversity_penalty,
            "repetition_penalty": self.repetition_penalty,
            "length_penalty": self.length_penalty,
            "random_seed": self.random_seed,
        }


# ─── weight packing kernels (NumPy, bit-exact ports of the C++ reference) ──

def _fp32_to_fp16(f):
    """Faithful port of ggml's ``ggml_compute_fp32_to_fp16`` (round-to-nearest-even).

    We reproduce the exact bit manipulation rather than relying on numpy's
    ``float16`` cast so the scale bytes stay bit-identical to the C++ reference
    for all inputs, including subnormals and signed zero.
    """
    f = np.ascontiguousarray(f, dtype=np.float32)
    w = f.view(np.uint32)

    scale_to_inf = np.array([0x77800000], dtype=np.uint32).view(np.float32)[0]  # 0x1.0p+112
    scale_to_zero = np.array([0x08800000], dtype=np.uint32).view(np.float32)[0]  # 0x1.0p-110

    base = (np.abs(f) * scale_to_inf) * scale_to_zero
    base = base.astype(np.float32, copy=False)

    shl1_w = (w + w).astype(np.uint32)
    sign = w & np.uint32(0x80000000)
    bias = shl1_w & np.uint32(0xFF000000)
    bias = np.where(bias < np.uint32(0x71000000), np.uint32(0x71000000), bias).astype(np.uint32)

    tmp_bits = ((bias >> np.uint32(1)) + np.uint32(0x07800000)).astype(np.uint32)
    base = (tmp_bits.view(np.float32) + base).astype(np.float32, copy=False)

    bits = base.view(np.uint32)
    exp_bits = (bits >> np.uint32(13)) & np.uint32(0x00007C00)
    mantissa_bits = bits & np.uint32(0x00000FFF)
    nonsign = (exp_bits + mantissa_bits).astype(np.uint32)

    result = np.bitwise_or(
        sign >> np.uint32(16),
        np.where(shl1_w > np.uint32(0xFF000000), np.uint32(0x7E00), nonsign).astype(np.uint32),
    )
    return result.astype(np.uint16)


def _signed_max_per_group(xg):
    """Value with the largest absolute magnitude per group (first on ties).

    Mirrors the C++ reduction (``max`` is the signed value whose ``fabsf`` is
    strictly largest; all-zero groups keep the initial ``+0.0f``).
    """
    abs_x = np.abs(xg)
    idx = np.argmax(abs_x, axis=-1)
    max_vals = np.take_along_axis(xg, idx[..., None], axis=-1)[..., 0]
    return np.where(np.abs(max_vals) != 0, max_vals, np.float32(0.0))


def _inverse_scale(max_vals, divisor):
    """Compute ``scale = max / -divisor`` and ``id = scale ? 1/scale : 0``."""
    scale = (max_vals / np.float32(-divisor)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.float32(1.0) / scale
    id_ = np.where(scale != 0, inv, np.float32(0.0)).astype(np.float32)
    return scale, id_


# ---------------------------------------------------------------------------
# W4A8: MsQuant4N0Group128 (group 128, NZ fractal layout, fp32 scales)
# ---------------------------------------------------------------------------
def _q4_n0_nz(x, n, d):
    """Port of ``quantize_row_q4_n_0_nz_reference``.

    ``x`` is the transposed weight ``[N, K]`` flattened; ``n=N``, ``d=K``.
    Returns the packed ``uint8`` buffer: weight bytes in Ascend NZ fractal
    order followed by fp32 scales.
    """
    qk = get_quant_preset(QuantType.W4A8).group_size
    n_factor_q = 64
    fractal_n = 16
    fractal_d = 32
    nb_row = d // qk

    aligned_n = (n + fractal_n - 1) // fractal_n * fractal_n

    xg = x.reshape(n, nb_row, qk)
    max_vals = _signed_max_per_group(xg)  # [n, nb_row]
    scale, id_ = _inverse_scale(max_vals, 8)  # [n, nb_row]

    x_scaled = xg * id_[:, :, None]  # [n, nb_row, 128]
    x_even = x_scaled[..., 0::2]  # [n, nb_row, 64]
    x_odd = x_scaled[..., 1::2]  # [n, nb_row, 64]

    xi0 = np.minimum(15, (x_even + np.float32(8.5)).astype(np.int64)) - 8
    xi1 = np.minimum(15, (x_odd + np.float32(8.5)).astype(np.int64)) - 8
    nib0 = xi0.astype(np.uint8) & 0x0F
    nib1 = xi1.astype(np.uint8) & 0x0F
    packed = nib0 | (nib1 << 4)  # [n, nb_row, 64] -> [n, d//2]

    # NZ fractal: for each 64-row block, layout rows as [d/64, aligned_rows, 32].
    weight_blocks = []
    for nr_n in range(0, n, n_factor_q):
        nr_loop = min(n_factor_q, n - nr_n)
        aligned_nr = (nr_loop + fractal_n - 1) // fractal_n * fractal_n
        block_rows = packed[nr_n:nr_n + nr_loop].reshape(nr_loop, d // 2)
        if nr_loop < aligned_nr:
            block_rows = np.concatenate(
                [block_rows, np.zeros((aligned_nr - nr_loop, d // 2), dtype=np.uint8)], axis=0
            )
        block = block_rows.reshape(aligned_nr, d // 64, fractal_d).transpose(1, 0, 2)
        weight_blocks.append(block.reshape(-1))

    weight_bytes = np.concatenate(weight_blocks) if weight_blocks else np.zeros(0, dtype=np.uint8)

    nb = aligned_n * nb_row
    scale_flat = scale.astype(np.float32).T.reshape(-1)  # [nb_row, n] -> j-major
    if scale_flat.size < nb:
        scale_flat = np.concatenate([scale_flat, np.zeros(nb - scale_flat.size, dtype=np.float32)])
    scale_bytes = scale_flat.view(np.uint8).reshape(-1)

    return np.concatenate([weight_bytes, scale_bytes])


# ---------------------------------------------------------------------------
# W2A16: MsQuant2N0Group32 (group 32, fp16 scales)
# ---------------------------------------------------------------------------
def _q2_n0(x, n, d):
    """Port of ``quantize_Q2_N_0_reference``.

    ``x`` is the transposed weight ``[N, K]`` flattened; ``n=N``, ``d=K``.
    Returns the packed ``uint8`` buffer: ``n*d/4`` weight bytes followed by
    ``n*d/32`` fp16 scales (``n*d/16`` bytes).
    """
    qk = get_quant_preset(QuantType.W2A16).group_size
    nb = n * d // qk
    xg = x.reshape(nb, qk)

    max_vals = _signed_max_per_group(xg)
    scale, id_ = _inverse_scale(max_vals, 2)

    xs = (xg * id_[:, None]).reshape(nb, 4, 8)  # element z*8+j
    xii = np.minimum(3, (xs + np.float32(2.5)).astype(np.int64)).astype(np.uint8)  # [nb, 4, 8]

    packed = xii[:, 0, :] | (xii[:, 1, :] << 2) | (xii[:, 2, :] << 4) | (xii[:, 3, :] << 6)
    weight_bytes = packed.reshape(-1)  # [nb, 8] -> nb*8

    scale_bytes = _fp32_to_fp16(scale).view(np.uint8).reshape(-1)
    return np.concatenate([weight_bytes, scale_bytes])


# ---------------------------------------------------------------------------
# Public wrappers: identical signatures/return dtypes to the original ctypes
# wrappers, minus the .so loading.
# ---------------------------------------------------------------------------
def _ceil(x, y):
    return (x + y - 1) // y * y


def quantize_weight_g128_4bit_nz(weight):
    """W4A8 weight quantize, 4 bits, symmetric, group size=128."""
    k, n = weight.shape  # [K, N]
    x = weight.T.astype(np.float32).reshape(-1)  # [N, K] flattened
    out = _q4_n0_nz(x, n, k)
    preset = get_quant_preset(QuantType.W4A8)
    length = _ceil(n, 16) * (k // 2 + k // preset.group_size * preset.scale_encoding.byte_size)
    return _pad_to_length(out, length).view(np.uint8)


def quantize_weight_g32_2bit_nd(weight):
    """W2A16 weight quantization, group size=32."""
    k, n = weight.shape  # [K, N]
    x = weight.T.astype(np.float32).reshape(-1)  # [N, K] flattened
    out = _q2_n0(x, n, k)
    preset = get_quant_preset(QuantType.W2A16)
    length = _ceil(n, 16) * (k // 4 + k // preset.group_size * preset.scale_encoding.byte_size)
    return _pad_to_length(out, length)


def _pad_to_length(out, length):
    if out.size < length:
        out = np.concatenate([out, np.zeros(length - out.size, dtype=np.uint8)])
    return out


# ─── graph-level quantization ──────────────────────────────────────────────

def _set_custom_output_shape(graph, value_infos, name, shape):
    """Update existing graph outputs/intermediates without duplicate value_info."""
    value_info = helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
    if name in value_infos:
        for existing in value_infos[name]:
            existing.type.CopyFrom(value_info.type)
    else:
        graph.value_info.append(value_info)
        value_infos[name] = [graph.value_info[-1]]


def _quantized_linear_output_shape(node, shape):
    """Resolve a linear's output width only when its input width agrees."""
    weight_shape = next((attr.s.decode() for attr in node.attribute
                         if attr.name == "input1_shape"), None)
    if weight_shape is None:
        return None
    weight_in, weight_out = map(int, weight_shape.split(","))
    return shape[:-1] + [weight_out] if shape[-1] == weight_in else None


def _quantized_graph_shapes(graph):
    """Collect existing value metadata and concrete shapes from the graph."""
    value_infos = {}
    for value_info in (*graph.input, *graph.value_info, *graph.output):
        value_infos.setdefault(value_info.name, []).append(value_info)
    known_shapes = {initializer.name: list(initializer.dims) for initializer in graph.initializer}
    for name, entries in value_infos.items():
        dimensions = entries[0].type.tensor_type.shape.dim
        if dimensions and all(dimension.HasField("dim_value") for dimension in dimensions):
            known_shapes[name] = [dimension.dim_value for dimension in dimensions]
    return value_infos, known_shapes


def _annotate_quantized_linear_shapes(graph):
    """Annotate concrete MsQuant outputs and their directly connected bias Adds.

    A linear maps [..., K] to [..., N]. Resolve only that rule here; standard
    ONNX inference handles other operators. Pending nodes allow quantized
    graphs whose nodes have not yet been sorted topologically.
    """
    value_infos, known_shapes = _quantized_graph_shapes(graph)
    quant_outputs = {node.output[0] for node in graph.node if node.op_type == "MsQuant4N0Group32"}
    pending = []
    for node in graph.node:
        if node.op_type == "MsQuant4N0Group32":
            pending.append(node)
        elif node.op_type == "Add" and node.input[0] in quant_outputs and node.output[0] not in known_shapes:
            pending.append(node)
    while pending:
        unresolved = []
        for node in pending:
            shape = known_shapes.get(node.input[0])
            if not shape:
                unresolved.append(node)
                continue
            if node.op_type == "Add":
                other = known_shapes.get(node.input[1])
                if other is None:
                    continue
                shape = list(np.broadcast_shapes(shape, other))
            else:
                shape = _quantized_linear_output_shape(node, shape)
            if shape is None:
                continue
            known_shapes[node.output[0]] = shape
            _set_custom_output_shape(graph, value_infos, node.output[0], shape)
        if len(unresolved) == len(pending):
            break
        pending = unresolved


def custom_op_infer_shape(graph, chunk_size, max_seq_len, num_kv_heads, num_q_heads, dim, is_prefill):
    """Infer shapes for the custom operators before and after quantization."""
    _annotate_quantized_linear_shapes(graph)
    value_infos = {}
    for value_info in (*graph.input, *graph.value_info, *graph.output):
        value_infos.setdefault(value_info.name, []).append(value_info)
    seq_len = chunk_size if is_prefill else 1
    query_shape = [1, num_q_heads, seq_len, dim]
    cache_shape = [1, num_kv_heads, max_seq_len, dim]

    for node in graph.node:
        if node.op_type == "MsScatterND":
            shapes = [cache_shape]
        elif node.op_type in ["MsRmsNorm", "MsAddRmsNorm"]:
            # Qwen3's per-head norms preserve BSND, not flattened hidden states.
            source = value_infos.get(node.input[0]) or value_infos.get(node.output[0])
            if source and source[0].type.tensor_type.HasField("shape"):
                shape = [
                    dimension.dim_value if dimension.HasField("dim_value") else dimension.dim_param
                    for dimension in source[0].type.tensor_type.shape.dim
                ]
            else:
                shape = [1, seq_len, num_q_heads * dim]
            shapes = [shape] * len(node.output)
        elif node.op_type == "MsRotaryPosEmb":
            shapes = [query_shape, [1, num_kv_heads, seq_len, dim]]
        elif node.op_type == "MsTransRopeScatterNDUpdate":
            shapes = [query_shape, cache_shape, cache_shape]
        elif node.op_type == "MsAttention":
            shapes = [query_shape]
        elif node.op_type == "MsGroupMatmul":
            if node.attribute[0].name == "trans_b" and node.attribute[0].s.lower() == b"true":
                shapes = [[1, num_q_heads, seq_len, max_seq_len]]
            else:
                shapes = [query_shape]
        else:
            continue
        for output_name, shape in zip(node.output, shapes):
            _set_custom_output_shape(graph, value_infos, output_name, shape)


def load_q2_constant():
    """Return the fixed weight-reorder table used by W2A16 (2-bit) packing."""
    return np.array(
        [
            0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
            32, 48, 33, 49, 34, 50, 35, 51, 36, 52, 37, 53, 38, 54, 39, 55,
            64, 80, 65, 81, 66, 82, 67, 83, 68, 84, 69, 85, 70, 86, 71, 87,
            96, 112, 97, 113, 98, 114, 99, 115, 100, 116, 101, 117, 102, 118, 103, 119,
            8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31,
            40, 56, 41, 57, 42, 58, 43, 59, 44, 60, 45, 61, 46, 62, 47, 63,
            72, 88, 73, 89, 74, 90, 75, 91, 76, 92, 77, 93, 78, 94, 79, 95,
            104, 120, 105, 121, 106, 122, 107, 123, 108, 124, 109, 125, 110, 126, 111, 127,
        ],
        dtype=np.uint8,
    )


def get_shape_info(graph):
    """Collect shapes from graph inputs and intermediate tensors."""
    shape_info = {}
    for value_info in [*graph.input, *graph.value_info]:
        tensor_type = value_info.type.tensor_type
        shape = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                shape.append(dim.dim_value)
            else:
                shape.append(dim.dim_param)
        if len(shape) != 0:
            shape_info[value_info.name] = shape
    return shape_info


def quant_node_4bit_gp32(shape_info, origin_node, initializers):
    """W4A16 quantization (MsQuant4N0Group32)."""
    quant_op_class = load_custom_op("MsQuant4N0Group32")

    new_node_list = []
    new_initializer_list = []
    weight_name = origin_node.input[1]
    weight_init = initializers[weight_name]
    weight_data = onnx.numpy_helper.to_array(weight_init)
    weight_shape = weight_data.shape
    quantized_weight = quant_op_class.quantize_weight_g32_4bit(weight_data)
    quant_weight_name = weight_name + "_quant"
    quant_weight_init = onnx.numpy_helper.from_array(quantized_weight, quant_weight_name)
    new_initializer_list.append(quant_weight_init)

    input_name = origin_node.input[0]
    if input_name not in shape_info:
        # Oversized skeletons quantize without prior shape inference; the
        # activation shape is not consumed here (weight shapes come from the
        # initializer), so this is advisory only.
        logger.warning("No shape info for %s input; quantizing on weight shape", origin_node.name)

    quant_linear_node = helper.make_node(
        get_quant_preset(QuantType.Q4_0).operator,
        inputs=[input_name, quant_weight_name],
        outputs=[origin_node.output[0]],
        input1_shape=f"{weight_shape[0]},{weight_shape[1]}",
        name=origin_node.name + "_quant",
        domain="custom",
    )
    new_node_list.append(quant_linear_node)
    return new_node_list, new_initializer_list


def quant_node_3bit_gp32(shape_info, origin_node, initializers):
    """Quantize decoder weights via lite_llm Q3_0 + op offline_reorder."""
    weight_name = origin_node.input[1]
    weight = onnx.numpy_helper.to_array(initializers[weight_name])
    if origin_node.input[0] not in shape_info:
        raise ValueError(f"Can not get input shape of {origin_node.name}.")
    blocks = quantize_q3_0_blocks(weight)
    adapter = load_custom_op(get_quant_preset(QuantType.Q3_0).operator)
    _, packed = adapter.offline_reorder([None, blocks], list(weight.shape))
    packed = np.ascontiguousarray(packed.detach().cpu().numpy() if hasattr(packed, "detach") else packed)
    packed_name = weight_name + "_quant"
    node = helper.make_node(
        get_quant_preset(QuantType.Q3_0).operator,
        inputs=[origin_node.input[0], packed_name],
        outputs=[origin_node.output[0]],
        input1_shape=list(weight.shape),
        name=origin_node.name + "_quant",
        domain="custom",
    )
    return [node], [onnx.numpy_helper.from_array(packed, packed_name)]


def quant_node_4bit(shape_info, origin_node, initializers):
    """W4A8 quantization (MsQuant4N0Group128)."""
    new_node_list = []
    new_initializer_list = []
    weight_name = origin_node.input[1]
    weight_init = initializers[weight_name]
    weight_data = onnx.numpy_helper.to_array(weight_init)
    weight_shape = weight_data.shape
    quantized_weight = quantize_weight_g128_4bit_nz(weight_data)
    quant_weight_name = weight_name + "_quant"
    quant_weight_init = onnx.numpy_helper.from_array(quantized_weight, quant_weight_name)
    new_initializer_list.append(quant_weight_init)

    input_name = origin_node.input[0]
    quant_act_name = input_name + "_quant"
    quant_act_node = helper.make_node(
        "MsFloatCastInt", inputs=[input_name], outputs=[quant_act_name], name=quant_act_name, domain="custom"
    )
    new_node_list.append(quant_act_node)

    if input_name not in shape_info:
        logger.warning("No shape info for %s input; quantizing on weight shape", origin_node.name)

    quant_linear_node = helper.make_node(
        get_quant_preset(QuantType.W4A8).operator,
        inputs=[quant_act_name, quant_weight_name],
        outputs=[origin_node.output[0]],
        input1_shape=f"{weight_shape[0]},{weight_shape[1]}",
        name=origin_node.name + "_quant",
        domain="custom",
    )
    new_node_list.append(quant_linear_node)
    return new_node_list, new_initializer_list


def quant_node_2bit(shape_info, origin_node, initializers, q2_v):
    """W2A16 quantization (MsQuant2N0Group32)."""
    new_node_list = []
    new_initializer_list = []
    weight_name = origin_node.input[1]
    weight_init = initializers[weight_name]
    weight_data = onnx.numpy_helper.to_array(weight_init)
    weight_shape = weight_data.shape

    quantized_weight = quantize_weight_g32_2bit_nd(weight_data)
    quant_weight_name = weight_name + "_quant"
    quant_weight_init = onnx.numpy_helper.from_array(
        np.frombuffer(quantized_weight.tobytes() + q2_v.tobytes(), np.uint8), quant_weight_name
    )
    new_initializer_list.append(quant_weight_init)

    input_name = origin_node.input[0]
    if input_name not in shape_info:
        # Oversized skeletons quantize without prior shape inference; the
        # activation shape is not consumed here (weight shapes come from the
        # initializer), so this is advisory only.
        logger.warning("No shape info for %s input; quantizing on weight shape", origin_node.name)

    quant_linear_node = helper.make_node(
        get_quant_preset(QuantType.W2A16).operator,
        inputs=[origin_node.input[0], quant_weight_name],
        outputs=[origin_node.output[0]],
        input1_shape=f"{weight_shape[0]},{weight_shape[1]}",
        name=origin_node.name + "_quant",
        domain="custom",
    )
    new_node_list.append(quant_linear_node)
    return new_node_list, new_initializer_list


def _find_lmhead_matmul(graph):
    """Locate the lm_head MatMul node.

    Matches by node name first (torch export naming ``/lm_head/MatMul``, and the
    quantized ``MsQuant*`` variant keeps that name with a ``_quant`` suffix), then
    by the weight initializer name containing ``lm_head`` (robust to renaming).
    """
    initializer_names = {init.name for init in graph.initializer}
    lmhead_quant_ops = {"MsQuant4N0Group32", "MsQuant4N0Group128", "MsQuant2N0Group32", "MsMatmulS16S4"}
    for node in graph.node:
        if node.op_type not in ["MatMul", *lmhead_quant_ops]:
            continue
        if "/lm_head/MatMul" in node.name or "lm_head" in node.name:
            return node
        if len(node.input) > 1 and node.input[1] in initializer_names and "lm_head" in node.input[1]:
            return node
    return None


def _validate_shared_s16s4_weight(head, initializers):
    """Validate the packed head layout required by CPU embedding lookup."""
    activation_scale = onnx.numpy_helper.to_array(initializers[head.input[1]])
    if activation_scale.size != 1 or not np.isfinite(activation_scale).all() or activation_scale.item() <= 0:
        raise ValueError("Shared S16S4 embedding requires a finite positive activation scale")
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in head.attribute}
    hidden, vocab = attrs["w_shape"]
    if hidden % S16S4_GROUP_SIZE or vocab % S16S4_N_TILE or attrs.get("group_size") != S16S4_GROUP_SIZE:
        raise ValueError("Shared S16S4 embedding requires Group128 and aligned dimensions")
    if list(initializers[head.input[2]].dims) != [vocab, hidden // 2]:
        raise ValueError("Unexpected packed S16S4 weight shape")
    if list(initializers[head.input[4]].dims) != [vocab // S16S4_N_TILE, hidden // S16S4_GROUP_SIZE, S16S4_N_TILE, 2]:
        raise ValueError("Unexpected S16S4 scale record shape")


@dataclass
class EmbeddingAsset:
    """Shared embedding payload, with buffers in file serialization order."""

    quant_type: Optional[QuantType]
    logical_shape: tuple[int, int]
    buffers: list[np.ndarray]

    def save(self, output_path):
        """Write the graph's existing payload without quantizing it again."""
        with open(output_path, "wb") as stream:
            for buffer in self.buffers:
                buffer.tofile(stream)


def _apply_shared_s16s4_weight(model):
    """Move packed head weights/scales from constants to two runtime inputs."""
    heads = [node for node in model.graph.node if node.op_type == "MsMatmulS16S4" and "lm_head" in node.name]
    if len(heads) != 1:
        raise ValueError("Expected exactly one S16S4 LM head")
    head = heads[0]
    initializers = {value.name: value for value in model.graph.initializer}
    _validate_shared_s16s4_weight(head, initializers)
    parameters = [(2, "embedding_weight"), (4, "embedding_scale")]
    inputs = []
    removed = set()
    buffers = []
    for index, name in parameters:
        value = initializers[head.input[index]]
        if value.data_type != onnx.TensorProto.INT8:
            raise ValueError("S16S4 shared parameters must be INT8 byte tensors")
        buffers.append(onnx.numpy_helper.to_array(value))
        inputs.append(helper.make_tensor_value_info(name, value.data_type, list(value.dims)))
        removed.add(value.name)
        head.input[index] = name
    # Sharing a constant with a different consumer would need a separate binding.
    if any(name in removed for node in model.graph.node for name in node.input):
        raise ValueError("Head parameters unexpectedly used by another node")
    remaining = [value for value in model.graph.initializer if value.name not in removed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(remaining)
    original = list(model.graph.input)
    del model.graph.input[:]
    model.graph.input.extend(original[:6] + inputs + original[6:])
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in head.attribute}
    hidden, vocab = attrs["w_shape"]
    return EmbeddingAsset(QuantType.S16S4, (vocab, hidden), buffers)


def apply_shared_weight(model):
    """Replace the tied lm_head weight with the ``embedding_weight`` graph input.

    Inserts the input at index 6 so the final input order is the NNRT contract:
    [valid_seq_len, lmhead_idx, rope_cos, rope_sin, inputs_embeds, attention_mask,
    embedding_weight] + past_key_i/past_val_i.
    S16S4 also inserts embedding_scale at index 7. Returns an EmbeddingAsset
    containing the removed weights/scales in embedding file layout.
    """
    graph = model.graph
    node = _find_lmhead_matmul(graph)
    if node is None:
        raise ValueError("lm_head MatMul node not found; cannot apply shared embedding weight")

    if node.op_type == "MsMatmulS16S4":
        return _apply_shared_s16s4_weight(model)

    quant_types = {
        "MsQuant4N0Group32": QuantType.Q4_0,
        "MsQuant4N0Group128": QuantType.W4A8,
        "MsQuant2N0Group32": QuantType.W2A16,
    }
    quant_type = quant_types.get(node.op_type)
    is_quant = quant_type is not None

    weight_name = node.input[1]
    for init in graph.initializer:
        if init.name != weight_name:
            continue

        weight_data = onnx.numpy_helper.to_array(init)

        if is_quant:
            attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
            hidden, vocab = map(int, attrs["input1_shape"].decode("ascii").split(","))
            asset = EmbeddingAsset(quant_type, (vocab, hidden), [weight_data])
            embedding_input = helper.make_tensor_value_info("embedding_weight", TensorProto.UINT8, weight_data.shape)
        else:
            embedding_weight = np.ascontiguousarray(weight_data.T, dtype=np.float16)
            asset = EmbeddingAsset(None, embedding_weight.shape, [embedding_weight])
            embedding_input = helper.make_tensor_value_info(
                "embedding_weight", TensorProto.FLOAT16, weight_data.T.shape
            )

        node_input = "embedding_weight"
        if not is_quant:
            transpose_node = helper.make_node(
                "Transpose",
                inputs=["embedding_weight"],
                outputs=["embedding_weight_transpose"],
                perm=[1, 0],
                name="embedding_weight_transpose",
            )
            node_input = "embedding_weight_transpose"
            graph.node.append(transpose_node)

        node.input[1] = node_input
        graph.input.insert(6, embedding_input)
        graph.initializer.remove(init)
        return asset
    raise ValueError(f"lm_head weight initializer '{weight_name}' not found")


def _quantize_linear_node(node, config, shape_info, initializers, q2_constant):
    """Pack the weight initializer for one static MatMul."""
    method = config.quant_method
    if method == QuantType.W4A8:
        return quant_node_4bit(shape_info, node, initializers)
    if method == QuantType.W2A16:
        return quant_node_2bit(shape_info, node, initializers, q2_constant)
    if method == QuantType.Q4_0:
        return quant_node_4bit_gp32(shape_info, node, initializers)
    if method == QuantType.Q3_0:
        return quant_node_3bit_gp32(shape_info, node, initializers)
    if method == QuantType.S16S4:
        return quant_node_s16s4(node, initializers, config.activation_scale)
    raise RuntimeError(f"quant method: {method} not supported")


def _collect_quantized_linears(graph, lmhead, embedding_config, decoder_config):
    """Quantize static decoder MatMuls and track missing activation shapes."""
    shape_info = get_shape_info(graph)
    initializers = {init.name: init for init in graph.initializer}
    q2_constant = None
    methods = (getattr(embedding_config, "quant_method", None), getattr(decoder_config, "quant_method", None))
    if QuantType.W2A16 in methods:
        q2_constant = load_q2_constant()

    nodes = []
    weights = []
    replaced = set()
    skip_slim = False
    if lmhead is not None and embedding_config.is_quant:
        if embedding_config.quant_method == QuantType.Q3_0:
            raise RuntimeError(f"quant method: {embedding_config.quant_method} not supported")
        head_nodes, head_weights = _quantize_linear_node(
            lmhead, embedding_config, shape_info, initializers, q2_constant
        )
        nodes.extend(head_nodes)
        weights.extend(head_weights)
        replaced.add(id(lmhead))

    # Keep these references alive so protobuf wrapper identities stay stable.
    original_nodes = list(graph.node)
    for node in original_nodes:
        if node.op_type != "MatMul" or node is lmhead:
            continue
        if node.input[1] not in initializers:
            # Preserve the original order of dynamic attention MatMuls.
            nodes.append(node)
        else:
            quant_nodes, quant_weights = _quantize_linear_node(
                node, decoder_config, shape_info, initializers, q2_constant
            )
            nodes.extend(quant_nodes)
            weights.extend(quant_weights)
            skip_slim = skip_slim or node.input[0] not in shape_info
        replaced.add(id(node))

    nodes.extend(node for node in original_nodes if id(node) not in replaced)
    return nodes, weights, skip_slim


def quantize_linear_ops(model, embedding_quant_config, decoder_quant_config, require_lm_head=True):
    """Quantize decoder Linear weights and the lm_head (tied embedding).

    With ``require_lm_head=False`` (embedding-task graphs, vision tower), a
    missing lm_head skips its quantization while ordinary Linears still quantize.
    """
    graph = model.graph
    lmhead = _find_lmhead_matmul(graph)
    if lmhead is None and require_lm_head:
        raise ValueError("lm_head MatMul node not found for quantization")

    nodes, weights, skip_slim = _collect_quantized_linears(
        graph, lmhead, embedding_quant_config, decoder_quant_config
    )
    quantized_names = {weight.name for weight in weights}
    weights.extend(init for init in graph.initializer if f"{init.name}_quant" not in quantized_names)
    new_graph = helper.make_graph(
        nodes, graph.name, graph.input, graph.output, weights, value_info=graph.value_info,
    )
    new_model = onnx.ModelProto()
    new_model.CopyFrom(model)
    new_model.graph.CopyFrom(new_graph)
    if not any(opset.domain == "custom" for opset in new_model.opset_import):
        new_model.opset_import.append(helper.make_opsetid("custom", 1))

    new_model = _optimize_quantized_graph(new_model, skip_slim=skip_slim)
    duplicate_shared_initializers(new_model)
    return new_model


def infer_shape(model, chunk_size, max_seq_len, num_kv_heads, num_q_heads, dim, is_prefill=True):
    """Run custom-op shape inference, then standard ONNX shape inference."""
    custom_op_infer_shape(model.graph, chunk_size, max_seq_len, num_kv_heads, num_q_heads, dim, is_prefill)
    model = shape_inference.infer_shapes(model)
    return model


def _has_external_data(model):
    """Return whether any initializer payload is stored outside the protobuf."""
    return any(initializer.data_location == TensorProto.EXTERNAL for initializer in model.graph.initializer)


def _optimize_quantized_graph(model, skip_slim=False):
    """Run optional slim without losing traced I/O or intermediate shapes.

    Missing activation shapes can make slim delete live bias Adds. Keep such
    graphs intact, and fall back to the original graph if slim fails or empties it.
    """
    from onnxslim import slim

    if skip_slim:
        logger.warning("Missing quantized Linear input shapes; skipping post-quant slim")
        return model
    inputs = [value.SerializeToString() for value in model.graph.input]
    outputs = [value.SerializeToString() for value in model.graph.output]
    shapes = {value.name: value.SerializeToString() for value in model.graph.value_info}
    try:
        optimized = slim(model, no_shape_infer=True)
        if not optimized.graph.node:
            logger.warning("onnxslim returned an empty graph; keeping pre-slim graph")
            return model
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("onnxslim failed (%s); keeping pre-slim graph", exc)
        return model

    model.graph.CopyFrom(optimized.graph)
    # Public I/O is a traced contract, not an optimization result.
    del model.graph.input[:]
    del model.graph.output[:]
    for blob in inputs:
        model.graph.input.add().ParseFromString(blob)
    for blob in outputs:
        model.graph.output.add().ParseFromString(blob)
    for value in model.graph.value_info:
        if not value.type.tensor_type.shape.dim and value.name in shapes:
            value.ParseFromString(shapes[value.name])
    return model


def apply_quant(input_model, output_model, model_config: ModelConfig):
    """Quantize and save weights + lm_head; callers then apply shared weights.

    Shape inference runs before external tensor payloads are loaded so large
    models do not exceed protobuf's in-memory size limit during inference
    (oversized fp16 skeletons are always saved with external data, so the
    structure-only proto stays small).  A second inference pass after
    quantization annotates the MsQuant outputs on the now-small graph.
    """
    model = onnx.load(input_model, load_external_data=False)

    kv_heads = model_config.num_key_value_heads
    q_heads = model_config.num_attention_heads
    head_dim = getattr(model_config, "head_dim", 0) or (
        model_config.hidden_size // model_config.num_attention_heads
    )
    model = infer_shape(
        model, model_config.chunk_size, model_config.max_length, kv_heads, q_heads, head_dim
    )

    if _has_external_data(model):
        onnx.external_data_helper.load_external_data_for_model(
            model, os.path.dirname(os.path.abspath(input_model))
        )

    model = quantize_linear_ops(
        model, model_config.embedding_quant, model_config.decoder_quant,
        getattr(model_config, "require_lm_head", True)
    )
    # The second inference pass annotates the MsQuant outputs (omg's engine
    # cannot infer custom-op shapes); only a quantized graph carries them.
    quant_configs = (c for c in (model_config.embedding_quant, model_config.decoder_quant)
                     if c is not None)
    if any(getattr(cfg, "is_quant", False) for cfg in quant_configs):
        model = infer_shape(
            model, model_config.chunk_size, model_config.max_length, kv_heads, q_heads, head_dim
        )

    _save_onnx(model, output_model)
    return output_model


S16S4_GROUP_SIZE = get_quant_preset(QuantType.S16S4).group_size
S16S4_N_TILE = 128
S16S4_K_TILE = 64


def unpack_s16s4_nz(packed, k, n):
    """Decode the physical NZ bytes into signed-S4 [K,N] values."""
    packed = np.ascontiguousarray(packed, dtype=np.int8)
    if packed.size != n * k // 2:
        raise ValueError(f"packed size {packed.size} does not match K={k}, N={n}")
    raw = packed.view(np.uint8).reshape(-1)
    reordered = np.empty(k * n, dtype=np.uint8)
    reordered[0::2] = raw & np.uint8(0x0F)
    reordered[1::2] = raw >> np.uint8(4)
    signed = ((reordered.astype(np.int8) << 4) >> 4).reshape((
        n // S16S4_N_TILE,
        k // S16S4_K_TILE,
        S16S4_N_TILE // 16,
        16,
        S16S4_K_TILE,
    ))
    return np.ascontiguousarray(
        signed.transpose(0, 2, 3, 1, 4).reshape(n, k).T
    )


def quantize_weight_s16s4_rtn128(weight, activation_scale=S16S4_ACTIVATION_SCALE):
    """Materialize one FP16/FP32 [K,N] projection for MsMatmulS16S4."""
    weight = np.ascontiguousarray(weight)
    if weight.ndim != 2:
        raise ValueError("weight must be rank-2 [K,N]")
    k, n = weight.shape
    if k % S16S4_GROUP_SIZE or n % S16S4_N_TILE:
        raise ValueError(
            f"MsMatmulS16S4 requires K%128=0 and N%128=0: {(k, n)}"
        )
    if not np.isfinite(weight).all():
        raise ValueError("weight contains NaN or infinity")
    if not np.isfinite(activation_scale) or not 0 < activation_scale <= float(np.finfo(np.float16).max):
        raise ValueError("S16S4 activation scale must be positive and representable in FP16")
    scale_fp16 = np.float16(activation_scale)
    if float(scale_fp16) != activation_scale:
        raise ValueError("S16S4 activation scale must be exactly representable in FP16")

    weight_nk = weight.T.astype(np.float32, copy=False)
    groups = k // S16S4_GROUP_SIZE
    grouped = weight_nk.reshape(n, groups, S16S4_GROUP_SIZE)
    signed_max = _signed_max_per_group(grouped)
    scales_ng, inverse_ng = _inverse_scale(signed_max, 8)
    quantized = np.minimum(
        15, (grouped * inverse_ng[..., None] + np.float32(8.5)).astype(np.int64)
    ) - 8
    weight_nk_s4 = np.ascontiguousarray(quantized.reshape(n, k), dtype=np.int8)
    scales_gn = np.ascontiguousarray(scales_ng.T, dtype=np.float16)
    # FP16 is the kernel's external scale representation. Bias must compensate
    # the same rounded values, including subnormal rounding, rather than FP32 originals.
    with np.errstate(over="ignore", under="ignore"):
        effective_scales = (scales_gn.astype(np.float32) / np.float32(scale_fp16)).astype(np.float16)
    if not np.isfinite(effective_scales).all():
        raise ValueError("S16S4 effective scales overflow FP16")
    adapter = load_custom_op("MsMatmulS16S4")
    x_scale = np.array([scale_fp16], dtype=np.float16)
    packed = np.empty((n, k // 2), dtype=np.int8)
    bias = np.empty(n, dtype=np.float16)
    scale_records = np.empty((n // S16S4_N_TILE, groups, S16S4_N_TILE, 2), dtype=np.int8)
    # Bound the plugin's FP64 bias scratch while producing one complete head.
    reorder_rows = 8192
    for start in range(0, n, reorder_rows):
        end = min(start + reorder_rows, n)
        with np.errstate(over="ignore"):
            _, _, block_weight, block_bias, block_scale = adapter.offline_reorder(
                [None, x_scale, weight_nk_s4[start:end].T,
                 np.zeros(end - start, dtype=np.float16), effective_scales[:, start:end]],
                (k, end - start), S16S4_GROUP_SIZE,
            )
        packed[start:end] = block_weight
        bias[start:end] = block_bias
        scale_records[start // S16S4_N_TILE:end // S16S4_N_TILE] = block_scale
    if not np.isfinite(bias).all():
        raise ValueError("S16S4 activation scale causes FP16 correction bias overflow")
    if not np.array_equal(unpack_s16s4_nz(packed, k, n).T, weight_nk_s4):
        raise RuntimeError("internal S16S4 pack/unpack verification failed")
    return {
        "w": packed,
        "bias": np.ascontiguousarray(bias),
        "w_scale": scale_records,
        "x_scale": x_scale,
        "weight_s4": weight_nk_s4,
        "scales": scales_gn,
    }


def quant_node_s16s4(origin_node, initializers, activation_scale=S16S4_ACTIVATION_SCALE):
    """RTN Group128 S16S4 quantization for one decoder MatMul."""
    weight_name = origin_node.input[1]
    weight_data = onnx.numpy_helper.to_array(initializers[weight_name])
    if weight_data.ndim != 2:
        raise ValueError(f"{origin_node.name}: weight must be rank-2")
    k_dim, n_dim = weight_data.shape
    materialized = quantize_weight_s16s4_rtn128(weight_data, activation_scale)

    packed_name = weight_name + "_quant"
    x_scale_name = weight_name + "_s16s4_x_scale"
    bias_name = weight_name + "_s16s4_bias"
    w_scale_name = weight_name + "_s16s4_w_scale"
    new_initializers = [
        onnx.numpy_helper.from_array(materialized["x_scale"], x_scale_name),
        onnx.numpy_helper.from_array(materialized["w"], packed_name),
        onnx.numpy_helper.from_array(materialized["bias"], bias_name),
        onnx.numpy_helper.from_array(materialized["w_scale"], w_scale_name),
    ]
    node = helper.make_node(
        get_quant_preset(QuantType.S16S4).operator,
        inputs=[
            origin_node.input[0],
            x_scale_name,
            packed_name,
            bias_name,
            w_scale_name,
        ],
        outputs=[origin_node.output[0]],
        w_shape=[int(k_dim), int(n_dim)],
        group_size=S16S4_GROUP_SIZE,
        name=origin_node.name + "_quant",
        domain="custom",
    )
    return [node], new_initializers
