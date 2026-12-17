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
"""Insert MsLoraA / MsLoraB / Add branches into a quantized generation graph.

The rewrite runs after quantization. Target nodes must be ``MsQuant*`` matmuls
whose names match q/k/v/o or up/gate/down projections. Attributes use the
official ``custom`` domain and ``group_size`` (not ``Group``). The packed
weight input is inserted after the fixed inputs and before per-layer KV.
"""

import logging
from typing import Dict, List, Optional, Sequence, Set

import onnx
from onnx import TensorProto, helper

from lora.lora_layout import (
    END_TO_END_RANK,
    GROUP_SIZE,
    LORA_WEIGHTS_INPUT,
    load_lora_meta,
    parse_proj_prefix,
    tensor_map,
    validate_ab_shapes,
)

logger = logging.getLogger(__name__)

_LORA_A_ATTRS = ("qw_offset", "scale_offset", "weight_shape", "group_size")
_LORA_B_ATTRS = ("w_offset", "weight_shape")


def _extract_shape(value_info) -> List[int]:
    """Return a tensor shape, using -1 for unknown dimensions."""
    if not value_info.type.HasField("tensor_type") or not value_info.type.tensor_type.HasField("shape"):
        return []
    shape = []
    for dim in value_info.type.tensor_type.shape.dim:
        shape.append(dim.dim_value if dim.HasField("dim_value") else -1)
    return shape


def build_shape_info(graph) -> Dict[str, List[int]]:
    """Map value names to shapes from value_info, inputs, and outputs."""
    shape_info = {}
    for value_info in list(graph.value_info) + list(graph.input) + list(graph.output):
        shape = _extract_shape(value_info)
        if shape:
            shape_info[value_info.name] = shape
    return shape_info


def insert_packed_lora_input(graph, total_bytes: int) -> None:
    """Insert ``lora_weights`` after fixed inputs and before KV inputs."""
    existing = [value_info.name for value_info in graph.input]
    if LORA_WEIGHTS_INPUT in existing:
        raise ValueError("graph already has a lora_weights input")
    insert_at = len(existing)
    for index, name in enumerate(existing):
        if name.startswith("past_key_") or name.startswith("past_val_"):
            insert_at = index
            break
    lora_input = helper.make_tensor_value_info(LORA_WEIGHTS_INPUT, TensorProto.INT8, [int(total_bytes)])
    graph.input.insert(insert_at, lora_input)


def _require_target_nodes(graph, tensors: Dict[str, Dict]) -> Dict[int, str]:
    """Resolve each meta projection to exactly one quantized graph node."""
    prefixes = {name.rsplit("/", 2)[0] for name in tensors}
    matched = set()
    targets = {}
    for index, node in enumerate(graph.node):
        prefix = parse_proj_prefix(node.name)
        if prefix not in prefixes:
            continue
        if node.op_type not in ("MsQuant3N0Group32", "MsQuant4N0Group32") or node.domain != "custom":
            raise ValueError(f"unsupported LoRA target operator {node.domain}::{node.op_type} at {prefix}")
        if prefix in matched:
            raise ValueError(f"LoRA target projection {prefix} is not unique in the graph")
        matched.add(prefix)
        targets[index] = prefix
    missing = prefixes - matched
    if missing:
        raise ValueError(f"LoRA target projections missing from the graph: {sorted(missing)}")
    return targets


def _validate_target_output_types(graph, targets: Dict[int, str]) -> None:
    """Reject declared base output types incompatible with the FP16 LoRA branch."""
    outputs = {graph.node[index].output[0]: prefix for index, prefix in targets.items()}
    for info in list(graph.value_info) + list(graph.output) + list(graph.input):
        if info.name not in outputs or not info.type.HasField("tensor_type"):
            continue
        dtype = info.type.tensor_type.elem_type
        if dtype not in (TensorProto.UNDEFINED, TensorProto.FLOAT16):
            raise ValueError(f"LoRA base output {info.name} at {outputs[info.name]} must be FLOAT16")


def lora_tensor_keys(proj_prefix: str):
    """Return (A weight, A scale, B weight) meta keys for a projection prefix."""
    return (
        f"{proj_prefix}/lora_a/weight",
        f"{proj_prefix}/lora_a/scale",
        f"{proj_prefix}/lora_b/weight",
    )


def _lookup_module(proj_prefix: str, tensors: Dict[str, Dict]) -> Dict[str, Dict]:
    """Resolve one projection's A/B meta entries, failing if any is missing."""
    keys = lora_tensor_keys(proj_prefix)
    missing = [key for key in keys if key not in tensors]
    if missing:
        raise ValueError(f"LoRA meta is missing {missing} for projection {proj_prefix}")
    return {"weight": tensors[keys[0]], "scale": tensors[keys[1]], "b": tensors[keys[2]]}


def _make_fp16_info(name: str, shape: Sequence[int]):
    """Build a FLOAT16 value_info proto."""
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, list(shape))


def _validate_lora_shapes(node, proj_prefix: str, module: Dict[str, Dict],
                          shape_info: Dict[str, List[int]]) -> None:
    """Check adapter dimensions against both graph shapes and quantized weight attributes."""
    validate_ab_shapes(module["weight"]["shape"], module["scale"]["shape"], module["b"]["shape"], GROUP_SIZE)
    if int(module["weight"]["shape"][1]) != END_TO_END_RANK:
        raise ValueError(f"projection {proj_prefix} rank is not {END_TO_END_RANK}")
    features = (module["weight"]["shape"][0], module["b"]["shape"][1])
    weight_shape = next((helper.get_attribute_value(attr) for attr in node.attribute
                         if attr.name == "input1_shape"), None)
    if isinstance(weight_shape, bytes):
        weight_shape = [int(dim) for dim in weight_shape.decode("ascii").split(",")]
    if weight_shape is not None and tuple(weight_shape) != features:
        raise ValueError(f"LoRA A/B features do not match input1_shape at {proj_prefix}")
    for value_name, expected, label in zip((node.input[0], node.output[0]), features, ("A input", "B output")):
        shape = shape_info.get(value_name)
        if shape and shape[-1] > 0:
            if shape[-1] != expected:
                raise ValueError(f"LoRA {label} features do not match graph at {proj_prefix}")
        elif weight_shape is None:
            raise ValueError(f"LoRA {label} features unknown at {proj_prefix}")


def _make_lora_a_node(proj_prefix: str, x_input: str, lora_a_out: str, module: Dict[str, Dict]):
    """Build the MsLoraA node for one projection."""
    return helper.make_node(
        "MsLoraA",
        inputs=[x_input, LORA_WEIGHTS_INPUT],
        outputs=[lora_a_out],
        name=f"{proj_prefix}/MsLoraA",
        domain="custom",
        qw_offset=[int(module["weight"]["offset"])],
        scale_offset=[int(module["scale"]["offset"])],
        weight_shape=[int(dim) for dim in module["weight"]["shape"]],
        group_size=[GROUP_SIZE],
    )


def _make_lora_b_node(proj_prefix: str, lora_a_out: str, lora_b_out: str, module: Dict[str, Dict]):
    """Build the MsLoraB node for one projection."""
    return helper.make_node(
        "MsLoraB",
        inputs=[lora_a_out, LORA_WEIGHTS_INPUT],
        outputs=[lora_b_out],
        name=f"{proj_prefix}/MsLoraB",
        domain="custom",
        w_offset=[int(module["b"]["offset"])],
        weight_shape=[int(dim) for dim in module["b"]["shape"]],
    )


def _register_branch_shape(output_name: str, source_shape, out_features: int,
                           shape_info: Dict[str, List[int]], new_value_infos: List):
    """Propagate a source shape through a LoRA branch and declare the FP16 output."""
    if not source_shape:
        return None
    shape = list(source_shape[:-1]) + [int(out_features)]
    new_value_infos.append(_make_fp16_info(output_name, shape))
    shape_info[output_name] = shape
    return shape


def _validate_lora_b_shape(proj_prefix: str, base_output: str, lora_b_shape,
                           shape_info: Dict[str, List[int]]) -> None:
    """Require the LoRA B output shape to match the original base output shape."""
    base_shape = shape_info.get(base_output, [])
    if base_shape and lora_b_shape:
        if len(base_shape) != len(lora_b_shape):
            raise ValueError(f"LoRA B output shape {lora_b_shape} does not match base {base_shape} at {proj_prefix}")
        if any(base > 0 and lora > 0 and base != lora for base, lora in zip(base_shape, lora_b_shape)):
            raise ValueError(f"LoRA B output shape {lora_b_shape} does not match base {base_shape} at {proj_prefix}")


def _append_lora_branch(node, proj_prefix: str, module: Dict[str, Dict], shape_info: Dict[str, List[int]],
                        new_value_infos: List) -> List:
    """Build MsLoraA, MsLoraB, and Add nodes for one quantized matmul."""
    _validate_lora_shapes(node, proj_prefix, module, shape_info)
    x_input = node.input[0]
    original_output = node.output[0]
    base_output = f"{original_output}_lora_base"
    lora_a_out = f"{original_output}_lora_a"
    lora_b_out = f"{original_output}_lora_b"
    node.output[0] = base_output

    if shape_info.get(original_output):
        shape_info[base_output] = list(shape_info[original_output])

    lora_a = _make_lora_a_node(proj_prefix, x_input, lora_a_out, module)
    lora_a_shape = _register_branch_shape(
        lora_a_out, shape_info.get(x_input), module["weight"]["shape"][1], shape_info, new_value_infos)

    lora_b = _make_lora_b_node(proj_prefix, lora_a_out, lora_b_out, module)
    lora_b_shape = _register_branch_shape(
        lora_b_out, lora_a_shape, module["b"]["shape"][1], shape_info, new_value_infos)
    _validate_lora_b_shape(proj_prefix, base_output, lora_b_shape, shape_info)

    add = helper.make_node(
        "Add",
        inputs=[base_output, lora_b_out],
        outputs=[original_output],
        name=f"{proj_prefix}/LoraAdd",
    )
    _assert_official_attrs(lora_a)
    _assert_official_attrs(lora_b)
    return [node, lora_a, lora_b, add]


def _assert_official_attrs(node) -> None:
    """Reject the unofficial Group attribute and require official names."""
    attr_names = {attr.name for attr in node.attribute}
    if "Group" in attr_names:
        raise ValueError(f"{node.name} uses unofficial attribute Group; export must use group_size")
    if node.op_type == "MsLoraA":
        missing = [name for name in _LORA_A_ATTRS if name not in attr_names]
        if missing:
            raise ValueError(f"{node.name} missing attributes {missing}")
        if node.domain != "custom":
            raise ValueError(f"{node.name} domain must be custom, got {node.domain!r}")
    if node.op_type == "MsLoraB":
        missing = [name for name in _LORA_B_ATTRS if name not in attr_names]
        if missing:
            raise ValueError(f"{node.name} missing attributes {missing}")
        if node.domain != "custom":
            raise ValueError(f"{node.name} domain must be custom, got {node.domain!r}")


def _prepare_lora_graph(graph, tensors: Dict[str, Dict]):
    """Validate target nodes and output shapes before rewriting the graph."""
    targets = _require_target_nodes(graph, tensors)
    _validate_target_output_types(graph, targets)
    shape_info = build_shape_info(graph)
    for index, prefix in targets.items():
        _validate_lora_shapes(graph.node[index], prefix, _lookup_module(prefix, tensors), shape_info)
    return targets, shape_info


def _rewrite_target_nodes(graph, targets: Dict[int, str], tensors: Dict[str, Dict],
                          shape_info: Dict[str, List[int]]):
    """Replace target quantized matmuls with their LoRA branches."""
    used_keys: Set[str] = set()
    new_nodes = []
    new_value_infos = []
    for index, node in enumerate(graph.node):
        if index not in targets:
            new_nodes.append(node)
            continue
        proj_prefix = targets[index]
        module = _lookup_module(proj_prefix, tensors)
        for key in lora_tensor_keys(proj_prefix):
            used_keys.add(key)
        new_nodes.extend(_append_lora_branch(node, proj_prefix, module, shape_info, new_value_infos))
    return new_nodes, new_value_infos, used_keys


def _replace_graph_nodes(graph, new_nodes, new_value_infos) -> None:
    """Publish new value_info declarations and node order into the graph."""
    for value_info in new_value_infos:
        graph.value_info.append(value_info)
    while len(graph.node) > 0:
        graph.node.pop()
    for node in new_nodes:
        graph.node.append(node)


def apply_lora(model: onnx.ModelProto, lora_meta_path: str) -> onnx.ModelProto:
    """Rewrite ``model`` in place and return it."""
    meta = load_lora_meta(lora_meta_path)
    tensors = tensor_map(meta)
    graph = model.graph
    targets, shape_info = _prepare_lora_graph(graph, tensors)
    insert_packed_lora_input(graph, int(meta["total_bytes"]))
    new_nodes, new_value_infos, used_keys = _rewrite_target_nodes(graph, targets, tensors, shape_info)

    unused = [name for name in tensors if name not in used_keys]
    if unused:
        raise ValueError(f"LoRA meta contains unused tensors not present in the graph: {unused}")

    _replace_graph_nodes(graph, new_nodes, new_value_infos)
    logger.info("inserted LoRA branches for %d projections from %s", len(targets), lora_meta_path)
    return model


def apply_lora_file(onnx_path: str, lora_meta_path: str, output_path: Optional[str] = None) -> str:
    """Load an ONNX file, apply LoRA rewrite, and save the result."""
    from utils.onnx_postprocess import _save_onnx

    model = onnx.load(onnx_path)
    model = apply_lora(model, lora_meta_path)
    destination = output_path or onnx_path
    _save_onnx(model, destination)
    return destination
