# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Lower the draft encoder's traced FP32 RMSNorm to the NNRT custom operator.

OMG's generic square/reduction path can fail dynamic argument patching when
merged behind the target. MsRmsNorm also avoids that path's large reduction
errors. Its FP16 scaling is not bit-identical to the unfused FP32 expression;
this lowering affects draft proposals, never target verification logits.
"""

import math

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _attribute(node, name, default=None):
    return next((helper.get_attribute_value(attr) for attr in node.attribute if attr.name == name), default)


def _has_arity(node, count):
    """Return whether the node has the expected fan-in and a single output."""
    return len(node.input) == count and len(node.output) == 1


def _producer(producers, name, kind, count):
    node = producers.get(name)
    if node is None:
        raise ValueError("not the traced encoder RMSNorm pattern")
    if node.domain or node.op_type != kind:
        raise ValueError("not the traced encoder RMSNorm pattern")
    if not _has_arity(node, count):
        raise ValueError("not the traced encoder RMSNorm pattern")
    return node


def _is_fp16_cast(node):
    """Return whether the node is the traced cast to FP16."""
    return not node.domain and node.op_type == "Cast" and _attribute(node, "to") == onnx.TensorProto.FLOAT16


def _pattern(last, producers):
    """Match cast((cast(x) * gamma) / sqrt(mean(cast(x)**2) + eps))."""
    if not _is_fp16_cast(last) or not _has_arity(last, 1):
        return None
    try:
        divide = _producer(producers, last.input[0], "Div", 2)
        scale = _producer(producers, divide.input[0], "Mul", 2)
        root = _producer(producers, divide.input[1], "Sqrt", 1)
        add = _producer(producers, root.input[0], "Add", 2)
        mean = _producer(producers, add.input[0], "ReduceMean", 2)
        square = _producer(producers, mean.input[0], "Mul", 2)
        cast = _producer(producers, square.input[0], "Cast", 1)
    except (ValueError, IndexError):
        return None
    if _attribute(cast, "to") != onnx.TensorProto.FLOAT or square.input[0] != square.input[1]:
        return None
    if scale.input[0] != cast.output[0]:
        return None
    if _attribute(mean, "keepdims", 1) != 1 or _attribute(mean, "noop_with_empty_axes", 0) != 0:
        return None
    return [cast, scale, square, mean, add, root, divide, last]


def _validate_axes_epsilon(axes, epsilon):
    """Check the constant reduction axis and return the positive epsilon."""
    if axes.shape != (1,) or axes.dtype != np.int64 or axes[0] != -1:
        raise ValueError("encoder RMSNorm must reduce only the last dimension")
    if epsilon.size != 1 or epsilon.dtype != np.float32:
        raise ValueError("encoder RMSNorm requires one FP32 epsilon")
    eps = float(epsilon.reshape(-1)[0])
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("encoder RMSNorm epsilon must be finite and positive")
    return eps


def _half_gamma(gamma):
    """Return gamma as FP16 only when the cast is exactly reversible."""
    if gamma.ndim != 1 or gamma.dtype != np.float32 or not np.all(np.isfinite(gamma)):
        raise ValueError("encoder RMSNorm requires a finite FP32 gamma vector")
    with np.errstate(over="ignore"):
        half = gamma.astype(np.float16)
    if not np.array_equal(gamma, half.astype(np.float32)):
        raise ValueError("encoder RMSNorm gamma cannot be represented exactly in FP16")
    return half


def _validate_projection(graph, cast, gamma):
    """Require the preceding custom projection to match the gamma width."""
    projection = next((node for node in graph.node if cast.input[0] in node.output), None)
    if projection is None or projection.domain != "custom" or projection.op_type != "MsMatmulS16S4":
        raise ValueError("encoder RMSNorm must follow an FP16 projection of matching width")
    if _attribute(projection, "w_shape", [])[-1:] != [gamma.size]:
        raise ValueError("encoder RMSNorm must follow an FP16 projection of matching width")


def _parameters(nodes, graph, directory):
    """Read only small constants, after external paths have been validated."""
    cast, scale, _, mean, add, *_ = nodes
    constants = {tensor.name: tensor for tensor in graph.initializer}
    try:
        gamma, axes, epsilon = (numpy_helper.to_array(constants[name], base_dir=str(directory))
                                for name in (scale.input[1], mean.input[1], add.input[1]))
    except KeyError as error:
        raise ValueError("encoder RMSNorm requires constant gamma, axes and epsilon") from error
    eps = _validate_axes_epsilon(axes, epsilon)
    half = _half_gamma(gamma)
    _validate_projection(graph, cast, gamma)
    return half, eps


def _check_observable(graph, removed, node_outputs):
    """Reject any observable intermediate before replacing the pattern."""
    if any(port.name in removed for port in graph.output):
        raise ValueError("encoder RMSNorm intermediate is a graph output")
    for node in graph.node:
        if node_outputs.intersection(node.output):
            continue
        if any(name in removed for name in node.input):
            raise ValueError("encoder RMSNorm intermediate has an external consumer")


def _gamma_name(graph, nodes):
    """Allocate a fresh initializer name for the FP16 gamma."""
    name = nodes[-1].output[0] + "_gamma_fp16"
    occupied = {port.name for port in (*graph.input, *graph.initializer)}
    occupied.update(name for node in graph.node for name in node.output)
    if name in occupied:
        raise ValueError("encoder RMSNorm gamma name is already used")
    return name


def _rebuild_nodes(graph, nodes, node_outputs, fused):
    """Replace the matched pattern with the fused node, keeping other nodes."""
    kept = []
    for node in graph.node:
        if nodes[0].output[0] in node.output:
            kept.append(fused)
        if not node_outputs.intersection(node.output):
            kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)


def _prune_initializers(graph, gamma, name):
    """Add the FP16 gamma and drop initializers no longer referenced."""
    graph.initializer.append(numpy_helper.from_array(gamma, name))
    live = {node_input for node in graph.node for node_input in node.input}
    live.update(port.name for port in (*graph.input, *graph.output))
    constants = [tensor for tensor in graph.initializer if tensor.name in live]
    del graph.initializer[:]
    graph.initializer.extend(constants)


def _replace(graph, nodes, parameters):
    """Keep the public tensor name and reject any observable intermediate."""
    removed = {name for node in nodes[:-1] for name in node.output}
    node_outputs = {node.output[0] for node in nodes}
    _check_observable(graph, removed, node_outputs)
    gamma, epsilon = parameters
    name = _gamma_name(graph, nodes)
    fused = helper.make_node("MsRmsNorm", [nodes[0].input[0], name], list(nodes[-1].output),
                             domain="custom", name=nodes[-1].name + "/MsRmsNorm", epsilon=epsilon)
    _rebuild_nodes(graph, nodes, node_outputs, fused)
    _prune_initializers(graph, gamma, name)


def lower_encoder_norm(graph, directory):
    """Lower supported traced norms before graph composition; return the count."""
    producers = {name: node for node in graph.node for name in node.output}
    patterns = []
    for node in graph.node:
        matched = _pattern(node, producers)
        if matched is not None:
            patterns.append(matched)
    for nodes in patterns:
        _replace(graph, nodes, _parameters(nodes, graph, directory))
    return len(patterns)
