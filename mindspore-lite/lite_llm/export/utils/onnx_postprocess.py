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
"""ONNX graph post-processing and the NNRT executor I/O contract.

Shared by all model exporters:

* ``fuse_add_rmsnorm`` — fuse ``Add -> MsRmsNorm`` into ``MsAddRmsNorm``
* ``duplicate_shared_initializers`` — deep-copy initializers shared by
  multiple nodes so each node owns an independent copy
* ``validate_contract`` — verify the ONNX matches the NNRT graph I/O
  contract (7 non-KV inputs in fixed order + interleaved
  past_key_i/past_val_i per layer; outputs logits + out_key_i/out_val_i).
* ``append_sample_node`` — append the fused ``custom::MsSample`` node to the
  graph tail (backend sampling): logits feeds MsSample together with the
  runtime sampling knobs, the graph gains ``token_id`` as a trailing output.
"""

import copy
import logging
import os
from typing import Optional

import onnx
from onnx import helper

from utils.quantization import EmbeddingFormat, QuantType, quant_support_skip_lmhead

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ONNX graph post-processing
# ─────────────────────────────────────────────────────────────────────────────


def get_initializers_info(model):
    """Build a mapping from initializer names to their consuming graph nodes."""
    init_usage_map = {init.name: [] for init in model.graph.initializer}
    for node in model.graph.node:
        for input_name in node.input:
            if input_name in init_usage_map:
                init_usage_map[input_name].append(node)

    name_2_init = {init.name: init for init in model.graph.initializer}
    return init_usage_map, name_2_init


def duplicate_shared_initializers(model):
    """Deep-copy ONNX initializers shared by multiple nodes.

    After graph rebuilds (slim / quantization) several nodes can reference the
    same weight initializer; each consuming node gets its own deep copy so a
    later in-place edit cannot affect the others.
    """
    init_usage_map, name_2_init = get_initializers_info(model)

    for init_name, nodes in init_usage_map.items():
        if len(nodes) <= 1:
            continue
        for idx, node in enumerate(nodes):
            idx_del = None
            for idx_re, i_name in enumerate(node.input):
                if i_name == init_name:
                    idx_del = idx_re
                    break
            get_init = name_2_init.get(init_name, None)
            if get_init is None or idx_del is None:
                continue

            new_init = copy.deepcopy(get_init)
            new_name = f"{init_name}_copy{idx}"
            new_init.name = new_name
            model.graph.initializer.append(new_init)
            node.input[idx_del] = new_name
        # All consumers now reference deep copies; the original shared
        # initializer is an orphan (no node references it) and would otherwise
        # be serialized into the output model as dead weight.  Skip removal if
        # any reference remains (e.g. an initializer referenced from a control-
        # flow subgraph attribute is invisible to init_usage_map) so a dangling
        # reference never invalidates the exported graph.
        if not any(init_name in gnode.input for gnode in model.graph.node):
            model.graph.initializer.remove(name_2_init[init_name])


def get_fusion_outputs(users):
    """Return (rms_node, add_node) candidates for an Add node's users."""
    if len(users) == 1:
        if users[0].op_type == "MsRmsNorm":
            return users[0], None
        return None, None

    if len(users) == 2:
        rms_node = None
        add_node = None
        for i, user in enumerate(users):
            if user.op_type == "MsRmsNorm":
                rms_node = user
                add_node = users[1 - i]
                break
        return rms_node, add_node
    return None, None


def fuse_add_rmsnorm(model_path, output_path):
    """Fuse ``Add -> MsRmsNorm`` into ``MsAddRmsNorm`` (NPU kernel fusion)."""
    model = onnx.load(model_path)

    node_map = {}
    for node in model.graph.node:
        for node_input in node.input:
            if node_input in node_map:
                node_map[node_input].append(node)
            else:
                node_map[node_input] = [node]

    for node in model.graph.node:
        if node.op_type != "Add":
            continue
        add_users = node_map.get(node.output[0], [])
        rms_node, add_node = get_fusion_outputs(add_users)
        if rms_node is None:
            continue

        node_name = rms_node.name.replace("rmsnorm", "addrmsnorm")
        outputs = [rms_node.output[0]] if add_node is None else [rms_node.output[0], node.output[0]]
        fused_rmsnorm = helper.make_node(
            "MsAddRmsNorm",
            name=node_name,
            inputs=[node.input[0], node.input[1], rms_node.input[1]],
            outputs=outputs,
            epsilon=rms_node.attribute[0].f,
            domain="custom",
        )

        model.graph.node.append(fused_rmsnorm)
        model.graph.node.remove(node)
        model.graph.node.remove(rms_node)

    _save_onnx(model, output_path)
    return model


def _save_onnx(model, output_path):
    if model.ByteSize() > onnx.checker.MAXIMUM_PROTOBUF:
        onnx.save(model, output_path, save_as_external_data=True, location=os.path.basename(output_path) + ".data")
    else:
        onnx.save(model, output_path)


NNRT_NON_KV_INPUTS = [
    "valid_seq_len",
    "lmhead_idx",
    "rope_cos",
    "rope_sin",
    "inputs_embeds",
    "attention_mask",
    "embedding_weight",
]


def validate_io_names(model, expected_inputs, expected_outputs):
    """Check ordered graph input/output names against a model-specific contract."""
    inputs = [vi.name for vi in model.graph.input]
    outputs = [vi.name for vi in model.graph.output]
    if inputs != expected_inputs:
        raise ValueError(f"NNRT contract mismatch: inputs {inputs} != expected {expected_inputs}")
    if outputs != expected_outputs:
        raise ValueError(f"NNRT contract mismatch: outputs {outputs} != expected {expected_outputs}")


def _validate_embedding_weight_dtype(model, embedding_quant, embedding_format):
    """Check the generation graph's tied embedding/LM-head weight input types."""
    from onnx import TensorProto

    expected_dtype = TensorProto.UINT8 if embedding_quant else TensorProto.FLOAT16
    if embedding_format == EmbeddingFormat.S16S4:
        # The S16S4 packed weight (int4 pairs) is an INT8 view; the shell
        # and base operators both declare it that way.
        expected_dtype = TensorProto.INT8
        if model.graph.input[7].type.tensor_type.elem_type != TensorProto.INT8:
            raise ValueError("embedding_scale must be INT8")
    actual_dtype = model.graph.input[6].type.tensor_type.elem_type
    if actual_dtype != expected_dtype:
        raise ValueError(
            f"embedding_weight dtype {actual_dtype} != expected "
            f"{expected_dtype} (embedding_quant={embedding_quant})"
        )
    return TensorProto.DataType.Name(expected_dtype)


def _validate_skip_lmhead(model):
    """Check the shell-op skip switch: INT32[1] right after the embedding inputs."""
    from onnx import TensorProto

    names = [vi.name for vi in model.graph.input]
    tensor_type = model.graph.input[names.index("skip_lmhead")].type.tensor_type
    if tensor_type.elem_type != TensorProto.INT32:
        raise ValueError("skip_lmhead must be INT32")
    dims = [d.dim_value for d in tensor_type.shape.dim]
    if dims != [1]:
        raise ValueError(f"skip_lmhead must be shape [1], got {dims}")


def validate_contract(model_path: str, num_layers: int,
                      embedding_quant_method: Optional[QuantType] = None,
                      embedding_format: str = EmbeddingFormat.W4A16, inplace_cache: bool = False,
                      has_lora: bool = False):
    """Verify generation graph I/O order and tied embedding/LM-head weight types."""
    embedding_quant = embedding_quant_method is not None
    skip_lmhead = quant_support_skip_lmhead(embedding_quant_method)
    model = onnx.load(model_path)
    expected_inputs = list(NNRT_NON_KV_INPUTS)
    if embedding_format == EmbeddingFormat.S16S4:
        expected_inputs.append("embedding_scale")
    if skip_lmhead:
        expected_inputs.append("skip_lmhead")
    if has_lora:
        expected_inputs.append("lora_weights")
    expected_inputs += [f"past_{kind}_{i}" for i in range(num_layers) for kind in ("key", "val")]
    expected_outputs = ["logits"]
    if not inplace_cache:
        expected_outputs += [f"out_{kind}_{i}" for i in range(num_layers) for kind in ("key", "val")]
    validate_io_names(model, expected_inputs, expected_outputs)
    embedding_dtype = _validate_embedding_weight_dtype(model, embedding_quant, embedding_format)
    if skip_lmhead:
        _validate_skip_lmhead(model)
    logger.info("NNRT generation contract OK: %d inputs / %d outputs (embedding_weight %s)",
                len(expected_inputs), len(expected_outputs), embedding_dtype)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Backend sampling (fused MsSample at the graph tail)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_BIAS_MAX = 64

# Sampling knob inputs appended by ``append_sample_node``; the order must
# match the MsSample OpDef declaration order in the operator repository.
SAMPLE_KNOB_INPUTS = [
    ("sample_do_sample", "INT32", [1]),
    ("sample_temperature", "FLOAT16", [1]),
    ("sample_top_k", "INT32", [1]),
    ("sample_top_p", "FLOAT16", [1]),
    ("sample_repetition_penalty", "FLOAT16", [1]),
    ("sample_presence_penalty", "FLOAT16", [1]),
    ("sample_frequency_penalty", "FLOAT16", [1]),
    ("sample_generated_tokens", "INT32", None),  # [max_new_tokens], set at call
    ("sample_valid_len", "INT32", [1]),
    ("sample_bias_tokens", "INT32", [SAMPLE_BIAS_MAX]),
    ("sample_bias_values", "FLOAT16", [SAMPLE_BIAS_MAX]),
    ("sample_bias_len", "INT32", [1]),
    ("sample_random", "FLOAT16", [1]),
]

SAMPLE_LOGITS_INPUT = "sample_logits"
SAMPLE_TOKEN_OUTPUT = "token_id"


def sample_input_names():
    """Graph input names of the sampling knob bundle (without logits)."""
    return [name for name, _, _ in SAMPLE_KNOB_INPUTS]


def resolved_sample_knob_shapes(max_new_tokens):
    """Knob (name, dtype, shape) list with the generated_tokens length resolved.

    Single source for the generated_tokens buffer length, shared by
    append_sample_node (graph input declarations) and
    omc_compiler._generation_input_shapes (--input_shape), so the ONNX and the
    omg command can never disagree on it.
    """
    return [(name, dtype, shape if shape is not None else [max_new_tokens])
            for name, dtype, shape in SAMPLE_KNOB_INPUTS]


def append_sample_node(model_path, output_path=None, max_new_tokens=1024):
    """Append the fused ``custom::MsSample`` node to the graph tail.

    Pure in-graph form: the graph's boundary output becomes ``token_id``
    (int32 [1]) alone. ``logits`` (fp32) is demoted to an internal tensor
    feeding an explicit fp16 Cast — every Ms* operator is FP16, and omg
    normalizes internal float edges to FP16 anyway. The upcast is monotone, so
    argmax order survives; two distinct fp32 logits can still collapse to the
    same fp16 value, and that near-tie is then broken by the first-index rule —
    the in-graph argmax can differ from the host fp32 argmax only inside that
    fp16-resolution window. The runtime sampling knobs are appended as dynamic
    graph inputs (never initializers), so generation-config changes never need
    a re-export.

    ``logits`` must NOT stay a graph output: the DDK omg enum_shape pass
    materializes boundary outputs per shape variant and cannot represent the
    same tensor also being consumed in-graph — the compiled omc comes out
    corrupt (graph_modifier AddEdge FAIL swallowed at compile time, RunSync
    fails on device). Verified model-independent (qwen2.5/qwen3); see the
    m3_evidence package, appendix 3. Runs after the exporter's
    ``validate_contract``, so the base contract check stays untouched.
    """
    from onnx import TensorProto

    model = onnx.load(model_path)
    if not model.graph.output or model.graph.output[0].name != "logits":
        raise ValueError(
            f"backend sampling expects 'logits' as the first graph output, "
            f"got {[out.name for out in model.graph.output]}"
        )
    logits_info = model.graph.output[0]
    model.graph.value_info.append(logits_info)
    model.graph.output.remove(logits_info)

    dtype_map = {"INT32": TensorProto.INT32, "FLOAT16": TensorProto.FLOAT16}
    for name, dtype, shape in resolved_sample_knob_shapes(max_new_tokens):
        try:
            tensor_dtype = dtype_map[dtype]
        except KeyError as exc:
            raise ValueError(f"unsupported sample knob dtype: {dtype}") from exc
        model.graph.input.append(
            helper.make_tensor_value_info(name, tensor_dtype, shape)
        )
    model.graph.node.append(
        helper.make_node(
            "Cast",
            name="ms_sample_logits_cast",
            inputs=["logits"],
            outputs=[SAMPLE_LOGITS_INPUT],
            to=TensorProto.FLOAT16,
        )
    )
    model.graph.node.append(
        helper.make_node(
            "MsSample",
            name="ms_sample",
            inputs=[SAMPLE_LOGITS_INPUT] + sample_input_names(),
            outputs=[SAMPLE_TOKEN_OUTPUT],
            domain="custom",
        )
    )
    model.graph.output.append(
        helper.make_tensor_value_info(SAMPLE_TOKEN_OUTPUT, TensorProto.INT32, [1])
    )

    _save_onnx(model, output_path if output_path is not None else model_path)
    logger.info("backend sampling: appended custom::MsSample (token_id sole output, "
                "logits internal, generated_tokens buffer %d)", max_new_tokens)
    return model
