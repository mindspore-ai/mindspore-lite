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
"""Tests for LoRA graph rewrite, input order, and official attribute names."""

from collections import OrderedDict
import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # pylint: disable=wrong-import-position
from lora.apply_lora import apply_lora, apply_lora_file  # pylint: disable=wrong-import-position
from lora.lora_layout import (  # pylint: disable=wrong-import-position
    GROUP_SIZE, LORA_WEIGHTS_INPUT, meta_tensor_name, write_lora_meta,
)
from lora.lora_pack import pack_tensors  # pylint: disable=wrong-import-position
from utils.onnx_postprocess import NNRT_NON_KV_INPUTS, validate_contract  # pylint: disable=wrong-import-position


def _fixed_inputs():
    """Build the official non-KV generation inputs."""
    infos = []
    for name in NNRT_NON_KV_INPUTS:
        if name in ("valid_seq_len", "lmhead_idx"):
            infos.append(helper.make_tensor_value_info(name, TensorProto.INT32, [1]))
        elif name == "embedding_weight":
            infos.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, [128]))
        elif name == "attention_mask":
            infos.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 1, 64, 128]))
        else:
            infos.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 64, 128]))
    return infos


def _quant_matmul(name, input_name, output_name, weight_name, k_dim, n_dim):
    """Create a fake MsQuant4N0Group32 matmul node and its weight initializer."""
    node = helper.make_node(
        "MsQuant4N0Group32",
        inputs=[input_name, weight_name],
        outputs=[output_name],
        name=name,
        domain="custom",
        input1_shape=f"{k_dim},{n_dim}",
    )
    weight = numpy_helper.from_array(np.zeros((k_dim, n_dim), dtype=np.int8), name=weight_name)
    return node, weight


_HIDDEN = 128
_INTERMEDIATE = 256
_SEQ = 64
_ONE_LAYER_PROJECTIONS = (
    ("/model/layers.0/self_attn/q_proj/MatMul_quant", _HIDDEN, _HIDDEN),
    ("/model/layers.0/self_attn/k_proj/MatMul_quant", _HIDDEN, 128),
    ("/model/layers.0/self_attn/v_proj/MatMul_quant", _HIDDEN, 128),
    ("/model/layers.0/self_attn/o_proj/MatMul_quant", _HIDDEN, _HIDDEN),
    ("/model/layers.0/mlp/gate_proj/MatMul_quant", _HIDDEN, _INTERMEDIATE),
    ("/model/layers.0/mlp/up_proj/MatMul_quant", _HIDDEN, _INTERMEDIATE),
    ("/model/layers.0/mlp/down_proj/MatMul_quant", _INTERMEDIATE, _HIDDEN),
)


def _append_projection_graph(nodes, inits, value_infos):
    """Append the seven q/k/v/o/mlp projection nodes and their value_infos."""
    for index, (name, k_dim, n_dim) in enumerate(_ONE_LAYER_PROJECTIONS):
        out = f"proj_out_{index}"
        inp = "inputs_embeds"
        if k_dim != _HIDDEN:
            value_infos.append(helper.make_tensor_value_info(
                "mlp_in", TensorProto.FLOAT16, [1, _SEQ, _INTERMEDIATE]))
            inp = "mlp_in"
        node, weight = _quant_matmul(name, inp, out, f"w_{index}", k_dim, n_dim)
        nodes.append(node)
        inits.append(weight)
        value_infos.append(helper.make_tensor_value_info(out, TensorProto.FLOAT16, [1, _SEQ, n_dim]))


def _one_layer_graph(path, include_extra=False):
    """Write a 1-layer Q4 graph with q/k/v/o and mlp projections plus KV inputs."""
    nodes = []
    inits = []
    value_infos = []
    _append_projection_graph(nodes, inits, value_infos)
    if include_extra:
        extra, extra_w = _quant_matmul(
            "/model/lm_head/MatMul_quant", "proj_out_6", "logits_pre", "w_lm", _HIDDEN, _HIDDEN
        )
        nodes.append(extra)
        inits.append(extra_w)
    inputs = _fixed_inputs()
    inputs.append(helper.make_tensor_value_info("past_key_0", TensorProto.FLOAT16, [1, 1, 128, 64]))
    inputs.append(helper.make_tensor_value_info("past_val_0", TensorProto.FLOAT16, [1, 1, 128, 64]))
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, 1, 1, 128])]
    # identity from last proj to logits so the graph is well-formed enough for rewrite
    nodes.append(helper.make_node("Identity", ["proj_out_6"], ["logits"], name="to_logits"))
    graph = helper.make_graph(nodes, "lora_test", inputs, outputs, inits, value_info=value_infos)
    model = helper.make_model(graph, producer_name="lora-test")
    onnx.save(model, path)
    return path


def _full_module_tensors():
    """One layer covering all 7 official projections."""
    specs = (
        ("self_attn/q_proj", 128, 128),
        ("self_attn/k_proj", 128, 128),
        ("self_attn/v_proj", 128, 128),
        ("self_attn/o_proj", 128, 128),
        ("mlp/gate_proj", 128, 256),
        ("mlp/up_proj", 128, 256),
        ("mlp/down_proj", 256, 128),
    )
    tensors = OrderedDict()
    for proj, in_features, out_features in specs:
        tensors[meta_tensor_name(0, proj, "lora_a/weight")] = np.ones((in_features, 16), dtype=np.int8)
        tensors[meta_tensor_name(0, proj, "lora_a/scale")] = np.ones((in_features // GROUP_SIZE, 16), dtype=np.float16)
        tensors[meta_tensor_name(0, proj, "lora_b/weight")] = np.ones((16, out_features), dtype=np.float16)
    return tensors


def test_apply_lora_inserts_official_ops_and_input_order(tmp_path):
    """Rewrite inserts MsLoraA/B after fixed inputs and before KV."""
    onnx_path = _one_layer_graph(str(tmp_path / "base.onnx"))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    meta_path = str(tmp_path / "pkg" / "lora_meta.json")
    apply_lora_file(onnx_path, meta_path, str(tmp_path / "lora.onnx"))
    model = onnx.load(str(tmp_path / "lora.onnx"))
    names = [value.name for value in model.graph.input]
    assert names[:7] == NNRT_NON_KV_INPUTS
    assert names[7] == LORA_WEIGHTS_INPUT
    assert names[8] == "past_key_0"
    assert names[9] == "past_val_0"
    lora_a = [node for node in model.graph.node if node.op_type == "MsLoraA"]
    lora_b = [node for node in model.graph.node if node.op_type == "MsLoraB"]
    adds = [node for node in model.graph.node if node.op_type == "Add" and node.name.endswith("/LoraAdd")]
    assert len(lora_a) == 7
    assert len(lora_b) == 7
    assert len(adds) == 7
    for node in lora_a:
        assert node.domain == "custom"
        attrs = {attr.name: attr for attr in node.attribute}
        assert "group_size" in attrs
        assert "Group" not in attrs
        assert attrs["group_size"].ints[0] == GROUP_SIZE
    for node in lora_b:
        assert node.domain == "custom"
    validate_contract(str(tmp_path / "lora.onnx"), num_layers=1, has_lora=True, inplace_cache=True)


def test_apply_lora_preserves_existing_value_info_and_unrelated_attributes(tmp_path):
    """Rewriting keeps existing output declarations and unrelated operator attributes."""
    path = _one_layer_graph(str(tmp_path / "base.onnx"), include_extra=True)
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    model = onnx.load(path)
    extra = next(node for node in model.graph.node if node.name == "/model/lm_head/MatMul_quant")
    extra.attribute.append(helper.make_attribute("Group", 32))
    original = next(info.SerializeToString() for info in model.graph.value_info if info.name == "proj_out_0")

    apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))

    infos = [info for info in model.graph.value_info if info.name == "proj_out_0"]
    assert len(infos) == 1
    assert infos[0].SerializeToString() == original
    extra = next(node for node in model.graph.node if node.name == "/model/lm_head/MatMul_quant")
    assert any(attr.name == "Group" and attr.i == 32 for attr in extra.attribute)


@pytest.mark.parametrize("declaration", ["value_info", "output"])
def test_apply_lora_rejects_non_fp16_base_output(tmp_path, declaration):
    """A declared FP32 base output cannot be added to the FP16 LoRA branch."""
    path = _one_layer_graph(str(tmp_path / "base.onnx"))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    model = onnx.load(path)
    info = next(info for info in model.graph.value_info if info.name == "proj_out_0")
    if declaration == "output":
        model.graph.output.append(info)
        model.graph.value_info.remove(info)
        info = model.graph.output[-1]
    info.type.tensor_type.elem_type = TensorProto.FLOAT
    before = model.SerializeToString()

    with pytest.raises(ValueError, match="base output.*FLOAT16"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    assert model.SerializeToString() == before


def test_apply_lora_does_not_rewrite_non_target_quant(tmp_path):
    """Non-target quantized matmuls such as lm_head stay unchanged."""
    onnx_path = _one_layer_graph(str(tmp_path / "base.onnx"), include_extra=True)
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    model = onnx.load(onnx_path)
    apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    lm_head = [node for node in model.graph.node if node.name == "/model/lm_head/MatMul_quant"]
    assert len(lm_head) == 1
    assert lm_head[0].output[0] == "logits_pre"


def test_apply_lora_rejects_incomplete_module(tmp_path):
    """A selected projection must have all three layout entries."""
    onnx_path = _one_layer_graph(str(tmp_path / "base.onnx"))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    meta_path = tmp_path / "pkg" / "lora_meta.json"
    meta = json.loads(meta_path.read_text())
    missing = meta_tensor_name(0, "mlp/down_proj", "lora_b/weight")
    meta["tensors"] = [entry for entry in meta["tensors"] if entry["name"] != missing]
    meta["num_tensors"] = len(meta["tensors"])
    write_lora_meta(str(meta_path), meta)
    with pytest.raises(ValueError, match="missing"):
        apply_lora_file(onnx_path, str(meta_path), str(tmp_path / "out.onnx"))


def test_apply_lora_rewrites_only_meta_projections(tmp_path):
    """A q-only adapter preserves all other projection nodes byte-for-byte."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    tensors = OrderedDict((name, value) for name, value in _full_module_tensors().items()
                          if "/q_proj/" in name)
    pack_tensors(tensors, str(tmp_path / "pkg"))
    unchanged = [node.SerializeToString() for node in model.graph.node if "/q_proj/" not in node.name]
    apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    assert [node.SerializeToString() for node in model.graph.node if "/q_proj/" not in node.name] == unchanged
    assert [node.name for node in model.graph.node if node.op_type == "MsLoraA"] == [
        "/model/layers.0/self_attn/q_proj/MsLoraA"
    ]


@pytest.mark.parametrize("target", ["missing", "duplicate_name", "duplicate_projection"])
def test_apply_lora_rejects_unresolved_targets(tmp_path, target):
    """Meta targets must exist exactly once, even when node names collide."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    if target == "missing":
        del model.graph.node[0]
    else:
        model.graph.node.append(model.graph.node[0])
        if target == "duplicate_projection":
            model.graph.node[-1].name += "_duplicate"
    before = model.SerializeToString()
    with pytest.raises(ValueError, match="missing|not unique"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    assert model.SerializeToString() == before


@pytest.mark.parametrize("dimension", ["input", "output"])
def test_apply_lora_rejects_feature_mismatch(tmp_path, dimension):
    """Known graph K/N dimensions must agree with the adapter."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    info = model.graph.input[4] if dimension == "input" else model.graph.value_info[0]
    info.type.tensor_type.shape.dim[-1].dim_value = 256
    with pytest.raises(ValueError, match="features"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))


@pytest.mark.parametrize("quant_op", ["MsQuant3N0Group32", "MsQuant4N0Group32"])
def test_apply_lora_accepts_unknown_feature_dimensions(tmp_path, quant_op):
    """Quantized weight attributes supply K/N when graph features are symbolic."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    model.graph.input[4].type.tensor_type.shape.dim[-1].dim_param = "hidden"
    model.graph.value_info[0].type.tensor_type.shape.dim[-1].dim_param = "q_features"
    model.graph.node[0].op_type = quant_op
    del model.graph.node[0].attribute[:]
    shape = [128, 128] if quant_op == "MsQuant3N0Group32" else "128,128"
    model.graph.node[0].attribute.append(helper.make_attribute("input1_shape", shape))
    apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    q_branch = next(node for node in model.graph.node
                    if node.name == "/model/layers.0/self_attn/q_proj/MsLoraB")
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in q_branch.attribute}
    assert attrs["weight_shape"] == [16, 128]


@pytest.mark.parametrize("quant_op", ["MsQuant3N0Group32", "MsQuant4N0Group32"])
@pytest.mark.parametrize("dimension", ["input", "output"])
def test_apply_lora_rejects_symbolic_feature_mismatch(tmp_path, quant_op, dimension):
    """Symbolic value_info must not hide adapter K/N mismatches with base weights."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    model.graph.input[4].type.tensor_type.shape.dim[-1].dim_param = "hidden"
    model.graph.value_info[0].type.tensor_type.shape.dim[-1].dim_param = "q_features"
    model.graph.node[0].op_type = quant_op
    del model.graph.node[0].attribute[:]
    shape = [128, 128] if quant_op == "MsQuant3N0Group32" else "128,128"
    model.graph.node[0].attribute.append(helper.make_attribute("input1_shape", shape))
    tensors = OrderedDict((name, value) for name, value in _full_module_tensors().items()
                          if "/q_proj/" in name)
    if dimension == "input":
        tensors[meta_tensor_name(0, "self_attn/q_proj", "lora_a/weight")] = np.ones((256, 16), dtype=np.int8)
        tensors[meta_tensor_name(0, "self_attn/q_proj", "lora_a/scale")] = np.ones(
            (256 // GROUP_SIZE, 16), dtype=np.float16)
    else:
        tensors[meta_tensor_name(0, "self_attn/q_proj", "lora_b/weight")] = np.ones((16, 256), dtype=np.float16)
    pack_tensors(tensors, str(tmp_path / "pkg"))
    with pytest.raises(ValueError, match="input1_shape"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))


@pytest.mark.parametrize("op,domain", [("MsQuant8N0Group32", "custom"), ("MatMul", ""), ("MsQuant4N0Group32", "")])
def test_apply_lora_rejects_unsupported_target_operator(tmp_path, op, domain):
    """LoRA rewrite rejects operators outside the MsQuant3/4 custom matmul set."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    model.graph.node[0].op_type = op
    model.graph.node[0].domain = domain
    before = model.SerializeToString()
    with pytest.raises(ValueError, match="unsupported LoRA target operator"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    assert model.SerializeToString() == before


@pytest.mark.parametrize("dimension", ["input", "output"])
def test_apply_lora_rejects_unknown_features_without_weight_shape(tmp_path, dimension):
    """Reject a target whose feature widths cannot be established."""
    model = onnx.load(_one_layer_graph(str(tmp_path / "base.onnx")))
    pack_tensors(_full_module_tensors(), str(tmp_path / "pkg"))
    info = model.graph.input[4] if dimension == "input" else model.graph.value_info[0]
    info.type.tensor_type.shape.dim[-1].dim_param = "unknown"
    del model.graph.node[0].attribute[:]
    before = model.SerializeToString()
    with pytest.raises(ValueError, match="features unknown"):
        apply_lora(model, str(tmp_path / "pkg" / "lora_meta.json"))
    assert model.SerializeToString() == before
