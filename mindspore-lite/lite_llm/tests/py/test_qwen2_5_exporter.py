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
"""Tests for the Qwen2.5-0.5B NNRT exporter and its packaging path.

The exporter lives in the flat ``lite_llm/export/`` tree (``mslite_llm_export.py``
+ ``models/`` + ``utils/``); tests import it by path, mirroring
``test_export_entrypoint.py``.

Requires the qwen2.5 export extras (``pip install -r requirements.txt``)
for the ONNX-graph tests; the config/quant-config tests run without torch/onnx.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

# utils is registered by tests/py/conftest.py before collection.
from utils.export_quant import QuantizationConfig
from utils.quantization import QuantType

# onnx is an optional dependency: importorskip must run first so the
# config-only tests still collect when onnx is absent; the import below
# therefore intentionally stays after it instead of at the module top.
onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # pylint: disable=wrong-import-position  # noqa: E402,H2305


def _make_lmhead_graph():
    """A minimal graph with an lm_head MatMul consuming a weight initializer.

    Mirrors the NNRT input contract: 6 non-embedding inputs precede the
    ``embedding_weight`` input so ``apply_shared_weight`` can insert at index 6.
    """
    weight = helper.make_tensor("lm_head.weight", TensorProto.FLOAT16, [4, 8], [0.0] * 32)
    hidden = helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, 1, 8])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, 1, 4])
    matmul = helper.make_node(
        "MatMul",
        inputs=["hidden", "lm_head.weight"],
        outputs=["logits"],
        name="model/lm_head/MatMul",
    )
    graph = helper.make_graph(
        [matmul],
        "g",
        [hidden],
        [logits],
        [weight],
    )
    # Contract inputs [valid_seq_len, lmhead_idx, rope_cos, rope_sin, inputs_embeds,
    # attention_mask] precede the 7th non-KV input (embedding_weight, inserted later).
    for i, name in enumerate(
        ["valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "inputs_embeds", "attention_mask"]
    ):
        graph.input.insert(i, helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1]))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    return model


def test_quantization_config():
    """Test that W4 quant schemes parse and unsupported schemes raise."""
    assert QuantizationConfig(None).is_quant is False
    cfg = QuantizationConfig("W4A16")
    assert cfg.is_quant and cfg.bits == 4 and cfg.group_size == 32
    cfg = QuantizationConfig("W4A8")
    assert cfg.group_size == 128
    with pytest.raises(ValueError):
        QuantizationConfig("W8A8")


def test_apply_shared_weight_inserts_embedding_input_at_index_6(tmp_path):
    """apply_shared_weight inserts the embedding input at the contract index."""
    from utils.export_quant import apply_shared_weight

    model = _make_lmhead_graph()
    model.graph.initializer[0].CopyFrom(
        onnx.numpy_helper.from_array(np.arange(32, dtype=np.float16).reshape(4, 8), "lm_head.weight")
    )
    expected = onnx.numpy_helper.to_array(model.graph.initializer[0]).T.copy()
    asset = apply_shared_weight(model)
    assert asset.quant_type is None
    assert asset.logical_shape == expected.shape
    path = tmp_path / "embedding.bin"
    asset.save(path)
    assert path.read_bytes() == expected.astype(np.float16).tobytes()

    names = [vi.name for vi in model.graph.input]
    assert "embedding_weight" in names
    # NNRT contract: embedding_weight sits at index 6 of the 7 non-KV inputs.
    assert names.index("embedding_weight") == 6
    # The lm_head MatMul now consumes the transposed graph input, and the
    # weight initializer is gone.
    assert not any(init.name == "lm_head.weight" for init in model.graph.initializer)
    lm_head = next(n for n in model.graph.node if "lm_head" in n.name)
    assert lm_head.input[1] == "embedding_weight_transpose"


def _compact_q4_graph():
    """Create a graph with a Q4 head and return its live initializer bytes."""
    from utils.export_quant import quant_node_4bit_gp32

    weight = np.tile(np.arange(-8, 8, dtype=np.float16), (48, 2)).T
    initializer = onnx.numpy_helper.from_array(weight, "lm_head.weight")
    original = helper.make_node("MatMul", ["hidden", "lm_head.weight"], ["logits"], name="lm_head/MatMul")
    nodes, initializers = quant_node_4bit_gp32({"hidden": [1, 1, 32]}, original, {initializer.name: initializer})
    input_names = ("valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "hidden", "attention_mask")
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1]) for name in input_names]
    model = helper.make_model(helper.make_graph(nodes, "quant", inputs, [], initializers))
    payload = onnx.numpy_helper.to_array(initializers[0])
    return model, payload


def test_quantized_lmhead_and_embedding_share_compact_graph_contract(tmp_path):
    """The quant pass and tied input expose the same live compact blob."""
    from utils.export_quant import apply_shared_weight
    from utils.omc_compiler import embedding_weight_elems

    model, payload = _compact_q4_graph()
    assert payload.dtype == np.uint8
    assert payload.shape == (48 * 32 // 32 * 18,)
    np.testing.assert_array_equal(payload[48 * 32 // 2:].view("<f2"), np.ones(48, dtype=np.float16))
    asset = apply_shared_weight(model)
    assert asset.logical_shape == (48, 32)
    path = tmp_path / "embedding_quant.bin"
    asset.save(path)
    assert path.read_bytes() == payload.tobytes()
    embedding = model.graph.input[6]
    assert embedding.name == "embedding_weight"
    assert embedding.type.tensor_type.elem_type == TensorProto.UINT8
    assert [dim.dim_value for dim in embedding.type.tensor_type.shape.dim] == [
        embedding_weight_elems(48, 32, "W4A16")
    ]
    node = model.graph.node[0]
    # The Q4 shell takes exactly its three REQUIRED edges; no filler edges.
    assert (node.domain, node.op_type, list(node.input)) == (
        "custom", "MsLMHeadQ4N0",
        ["hidden", "embedding_weight", "skip_lmhead"],
    )
    assert helper.get_attribute_value(node.attribute[0]) == b"32,48"
    assert len(model.graph.initializer) == 0
    skip = model.graph.input[7]
    assert skip.name == "skip_lmhead"
    assert skip.type.tensor_type.elem_type == TensorProto.INT32
    assert [d.dim_value for d in skip.type.tensor_type.shape.dim] == [1]


@pytest.mark.parametrize("is_prefill", [True, False])
def test_custom_matmul_shapes_decode_string_attributes(is_prefill):
    """QK uses cache length, while PV uses head dimension, including decode."""
    from utils.export_quant import custom_op_infer_shape

    seq_len = 8 if is_prefill else 1
    qk = helper.make_node(
        "MsGroupMatmul", ["query", "key"], ["scores"], domain="custom", trans_b="True"
    )
    pv = helper.make_node(
        "MsGroupMatmul", ["scores", "value"], ["context"], domain="custom", trans_b="False"
    )
    graph = helper.make_graph(
        [qk, pv], "attention", [],
        [helper.make_tensor_value_info("context", TensorProto.FLOAT16, [1])],
        value_info=[helper.make_tensor_value_info("scores", TensorProto.FLOAT16, [1])],
    )
    for _ in range(2):
        custom_op_infer_shape(graph, 8, 64, 2, 4, 16, is_prefill)

    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in (*graph.value_info, *graph.output)
    }
    assert shapes == {"scores": [1, 4, seq_len, 64], "context": [1, 4, seq_len, 16]}
    assert [value.name for value in graph.value_info] == ["scores"]


def test_custom_norm_preserves_per_head_key_shape():
    """Qwen3 key RMSNorm must not acquire flattened query hidden dimensions."""
    from utils.export_quant import custom_op_infer_shape

    node = helper.make_node("MsRmsNorm", ["key", "weight"], ["normalized"], domain="custom")
    graph = helper.make_graph(
        [node], "key_norm",
        [helper.make_tensor_value_info("key", TensorProto.FLOAT16, [1, 8, 2, 16])],
        [helper.make_tensor_value_info("normalized", TensorProto.FLOAT16, [1, 8, 2, 16])],
    )
    custom_op_infer_shape(graph, 8, 64, 2, 4, 16, True)
    assert [dim.dim_value for dim in graph.output[0].type.tensor_type.shape.dim] == [1, 8, 2, 16]
    assert not graph.value_info


def test_quantized_model_retains_shape_and_model_metadata(tmp_path):
    """The saved quantized graph keeps custom shapes and its original model contract."""
    from utils.export_quant import quantize_linear_ops

    norm = helper.make_node(
        "MsRmsNorm", ["hidden", "norm.weight"], ["normalized"], domain="custom", epsilon=1e-6
    )
    lmhead = helper.make_node(
        "MatMul", ["normalized", "lm_head.weight"], ["logits"], name="/lm_head/MatMul"
    )
    graph = helper.make_graph(
        [norm, lmhead], "metadata",
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, 2, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, 2, 16])],
        [
            onnx.numpy_helper.from_array(np.ones(32, dtype=np.float16), "norm.weight"),
            onnx.numpy_helper.from_array(np.ones((32, 16), dtype=np.float16), "lm_head.weight"),
        ],
        value_info=[helper.make_tensor_value_info("normalized", TensorProto.FLOAT16, [1, 2, 32])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom", 1)],
        producer_name="export-regression", producer_version="2", domain="lite_llm",
        model_version=7, doc_string="Quantized model metadata regression",
    )
    model.ir_version = 8
    helper.set_model_props(model, {"architecture": "qwen3"})
    quantized = quantize_linear_ops(model, QuantizationConfig("W4A16"), QuantizationConfig("W4A16"))
    path = tmp_path / "quantized.onnx"
    onnx.save(quantized, str(path))
    restored = onnx.load(str(path))

    onnx.checker.check_model(restored)
    assert restored.ir_version == 8
    assert {(opset.domain, opset.version) for opset in restored.opset_import} == {("", 17), ("custom", 1)}
    assert (restored.producer_name, restored.producer_version, restored.domain, restored.model_version) == (
        "export-regression", "2", "lite_llm", 7
    )
    assert restored.doc_string == "Quantized model metadata regression"
    assert {prop.key: prop.value for prop in restored.metadata_props} == {"architecture": "qwen3"}
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in restored.graph.value_info
    }
    assert shapes["normalized"] == [1, 2, 32]


@pytest.mark.parametrize("head_dim", [None, 32])
def test_export_quantized_attention_shape_uses_model_head_dim(tmp_path, monkeypatch, head_dim):
    """The saved quantized ONNX uses the source geometry, including explicit head dimensions."""
    from types import SimpleNamespace
    from models.qwen2_5 import qwen2_5_exporter

    config = SimpleNamespace(model_type="qwen2", num_hidden_layers=1, hidden_size=64,
                             intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
                             vocab_size=32, max_position_embeddings=128, eos_token_id=0)
    if head_dim is not None:
        config.head_dim = head_dim

    class Exporter:
        """Supply a small graph to the production quantization path."""
        num_layers = 1
        model_name = "qwen2.5"

        def __init__(self):
            self.config = config

        @staticmethod
        def load(model_path, layers):
            """Keep the fixture geometry for the requested source."""
            assert model_path == "source.gguf" and layers is None

        @staticmethod
        def export(path, max_seq_len, chunk_size):
            """Write an ONNX graph with an attention output to infer."""
            del max_seq_len, chunk_size
            attention = helper.make_node("MsAttention", ["query"], ["context"], domain="custom")
            lmhead = helper.make_node("MatMul", ["hidden", "lm_head.weight"], ["logits"], name="/lm_head/MatMul")
            graph = helper.make_graph(
                [attention, lmhead], "head_dim",
                [helper.make_tensor_value_info("query", TensorProto.FLOAT16, [1]),
                 helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, 8, 64])],
                [helper.make_tensor_value_info("context", TensorProto.FLOAT16, [1]),
                 helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, 8, 32])],
                [onnx.numpy_helper.from_array(np.ones((64, 32), dtype=np.float16), "lm_head.weight")],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                             helper.make_opsetid("custom", 1)])
            onnx.save(model, path)

        @staticmethod
        def build_config(*_args):
            """Return an empty config for the fixture export path."""
            return {}

    monkeypatch.setattr(qwen2_5_exporter, "Qwen2Onnx", Exporter)
    monkeypatch.setattr(qwen2_5_exporter, "apply_shared_weight", lambda _model: None)
    monkeypatch.setattr(qwen2_5_exporter, "validate_contract", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(qwen2_5_exporter, "write_decoder_assets", lambda *_args: None)
    output = qwen2_5_exporter.export_qwen2_5("source.gguf", str(tmp_path), max_length=64, chunk_size=8,
                                              decoder_quant="q4_0")
    onnx_name = json.loads(Path(output).read_text(encoding="utf-8"))["onnx"]
    graph = onnx.load(tmp_path / onnx_name).graph
    context = next(value for value in graph.output if value.name == "context")
    assert [dim.dim_value for dim in context.type.tensor_type.shape.dim] == [1, 4, 8, head_dim or 16]


def test_fuse_add_rmsnorm():
    """Add -> MsRmsNorm gets fused into MsAddRmsNorm."""
    from utils.onnx_postprocess import fuse_add_rmsnorm

    rms = helper.make_node(
        "MsRmsNorm",
        name="layer0/rmsnorm",
        inputs=["residual_add", "norm.weight"],
        outputs=["norm_out"],
        epsilon=1e-6,
    )
    add = helper.make_node(
        "Add",
        name="layer0/add",
        inputs=["hidden", "residual"],
        outputs=["residual_add"],
    )
    out = helper.make_tensor_value_info("norm_out", TensorProto.FLOAT16, [1, 128, 8])
    graph = helper.make_graph([add, rms], "g", [], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8

    path = str(Path(__file__).parent / "tmp_fuse_add_rmsnorm.onnx")
    onnx.save(model, path)
    fused = fuse_add_rmsnorm(path, path)
    os.remove(path)

    assert any(n.op_type == "MsAddRmsNorm" for n in fused.graph.node)
    assert not any(n.op_type == "MsRmsNorm" for n in fused.graph.node)


def _make_contract_model(num_layers=2, embedding_quant=False):
    """Build a synthetic ONNX matching the NNRT contract (names/order only)."""

    input_names = [
        "valid_seq_len",
        "lmhead_idx",
        "rope_cos",
        "rope_sin",
        "inputs_embeds",
        "attention_mask",
        "embedding_weight",
    ]
    for i in range(num_layers):
        input_names.append(f"past_key_{i}")
        input_names.append(f"past_val_{i}")
    output_names = ["logits"]
    for i in range(num_layers):
        output_names.append(f"out_key_{i}")
        output_names.append(f"out_val_{i}")

    emb_dtype = TensorProto.UINT8 if embedding_quant else TensorProto.FLOAT16
    if embedding_quant:
        # Quantized graphs carry the lm_head skip switch right after the weight input.
        input_names.insert(input_names.index("embedding_weight") + 1, "skip_lmhead")
    inputs = [helper.make_tensor_value_info(
        name, TensorProto.INT32 if name == "skip_lmhead"
        else emb_dtype if name == "embedding_weight" else TensorProto.FLOAT16, [1])
        for name in input_names]
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1]) for name in output_names]
    graph = helper.make_graph([], "g", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    return model, input_names


def test_fused_export_uses_inplace_cache_and_attention(tmp_path):
    """Qwen2.5 traces a logits-only graph with the fused cache/attention ops."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from models.qwen2_5.qwen2_5_exporter import Qwen2Onnx

    config = transformers.Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=True, max_position_embeddings=128,
    )
    torch.manual_seed(11)
    model = transformers.Qwen2ForCausalLM(config).half().eval()
    exporter = Qwen2Onnx()
    exporter.config = config
    exporter.model = model
    exporter.num_layers, exporter.hidden_size, exporter.num_kv_heads = 2, 128, 2

    path = tmp_path / "tiny.onnx"
    exporter.export(str(path), max_seq_len=64, chunk_size=16)

    traced = onnx.load(str(path))
    assert [output.name for output in traced.graph.output] == ["logits"]
    assert [value.name for value in traced.graph.input] == [
        "valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "inputs_embeds",
        "attention_mask", "past_key_0", "past_val_0", "past_key_1", "past_val_1",
    ]
    fused = [node for node in traced.graph.node if node.op_type == "MsTransRopeScatterNDUpdate"]
    assert len(fused) == 2
    for layer, node in enumerate(fused):
        assert list(node.input[5:7]) == [f"past_key_{layer}", f"past_val_{layer}"]
        assert len(node.output) == 1
        attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        assert attrs["storage_layout"] == b"NZ"
    attention = [node for node in traced.graph.node if node.op_type == "MsAttention"]
    assert len(attention) == 2
    for layer, node in enumerate(attention):
        assert list(node.input[1:3]) == [f"past_key_{layer}", f"past_val_{layer}"]
    unfused = {"MsGroupMatmul", "MsAddSoftmax", "MsScatterND", "MsRotaryPosEmb"}
    assert not any(node.op_type in unfused for node in traced.graph.node)


def test_validate_contract_ok():
    """Test that a synthetic contract-conforming model passes validation."""
    from utils.onnx_postprocess import validate_contract

    model, _ = _make_contract_model(num_layers=2)
    path = str(Path(__file__).parent / "tmp_contract.onnx")
    onnx.save(model, path)
    try:
        assert validate_contract(path, num_layers=2) is True
    finally:
        os.remove(path)


def test_validate_contract_quant_dtype():
    """validate_contract rejects an embedding dtype that contradicts config."""
    from utils.onnx_postprocess import validate_contract

    model, _ = _make_contract_model(num_layers=1, embedding_quant=True)
    path = str(Path(__file__).parent / "tmp_contract_quant.onnx")
    onnx.save(model, path)
    try:
        assert validate_contract(path, num_layers=1, embedding_quant_method=QuantType.Q4_0) is True
        with pytest.raises(ValueError):
            validate_contract(path, num_layers=1)  # dtype mismatch
    finally:
        os.remove(path)


def test_validate_contract_rejects_bad_order():
    """validate_contract rejects input order that violates the NNRT contract."""
    from utils.onnx_postprocess import validate_contract

    model, input_names = _make_contract_model(num_layers=1)
    # Swap the first two inputs to break the contract order.
    model.graph.input[0].name, model.graph.input[1].name = input_names[1], input_names[0]
    path = str(Path(__file__).parent / "tmp_contract_bad.onnx")
    onnx.save(model, path)
    try:
        with pytest.raises(ValueError):
            validate_contract(path, num_layers=1)
    finally:
        os.remove(path)


def test_backend_sampling_append_node(tmp_path):
    """append_sample_node wires the fused sampler behind the base contract."""
    from utils.onnx_postprocess import SAMPLE_LOGITS_INPUT, append_sample_node, sample_input_names

    model, input_names = _make_contract_model(num_layers=2)
    path = tmp_path / "contract.onnx"
    onnx.save(model, str(path))

    append_sample_node(str(path), max_new_tokens=77)

    got = onnx.load(str(path))
    # 13 static sample_* knob inputs are appended behind the KV inputs; the
    # fused node taps logits through an explicit fp16 cast tensor. Pure
    # in-graph form: token_id is the sole boundary output (a logits boundary
    # output consumed in-graph corrupts the omg enum_shape compile).
    assert [vi.name for vi in got.graph.input] == input_names + sample_input_names()
    outputs = [output.name for output in got.graph.output]
    assert "logits" not in outputs and outputs[-1] == "token_id"

    cast = [n for n in got.graph.node if n.op_type == "Cast"]
    assert len(cast) == 1 and list(cast[0].output) == [SAMPLE_LOGITS_INPUT]
    assert cast[0].attribute[0].i == TensorProto.FLOAT16

    ms_sample = [n for n in got.graph.node if n.op_type == "MsSample"]
    assert len(ms_sample) == 1
    assert ms_sample[0].input[0] == SAMPLE_LOGITS_INPUT
    assert list(ms_sample[0].input[1:]) == sample_input_names()

    by_name = {vi.name: vi for vi in got.graph.input}
    assert by_name["sample_generated_tokens"].type.tensor_type.shape.dim[0].dim_value == 77
    assert by_name["sample_random"].type.tensor_type.elem_type == TensorProto.FLOAT16
    assert by_name["sample_do_sample"].type.tensor_type.elem_type == TensorProto.INT32


def test_attach_lora_config_takes_rank_and_bytes_from_meta(monkeypatch):
    """LoRA config carries rank and total_bytes read from the meta file."""
    from models.qwen2_5 import qwen2_5_exporter
    monkeypatch.setattr(qwen2_5_exporter, "load_lora_meta",
                        lambda _path: {"rank": 16, "total_bytes": 4096})
    config = {}
    qwen2_5_exporter._attach_lora_config(config, "layout.json")  # pylint: disable=protected-access
    assert config["lora"] == {
        "present": True,
        "input_name": "lora_weights",
        "total_bytes": 4096,
        "rank": 16,
    }


@pytest.mark.parametrize("hidden_size", [896, 1024])
def test_gguf_skeleton_uses_own_metadata_without_loading_weights(monkeypatch, tmp_path, hidden_size):
    """Q3 needs neither HF weights nor a second, potentially mismatched config."""
    from types import SimpleNamespace
    import gguf
    from transformers import modeling_gguf_pytorch_utils
    from models.qwen2_5 import qwen2_5_exporter

    path = tmp_path / "model.gguf"
    path.touch()
    metadata = {"model_type": "qwen2", "num_hidden_layers": 24, "intermediate_size": 4864,
                "max_position_embeddings": 32768, "hidden_size": 896,
                "num_attention_heads": 14, "num_key_value_heads": 2, "vocab_size": 151936}
    metadata["hidden_size"] = hidden_size
    calls = []

    def read_metadata(source, return_tensors):
        assert source == str(path)
        assert return_tensors is False
        return {"config": metadata}

    def make_model(config, **kwargs):
        assert kwargs["attn_implementation"] == "eager"
        calls.append(config)
        return SimpleNamespace(config=config, named_parameters=lambda: (),
                               eval=lambda: SimpleNamespace(config=config))

    monkeypatch.setattr(modeling_gguf_pytorch_utils, "load_gguf_checkpoint", read_metadata)
    monkeypatch.setattr(gguf, "GGUFReader", lambda _path: SimpleNamespace(fields={}))
    monkeypatch.setattr(qwen2_5_exporter, "register_private_q3_0_type", lambda: None)
    monkeypatch.setattr(qwen2_5_exporter.AutoConfig, "for_model", SimpleNamespace)
    monkeypatch.setattr(qwen2_5_exporter.AutoModelForCausalLM, "from_config", make_model)
    monkeypatch.setattr(qwen2_5_exporter.AutoModelForCausalLM, "from_pretrained",
                        lambda *_args, **_kwargs: pytest.fail("GGUF skeleton must not load full weights"))
    exporter = qwen2_5_exporter.Qwen2Onnx()
    if hidden_size != 896:
        with pytest.raises(ValueError, match="hidden_size=1024 is not divisible"):
            exporter.load(str(path))
        assert not calls
    else:
        exporter.load(str(path))
        assert len(calls) == 1
        assert exporter.config.tie_word_embeddings
        assert exporter.hidden_size == 896


def test_gguf_explicit_head_dim_matches_real_transformers_skeleton(monkeypatch, tmp_path):
    """Use GGUF key_length for actual Q/K/V/O projections, or reject unsupported Transformers."""
    import gguf
    from transformers import modeling_gguf_pytorch_utils
    from models.qwen2_5 import qwen2_5_exporter

    path = tmp_path / "explicit-head.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen2")
    writer.add_uint32("qwen2.attention.key_length", 32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    metadata = {"model_type": "qwen2", "num_hidden_layers": 1, "intermediate_size": 96,
                "max_position_embeddings": 128, "hidden_size": 64,
                "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 32}
    monkeypatch.setattr(modeling_gguf_pytorch_utils, "load_gguf_checkpoint",
                        lambda *_args, **_kwargs: {"config": metadata})
    exporter = qwen2_5_exporter.Qwen2Onnx()
    try:
        exporter.load(str(path))
    except ValueError as exc:
        assert "Transformers cannot construct" in str(exc)
        return
    attention = exporter.model.model.layers[0].self_attn
    assert exporter.config.head_dim == 32
    assert attention.q_proj.weight.shape == (128, 64)
    assert attention.k_proj.weight.shape == (64, 64)
    assert attention.v_proj.weight.shape == (64, 64)
    assert attention.o_proj.weight.shape == (64, 128)


def _trace_biased_projection(path):
    """Trace a projection with a retained bias slot and return its input."""
    import torch
    from onnxslim import slim
    from models.qwen2_5.qwen2_5_exporter import _preserve_gguf_bias_slots
    from utils.onnx_postprocess import duplicate_shared_initializers

    class Projection(torch.nn.Module):
        """Exercise the same named, biased projection emitted by the decoder."""

        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 16, bias=True).half()
            with torch.no_grad():
                self.q_proj.weight.fill_(0.25)
                self.q_proj.bias.zero_()

        def forward(self, hidden):
            """Project the hidden state through the test attention layer."""
            return self.q_proj(hidden)

    projection = Projection().eval()
    _preserve_gguf_bias_slots(projection)
    sample = torch.ones((1, 2, 32), dtype=torch.float16)
    torch.onnx.export(projection, sample, str(path), input_names=["hidden"], output_names=["output"],
                      opset_version=18, do_constant_folding=True, dynamo=False)
    graph = slim(str(path), skip_fusion_patterns=["FusionGemm"])
    duplicate_shared_initializers(graph)
    assert any(node.name == "/q_proj/Add" for node in graph.graph.node)
    return graph, sample


@pytest.mark.parametrize("zero_bias", [False, True])
def test_gguf_bias_survives_trace_slim_and_real_weight_injection(tmp_path, monkeypatch, zero_bias):
    """A real Linear keeps its Add slot, then receives the actual GGUF bias."""
    from onnx.reference import ReferenceEvaluator
    from models.qwen2_5 import qwen2_5_gguf_loader

    graph, sample = _trace_biased_projection(tmp_path / "projection.onnx")
    real_bias = np.zeros(16, dtype=np.float16) if zero_bias else np.arange(16, dtype=np.float16) / 16
    monkeypatch.setattr(qwen2_5_gguf_loader, "FP16_WEIGHT_MAP", {"/q_proj/Add": "blk.0.attn_q.bias"})
    replacements = qwen2_5_gguf_loader.load_decode_fp16_weight(
        graph, {"blk.0.attn_q.bias": real_bias}, layers=1
    )
    assert len(replacements) == 1
    for initializer in graph.graph.initializer:
        if initializer.name == replacements[0].name:
            initializer.CopyFrom(replacements[0])
    actual = ReferenceEvaluator(graph).run(None, {"hidden": sample.numpy()})[0]
    expected = np.full((1, 2, 16), 8, dtype=np.float16) + real_bias
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="Missing required GGUF tensor"):
        qwen2_5_gguf_loader.load_decode_fp16_weight(graph, {}, layers=1)
