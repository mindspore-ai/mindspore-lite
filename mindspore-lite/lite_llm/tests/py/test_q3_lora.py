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
"""Q3 decoder, Q4 tied head and packed LoRA compilation contracts."""

import numpy as np
import onnx
import pytest

from lora.apply_lora import apply_lora_file
from lora.lora_layout import jcs_dumps
from lora.lora_pack import pack_tensors
from utils.export_quant import QuantizationConfig, apply_shared_weight, quantize_linear_ops
from utils.omc_compiler import OmgOptions, build_omg_command
from utils.onnx_postprocess import validate_contract
from utils.quantization import QuantType, get_quant_preset


PROJECTION = "/model/layers.0/self_attn/q_proj"


def _projection_graph(sequence):
    """Create a small executable projection followed by a tied language head."""
    helper = onnx.helper
    fp16 = onnx.TensorProto.FLOAT16
    inputs = [
        helper.make_tensor_value_info("valid_seq_len", onnx.TensorProto.INT32, [1]),
        helper.make_tensor_value_info("lmhead_idx", onnx.TensorProto.INT32, [1]),
        helper.make_tensor_value_info("rope_cos", fp16, [1, sequence, 64]),
        helper.make_tensor_value_info("rope_sin", fp16, [1, sequence, 64]),
        helper.make_tensor_value_info("inputs_embeds", fp16, [1, sequence, 128]),
        helper.make_tensor_value_info("attention_mask", fp16, [1, 1, sequence, 64]),
        helper.make_tensor_value_info("past_key_0", fp16, [1, 1, 64, 64]),
        helper.make_tensor_value_info("past_val_0", fp16, [1, 1, 64, 64]),
    ]
    weight = np.tile(np.arange(-4, 4, dtype=np.float16), (128, 16))
    nodes = [
        helper.make_node("MatMul", ["inputs_embeds", "decoder"], ["hidden"], name='/'.join((PROJECTION, "MatMul"))),
        helper.make_node("MatMul", ["hidden", "head"], ["logits"], name="/lm_head/MatMul"),
    ]
    graph = helper.make_graph(
        nodes, "q3_lora", inputs,
        [helper.make_tensor_value_info("logits", fp16, [1, sequence, 128])],
        [onnx.numpy_helper.from_array(weight, "decoder"),
         onnx.numpy_helper.from_array(np.eye(128, dtype=np.float16), "head")],
        value_info=[helper.make_tensor_value_info("hidden", fp16, [1, sequence, 128])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


@pytest.mark.parametrize("sequence", [1, 64])
def test_q3_lora_retains_packing_and_q4_head_on_9030(tmp_path, sequence):
    """Real quantization and LoRA rewriting preserve the compiler's byte ABI."""
    get_quant_preset(QuantType.Q3_0).validate_target("kirin9030")
    model = quantize_linear_ops(_projection_graph(sequence), QuantizationConfig("q4_0"),
                                QuantizationConfig("q3_0"))
    embedding = apply_shared_weight(model)
    assert embedding.quant_type is QuantType.Q4_0
    nodes = {node.name: node for node in model.graph.node}
    projection = nodes['/'.join((PROJECTION, "MatMul_quant"))]
    before = next(weight.SerializeToString() for weight in model.graph.initializer
                  if weight.name == projection.input[1])
    assert projection.op_type == "MsQuant3N0Group32"
    assert onnx.helper.get_attribute_value(projection.attribute[0]) == [128, 128]
    assert nodes["/lm_head/MatMul_quant"].input[1] == "embedding_weight"
    assert nodes["/lm_head/MatMul_quant"].op_type == "MsLMHeadQ4N0"
    meta = pack_tensors({
        '/'.join((PROJECTION, "lora_a/weight")): np.ones((128, 16), dtype=np.int8),
        '/'.join((PROJECTION, "lora_a/scale")): np.full((4, 16), 0.125, dtype=np.float16),
        '/'.join((PROJECTION, "lora_b/weight")): np.full((16, 128), 0.25, dtype=np.float16),
    }, str(tmp_path))
    meta_path = tmp_path / "lora_meta.json"
    assert meta_path.read_bytes() == jcs_dumps(meta)
    model_path = tmp_path / "q3.onnx"
    onnx.save(model, model_path)
    apply_lora_file(str(model_path), str(meta_path))
    rewritten = onnx.load(model_path)
    assert before in [weight.SerializeToString() for weight in rewritten.graph.initializer]
    validate_contract(str(model_path), 1, embedding_quant_method=QuantType.Q4_0, inplace_cache=True, has_lora=True)
    nodes = {node.name: node for node in rewritten.graph.node}
    assert nodes['/'.join((PROJECTION, "MsLoraA"))].input == ["inputs_embeds", "lora_weights"]
    assert nodes['/'.join((PROJECTION, "LoraAdd"))].output == ["hidden"]
    assert nodes["/lm_head/MatMul_quant"].input == ["hidden", "embedding_weight", "skip_lmhead"]
    command = build_omg_command(
        str(model_path), str(tmp_path / "q3"),
        {"num_layers": 1, "hidden_size": 128, "vocab_size": 128, "num_heads": 2, "num_kv_heads": 1},
        64, (1, 64), QuantType.Q4_0,
        OmgOptions(platform="kirin9030", omg="/ddk/omg",
                   save_external_weights=True, lora_total_bytes=meta["total_bytes"]),
    )
    assert "--platform=kirin9030" in command
    assert "--save_weights_as_external_data=true" in command
    shapes = next(item.removeprefix("--input_shape=") for item in command if item.startswith("--input_shape="))
    assert f"embedding_weight:9216;skip_lmhead:1;lora_weights:{meta['total_bytes']};past_key_0:" in shapes
