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
"""Regression checks for the model-specific Qwen3-VL export helpers."""

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from gguf import GGMLQuantizationType
from onnx import TensorProto, helper

from models.qwen3_vl_embedding.export_helpers import resolve_mmproj, validate_embedding_contract
from models.qwen3_vl_embedding import export_helpers


@pytest.mark.parametrize("corruption", [None, "input_order", "output_name"])
def test_embedding_contract_rejects_misbound_graph_io(tmp_path, corruption):
    """DeepStack/cache input order and the pooled output remain strict contracts."""
    inputs = ["valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "inputs_embeds", "attention_mask",
              "deepstack_embeds_0", "past_key_0", "past_val_0"]
    outputs = ["embedding", "out_key_0", "out_val_0"]
    if corruption == "input_order":
        inputs[6], inputs[7] = inputs[7], inputs[6]
    if corruption == "output_name":
        outputs[0] = "logits"
    graph = helper.make_graph([], "contract", [helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1])
                                              for n in inputs],
                              [helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1]) for n in outputs])
    path = tmp_path / "text.onnx"
    onnx.save(helper.make_model(graph), path)
    if corruption is None:
        assert validate_embedding_contract(str(path), 1, 1)
    else:
        with pytest.raises(ValueError, match="NNRT contract mismatch"):
            validate_embedding_contract(str(path), 1, 1)


@pytest.mark.parametrize("name", ["v.position_embd", "v.patch_embd.weight.1", "v.blk.0.attn_qkv.weight"])
def test_quantized_vision_weights_decode_to_logical_shape(name):
    """Decode quantized vision weights into their logical tensor shapes."""
    from utils.gguf_mapping import load_vision_file_from_tensors

    # A Q8_0 block stores one fp16 scale followed by 32 signed bytes.
    block = np.ones((1, 34), dtype=np.uint8)
    block[0, :2] = np.array([0.5], dtype="<f2").view(np.uint8)
    tensor = SimpleNamespace(name=name, tensor_type=GGMLQuantizationType.Q8_0, data=block)
    result = load_vision_file_from_tensors([tensor])
    weight = result["v.position_embd.weight" if name == "v.position_embd" else name]
    np.testing.assert_array_equal(weight, np.full((1, 32), 0.5, dtype=np.float16))


def test_mmproj_explicit_path_takes_precedence_over_sibling(tmp_path):
    """Moving source discovery must preserve explicit selection and missing-file errors."""
    sibling = tmp_path / "mmproj-model.gguf"
    sibling.touch()
    explicit = tmp_path / "selected.gguf"
    explicit.touch()
    args = SimpleNamespace(model=str(tmp_path / "text.gguf"), mmproj=str(explicit))
    assert resolve_mmproj(args) == str(explicit)
    args.mmproj = None
    assert resolve_mmproj(args) == str(sibling)
    args.mmproj = str(tmp_path / "missing.gguf")
    with pytest.raises(ValueError, match="--mmproj not found"):
        resolve_mmproj(args)


@pytest.fixture(name="embedding_pipeline_stubs")
def fixture_embedding_pipeline_stubs(tmp_path, monkeypatch):
    """Replace expensive steps at their owning model module, keeping orchestration real."""
    calls = {}
    architecture = {
        "hidden_size": 64, "num_heads": 4, "num_kv_heads": 2, "head_dim": 16,
        "num_layers": 2, "num_deepstack": 1,
        "vision": {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
                   "deepstack_visual_indexes": [1], "num_position_embeddings": 2304},
    }

    def fake_exporter(**kwargs):
        calls["export"] = kwargs
        (tmp_path / "architecture.json").write_text(json.dumps(architecture))

    def fake_compile(**kwargs):
        options = kwargs.pop("options", None)
        if options is not None:
            for field in ("omc_path", "platform", "save_external_weights", "input_shapes"):
                kwargs[field] = getattr(options, field)
        calls.setdefault("compiles", []).append(kwargs)
        directory = Path(kwargs["omc_path"])
        directory.mkdir()
        (directory / export_helpers.EXTERNAL_WEIGHT_FILE).touch()
        return str(directory / (directory.name + ".omc"))

    def fake_tokenizer(**kwargs):
        calls["tokenizer"] = kwargs
        directory = Path(kwargs["output_dir"])
        directory.mkdir()
        (directory / "generation_policy.json").write_text("{}")
        return str(directory / "vocab.bin")

    def fake_pack(request):
        calls["package"] = request
        return request.output_path

    def fake_loader(request):
        calls["inject"] = asdict(request)

    monkeypatch.setattr(export_helpers, "compile_omc", fake_compile)
    monkeypatch.setattr(export_helpers, "compile_vision_omc", fake_compile)
    monkeypatch.setattr(export_helpers, "export_tokenizer", fake_tokenizer)
    monkeypatch.setattr(export_helpers, "build_single_file_msl", fake_pack)
    monkeypatch.setattr(export_helpers, "build_qwen3_vl_skeleton", lambda *_: ("skeleton", None))
    metadata = {
        "exporter": fake_exporter, "gguf_loader": fake_loader, "layers": 2,
        "model_name": "qwen3-vl", "external_weights": True,
        "vision_onnx_name": "vision.onnx", "quant_name": "text_quant.onnx",
        "vision_quant_name": "vision_quant.onnx", "gguf_name": "text_gguf.onnx",
        "vision_gguf_name": "vision_gguf.onnx", "embedding_retrieval_template": "template",
    }
    return calls, metadata


@pytest.mark.parametrize("model_kind", ["hf", "gguf"])
def test_embedding_pipeline_compiles_and_packages_both_sources(tmp_path, embedding_pipeline_stubs, model_kind):
    """HF and GGUF keep their artifacts, geometry, external weights and package contracts."""
    calls, metadata = embedding_pipeline_stubs
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.touch()
    args = SimpleNamespace(model=str(tmp_path / "model"), mmproj=str(mmproj),
                           output=str(tmp_path / "out.msl"), quant_type="q4_0",
                           vision_image_size="256x512", max_length=1024, chunk_size=64, target="kirin9030")
    assert export_helpers.run_embedding_pipeline(args, str(tmp_path), metadata, model_kind) == args.output
    text, vision = calls["compiles"]
    assert text["chunk_sizes"] == (64,)
    assert "deepstack_embeds_0:1,-1,64" in text["input_shapes"]
    assert vision["n_patches"] == 16 * 32 and vision["patch_bytes"] == 1536
    assert text["save_external_weights"] and vision["save_external_weights"]
    assert text["platform"] == vision["platform"] == args.target
    assert calls["tokenizer"]["chat_template"] == "template"
    package = calls["package"]
    assert package.task == "embedding"
    assert package.architecture["embedding_instruction"] == "Represent the user's input."
    assert package.npu_config["q4_0_weight_layout"] == "q4_0_nzf_compact_phase4"
    assert package.external_weight_path == str(tmp_path / "model" / "SubGraph_0.weight")
    assert package.vision_external_weight_path == str(tmp_path / "vision_model" / "SubGraph_0.weight")
    assert calls["export"]["options"].vision_quant == "W4A16"
    if model_kind == "gguf":
        assert calls["export"]["skeleton_model"] == "skeleton"
        assert calls["inject"]["mmproj_path"] == str(mmproj)
        assert calls["inject"]["grid_h"] == 16 and calls["inject"]["grid_w"] == 32
        assert calls["inject"]["num_grid_per_side"] == 48
        assert text["onnx_path"] == str(tmp_path / metadata["gguf_name"])
        assert package.embedding_path == str(tmp_path / "embedding_weight.bin")
    else:
        assert calls["export"]["skeleton_model"] is None and "inject" not in calls
        assert text["onnx_path"] == str(tmp_path / metadata["quant_name"])
        assert package.embedding_path == str(tmp_path / "embedding_quant.bin")


@pytest.mark.parametrize("quant_type", ["q3_0", "s16s4"])
def test_embedding_pipeline_rejects_unsupported_quantization(tmp_path, embedding_pipeline_stubs, quant_type):
    """Unsupported quantization must fail before any expensive step runs."""
    calls, metadata = embedding_pipeline_stubs
    args = SimpleNamespace(vision_image_size="256x256", quant_type=quant_type)
    with pytest.raises(ValueError, match=f"{quant_type} is not supported"):
        export_helpers.run_embedding_pipeline(args, str(tmp_path), metadata, "hf")
    assert not calls
