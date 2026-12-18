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
"""Tests for the one-click export entry point (``export/mslite_llm_export.py``).

The flat export scripts live in the ``export/`` tree; tests import them by file
path.  The heavy pipeline steps (skeleton export / omg / mspacker) require a DDK
environment and a real model, so only the pure interface logic is exercised here.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.qwen3_vl_embedding.export_helpers import embedding_input_shapes, parse_vision_image_size


_EXPORT_DIR = Path(__file__).resolve().parents[2] / "export"


@pytest.fixture(scope="module", name="export_module")
def export_module_fixture():
    """Load the export entry point module from export/ by file path."""
    spec = importlib.util.spec_from_file_location(
        "mslite_llm_export", str(_EXPORT_DIR / "mslite_llm_export.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detect_model_kind(export_module,  # pylint: disable=redefined-outer-name
    tmp_path):
    """Model-kind detection: HF dir, GGUF file and unknown are distinct."""
    hf_dir = tmp_path / "model_dir"
    hf_dir.mkdir()
    gguf = tmp_path / "model.gguf"
    gguf.write_text("")
    txt = tmp_path / "model.txt"
    txt.write_text("")

    assert export_module.detect_model_kind(str(hf_dir)) == "hf"
    assert export_module.detect_model_kind(str(gguf)) == "gguf"

    with pytest.raises(ValueError):
        export_module.detect_model_kind(str(txt))
    with pytest.raises(ValueError):
        export_module.detect_model_kind(str(tmp_path / "missing"))


def test_detect_model_type_hf(export_module,  # pylint: disable=redefined-outer-name
    tmp_path):
    """An HF dir with config.json reports model type from its arch name."""
    hf_dir = tmp_path / "model_dir"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen2", "num_hidden_layers": 24}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen2_5", 24)

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen2", "num_hidden_layers": 36}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen2_5", 36)

    (hf_dir / "config.json").write_text(
        '{"model_type": "llama", "num_hidden_layers": 24}'
    )
    with pytest.raises(ValueError, match="unsupported model architecture"):
        export_module.detect_model_type(str(hf_dir))

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3", "num_hidden_layers": 8}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen3", 8)

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3", "num_hidden_layers": 28}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen3", 28)

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3", "num_hidden_layers": 36}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen3", 36)

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3", "num_hidden_layers": 12}'
    )
    with pytest.raises(ValueError, match="unsupported model size"):
        export_module.detect_model_type(str(hf_dir))


@pytest.mark.parametrize("source_type", ["F16", "BF16", "Q4_0"])
def test_s16s4_source_types(export_module, tmp_path, monkeypatch, source_type):
    """Accept original floating weights and reject a second lossy quantization."""
    import gguf
    model = tmp_path / "model.gguf"
    model.touch()
    projections = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    tensor_type = getattr(gguf.GGMLQuantizationType, source_type)
    names = [f"blk.0.{projection}.weight" for projection in projections]
    tensors = [SimpleNamespace(name=name, tensor_type=tensor_type) for name in names]
    monkeypatch.setattr(gguf, "GGUFReader", lambda path: SimpleNamespace(tensors=tensors))
    if source_type == "Q4_0":
        with pytest.raises(ValueError, match="original F16/BF16"):
            export_module.validate_s16s4_source(str(model), 1)
    else:
        export_module.validate_s16s4_source(str(model), 1)


def test_qwen3_structural_validation(export_module):  # pylint: disable=redefined-outer-name
    """Both supported sizes use structural validation rather than MiniMind dimensions."""
    qwen3_cls = export_module.export_qwen3.__globals__["Qwen3Onnx"]

    def valid_config(layers):
        return SimpleNamespace(
            model_type="qwen3",
            num_hidden_layers=layers,
            hidden_act="silu",
            use_sliding_window=False,
            num_experts=0,
            tie_word_embeddings=True,
        )

    for layers in (8, 36):
        exporter = qwen3_cls()
        exporter.config = valid_config(layers)
        exporter._validate_config()  # pylint: disable=protected-access

    invalid = valid_config(36)
    invalid.num_experts = 8
    exporter.config = invalid
    with pytest.raises(ValueError, match="MoE"):
        exporter._validate_config()  # pylint: disable=protected-access

    invalid = valid_config(36)
    invalid.tie_word_embeddings = False
    exporter.config = invalid
    with pytest.raises(ValueError, match="tied"):
        exporter._validate_config()  # pylint: disable=protected-access


def test_qwen3_hf_load_disables_remote_code(export_module, monkeypatch, tmp_path):  # pylint: disable=redefined-outer-name
    """HF-directory loading uses the built-in transformers Qwen3 implementation."""
    qwen3_globals = export_module.export_qwen3.__globals__
    qwen3_cls = qwen3_globals["Qwen3Onnx"]
    calls = {}
    config = SimpleNamespace(
        model_type="qwen3",
        num_hidden_layers=8,
        hidden_act="silu",
        use_sliding_window=False,
        num_experts=0,
        tie_word_embeddings=True,
        hidden_size=2560,
        num_key_value_heads=8,
    )

    class FakeModel:
        def __init__(self, model_config):
            self.config = model_config

        def eval(self):
            """Return the fake model in evaluation mode."""
            return self

    def load_config(path, **kwargs):
        del path
        calls["config"] = kwargs
        return config

    def load_model(path, **kwargs):
        del path
        calls["model"] = kwargs
        return FakeModel(kwargs["config"])

    monkeypatch.setattr(qwen3_globals["AutoConfig"], "from_pretrained", load_config)
    monkeypatch.setattr(qwen3_globals["AutoModelForCausalLM"], "from_pretrained", load_model)
    monkeypatch.setattr(qwen3_globals["AutoTokenizer"], "from_pretrained", lambda path: object())

    qwen3_cls().load(str(tmp_path), layers=36)
    assert calls["config"]["trust_remote_code"] is False
    assert calls["model"]["trust_remote_code"] is False
    assert config.num_hidden_layers == 36


def _generation_quantization_cases():
    """Cover each supported quantization with GGUF and HF input."""
    families = [
        ("qwen3", 8, ("q4_0", "s16s4")),
        ("qwen3", 36, ("q4_0", "s16s4")),
        ("qwen2_5", 24, ("q4_0", "q3_0")),
        ("minicpm", 40, ("q4_0",)),
    ]
    for family, layers, quant_types in families:
        for kind in ("gguf", "hf"):
            for quant_type in quant_types:
                yield family, layers, kind, quant_type


def _stub_generation_outputs(work_dir, model_info, calls, quant_type):
    """Provide decoder, compiler and tokenizer artifacts for the test pipeline."""
    def fake_exporter(**kwargs):
        calls["export_layers"] = kwargs["layers"]
        calls["decoder_quant"] = kwargs["decoder_quant"]
        calls["embedding_quant"] = kwargs["embedding_quant"]
        (work_dir / model_info["quant_name" if kwargs["decoder_quant"] else "onnx_name"]).write_bytes(b"onnx")
        (work_dir / "architecture.json").write_text(json.dumps({"vocab_size": 128, "hidden_size": 128}))
        config_path = work_dir / "export_config.json"
        npu = {"embedding_format": "W4A16"}
        if quant_type == "s16s4":
            npu = {"embedding_format": "S16S4", "embedding_activation_scale": 0.125}
        config_path.write_text(json.dumps({"npu": npu}))
        return str(config_path)

    def fake_compile(**kwargs):
        options = kwargs.pop("options", None)
        if options is not None:
            for field in options._fields:
                kwargs[field] = getattr(options, field)
        calls["onnx_path"] = kwargs["onnx_path"]
        calls["compile_quant"] = kwargs["embedding_quant"]
        calls["platform"] = kwargs["platform"]
        calls["save_external_weights"] = kwargs["save_external_weights"]
        output_dir = work_dir / "model"
        output_dir.mkdir()
        path = output_dir / "model.omc"
        path.write_bytes(b"omc")
        (output_dir / "SubGraph_0.weight").write_bytes(b"external-weights")
        return str(path)

    def fake_tokenizer(**_kwargs):
        tokenizer_dir = work_dir / "tokenizer"
        tokenizer_dir.mkdir()
        (tokenizer_dir / "generation_policy.json").write_text("{}")
        vocab = tokenizer_dir / "vocab.bin"
        vocab.write_bytes(b"vocab")
        return str(vocab)

    return {"exporter": fake_exporter, "compile": fake_compile, "tokenizer": fake_tokenizer}


def _install_generation_doubles(export_module, monkeypatch, work_dir, case):
    """Replace external pipeline stages while capturing their inputs."""
    family, layers, kind, quant_type = case
    quant = export_module.QuantType(quant_type)
    embedding_quant = export_module.QuantType.Q4_0 if quant_type == "q3_0" else quant
    model_info = export_module.MODEL_TYPES[family]
    calls = {}
    stages = _stub_generation_outputs(work_dir, model_info, calls, quant_type)
    monkeypatch.setitem(model_info, "exporter", stages["exporter"])
    monkeypatch.setattr(export_module, "compile_omc", stages["compile"])
    monkeypatch.setattr(export_module, "export_tokenizer", stages["tokenizer"])

    def fake_loader(**kwargs):
        calls["loader_layers"] = kwargs["layers"]

    monkeypatch.setattr(export_module, "detect_model_kind", lambda _model: kind)
    monkeypatch.setattr(export_module, "detect_model_type", lambda _model: (family, layers))
    monkeypatch.setattr(export_module, "open_gguf_reader", lambda _model: object())
    monkeypatch.setattr(export_module, "detect_gguf_quantization", lambda _reader: (quant, embedding_quant))
    if family == "qwen2_5":
        monkeypatch.setitem(model_info, "validate_source", lambda *_: None)
    monkeypatch.setitem(model_info, "gguf_loader", fake_loader)

    def fake_pack(request):
        calls["package_name"] = request.package_name
        calls["architecture"] = request.architecture
        calls["npu_config"] = request.npu_config
        calls["embedding_path"] = request.embedding_path
        calls["external_weight_path"] = request.external_weight_path
        return request.output_path

    monkeypatch.setattr(export_module, "build_single_file_msl", fake_pack)

    return calls


def _injects_gguf_weights(quant_type, kind):
    """Whether this quantization case injects weights from a GGUF source."""
    return quant_type in ("q4_0", "q3_0") and kind == "gguf"


def _assert_generation_quant_calls(calls, case, export_module):
    """Check export, weight injection and compile choices for one quantization case."""
    layers = case[1]
    quant_type = case[3]
    quant = export_module.QuantType(quant_type)
    embedding_quant = export_module.QuantType.Q4_0 if quant_type == "q3_0" else quant
    inject_gguf = _injects_gguf_weights(quant_type, case[2])
    assert calls["export_layers"] == layers
    assert calls["decoder_quant"] == quant
    assert calls["embedding_quant"] == embedding_quant
    assert calls.get("loader_layers") == (layers if inject_gguf else None)
    assert calls["compile_quant"] == embedding_quant


def _assert_generation_output_paths(calls, case, export_module, work_dir):
    """Check ONNX and embedding artifact paths selected for one quantization case."""
    model_info = export_module.MODEL_TYPES[case[0]]
    inject_gguf = _injects_gguf_weights(case[3], case[2])
    assert calls["onnx_path"] == str(
        work_dir / model_info["gguf_name" if inject_gguf else "quant_name"])
    assert calls["embedding_path"] == str(
        work_dir / ("embedding_weight.bin" if inject_gguf else "embedding_quant.bin"))


def _assert_generation_npu_config(calls, case, export_module):
    """Check packaged NPU metadata for one quantization case."""
    family = case[0]
    quant_type = case[3]
    model_info = export_module.MODEL_TYPES[family]
    assert calls["npu_config"]["embedding_format"] == ("S16S4" if quant_type == "s16s4" else "W4A16")
    assert calls["npu_config"]["scale_gp_size"] == (128 if quant_type == "s16s4" else 32)
    assert "activation_scale" not in calls["npu_config"]
    assert calls["npu_config"].get("embedding_activation_scale") == (
        0.125 if quant_type == "s16s4" else None)
    assert calls["package_name"] == "custom-output"
    assert calls["architecture"]["name"] == model_info["model_name"]
    assert calls["npu_config"].get("q4_0_weight_layout") == (
        "q4_0_nzf_compact_phase4" if quant_type in ("q4_0", "q3_0") else None
    )
    assert calls["save_external_weights"] == (family in ("qwen3", "qwen2_5"))


@pytest.mark.parametrize("case", list(_generation_quantization_cases()))
@pytest.mark.parametrize("target", ["kirin9020", "kirin9030"])
def test_model_quantization_pipeline(export_module, monkeypatch, tmp_path, case, target):
    """The selected mode controls export, weight injection and package metadata."""
    quant_type = case[3]
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    calls = _install_generation_doubles(export_module, monkeypatch, work_dir, case)
    args = SimpleNamespace(
        model="model.gguf",
        output=str(tmp_path / "custom-output.msl"),
        max_length=1024,
        chunk_size=64,
        target="kirin9030" if quant_type == "s16s4" else target,
        quant_type=quant_type,
    )
    assert export_module.run_pipeline(args, str(work_dir)) == args.output
    _assert_generation_quant_calls(calls, case, export_module)
    _assert_generation_output_paths(calls, case, export_module, work_dir)
    _assert_generation_npu_config(calls, case, export_module)
    assert calls["platform"] == args.target



@pytest.mark.parametrize("names,detail", [
    ({"model_name": "model"}, "missing=['gguf_name', 'onnx_name', 'quant_name'], unexpected=[]"),
    ({"onnx_name": "a", "quant_name": "b", "gguf_name": "c", "model_name": "d", "exporter": "e"},
     "missing=[], unexpected=['exporter']"),
    (None, "NoneType"),
    ({"onnx_name": None, "quant_name": "b", "gguf_name": "c", "model_name": "d"}, "onnx_name"),
    ({"onnx_name": "a", "quant_name": "", "gguf_name": "c", "model_name": "d"}, "quant_name"),
])
def test_qwen2_invalid_resolved_names(export_module, monkeypatch, tmp_path, names, detail):
    """Reject invalid hook results before invoking the exporter."""
    mt = export_module.MODEL_TYPES["qwen2_5"]
    calls = []
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen2_5", 28))
    monkeypatch.setitem(mt, "validate_source", lambda *_: None)
    monkeypatch.setitem(mt, "resolve_names", lambda _: names)
    monkeypatch.setitem(mt, "exporter", lambda **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError) as error:
        export_module.run_pipeline(SimpleNamespace(model="model"), str(tmp_path))
    assert "qwen2_5" in str(error.value) and "resolve_names" in str(error.value)
    assert detail in str(error.value)
    assert not calls


def test_qwen2_resolve_names_exception(export_module, monkeypatch, tmp_path):
    """Preserve hook exceptions as causes before invoking the exporter."""
    mt = export_module.MODEL_TYPES["qwen2_5"]
    calls = []
    original = RuntimeError("hook error")

    def fail_hook(path):
        raise original

    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen2_5", 28))
    monkeypatch.setitem(mt, "validate_source", lambda *_: None)
    monkeypatch.setitem(mt, "resolve_names", fail_hook)
    monkeypatch.setitem(mt, "exporter", lambda **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError) as error:
        export_module.run_pipeline(SimpleNamespace(model="model"), str(tmp_path))
    assert "qwen2_5" in str(error.value) and "resolve_names" in str(error.value)
    assert error.value.__cause__ is original
    assert not calls


@pytest.mark.parametrize("layers", [1, 28])
def test_qwen2_resolved_names_pipeline(export_module, monkeypatch, tmp_path, layers):
    """Hooks override names per invocation without changing the family defaults."""
    mt = export_module.MODEL_TYPES["qwen2_5"]
    names = {"onnx_name": "qwen2_5_1b5.onnx", "quant_name": "qwen2_5_1b5_quant.onnx",
             "gguf_name": "qwen2_5_1b5_gguf.onnx", "model_name": "qwen2.5-1.5b"}
    calls = {}

    def fake_exporter(**kwargs):
        calls.update(kwargs)
        (tmp_path / names["quant_name"]).touch()
        (tmp_path / "architecture.json").write_text("{}")
        config = tmp_path / "config.json"
        config.write_text('{"npu": {}}')
        return str(config)

    def fake_compile(**kwargs):
        calls["compiled"] = kwargs["onnx_path"]
        (tmp_path / "SubGraph_0.weight").touch()
        return str(tmp_path / "model.omc")

    def fake_tokenizer(**kwargs):
        path = Path(kwargs["output_dir"])
        path.mkdir()
        (path / "generation_policy.json").write_text("{}")
        return str(path / "vocab.bin")

    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen2_5", layers))
    monkeypatch.setitem(mt, "exporter", fake_exporter)
    monkeypatch.setitem(mt, "validate_source", lambda path, count: calls.update(source=(path, count)))
    monkeypatch.setitem(mt, "resolve_names", lambda _: names)
    original = dict(mt)
    monkeypatch.setattr(export_module, "compile_omc", fake_compile)
    monkeypatch.setattr(export_module, "export_tokenizer", fake_tokenizer)
    monkeypatch.setattr(export_module, "build_single_file_msl", lambda request: request.output_path)
    args = SimpleNamespace(model="model", output=str(tmp_path / "out.msl"), max_length=1024,
                           chunk_size=64, target="kirin9020", quant_type="q4_0")
    assert export_module.run_pipeline(args, str(tmp_path)) == args.output
    assert calls["source"] == ("model", layers)
    assert calls["layers"] == layers
    assert calls["onnx_name"] == names["onnx_name"]
    assert calls["model_name"] == names["model_name"]
    assert calls["compiled"] == str(tmp_path / names["quant_name"])
    assert mt == original


@pytest.mark.parametrize("dirname,onnx_name,model_name,quant_name", [
    ("ms-model", "qwen2_5.onnx", "qwen2.5", "qwen2_5_quant.onnx"),
    ("Qwen2.5-1.5B-Instruct", "qwen2_5_1b5.onnx", "qwen2.5-1.5b", "qwen2_5_1b5_quant.onnx"),
])
def test_qwen2_real_names_pipeline(export_module, monkeypatch, tmp_path, dirname, onnx_name, model_name, quant_name):
    """The real name resolver drives exporter and compiler names from the path."""
    model = tmp_path / dirname
    model.mkdir()
    calls = {}
    mt = export_module.MODEL_TYPES["qwen2_5"]

    def fake_exporter(**kwargs):
        calls.update(kwargs)
        (tmp_path / (Path(kwargs["onnx_name"]).stem + "_quant.onnx")).touch()
        (tmp_path / "architecture.json").write_text("{}")
        config = tmp_path / "config.json"
        config.write_text('{"npu": {}}')
        return str(config)

    def fake_compile(**kwargs):
        calls["compiled"] = kwargs["onnx_path"]
        (tmp_path / "SubGraph_0.weight").touch()
        return str(tmp_path / "model.omc")

    def fake_tokenizer(**kwargs):
        path = Path(kwargs["output_dir"])
        path.mkdir()
        (path / "generation_policy.json").write_text("{}")
        return str(path / "vocab.bin")

    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen2_5", 1))
    monkeypatch.setitem(mt, "exporter", fake_exporter)
    monkeypatch.setitem(mt, "validate_source", lambda *_: None)
    monkeypatch.setattr(export_module, "compile_omc", fake_compile)
    monkeypatch.setattr(export_module, "export_tokenizer", fake_tokenizer)
    monkeypatch.setattr(export_module, "build_single_file_msl", lambda request: request.output_path)
    args = SimpleNamespace(model=str(model), output=str(tmp_path / "out.msl"), max_length=1024,
                           chunk_size=64, target="kirin9020", quant_type="q4_0")
    assert export_module.run_pipeline(args, str(tmp_path)) == args.output
    assert calls["onnx_name"] == onnx_name
    assert calls["model_name"] == model_name
    assert calls["compiled"] == str(tmp_path / quant_name)


@pytest.mark.parametrize("layers", [28, 30])
def test_qwen2_arbitrary_layers(export_module, tmp_path, layers):
    """Qwen2 layer counts are checked against weights rather than a whitelist."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": layers}))
    assert export_module.detect_model_type(str(tmp_path)) == ("qwen2_5", layers)


def test_external_weight_policy_preserves_qwen_families(export_module):  # pylint: disable=redefined-outer-name
    """Every supported Qwen size preserves external decoder weights."""
    qwen3 = export_module.MODEL_TYPES["qwen3"]
    qwen2_5 = export_module.MODEL_TYPES["qwen2_5"]

    assert qwen3["external_weights"] is True
    assert qwen2_5["external_weights"] is True


def test_qwen2_neutral_artifact_names(export_module):
    """The registry exposes all four neutral defaults."""
    from models.qwen2_5.qwen2_5_exporter import QWEN2_5_NEUTRAL_NAMES

    mt = export_module.MODEL_TYPES["qwen2_5"]
    assert {key: mt[key] for key in QWEN2_5_NEUTRAL_NAMES} == QWEN2_5_NEUTRAL_NAMES


def test_qwen3_family_artifact_names(export_module):  # pylint: disable=redefined-outer-name
    """Generated Qwen3 artifacts use family names for every supported size."""
    qwen3 = export_module.MODEL_TYPES["qwen3"]
    assert qwen3["onnx_name"] == "qwen3.onnx"
    assert qwen3["quant_name"] == "qwen3_quant.onnx"
    assert qwen3["gguf_name"] == "qwen3_gguf.onnx"
    assert qwen3["model_name"] == "qwen3"


def test_parser_interface(export_module,  # pylint: disable=redefined-outer-name
    tmp_path):
    """CLI parser defaults and custom overrides wire up correctly."""
    gguf = tmp_path / "model.gguf"
    gguf.write_text("")

    args = export_module.build_parser().parse_args(
        ["--target", "kirin9020", "--model", str(gguf), "--output", "out.msl"]
    )
    assert args.target == "kirin9020"
    assert args.max_length == 1024
    assert args.chunk_size == 64
    assert args.quant_type == "q4_0"
    # --target has a default; the one-click invocation needs only model+output.
    args = export_module.build_parser().parse_args(
        ["--model", str(gguf), "--output", "out.msl"]
    )
    assert args.target == "kirin9020"
    assert args.backend_sampling is False

    args = export_module.build_parser().parse_args(
        [
            "--target", "kirin9020",
            "--model", str(gguf),
            "--output", "out.msl",
            "--max-length", "2048",
            "--chunk-size", "256",
            "--verbose",
        ]
    )
    assert args.max_length == 2048
    assert args.chunk_size == 256
    assert args.verbose

    args = export_module.build_parser().parse_args(
        ["--target", "kirin9030", "--model", str(gguf), "--output", "out.msl"]
    )
    assert args.target == "kirin9030"
    args = export_module.build_parser().parse_args(
        ["--target", "kirin9030", "--model", str(gguf), "--output", "out.msl", "--backend-sampling"]
    )
    assert args.backend_sampling


def test_unsupported_target_rejected(export_module,  # pylint: disable=redefined-outer-name
    tmp_path):
    """Unknown --target values must be rejected by the parser."""
    gguf = tmp_path / "model.gguf"
    gguf.write_text("")

    with pytest.raises(ValueError, match="not supported"):
        export_module.main(["--target", "foo", "--model", str(gguf), "--output", "out.msl"])


def test_detect_model_type_qwen3_vl_nested(export_module,  # pylint: disable=redefined-outer-name
    tmp_path):
    """qwen3_vl HF configs carry the layer count in nested text_config."""
    hf_dir = tmp_path / "qwen3vl_dir"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3_vl", "text_config": {"num_hidden_layers": 28}}'
    )
    assert export_module.detect_model_type(str(hf_dir)) == ("qwen3_vl_embedding", 28)

    (hf_dir / "config.json").write_text(
        '{"model_type": "qwen3_vl", "text_config": {"num_hidden_layers": 36}}'
    )
    with pytest.raises(ValueError, match="unsupported model size"):
        export_module.detect_model_type(str(hf_dir))


@pytest.mark.parametrize("model_kind", ["hf", "gguf"])
def test_embedding_pipeline_delegates_to_model_helper(export_module, monkeypatch, tmp_path, model_kind):
    """The CLI passes model metadata and source kind to the model-owned pipeline."""
    calls = []
    args = SimpleNamespace(model="model", output="out.msl")
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: model_kind)
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen3_vl_embedding", 28))

    def fake_pipeline(*arguments):
        calls.append(arguments)
        return args.output

    monkeypatch.setattr(export_module, "run_embedding_pipeline", fake_pipeline)
    assert export_module.run_pipeline(args, str(tmp_path)) == args.output
    assert calls == [(args, str(tmp_path), export_module.MODEL_TYPES["qwen3_vl_embedding"], model_kind)]


def test_parser_multimodal_options(export_module):  # pylint: disable=redefined-outer-name
    """--vision-image-size / --mmproj wire up with their defaults."""
    args = export_module.build_parser().parse_args(
        ["--model", "m.gguf", "--output", "out.msl"]
    )
    assert args.vision_image_size == "256x256"
    assert parse_vision_image_size(args.vision_image_size) == (256, 256)
    assert args.mmproj is None
    assert args.quant_type == "q4_0"

    with pytest.raises(ValueError, match="HxW"):
        parse_vision_image_size("512")

    args = export_module.build_parser().parse_args(
        ["--model", "m.gguf", "--output", "out.msl",
         "--vision-image-size", "448x576", "--mmproj", "mmproj.gguf"]
    )
    assert args.vision_image_size == "448x576"
    assert parse_vision_image_size(args.vision_image_size) == (448, 576)
    assert args.mmproj == "mmproj.gguf"

    args = export_module.build_parser().parse_args(
        ["--model", "m.gguf", "--output", "out.msl", "--vision-image-size", "256x1024"]
    )
    assert parse_vision_image_size(args.vision_image_size) == (256, 1024)
    with pytest.raises(ValueError, match="multiples of 64"):
        parse_vision_image_size("224x448")
    with pytest.raises(ValueError, match="576"):
        parse_vision_image_size("640x640")
    assert parse_vision_image_size("576x576") == (576, 576)
    with pytest.raises(ValueError):
        parse_vision_image_size("0x448")
    with pytest.raises(ValueError):
        parse_vision_image_size("abc")


def test_embedding_omg_command_shape():
    """The embedding-task omg command drops embedding_weight, adds deepstack."""

    spec = importlib.util.spec_from_file_location(
        "omc_compiler", str(_EXPORT_DIR / "utils" / "omc_compiler.py")
    )
    omc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(omc)

    config = {
        "vocab_size": 1000, "num_layers": 2, "hidden_size": 64,
        "num_kv_heads": 2, "num_heads": 4, "head_dim": 16,
    }
    cmd = omc.build_omg_command(
        "m.onnx", "out", config, max_seq_len=64, chunk_sizes=(32,),
        embedding_quant=None,
        options=omc.OmgOptions(omg="/fake/omg",
                               input_shapes=embedding_input_shapes({**config, "num_deepstack": 1}, 64)),
    )
    shape = [part for part in cmd if part.startswith("--input_shape=")][0]
    assert "embedding_weight" not in shape
    assert "deepstack_embeds_0:1,-1,64" in shape
    assert "past_key_1:1,2,64,16" in shape
    dims = [part for part in cmd if part.startswith("--dynamic_dims=")][0]
    # prefill gear only (no decode); 5 values per gear = 4 base dynamic dims
    # (rope x2, embeds, mask) + K=1 deepstack inputs.
    assert dims == "--dynamic_dims=" + ",".join(["32"] * 5)

    generation_cmd = omc.build_omg_command(
        "m.onnx", "out", config, max_seq_len=64, chunk_sizes=(32,),
        embedding_quant=None, options=omc.OmgOptions(omg="/fake/omg"),
    )
    gen_shape = [part for part in generation_cmd if part.startswith("--input_shape=")][0]
    assert "embedding_weight:64000" in gen_shape  # fp16: 1000 * 64
    assert "deepstack_embeds_0" not in gen_shape


@pytest.mark.parametrize("layers", [8, 36])
def test_s16s4_requires_9030(export_module, monkeypatch, tmp_path, layers):  # pylint: disable=redefined-outer-name
    """Reject unsupported targets before loading an S16S4 model."""
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen3", layers))
    args = SimpleNamespace(model="unused", target="kirin9020", quant_type="s16s4")
    with pytest.raises(ValueError, match="kirin9030"):
        export_module.run_pipeline(args, str(tmp_path))



@pytest.mark.parametrize("option", ["--quant-type", "--quant_type"])
@pytest.mark.parametrize("quant_type", ["q4_0", "s16s4"])
def test_quant_type_option(export_module, option, quant_type):
    """Both CLI spellings select one of the supported quantization modes."""
    args = export_module.build_parser().parse_args(
        ["--model", "model.gguf", "--output", "out.msl", option, quant_type]
    )
    assert args.quant_type == quant_type


def test_unknown_quant_type_rejected(export_module):
    """Reject unsupported modes at argument parsing time."""
    with pytest.raises(SystemExit):
        export_module.build_parser().parse_args(
            ["--model", "model.gguf", "--output", "out.msl", "--quant-type", "int8"]
        )


@pytest.mark.parametrize("value", ["q3_0", "W3A16"])
def test_cli_accepts_q3_aliases(export_module, value):
    """Canonical name and legacy precision alias select the same preset."""
    args = export_module.build_parser().parse_args(["--model", "model", "--output", "out", "--quant-type", value])
    assert args.quant_type is export_module.QuantType.Q3_0


def test_cli_rejects_old_q3_name(export_module, capsys):
    """The old CLI spelling is not an alias and the replacement is suggested."""
    with pytest.raises(SystemExit):
        export_module.build_parser().parse_args(["--model", "model", "--output", "out", "--quant-type", "msl_q3_0"])
    assert "use q3_0 for 3-bit" in capsys.readouterr().err


@pytest.mark.parametrize("family,layers", [("qwen2_5", 24), ("minicpm", 40)])
def test_unsupported_model_quant_type(export_module, monkeypatch, tmp_path, family, layers):
    """Reject S16S4 when the model exporter lacks the shared-weight contract."""
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: (family, layers))
    if family == "qwen2_5":
        monkeypatch.setitem(export_module.MODEL_TYPES[family], "validate_source", lambda *_: None)
    args = SimpleNamespace(model="unused", target="kirin9030", quant_type="s16s4")
    with pytest.raises(ValueError, match="not supported by"):
        export_module.run_pipeline(args, str(tmp_path))


@pytest.mark.parametrize("family,target", [
    ("qwen2_5", "kirin9000"), ("qwen3", "kirin9020"), ("qwen3", "kirin9030"), ("minicpm", "kirin9030"),
])
def test_q3_rejects_unsupported_target_and_model(export_module, monkeypatch, tmp_path, family, target):
    """Reject unsupported Q3 combinations before running the exporter."""
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: (family, 24))
    monkeypatch.setitem(export_module.MODEL_TYPES[family], "validate_source", lambda *_: None)
    args = SimpleNamespace(model="model", quant_type="q3_0", target=target)
    with pytest.raises(ValueError, match="supported"):
        export_module.run_pipeline(args, str(tmp_path))


def test_export_cli_has_no_gguf_output_mode(export_module):
    """GGUF production is upstream quantization, not part of model export."""
    parser = export_module.build_parser()
    assert "--output-format" not in parser.format_help()
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "model", "--output", "out",
                           "--output-format", "gguf"])


def test_lora_input_layout_cli_flags(export_module):
    """Live #394: --input-lora-meta unifies the former base/ref layout flags."""
    parser = export_module.build_parser()
    help_text = parser.format_help()
    assert "--input-lora-meta" in help_text
    assert "--output-lora-meta" in help_text
    # "--lora-meta" is a suffix of the new flag; strip it before rejecting the old name.
    assert "--lora-meta" not in help_text.replace("--input-lora-meta", "")
    assert "--ref-lora-meta" not in help_text

    args = parser.parse_args([
        "--lora", "task.gguf",
        "--output", "task.msl",
        "--input-lora-meta", "layout.json",
        "--output-lora-meta", "out.json",
    ])
    assert args.lora == "task.gguf"
    assert args.input_lora_meta == "layout.json"
    assert args.output_lora_meta == "out.json"
    assert not hasattr(args, "lora_meta")
    assert not hasattr(args, "ref_lora_meta")

    args = parser.parse_args([
        "--model", "base.gguf",
        "--output", "base.msl",
        "--input-lora-meta", "layout.json",
    ])
    assert args.model == "base.gguf"
    assert args.input_lora_meta == "layout.json"

    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "base.gguf", "--output", "base.msl", "--lora-meta", "layout.json"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--lora", "task.gguf", "--output", "task.msl", "--ref-lora-meta", "layout.json"])


def test_output_lora_meta_requires_lora(export_module, tmp_path):
    """--output-lora-meta is a LoRA-export option and is rejected on --model."""
    model = tmp_path / "base.gguf"
    model.write_bytes(b"x")
    with pytest.raises(ValueError, match="--output-lora-meta requires --lora"):
        export_module.main([
            "--model", str(model),
            "--output", str(tmp_path / "base.msl"),
            "--output-lora-meta", str(tmp_path / "out.json"),
        ])


def test_model_and_lora_are_mutually_exclusive(export_module, tmp_path):
    """--model and --lora select different export modes; giving both is rejected."""
    model = tmp_path / "base.gguf"
    model.write_bytes(b"x")
    with pytest.raises(ValueError, match="mutually exclusive"):
        export_module.main([
            "--model", str(model),
            "--lora", str(model),
            "--output", str(tmp_path / "out.msl"),
        ])


def test_input_lora_meta_missing_file_is_rejected(export_module, tmp_path):
    """Both export modes require the input layout file to exist when provided."""
    model = tmp_path / "base.gguf"
    model.write_bytes(b"x")
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="--input-lora-meta file not found"):
        export_module.main([
            "--model", str(model),
            "--output", str(tmp_path / "base.msl"),
            "--input-lora-meta", str(missing),
        ])
    lora = tmp_path / "task.gguf"
    lora.write_bytes(b"x")
    with pytest.raises(ValueError, match="--input-lora-meta file not found"):
        export_module.main([
            "--lora", str(lora),
            "--output", str(tmp_path / "task.msl"),
            "--input-lora-meta", str(missing),
        ])


@pytest.mark.parametrize("collision", ["same", "symlink", "hardlink"])
def test_base_output_cannot_replace_input_layout(export_module, tmp_path, collision):
    """Protect the input layout from output path aliases."""
    model = tmp_path / "base.gguf"
    model.write_bytes(b"model")
    layout = tmp_path / "layout.json"
    layout.write_bytes(b"reference layout")
    output = tmp_path / "base.msl"
    if collision == "same":
        output = layout
    elif collision == "symlink":
        output.symlink_to(layout)
    else:
        output.hardlink_to(layout)
    with pytest.raises(ValueError, match="same file"):
        export_module.main(["--model", str(model), "--output", str(output), "--input-lora-meta", str(layout)])
    assert layout.read_bytes() == b"reference layout"


def test_lora_chunk_size_32_rejected_before_export(export_module, tmp_path):
    """An unsupported chunk size is rejected before the exporter touches the layout."""
    model = tmp_path / "base.gguf"
    model.write_bytes(b"model")
    layout = tmp_path / "layout.json"
    layout.write_bytes(b"reference layout")
    with pytest.raises(ValueError, match="chunk-size must be 1, 64, or 128"):
        export_module.main(["--model", str(model), "--output", str(tmp_path / "base.msl"),
                            "--input-lora-meta", str(layout), "--chunk-size", "32"])
    assert layout.read_bytes() == b"reference layout"


def test_lora_export_forwards_input_layout(export_module, tmp_path, monkeypatch):
    """--lora --input-lora-meta/--output-lora-meta is forwarded to the packer."""
    lora = tmp_path / "task.gguf"
    lora.write_bytes(b"x")
    layout = tmp_path / "layout.json"
    layout.write_bytes(b"{}")
    captured = {}

    def fake_export(gguf_path, output_msl, output_meta=None, ref_meta_path=None):
        captured["gguf"] = gguf_path
        captured["output"] = output_msl
        captured["output_meta"] = output_meta
        captured["ref_meta_path"] = ref_meta_path
        return {}

    pack = importlib.import_module("lora.lora_pack")
    monkeypatch.setattr(pack, "export_lora_package", fake_export)
    assert export_module.main([
        "--lora", str(lora),
        "--output", str(tmp_path / "task.msl"),
        "--input-lora-meta", str(layout),
        "--output-lora-meta", str(tmp_path / "out.json"),
    ]) == 0
    assert captured["gguf"] == str(lora)
    assert captured["output"] == str(tmp_path / "task.msl")
    assert captured["output_meta"] == str(tmp_path / "out.json")
    assert captured["ref_meta_path"] == str(layout)


@pytest.mark.parametrize("quant_type", ["q4_0", "q3_0"])
def test_lora_rejects_target_without_adapter_kernels(export_module, tmp_path, quant_type):
    """A supported base quantization does not imply LoRA kernel availability."""
    args = export_module.build_parser().parse_args([
        "--model", str(tmp_path / "base.gguf"), "--output", str(tmp_path / "base.msl"),
        "--input-lora-meta", str(tmp_path / "layout.json"),
        "--target", "kirin9020", "--quant-type", quant_type,
    ])
    with pytest.raises(ValueError, match="requires kirin9030"):
        export_module.run_pipeline(args, str(tmp_path))


def _write_single_projection_lora_meta(tmp_path):
    """Pack one projection layout and verify canonical JSON serialization."""
    from lora.lora_layout import jcs_dumps
    from lora.lora_pack import pack_tensor_map
    import numpy as np

    layout = tmp_path / "layout.json"
    prefix = "/model/layers.0/self_attn/q_proj"
    _, meta, meta_bytes = pack_tensor_map({
        prefix + "/lora_a/weight": np.ones((128, 16), dtype=np.int8),
        prefix + "/lora_a/scale": np.ones((4, 16), dtype=np.float16),
        prefix + "/lora_b/weight": np.ones((16, 128), dtype=np.float16),
    })
    assert meta_bytes == jcs_dumps(meta)
    layout.write_bytes(meta_bytes)
    return layout, meta, meta_bytes


def _install_lora_export_pipeline_doubles(export_module, monkeypatch, work_dir, model_info,
                                          layout, meta, meta_bytes):
    """Install export pipeline stage doubles for the LoRA base-export test."""
    calls = {}

    def fake_exporter(**kwargs):
        calls["exporter"] = kwargs
        assert Path(kwargs["lora_meta"]).read_bytes() == meta_bytes
        layout.write_bytes(b"replaced concurrently")
        (work_dir / model_info["quant_name"]).write_bytes(b"onnx")
        (work_dir / "architecture.json").write_text(json.dumps({
            "vocab_size": 128,
            "hidden_size": 128,
            "num_layers": 24,
        }))
        config = {"npu": {"embedding_format": "W4A16"}}
        if kwargs.get("lora_meta"):
            config["lora"] = {
                "present": True,
                "input_name": "lora_weights",
                "total_bytes": meta["total_bytes"],
                "rank": 16,
            }
        config_path = work_dir / "export_config.json"
        config_path.write_text(json.dumps(config))
        return str(config_path)

    def fake_compile(**kwargs):
        options = kwargs.pop("options", None)
        if options is not None:
            for field in options._fields:
                kwargs[field] = getattr(options, field)
        calls["compile"] = kwargs
        output_dir = work_dir / "model"
        output_dir.mkdir()
        path = output_dir / "model.omc"
        path.write_bytes(b"omc")
        (output_dir / "SubGraph_0.weight").write_bytes(b"external-weights")
        return str(path)

    def fake_tokenizer(**_kwargs):
        tokenizer_dir = work_dir / "tokenizer"
        tokenizer_dir.mkdir()
        (tokenizer_dir / "generation_policy.json").write_text("{}")
        vocab = tokenizer_dir / "vocab.bin"
        vocab.write_bytes(b"vocab")
        return str(vocab)

    def fake_validate(*_args, **kwargs):
        calls["validate"] = kwargs

    def fake_pack(request):
        calls["package"] = request
        return request.output_path

    onnx_postprocess = importlib.import_module("utils.onnx_postprocess")
    monkeypatch.setattr(onnx_postprocess, "validate_contract", fake_validate)
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _model: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _model: ("qwen2_5", 24))
    monkeypatch.setitem(model_info, "exporter", fake_exporter)
    monkeypatch.setitem(model_info, "validate_source", lambda *_: None)
    monkeypatch.setattr(export_module, "compile_omc", fake_compile)
    monkeypatch.setattr(export_module, "export_tokenizer", fake_tokenizer)
    monkeypatch.setattr(export_module, "build_single_file_msl", fake_pack)
    return calls


@pytest.mark.parametrize("quant_type", ["q4_0", "q3_0"])
def test_input_lora_meta_enters_base_lora_export_path(export_module, tmp_path, monkeypatch, quant_type):
    """Q4/Q3 decoder exports retain Q4 embeddings and the LoRA input on 9030."""
    model_info = export_module.MODEL_TYPES["qwen2_5"]
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    layout, meta, meta_bytes = _write_single_projection_lora_meta(tmp_path)
    calls = _install_lora_export_pipeline_doubles(
        export_module, monkeypatch, work_dir, model_info, layout, meta, meta_bytes)

    args = export_module.build_parser().parse_args([
        "--model", "model.gguf",
        "--output", str(tmp_path / "base.msl"),
        "--input-lora-meta", str(layout),
        "--quant-type", quant_type,
        "--target", "kirin9030",
        "--chunk-size", "64",
    ])
    assert args.input_lora_meta == str(layout)
    assert not hasattr(args, "lora_meta")
    assert export_module.run_pipeline(args, str(work_dir)) == args.output
    assert calls["exporter"]["lora_meta"] != str(layout)
    assert calls["validate"]["has_lora"] is True
    assert calls["compile"]["lora_total_bytes"] == meta["total_bytes"]
    assert calls["compile"]["platform"] == "kirin9030"
    assert calls["compile"]["embedding_quant"] == export_module.QuantType.Q4_0
    assert calls["exporter"]["decoder_quant"] == export_module.QuantType(quant_type)
    assert calls["exporter"]["embedding_quant"] == export_module.QuantType.Q4_0
    # The base package carries the LoRA contract in the container KV region
    # (the runtime's ReadLoraKv source), keyed by the shared layout bytes.
    assert calls["package"].lora_kv["lora_id"] == hashlib.sha256(meta_bytes).hexdigest()
    assert calls["package"].lora_kv["lora.present"] is True
    assert calls["package"].lora_kv["lora.input_name"] == "lora_weights"
    assert calls["package"].lora_kv["lora.total_bytes"] == meta["total_bytes"]
    assert calls["package"].lora_kv["lora.rank"] == 16
    # The base package embeds the private snapshot (not the user's mutable
    # file), so Build can match adapters against these exact bytes.
    snapshot = Path(calls["package"].lora_meta_path)
    assert snapshot != layout
    assert snapshot.read_bytes() == meta_bytes
    assert calls["package"].npu_config["embedding_format"] == "W4A16"


def test_embedding_rejects_lora_before_export(export_module, tmp_path, monkeypatch):
    """Unsupported embedding models cannot silently ignore the adapter layout."""
    monkeypatch.setattr(export_module, "detect_model_kind", lambda _: "hf")
    monkeypatch.setattr(export_module, "detect_model_type", lambda _: ("qwen3_vl_embedding", 1))
    args = SimpleNamespace(model="model", target="kirin9030", input_lora_meta="layout.json",
                           chunk_size=64, output=str(tmp_path / "out.msl"))
    with pytest.raises(ValueError, match="only supported for Qwen2.5"):
        export_module.run_pipeline(args, str(tmp_path))
