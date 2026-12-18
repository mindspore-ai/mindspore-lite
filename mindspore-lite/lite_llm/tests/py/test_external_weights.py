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
"""Compiler input sizes and opt-in external OMC package weights."""

import importlib

import numpy as np
import pytest

# utils/models are registered by tests/py/conftest.py before collection.
from mslite_llm_ops import MsQuant4N0Group32  # pylint: disable=wrong-import-position
from models.qwen3_vl_embedding import export_helpers
from utils import msl_pack, omc_compiler, export_quant  # pylint: disable=wrong-import-position


COMPACT_LAYOUT = "q4_0_nzf_compact_phase4"


def _architecture():
    return {
        "num_layers": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 16,
        "vocab_size": 64,
        "max_position_embeddings": 128,
    }


def test_omg_external_weight_flag_and_output_contract(monkeypatch, tmp_path):
    """Text and vision compilers share the external-weight omg contract."""
    calls = []
    monkeypatch.setattr(omc_compiler.subprocess, "run", lambda command, check, env: calls.append((command, check)))
    monkeypatch.setattr(omc_compiler, "resolve_omg", lambda: "omg")
    # omg is mocked, so no .omc exists; the padding cleanup has its own tests
    # (test_omc_kernel_pads.py).
    monkeypatch.setattr(omc_compiler, "sanitize_omc_kernel_pads", lambda path: None)

    text_out = tmp_path / "model"
    result = omc_compiler.compile_omc(
        "input.onnx", _architecture(),
        options=omc_compiler.OmgCompileOptions(omc_path=str(text_out), save_external_weights=True),
    )
    assert calls[0][1] is True
    assert "--save_weights_as_external_data=true" in calls[0][0]
    assert result == str(text_out / "model.omc")

    monkeypatch.setattr(export_helpers, "resolve_omg", lambda: "omg")
    vision_out = tmp_path / "vision_model"
    result = export_helpers.compile_vision_omc(
        "vision.onnx", n_patches=784, patch_bytes=1536, omc_path=str(vision_out),
        save_external_weights=True,
    )
    assert calls[1][1] is True
    assert "--save_weights_as_external_data=true" in calls[1][0]
    assert result == str(vision_out / "vision_model.omc")


@pytest.mark.parametrize("n,k", [(16, 32), (48, 896), (80, 1056)])
def test_omg_embedding_input_matches_compact_payload(n, k):
    """OMG must receive live byte counts even when both tile dimensions end."""
    arch = _architecture()
    arch.update(vocab_size=n, hidden_size=k)
    command = omc_compiler.build_omg_command(
        "input.onnx", "output", arch, 1024, (1, 64), "W4A16",
        omc_compiler.OmgOptions(omg="omg", save_external_weights=True),
    )
    shapes = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--input_shape="))
    dimensions = dict(part.split(":", 1) for part in shapes.split(";"))
    payload = MsQuant4N0Group32.quantize_weight_g32_4bit(np.zeros((k, n), dtype=np.float16))
    assert dimensions["embedding_weight"] == str(payload.size) == str(n * k // 32 * 18)
    assert dimensions["past_key_0"] == "1,1,1024,16"
    assert "--dynamic_dims=1,1,1,1;64,64,64,64" in command
    assert "--save_weights_as_external_data=true" in command


@pytest.mark.parametrize("n,k", [(1, 32), (17, 32), (16, 31), (16, 0), (0, 32)])
def test_omg_rejects_shapes_outside_compact_kernel_contract(n, k):
    """OMG must reject embedding shapes outside the compact kernel contract."""
    arch = _architecture()
    arch.update(vocab_size=n, hidden_size=k)
    with pytest.raises(ValueError):
        omc_compiler.build_omg_command(
            "input.onnx", "output", arch, 1024, (64,), "W4A16", omc_compiler.OmgOptions(omg="omg"))


@pytest.mark.parametrize("quant,expected", [(None, 17 * 128), ("FP16", 17 * 128), ("W4A8", 32 * 68)])
def test_non_w4a16_embedding_sizes_keep_their_original_contract(quant, expected):
    """Non-W4A16 quantization must keep the original embedding element-count contract."""
    assert omc_compiler.embedding_weight_elems(17, 128, quant) == expected


def test_compile_omc_sets_soc_version(monkeypatch):
    """A clean CI shell still gives the AscendC store its target platform."""
    invocation = {}

    def fake_run(command, check, env):
        invocation.update(command=command, check=check, env=env)

    monkeypatch.delenv("SOC_VERSION", raising=False)
    monkeypatch.setattr(omc_compiler, "resolve_omg", lambda: "omg")
    monkeypatch.setattr(omc_compiler.subprocess, "run", fake_run)
    # omg is mocked, so no .omc exists; the padding cleanup has its own tests
    # (test_omc_kernel_pads.py).  Here only check it is applied to the output.
    monkeypatch.setattr(omc_compiler, "sanitize_omc_kernel_pads",
                        lambda path: invocation.setdefault("sanitized", path))

    output = omc_compiler.compile_omc(
        "input.onnx", _architecture(), max_seq_len=128,
        chunk_sizes=(32,), embedding_quant=None,
        options=omc_compiler.OmgCompileOptions(platform="kirin9020"),
    )

    assert output == "input.omc"
    assert invocation["sanitized"] == "input.omc"
    assert invocation.get("check") is True
    assert invocation.get("env", {}).get("SOC_VERSION") == "kirin9020"
    assert "--platform=kirin9020" in invocation.get("command", ())


def _file(files, name):
    """Return a package-input path, failing loudly on an unknown artifact name."""
    value = files.get(name)
    assert value is not None, f"unknown package input: {name}"
    return value


def _package_inputs(tmp_path, layout):
    """Create real package assets and caller-owned metadata for both modes."""
    files = {}
    for name in ("model.omc", "vocab.bin", "embedding.bin", "cos.bin", "sin.bin", "mask.bin"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = str(path)
    npu = {
        "max_length": 128, "chunk_size": 32, "embedding_quant": layout is not None,
    }
    if layout is not None:
        npu["q4_0_weight_layout"] = layout
    return {
        "omc_path": _file(files, "model.omc"), "vocab_path": _file(files, "vocab.bin"),
        "embedding_path": _file(files, "embedding.bin"), "rope_cos": _file(files, "cos.bin"),
        "rope_sin": _file(files, "sin.bin"), "attention_mask": _file(files, "mask.bin"),
        "architecture": _architecture(), "npu_config": npu,
        "generation_policy": {}, "package_name": "test",
    }


@pytest.mark.parametrize("layout", [None, COMPACT_LAYOUT])
@pytest.mark.parametrize("weight_dir", ["weights", "decoder_payload"])
def test_external_weight_package_is_opt_in(tmp_path, layout, weight_dir):
    """Only an explicit external payload can create a packaged weight resource."""
    common = _package_inputs(tmp_path, layout)
    external = tmp_path / "SubGraph_0.weight"
    external.write_bytes(b"external-weights")

    # Embedded: the text graph declares no weights resource and none is packed.
    embedded = tmp_path / "embedded.msl"
    msl_pack.build_single_file_msl(msl_pack.SingleFileMslRequest(output_path=str(embedded), **common))
    embedded_dir = tmp_path / "embedded"
    embedded_manifest = msl_pack.unpack(str(embedded), str(embedded_dir))
    text = embedded_manifest["graphs"][0]
    assert "weights" not in text
    assert not (embedded_dir / weight_dir / "SubGraph_0.weight").exists()

    # Split: the weights resource is named "{dir}/SubGraph_0.weight" and present.
    split = tmp_path / "split.msl"
    msl_pack.build_single_file_msl(msl_pack.SingleFileMslRequest(
        output_path=str(split), external_weight_path=str(external),
        external_weight_dir=weight_dir, **common
    ))
    split_dir = tmp_path / "split"
    split_manifest = msl_pack.unpack(str(split), str(split_dir))
    split_text = split_manifest["graphs"][0]
    assert split_text["weights"] == f"{weight_dir}/SubGraph_0.weight"
    assert (split_dir / weight_dir / "SubGraph_0.weight").read_bytes() == b"external-weights"
    assert (split_dir / split_text["file"]).read_bytes() == b"model.omc"
    # The caller's npu_config is not mutated by packaging.
    assert "om_weight_dir" not in common["npu_config"]


@pytest.mark.parametrize("layout,embedding_quant", [
    (None, False), (None, True), (COMPACT_LAYOUT, True), ("q4_0_nzf_phase4", True),
    ("q4_0_nzf", True), ("planar", True), ("future_layout_v2", True),
])
def test_manifest_does_not_leak_weight_layout(tmp_path, layout, embedding_quant):
    """The q4_0 weight layout is a request field; it never enters the manifest.

    Packaging must build a valid manifest for any layout marker (including
    legacy/unknown values) without copying it into the graph ``options`` — the
    runtime reads the layout from the request, not the manifest.
    """
    npu_config = {"max_length": 128, "chunk_size": 32, "embedding_quant": embedding_quant}
    if layout is not None:
        npu_config["q4_0_weight_layout"] = layout
    manifest = msl_pack.build_manifest("qwen", _architecture(), npu_config, {}, "model.omc")
    package = tmp_path / "metadata.msl"
    msl_pack.build_single_file_msl(msl_pack.SingleFileMslRequest(
        output_path=str(package),
        omc_path=str(_touch(tmp_path, "model.omc")),
        vocab_path=str(_touch(tmp_path, "vocab.bin")),
        embedding_path=str(_touch(tmp_path, "embedding.bin")),
        rope_cos=str(_touch(tmp_path, "cos.bin")),
        rope_sin=str(_touch(tmp_path, "sin.bin")),
        attention_mask=str(_touch(tmp_path, "mask.bin")),
        architecture=_architecture(), npu_config=npu_config,
        generation_policy={}, package_name="qwen",
    ))
    decoded = msl_pack.unpack(str(package), str(tmp_path / "unpacked"))
    text = decoded["graphs"][0]
    # The layout marker is never emitted as a manifest field.
    assert "q4_0_weight_layout" not in text.get("options", {})
    assert "q4_0_weight_layout" not in text
    assert manifest["graphs"][0] == text


def _touch(tmp_path, name):
    """Create a tiny real asset and return its path."""
    path = tmp_path / name
    path.write_bytes(name.encode())
    return path


def _build_tiny_fragment(family, quant_method):
    """Build a config fragment from a tiny randomly initialized exporter."""
    module_name, exporter_name, hf_family = family
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config_type = getattr(transformers, hf_family + "Config")
    model_type = getattr(transformers, hf_family + "ForCausalLM")
    config = config_type(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=128, eos_token_id=2,
    )
    exporter = getattr(importlib.import_module(module_name), exporter_name)()
    with torch.random.fork_rng(devices=[]):
        exporter.model = model_type(config)
    quant = export_quant.QuantizationConfig(quant_method)
    extra = {"model_name": "tiny"} if hf_family == "Qwen3" else {}
    return exporter.build_config(128, 32, quant, quant, **extra)


@pytest.mark.parametrize("family", [
    ("models.qwen2_5.qwen2_5_exporter", "Qwen2Onnx", "Qwen2"),
    ("models.qwen3.qwen3_exporter", "Qwen3Onnx", "Qwen3"),
    ("models.minicpm.minicpm_exporter", "MiniCpmOnnx", "Llama"),
])
@pytest.mark.parametrize("quant_method,fmt", [(None, None), ("W4A8", None), ("W4A16", "w4a16")])
def test_quantized_exporter_fragment_builds_valid_manifest(tmp_path, family, quant_method, fmt):  # pylint: disable=unused-argument
    """Each producer's config fragment must build a valid graph manifest."""
    fragment = _build_tiny_fragment(family, quant_method)
    manifest = msl_pack.build_manifest(
        "tiny", fragment["architecture"], fragment["npu"], fragment["generation"], "model.omc"
    )
    assert manifest["format_version"] == "1.0"
    assert manifest["model"]["task"] == "generation"
    options = manifest["graphs"][0].get("options", {})
    if fmt is None:
        assert "embedding_format" not in options
    else:
        assert options["embedding_format"] == fmt
