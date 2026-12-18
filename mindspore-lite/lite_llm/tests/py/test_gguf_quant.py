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
"""Independent HF-to-GGUF CLI, pure quantization, and consumer contracts."""

import ast
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
from safetensors.numpy import save_file

from utils import gguf_mapping
from utils.quantization import QuantType
from mslite_llm_quant import gguf_quant


@pytest.fixture(name="tiny_hf")
def tiny_hf_fixture(tmp_path):
    """A complete miniature tied Qwen2 layer with local tokenizer/checkpoint."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast, Qwen2Config

    config = Qwen2Config(
        vocab_size=16, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True,
    )
    config.save_pretrained(tmp_path)
    backend = Tokenizer(BPE(vocab={"<unk>": 0, "a": 1, "b": 2, "<eos>": 3},
                            merges=[], unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>",
                                        unk_token="<unk>", pad_token="<eos>")
    tokenizer.save_pretrained(tmp_path)
    rng = np.random.default_rng(41)
    tensors = {}
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        tensors[f"model.layers.0.self_attn.{proj}.weight"] = rng.normal(size=(64, 64)).astype(np.float32)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        tensors[f"model.layers.0.mlp.{proj}.weight"] = rng.normal(size=(64, 64)).astype(np.float32)
    for proj in ("q_proj", "k_proj", "v_proj"):
        tensors[f"model.layers.0.self_attn.{proj}.bias"] = np.zeros(64, dtype=np.float32)
    for norm in ("input_layernorm", "post_attention_layernorm"):
        tensors[f"model.layers.0.{norm}.weight"] = np.ones(64, dtype=np.float32)
    tensors["model.norm.weight"] = np.ones(64, dtype=np.float32)
    tensors["model.embed_tokens.weight"] = rng.normal(size=(16, 64)).astype(np.float32)
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].copy()
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, config, tensors


def _assert_q4_q_projection(reader, tensors):
    """Verify the quantized q_proj payload matches upstream GGUF quantization."""
    from gguf.quants import quantize

    q = next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight")
    np.testing.assert_array_equal(q.data, quantize(
        tensors["model.layers.0.self_attn.q_proj.weight"], gguf.GGMLQuantizationType.Q4_0))


@pytest.mark.parametrize("quant_type,wire_type,block_bytes", [("q4_0", 2, 18), ("q3_0", 41, 14)])
def test_full_hf_to_pure_gguf_and_loader(tiny_hf, quant_type, wire_type, block_bytes):
    """Real HF files -> CLI -> real GGUF -> type detection and runtime packing."""
    model, config, tensors = tiny_hf
    # The production guard checks operator capability on the derived geometry,
    # so a complete tiny layer passes without patching any size table.
    assert config.hidden_size % 32 == 0 and config.intermediate_size % 16 == 0
    output = model / f"pure-{quant_type}.gguf"
    assert gguf_quant.main(["--model", str(model), "--output", str(output),
                           "--quant-type", quant_type]) == 0
    reader = gguf_mapping.open_gguf_reader(output)
    quant = QuantType(quant_type)
    assert gguf_mapping.detect_gguf_quantization(reader) == (quant, QuantType.Q4_0)
    assert {int(t.tensor_type) for t in reader.tensors} == {0, 2, wire_type}
    assert not any(int(t.tensor_type) in (3, 14) for t in reader.tensors)  # Q4_1 / Q6_K
    decoder = [t for t in reader.tensors if t.name.startswith("blk.") and t.data.ndim == 2]
    assert len(decoder) == 7
    for tensor in decoder:
        assert int(tensor.tensor_type) == wire_type
        assert tuple(tensor.shape) == (64, 64)
        assert tensor.data.shape == (64, 2 * block_bytes)
    assert not any(t.name == "output.weight" for t in reader.tensors)
    for tensor in reader.tensors:
        if tensor.data.ndim == 1:
            assert int(tensor.tensor_type) == 0  # F32 norms and biases
    embedding = model / "embedding.bin"
    packed = gguf_mapping.load_file_from_tensors(reader.tensors, embedding, quant, QuantType.Q4_0)
    assert embedding.is_file() and embedding.stat().st_size > 0
    assert len(packed) == len(reader.tensors)
    assert packed["blk.0.attn_q.weight"].size == 64 * 64 // 32 * block_bytes
    if quant_type == "q4_0":
        _assert_q4_q_projection(reader, tensors)


def test_q4_untied_qwen3_keeps_pure_output(tiny_hf):
    """Qwen3's explicit output and per-head norms must not trigger mixed types."""
    model, _, tensors = tiny_hf
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    config.update(model_type="qwen3", tie_word_embeddings=False, head_dim=16)
    config_path.write_text(json.dumps(config))
    tensors["model.layers.0.self_attn.q_norm.weight"] = np.ones(16, dtype=np.float32)
    tensors["model.layers.0.self_attn.k_norm.weight"] = np.ones(16, dtype=np.float32)
    save_file(tensors, str(model / "model.safetensors"))
    output = model / "qwen3-pure.gguf"
    gguf_quant.export_gguf(model, output, "q4_0")
    reader = gguf_mapping.open_gguf_reader(output)
    by_name = {t.name: t for t in reader.tensors}
    assert int(by_name["output.weight"].tensor_type) == 2
    assert int(by_name["blk.0.attn_q_norm.weight"].tensor_type) == 0
    assert int(by_name["blk.0.attn_k_norm.weight"].tensor_type) == 0
    assert {int(t.tensor_type) for t in reader.tensors} == {0, 2}
    assert gguf_mapping.detect_gguf_quantization(reader) == (QuantType.Q4_0, QuantType.Q4_0)


def _write_source_tensor(writer, tensor, mode, rng):
    """Write a source tensor, with the requested geometry or bias defect."""
    from gguf.quants import dequantize, quantize

    if mode == "missing_bias" and tensor.name == "blk.0.attn_q.bias":
        return
    if mode == "bad_bias" and tensor.name == "blk.0.attn_k.bias":
        writer.add_tensor(tensor.name, np.zeros(32, dtype=np.float32))
        return
    if mode == "head_dim" and tensor.name in (
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight"):
        shape = (64, 128) if tensor.name == "blk.0.attn_output.weight" else (128, 64)
        data = quantize(rng.normal(size=shape).astype(np.float32), gguf.GGMLQuantizationType.Q4_0)
        writer.add_tensor(tensor.name, data, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        return
    if mode == "head_dim" and tensor.name in ("blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias"):
        writer.add_tensor(tensor.name, np.zeros(128, dtype=np.float32))
        return
    if tensor.name == "output.weight":
        data = quantize(dequantize(tensor.data, tensor.tensor_type), gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(tensor.name, data, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)


def _copy_source_metadata(reader, writer, mode, rng):
    """Copy source metadata, optional test fields and tensors into the writer."""
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
    if mode == "arrays":
        writer.add_key_value("test.empty", struct.pack("<IQ", 8, 0), gguf.GGUFValueType.ARRAY)
        writer.add_key_value("test.nested", struct.pack("<IQIQII", 9, 1, 4, 2, 7, 8),
                             gguf.GGUFValueType.ARRAY)
    if mode == "head_dim":
        writer.add_uint32("qwen2.attention.key_length", 32)
        writer.add_uint32("qwen2.rope.dimension_count", 32)
    if mode == "vocab":
        writer.add_uint32("qwen2.vocab_size", 17)
    if mode == "partial_rope":
        writer.add_uint32("qwen2.rope.dimension_count", 8)
    for tensor in reader.tensors:
        _write_source_tensor(writer, tensor, mode, rng)


def _write_q4_source(tiny_hf, mode=None):
    """Create a Qwen2 Q4 file with rectangular FFN matrices and an untied Q8 head."""
    model, _, tensors = tiny_hf
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    config.update(intermediate_size=96, tie_word_embeddings=False)
    config_path.write_text(json.dumps(config))
    rng = np.random.default_rng(23)
    for role in ("gate_proj", "up_proj"):
        tensors[f"model.layers.0.mlp.{role}.weight"] = rng.normal(size=(96, 64)).astype(np.float32)
    tensors["model.layers.0.mlp.down_proj.weight"] = rng.normal(size=(64, 96)).astype(np.float32)
    save_file(tensors, str(model / "model.safetensors"))
    original, source = model / "original.gguf", model / "source.gguf"
    gguf_quant.export_gguf(model, original, "q4_0")
    reader = gguf.GGUFReader(original)

    class SourceWriter(gguf.GGUFWriter):
        def _pack_val(self, val, vtype, add_vtype, sub_type=None):
            if isinstance(val, bytes) and vtype == gguf.GGUFValueType.ARRAY:
                return struct.pack("<I", int(vtype)) + val
            return super()._pack_val(val, vtype, add_vtype, sub_type)

    writer = SourceWriter(str(source), "qwen2")
    try:
        _copy_source_metadata(reader, writer, mode, rng)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return source


def _decode_q3_rows(data):
    """Decode the public type-41 block layout independently of its encoder."""
    blocks = np.asarray(data).reshape(-1, 14)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
    shifts = np.arange(8, dtype=np.uint8)
    high = ((blocks[:, 2:6, None] >> shifts) & 1).reshape(-1, 32)
    low = ((blocks[:, 6:14, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3).reshape(-1, 32)
    return ((low | (high << 2)).astype(np.float32) - 4) * scales


def test_q4_gguf_to_q3_preserves_metadata_and_non_decoder_tensors(tiny_hf):
    """Q4 decoder rows become Q3; a Q8 head is replaced by the shared embedding."""
    from gguf.quants import dequantize

    source = _write_q4_source(tiny_hf)
    output = source.with_name("converted.gguf")
    assert gguf_quant.main(["--model", str(source), "--output", str(output), "--quant-type", "q3_0"]) == 0
    before = gguf.GGUFReader(source)
    after = gguf_mapping.open_gguf_reader(output)
    source_tensors = {tensor.name: tensor for tensor in before.tensors}
    result_tensors = {tensor.name: tensor for tensor in after.tensors}
    assert int(source_tensors["output.weight"].tensor_type) == 8
    assert "output.weight" not in result_tensors
    for name, field in before.fields.items():
        if not name.startswith("GGUF.") and name != "general.file_type":
            assert after.fields[name].types == field.types
            assert after.fields[name].contents() == field.contents()
    for name, tensor in result_tensors.items():
        original = source_tensors[name]
        assert tuple(tensor.shape) == tuple(original.shape)
        if name.startswith("blk.") and name.endswith(".weight") and not name.endswith("_norm.weight"):
            assert int(tensor.tensor_type) == 41
            expected = dequantize(original.data, original.tensor_type).reshape(-1, 32)
            actual = _decode_q3_rows(tensor.data)
            tolerance = np.max(np.abs(expected), axis=1, keepdims=True) / 4 + 0.002
            assert np.all(np.abs(actual - expected) <= tolerance)
        else:
            assert tensor.tensor_type == original.tensor_type
            np.testing.assert_array_equal(tensor.data, original.data)


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_q4_gguf_rejects_overwriting_input(tiny_hf, alias):
    """Even another name for the source cannot be used as the destination."""
    source = _write_q4_source(tiny_hf)
    target = source if alias == "same" else source.with_name(alias + ".gguf")
    if alias == "symlink":
        target.symlink_to(source)
    elif alias == "hardlink":
        os.link(source, target)
    before = source.read_bytes()
    with pytest.raises(ValueError):
        gguf_quant.main(["--model", str(source), "--output", str(target), "--quant-type", "q3_0"])
    assert source.read_bytes() == before


def test_gguf_input_rejects_unsupported_conversion(tiny_hf):
    """A GGUF source is not silently accepted by the HF-only Q4 path."""
    source = _write_q4_source(tiny_hf)
    target = source.with_name("invalid.gguf")
    with pytest.raises(ValueError):
        gguf_quant.main(["--model", str(source), "--output", str(target), "--quant-type", "q4_0"])
    assert not target.exists()


@pytest.mark.parametrize("defect", ["architecture", "missing", "mixed_type"])
def test_q4_gguf_rejects_incompatible_models(tiny_hf, defect):
    """Foreign architectures, missing projections, and mixed decoder types fail."""
    from gguf.quants import dequantize

    source = _write_q4_source(tiny_hf)
    reader = gguf.GGUFReader(source)
    broken = source.with_name("broken.gguf")
    writer = gguf.GGUFWriter(str(broken), "qwen3" if defect == "architecture" else "qwen2")
    try:
        for field in reader.fields.values():
            if field.name.startswith("GGUF.") or field.name == "general.architecture":
                continue
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
        for tensor in reader.tensors:
            if tensor.name == "blk.0.attn_q.weight" and defect == "missing":
                continue
            if tensor.name == "blk.0.attn_q.weight" and defect == "mixed_type":
                writer.add_tensor(tensor.name, dequantize(tensor.data, tensor.tensor_type))
            else:
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    output = source.with_name("rejected.gguf")
    with pytest.raises(ValueError):
        gguf_quant.main(["--model", str(broken), "--output", str(output), "--quant-type", "q3_0"])
    assert not output.exists()


def test_q4_gguf_preserves_empty_and_nested_metadata(tiny_hf):
    """Array type tags and nested wire data survive without flattening."""
    source = _write_q4_source(tiny_hf, "arrays")
    target = source.with_name("arrays.gguf")
    gguf_quant.main(["--model", str(source), "--output", str(target), "--quant-type", "q3_0"])
    before = gguf.GGUFReader(source)
    after = gguf_mapping.open_gguf_reader(target)
    for name in ("test.empty", "test.nested"):
        assert b"".join(p.tobytes() for p in before.fields[name].parts[2:]) == \
               b"".join(p.tobytes() for p in after.fields[name].parts[2:])


def test_q4_gguf_uses_explicit_attention_key_length(tiny_hf):
    """Explicit head size controls projection and bias geometry."""
    source = _write_q4_source(tiny_hf, "head_dim")
    target = source.with_name("head-dim.gguf")
    gguf_quant.main(["--model", str(source), "--output", str(target), "--quant-type", "q3_0"])
    reader = gguf_mapping.open_gguf_reader(target)
    assert tuple(next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight").shape) == (64, 128)


@pytest.mark.parametrize("mode", ["vocab", "missing_bias", "bad_bias", "partial_rope"])
def test_q4_gguf_rejects_bad_vocab_or_bias_without_overwriting(tiny_hf, mode):
    """Cover: q4 gguf rejects bad vocab or bias without overwriting."""
    source = _write_q4_source(tiny_hf, mode)
    target = source.with_name("existing.gguf")
    target.write_bytes(b"keep existing output")
    with pytest.raises(ValueError):
        gguf_quant.main(["--model", str(source), "--output", str(target), "--quant-type", "q3_0"])
    assert target.read_bytes() == b"keep existing output"


@pytest.mark.parametrize("quant_type", ["q4_0", "q3_0"])
def test_standalone_cli_dispatch(monkeypatch, quant_type):
    """The independent command calls only its writer, without export/DDK work."""
    calls = []
    monkeypatch.setattr(gguf_quant, "export_gguf", lambda *args: calls.append(args))
    assert gguf_quant.main(["--model", "local", "--output", "pure.gguf",
                           "--quant-type", quant_type]) == 0
    assert calls == [("local", "pure.gguf", quant_type)]


@pytest.mark.parametrize("value", ["msl_q3_0", "q4_1", "q6_k"])
def test_standalone_cli_rejects_unsupported_types(value):
    """Only the supported pure quantization modes are exposed."""
    with pytest.raises(SystemExit):
        gguf_quant.build_parser().parse_args(["--model", "local", "--output", "out",
                                             "--quant-type", value])


def test_standalone_default_is_q4():
    """The standalone command defaults to standard Q4_0."""
    args = gguf_quant.build_parser().parse_args(["--model", "local", "--output", "out"])
    assert args.quant_type == "q4_0"


def test_q4_unsupported_family_rejected():
    """Unsupported HF architecture names fail before conversion."""
    with pytest.raises(ValueError, match="dense Qwen2/Qwen3"):
        gguf_quant.validate_config(SimpleNamespace(model_type="llama"), "q4_0")


@pytest.mark.parametrize("invalid", ["shape", "nan"])
def test_q4_invalid_weights_fail_explicitly(tiny_hf, invalid):
    """Public HF conversion rejects malformed or non-finite checkpoint weights."""
    model, _, _ = tiny_hf
    data = np.zeros((16, 33 if invalid == "shape" else 64), dtype=np.float32)
    if invalid == "nan":
        data[0, 0] = np.nan
    save_file({"model.layers.0.self_attn.q_proj.weight": data}, str(model / "model.safetensors"))
    with pytest.raises(ValueError, match="divisible by 32|non-finite"):
        gguf_quant.export_gguf(model, model / "bad.gguf", "q4_0")


LITE_LLM_DIR = Path(__file__).resolve().parents[2]


def _export_top_level_names():
    """Top-level import names that the export tree installs (packages and modules)."""
    export_dir = LITE_LLM_DIR / "export"
    names = {"export"}
    names.update(path.parent.name for path in export_dir.glob("*/__init__.py"))
    names.update(path.stem for path in export_dir.glob("*.py"))
    return names


def _imported_roots(tree):
    """Yield (line, top-level name) for every absolute import in a module AST."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module.split(".")[0]


def test_quant_package_never_imports_export():
    """quant is the lower layer: export may import it, never the reverse."""
    own = gguf_quant.__name__.split(".")[0]
    forbidden = _export_top_level_names() - {own}
    assert {"utils", "models", "mslite_llm_export"} <= forbidden
    # quant/tests/ is not packaged; cross-tool contract tests there may use export.
    quant_dir = LITE_LLM_DIR / "quant"
    sources = sorted(path for path in quant_dir.rglob("*.py")
                     if "tests" not in path.relative_to(quant_dir).parts)
    assert sources
    violations = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, root in _imported_roots(tree):
            if root in forbidden:
                violations.append(f"{path.relative_to(LITE_LLM_DIR)}:{line} imports {root}")
    assert not violations, violations
