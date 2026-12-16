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
"""Error-path tests for ``msl_pack.unpack_bytes`` (malformed .msl buffers).

Every case starts from a valid buffer produced by ``pack()`` (golden
round-trip construction) and corrupts exactly one region, so the asserted
message pinpoints which parse stage (_parse_kv_region /
_extract_resources / _extract_resource) rejected the input.
"""

import hashlib
import json
import re
import struct

import pytest

from utils import msl_pack as mp

# Fixed inputs: two resources exercising both access modes and a
# sub-directory name; KV mixes the value kinds the parser must decode.
KV = {
    "model.name": "tiny",
    "arch.num_layers": 2,
    "npu.embedding_quant": True,
}
RESOURCES = [
    ("npu_offline/x.omc", mp.ACCESS_MMAP, b"OMC-PAYLOAD"),
    ("a.bin", mp.ACCESS_READ, b"tail"),
]


def _packed_bytes(tmp_path):
    """Round-trip helper: pack KV/RESOURCES and return the .msl bytes."""
    entries = []
    for name, access, payload in RESOURCES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entries.append((name, str(path), access))
    out = tmp_path / "valid.msl"
    mp.pack(str(out), KV, entries)
    return out.read_bytes()


def test_pack_writes_v1_container_regardless_of_lora_kv(tmp_path):
    """The container version is always 1; LoRA identity travels in the KV."""
    output = tmp_path / "model.msl"
    kv = {"package.kind": "lora", "lora.present": True, "model.format_version": "1.0"}
    mp.pack(str(output), kv, [])
    assert struct.unpack_from("<I", output.read_bytes(), 4)[0] == mp.VERSION


def test_pack_lora_adapter_msl_writes_v1_contract(tmp_path):
    """Adapter packages are v1 containers with the runtime's LoRA KV contract."""
    output = tmp_path / "adapter.msl"
    meta = b'{"layout":"example"}'
    weights = b"\x01\x02\x03\x04"
    mp.pack_lora_adapter_msl(str(output), meta, weights, "a" * 64)
    header = output.read_bytes()
    assert struct.unpack_from("<I", header, 4)[0] == mp.VERSION
    extracted = tmp_path / "unpacked"
    kv = mp.unpack(str(output), str(extracted))
    assert kv["model.format_version"] == "1.0"
    assert kv["package.kind"] == "lora"
    assert kv["lora_id"] == "a" * 64
    assert kv["lora.total_bytes"] == len(weights)
    assert (extracted / "lora_meta.json").read_bytes() == meta
    assert (extracted / "lora_weights.bin").read_bytes() == weights


def test_unpack_rejects_missing_manifest_for_non_lora(tmp_path):
    """A v1 package without manifest.json is malformed unless it is a LoRA."""
    output = tmp_path / "model.msl"
    mp.pack(str(output), {"model.name": "tiny"}, [])
    with pytest.raises(mp.MslPackError, match="package has no manifest.json resource"):
        mp.unpack(str(output), str(tmp_path / "out"))


def test_unpack_merges_base_kv_into_manifest(tmp_path):
    """Base packages expose their KV contract (e.g. lora.*) merged into the manifest."""
    manifest = {"model": {"name": "tiny"}, "graphs": [{"file": "npu_offline/x.omc"}]}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    entries = [("manifest.json", str(manifest_path), mp.ACCESS_READ)]
    output = tmp_path / "base.msl"
    mp.pack(str(output), {"lora.present": True, "lora.rank": 16}, entries)

    unpacked = mp.unpack(str(output), str(tmp_path / "out"))
    assert unpacked["lora.present"] is True
    assert unpacked["lora.rank"] == 16
    assert unpacked["graphs"][0]["file"] == "npu_offline/x.omc"


def _base_package_files(tmp_path):
    """Create the real input artifacts build_single_file_msl expects."""
    names = ("model.omc", "vocab.bin", "embedding.bin", "cos.bin", "sin.bin", "mask.bin")
    files = {}
    for name in names:
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = str(path)
    return files


def test_build_single_file_msl_writes_lora_kv(tmp_path):
    """A LoRA-enabled base export carries its contract and embeds the layout."""
    files = _base_package_files(tmp_path)
    output = tmp_path / "base.msl"
    meta = b'{"total_bytes":13910016,"tensors":[]}'
    meta_path = tmp_path / "lora_meta.json"
    meta_path.write_bytes(meta)
    mp.build_single_file_msl(mp.SingleFileMslRequest(
        omc_path=files["model.omc"], vocab_path=files["vocab.bin"],
        embedding_path=files["embedding.bin"], rope_cos=files["cos.bin"],
        rope_sin=files["sin.bin"], attention_mask=files["mask.bin"],
        architecture=_generation_architecture(), npu_config=_generation_npu_config(),
        generation_policy={}, package_name="tiny", output_path=str(output),
        lora_kv={
            "lora.present": True,
            "lora.input_name": "lora_weights",
            "lora.rank": 16,
            "lora.total_bytes": 13910016,
            "lora_id": hashlib.sha256(meta).hexdigest(),
        },
        lora_meta_path=str(meta_path),
    ))
    extracted = tmp_path / "out"
    unpacked = mp.unpack(str(output), str(extracted))
    assert unpacked["lora.present"] is True
    assert unpacked["lora.input_name"] == "lora_weights"
    assert unpacked["lora.rank"] == 16
    assert unpacked["lora.total_bytes"] == 13910016
    assert unpacked["lora_id"] == hashlib.sha256(meta).hexdigest()
    inputs = unpacked["graphs"][0]["inputs"]
    assert inputs[-2] == {"name": "lora_weights", "role": "lora", "dtype": "int8", "shape": [13910016]}
    assert "repeat" in inputs[-1]
    # The runtime compares this byte-exact resource with every adapter.
    assert (extracted / "lora_meta.json").read_bytes() == meta


def _base_request(tmp_path, **overrides):
    """Minimal valid request; overrides drive the conditional LoRA contract."""
    files = _base_package_files(tmp_path)
    kwargs = {
        "omc_path": files["model.omc"], "vocab_path": files["vocab.bin"],
        "embedding_path": files["embedding.bin"], "rope_cos": files["cos.bin"],
        "rope_sin": files["sin.bin"], "attention_mask": files["mask.bin"],
        "architecture": _generation_architecture(), "npu_config": _generation_npu_config(),
        "generation_policy": {}, "package_name": "tiny",
        "output_path": str(tmp_path / "base.msl"),
    }
    kwargs.update(overrides)
    return mp.SingleFileMslRequest(**kwargs)


def _lora_kv(lora_id):
    return {
        "lora.present": True,
        "lora.input_name": "lora_weights",
        "lora.rank": 16,
        "lora.total_bytes": 2,
        "lora_id": lora_id,
    }


def test_build_single_file_msl_rejects_lora_without_layout(tmp_path):
    """lora.present=true without the shared layout must fail before packing."""
    with pytest.raises(mp.MslPackError, match="requires lora_meta_path"):
        mp.build_single_file_msl(_base_request(tmp_path, lora_kv=_lora_kv("a" * 64)))


def test_build_single_file_msl_rejects_layout_without_lora(tmp_path):
    """A plain base must not smuggle a layout resource into the package."""
    meta_path = tmp_path / "lora_meta.json"
    meta_path.write_bytes(b"{}")
    with pytest.raises(mp.MslPackError, match="requires lora.present=true"):
        mp.build_single_file_msl(_base_request(tmp_path, lora_meta_path=str(meta_path)))


def test_build_single_file_msl_rejects_missing_layout_file(tmp_path):
    """A declared but absent layout file fails at export, not at runtime."""
    with pytest.raises(mp.MslPackError, match="not found"):
        mp.build_single_file_msl(_base_request(
            tmp_path, lora_kv=_lora_kv("a" * 64), lora_meta_path=str(tmp_path / "absent.json")))


def test_build_single_file_msl_rejects_stale_layout(tmp_path):
    """The embedded bytes and the KV lora_id must describe the same snapshot."""
    meta_path = tmp_path / "lora_meta.json"
    meta_path.write_bytes(b"{}")
    with pytest.raises(mp.MslPackError, match="does not match lora_id"):
        mp.build_single_file_msl(_base_request(
            tmp_path, lora_kv=_lora_kv("b" * 64), lora_meta_path=str(meta_path)))


def test_build_single_file_msl_keeps_kv_empty_without_lora(tmp_path):
    """A plain export writes no KV entries (kv_count = 0)."""
    files = _base_package_files(tmp_path)
    output = tmp_path / "plain.msl"
    mp.build_single_file_msl(mp.SingleFileMslRequest(
        omc_path=files["model.omc"], vocab_path=files["vocab.bin"],
        embedding_path=files["embedding.bin"], rope_cos=files["cos.bin"],
        rope_sin=files["sin.bin"], attention_mask=files["mask.bin"],
        architecture=_generation_architecture(), npu_config=_generation_npu_config(),
        generation_policy={}, package_name="tiny", output_path=str(output),
    ))
    assert struct.unpack_from("<I", output.read_bytes(), 8)[0] == 0


def _generation_architecture():
    return {
        "name": "tiny",
        "num_layers": 2,
        "hidden_size": 64,
        "num_kv_heads": 2,
        "head_dim": 32,
        "vocab_size": 128,
    }


def _generation_npu_config(**extra):
    return {"chunk_size": 8, "max_length": 16, **extra}


def test_backend_sampling_toggles_graph_sample_inputs():
    """backend_sampling adds the fused sampler input contract to the text graph."""
    base = mp.build_manifest("tiny", _generation_architecture(), _generation_npu_config(), None, "x.omc")
    sampled = mp.build_manifest(
        "tiny", _generation_architecture(), _generation_npu_config(backend_sampling=True), None, "x.omc")
    base_inputs = {inp["name"] for inp in base["graphs"][0]["inputs"] if "name" in inp}
    sample_inputs = [inp for inp in sampled["graphs"][0]["inputs"] if inp.get("role", "").startswith("sample_")]
    expected_names = [
        "sample_do_sample", "sample_temperature", "sample_top_k", "sample_top_p",
        "sample_repetition_penalty", "sample_presence_penalty", "sample_frequency_penalty",
        "sample_generated_tokens", "sample_valid_len", "sample_bias_tokens", "sample_bias_values",
        "sample_bias_len", "sample_random",
    ]
    assert not base_inputs.intersection(expected_names)
    assert [inp["name"] for inp in sample_inputs] == expected_names
    assert all(inp["name"] == inp["role"] for inp in sample_inputs)


def _table_offset():
    """File offset of the resource table for the fixed KV above."""
    return mp.HEADER_SIZE + len(mp._encode_kv_region(KV)[1])  # pylint: disable=protected-access


def test_header_truncated_rejected(tmp_path):
    """A buffer shorter than the 24-byte header is rejected up front."""
    data = _packed_bytes(tmp_path)
    assert len(data) > 10
    with pytest.raises(mp.MslPackError, match=re.escape("not a .msl file (bad magic)")):
        mp.unpack_bytes(data[:10], str(tmp_path / "out"))


def test_kv_key_length_out_of_bounds_rejected(tmp_path):
    """A KV key length field pointing past EOF fails the region bounds check."""
    data = bytearray(_packed_bytes(tmp_path))
    struct.pack_into("<I", data, mp.HEADER_SIZE, 0xFFFFFF00)
    with pytest.raises(mp.MslPackError, match=re.escape("KV key truncated")):
        mp.unpack_bytes(bytes(data), str(tmp_path / "out"))


def test_resource_table_truncated_rejected(tmp_path):
    """A file cut inside the resource table fails the table range check."""
    data = _packed_bytes(tmp_path)
    cut = _table_offset() + mp.ENTRY_SIZE * len(RESOURCES) - 10
    with pytest.raises(mp.MslPackError, match=re.escape("resource table out of range")):
        mp.unpack_bytes(data[:cut], str(tmp_path / "out"))


def test_data_region_truncated_rejected(tmp_path):
    """Dropping the last payload byte puts the final resource out of file bounds."""
    data = _packed_bytes(tmp_path)
    with pytest.raises(
        mp.MslPackError,
        match=re.escape("resource 'a.bin' range out of file bounds"),
    ):
        mp.unpack_bytes(data[:-1], str(tmp_path / "out"))


def test_kv_unknown_value_type_rejected(tmp_path):
    """An unknown KV type code is a layout contract violation and is rejected."""
    data = bytearray(_packed_bytes(tmp_path))
    first_key = next(iter(KV))
    type_offset = mp.HEADER_SIZE + 4 + len(first_key.encode("utf-8"))
    struct.pack_into("<I", data, type_offset, 99)
    with pytest.raises(mp.MslPackError, match=re.escape("unknown KV value type: 99")):
        mp.unpack_bytes(bytes(data), str(tmp_path / "out"))


def test_resource_name_escape_rejected(tmp_path):
    """A table entry whose name escapes out_dir ('../x') is rejected on extract."""
    data = bytearray(_packed_bytes(tmp_path))
    base = _table_offset()
    data[base:base + mp.NAME_MAX] = b"../x" + b"\x00" * (mp.NAME_MAX - 4)
    with pytest.raises(
        mp.MslPackError,
        match=re.escape("resource name escapes output dir: '../x'"),
    ):
        mp.unpack_bytes(bytes(data), str(tmp_path / "out"))
