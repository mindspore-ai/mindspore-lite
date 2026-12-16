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
"""Golden tests for the single-file ``.msl`` container.

``tests/data/golden.msl`` is the authoritative byte layout: the C++ test
validates it from the runtime side, this test validates that
``msl_pack.py`` can (a) reproduce it byte-identically from the same
inputs, and (b) decode it back to the embedded graph manifest and the
original resource payloads.
"""

import importlib.util
import json
import os
import re
import struct
import tempfile

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TESTS_DIR, "..", "data")

# msl_pack is stdlib-only; load it straight from the export tree by file path
# (same pattern as tests/py/test_export_entrypoint.py) — no sys.path mutation.
_MSL_PACK = os.path.join(TESTS_DIR, "..", "..", "export", "utils", "msl_pack.py")
_spec = importlib.util.spec_from_file_location("msl_pack", _MSL_PACK)
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)

# The golden generator is the single source of truth for the fixture inputs.
_GEN = os.path.join(DATA_DIR, "gen_golden.py")
_gen_spec = importlib.util.spec_from_file_location("gen_golden", _GEN)
gen = importlib.util.module_from_spec(_gen_spec)
_gen_spec.loader.exec_module(gen)

GOLDEN_MSL = os.path.join(DATA_DIR, "golden.msl")
GOLDEN_EXPECTED = os.path.join(DATA_DIR, "golden.expected.json")


def test_model_name_prefers_architecture_over_package_name(tmp_path):  # pylint: disable=unused-argument
    """The manifest identity is the canonical architecture name when present."""
    manifest = mp.build_manifest(
        "custom-output", {"name": "qwen3", "num_layers": 36, "hidden_size": 1024,
                          "num_kv_heads": 8, "head_dim": 128, "vocab_size": 151936},
        {"max_length": 1024, "chunk_size": 128, "embedding_quant": True,
         "embedding_format": "s16s4", "scale_gp_size": 128,
         "embedding_activation_scale": 128.0}, {}, "model.omc")
    assert manifest["model"]["name"] == "qwen3"
    assert manifest["model"]["task"] == "generation"
    assert manifest["graphs"][0]["options"]["embedding_format"] == "s16s4"


def test_model_name_falls_back_to_package_name():
    """Without an architecture name the package name identifies the model."""
    manifest = mp.build_manifest(
        "fallback-name", {"num_layers": 24, "hidden_size": 1024, "num_kv_heads": 8,
                          "head_dim": 128, "vocab_size": 151936},
        {"max_length": 1024, "chunk_size": 128}, {}, "model.omc")
    assert manifest["model"]["name"] == "fallback-name"


def test_unquantized_embedding_omits_format_option():
    """fp16 storage needs no format marker: the graph carries no options."""
    manifest = mp.build_manifest(
        "fp16-model", {"num_layers": 24, "hidden_size": 1024, "num_kv_heads": 8,
                       "head_dim": 128, "vocab_size": 151936},
        {"max_length": 1024, "chunk_size": 128, "embedding_quant": False}, {}, "model.omc")
    assert "options" not in manifest["graphs"][0]


def test_parse_config_round_trip(tmp_path):
    """ENTRY lines pack every named resource; unpack returns the manifest."""
    manifest = {
        "format_version": "1.0",
        "model": {"name": "m", "version": "", "task": "generation", "tokenizer": "vocab/vocab.bin"},
        "graphs": [{"id": "text"}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    omc = tmp_path / "npu_offline" / "x.omc"
    omc.parent.mkdir()
    omc.write_bytes(b"omc-bytes")
    config = (f"OUTPUT_PATH:{tmp_path / 'out.msl'}\n"
              f"ENTRY:npu_offline/x.omc 0\n"
              f"ENTRY:manifest.json 1")
    output_path, resources = mp.parse_config(config, str(tmp_path))
    assert output_path == str(tmp_path / "out.msl")
    mp.pack(output_path, {}, resources)
    unpacked = tmp_path / "unpacked"
    got = mp.unpack(output_path, str(unpacked))
    assert got["model"]["task"] == "generation"
    assert (unpacked / "npu_offline" / "x.omc").read_bytes() == b"omc-bytes"


def test_golden_reproducible():
    """Re-packing the same inputs must produce byte-identical output."""
    with tempfile.TemporaryDirectory(prefix="golden_repro_") as tmp:
        rebuilt = os.path.join(tmp, "rebuilt.msl")
        paths = []
        for name, access, size in gen.BLOB_RESOURCES:
            path = os.path.join(tmp, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(gen.payload(size))
            paths.append((name, path, access))
        manifest_path = os.path.join(tmp, "manifest.json")
        with open(manifest_path, "wb") as f:
            f.write(gen.build_manifest_bytes())
        paths.append(("manifest.json", manifest_path, mp.ACCESS_READ))
        mp.pack(rebuilt, {}, paths)
        with open(GOLDEN_MSL, "rb") as f:
            golden = f.read()
        with open(rebuilt, "rb") as f:
            produced = f.read()
        assert produced == golden, "msl_pack.py no longer reproduces golden.msl byte-identically"


def test_golden_expected_json_matches():
    """The checked-in expected file must reflect the actual golden bytes."""
    with open(GOLDEN_EXPECTED, encoding="utf-8") as f:
        expected = json.load(f)
    with open(GOLDEN_MSL, "rb") as f:
        data = f.read()
    assert data[:4] == bytes(expected["magic"])
    version, kv_count, res_count, alignment, _ = struct.unpack_from("<IIIII", data, 4)
    assert version == expected["version"]
    assert kv_count == expected["kv_count"]
    assert res_count == len(expected["resources"])
    assert alignment == expected["alignment"]
    assert len(data) == expected["file_size"]


def test_golden_unpack():
    """Decoding the golden file yields the manifest and resource payloads."""
    with tempfile.TemporaryDirectory(prefix="golden_unpack_") as tmp:
        manifest = mp.unpack(GOLDEN_MSL, tmp)
        assert manifest["format_version"] == "1.0"
        assert manifest["model"]["name"] == gen.ARCHITECTURE["name"]
        assert manifest["model"]["task"] == "generation"
        assert manifest["graphs"][0]["weights"] == gen.WEIGHTS_NAME
        for name, _, size in gen.BLOB_RESOURCES:
            with open(os.path.join(tmp, name), "rb") as f:
                payload = f.read()
            assert payload == gen.payload(size), name


def test_pack_rejects_invalid_resource_names():
    """pack() refuses path-escaping and overlong resource names up front."""
    with tempfile.TemporaryDirectory(prefix="golden_badname_") as tmp:
        path = os.path.join(tmp, "a.bin")
        with open(path, "wb") as f:
            f.write(b"x")
        out = os.path.join(tmp, "o.msl")
        # Note: duplicate names are NOT among pack()'s validations (the table
        # allows them; last one wins on unpack) — the enforced name rules are
        # path safety and the 1..63-byte length budget.
        with pytest.raises(
            mp.MslPackError,
            match=re.escape("resource name has invalid path segment: '../esc.bin'"),
        ):
            mp.pack(out, {}, [("../esc.bin", path, mp.ACCESS_READ)])
        overlong = "q" * mp.NAME_MAX
        expected = f"resource name must be 1..{mp.NAME_MAX - 1} bytes: {overlong!r}"
        with pytest.raises(mp.MslPackError, match=re.escape(expected)):
            mp.pack(out, {}, [(overlong, path, mp.ACCESS_READ)])


def test_pack_rejects_invalid_access_mode():
    """pack() refuses resource access modes outside {0 mmap, 1 read}."""
    with tempfile.TemporaryDirectory(prefix="golden_access_") as tmp:
        path = os.path.join(tmp, "x.omc")
        with open(path, "wb") as f:
            f.write(b"omc")
        with pytest.raises(
            mp.MslPackError,
            match=re.escape("invalid access mode 7 for 'npu_offline/x.omc'"),
        ):
            mp.pack(os.path.join(tmp, "o.msl"), {}, [("npu_offline/x.omc", path, 7)])
