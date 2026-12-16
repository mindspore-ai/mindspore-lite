#!/usr/bin/env python3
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
"""Regenerate the single-file ``.msl`` golden artifacts.

Produces ``golden.msl`` (a deterministic, minimal-but-complete generation
package: container header + empty key-value region + resource table with
aligned payloads, including the ``manifest.json`` graph manifest) plus
``golden.expected.json`` (the layout the tests pin down).

Re-running this script must reproduce byte-identical ``golden.msl``; the
Python test asserts that, and the C++ test validates the file against the
container layout contract and parses the embedded manifest.
"""

import importlib.util
import json
import logging
import os
import sys
import tempfile

# msl_pack is stdlib-only; load it straight from the export tree by file path
# (same pattern as tests/py/test_export_entrypoint.py) — no sys.path mutation.
_MSL_PACK = os.path.join(os.path.dirname(__file__), "..", "..", "export", "utils", "msl_pack.py")
_spec = importlib.util.spec_from_file_location("msl_pack", _MSL_PACK)
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
MSL_PATH = os.path.join(HERE, "golden.msl")
EXPECTED_PATH = os.path.join(HERE, "golden.expected.json")

# Fixture inputs for the golden generation manifest.
PACKAGE_NAME = "qwen3-golden"
ARCHITECTURE = {
    "name": "qwen3",
    "num_layers": 24,
    "hidden_size": 1024,
    "num_kv_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
}
NPU_CONFIG = {
    "max_length": 1024,
    "chunk_size": 128,
    "embedding_quant": True,
    "embedding_format": "w4a16",
    "scale_gp_size": 32,
    "q4_0_weight_layout": "q4_0_nzf_compact_phase4",
}
GENERATION_POLICY = {"stop_token_ids": [151643], "suppress_token_ids": []}
OMC_NAME = "model.omc"
WEIGHTS_NAME = "weights/SubGraph_0.weight"

# Non-manifest resources carry deterministic payloads of a fixed size; the
# manifest.json resource carries the serialized graph manifest (size derived).
BLOB_RESOURCES = [
    ("npu_offline/model.omc", mp.ACCESS_MMAP, 70000),
    ("weights/SubGraph_0.weight", mp.ACCESS_MMAP, 40000),
    ("vocab/vocab.bin", mp.ACCESS_READ, 3000),
    ("assets/embedding_quant.bin", mp.ACCESS_MMAP, 12345),
    ("assets/rope_cos.bin", mp.ACCESS_READ, 2048),
    ("assets/rope_sin.bin", mp.ACCESS_READ, 2048),
    ("assets/attention_mask.bin", mp.ACCESS_READ, 4096),
]


def payload(size: int) -> bytes:
    """Return deterministic pseudo-random payload bytes of the given size."""
    return bytes((i * 7 + 3) % 256 for i in range(size))


def build_manifest_bytes() -> bytes:
    """Serialize the golden graph manifest exactly as the packer writes it."""
    manifest = mp.build_manifest(
        PACKAGE_NAME, ARCHITECTURE, NPU_CONFIG, GENERATION_POLICY, OMC_NAME,
        task="generation", weights_name=WEIGHTS_NAME)
    return json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")


def _resource_sizes() -> list:
    """(name, access, size) for every resource, manifest.json appended last."""
    resources = list(BLOB_RESOURCES)
    resources.append(("manifest.json", mp.ACCESS_READ, len(build_manifest_bytes())))
    return resources


def build_expected() -> dict:
    """Replicate the pack layout to record offsets for the expected file."""
    resources = _resource_sizes()
    # The key-value region is empty: the data region starts right after the header.
    data_offset = mp.HEADER_SIZE
    file_pos = data_offset
    entries = []
    for name, access, size in resources:
        aligned = ((file_pos + mp.DEFAULT_ALIGNMENT - 1) // mp.DEFAULT_ALIGNMENT) * mp.DEFAULT_ALIGNMENT
        entries.append({"name": name, "offset": aligned, "size": size, "access": access})
        file_pos = aligned + size
    return {
        "magic": list(b".MSL"),
        "version": mp.VERSION,
        "alignment": mp.DEFAULT_ALIGNMENT,
        "kv_count": 0,
        "resources": entries,
        "file_size": file_pos,
    }


def main() -> int:
    """Regenerate golden.msl and golden.expected.json deterministically."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest_bytes = build_manifest_bytes()

    with tempfile.TemporaryDirectory(prefix="golden_gen_") as tmp:
        paths = []
        for name, access, size in BLOB_RESOURCES:
            path = os.path.join(tmp, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(payload(size))
            paths.append((name, path, access))
        manifest_path = os.path.join(tmp, "manifest.json")
        with open(manifest_path, "wb") as f:
            f.write(manifest_bytes)
        paths.append(("manifest.json", manifest_path, mp.ACCESS_READ))
        mp.pack(MSL_PATH, {}, paths)

    expected = build_expected()
    with open(EXPECTED_PATH, "w", encoding="utf-8") as f:
        json.dump(expected, f, indent=2)
    logger.info("wrote %s (%d bytes) and %s", MSL_PATH, os.path.getsize(MSL_PATH), EXPECTED_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
