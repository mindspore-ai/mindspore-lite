#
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
#/
"""Create tiny FP16 resources for the real C++ nodes with a fake executor."""

import json
from copy import deepcopy
import struct
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "export"))
from models.qwen3_4b_dflash.dflash_manifest import make_manifest  # pylint: disable=wrong-import-position


def invalid_manifests(path, manifest):
    """Parser cases exercise the serialized pipeline contract."""
    for case in ("unknown_stage", "unknown_input", "duplicate", "self", "reverse", "bad_array",
                 "zero_limit", "large_limit"):
        invalid = deepcopy(manifest)
        links = invalid["pipelines"][0]["sharing"]
        if case == "unknown_stage":
            links[0]["from"]["stage"] = "missing"
        elif case == "unknown_input":
            links[0]["from"]["inputs"][0] = "missing"
        elif case == "duplicate":
            links.append(deepcopy(links[0]))
        elif case == "self":
            links[0]["from"] = deepcopy(links[0]["to"])
        elif case == "reverse":
            links[0]["from"], links[0]["to"] = links[0]["to"], links[0]["from"]
        elif case in {"zero_limit", "large_limit"}:
            invalid["graphs"][0]["options"]["logical_context_length"] = 0 if case == "zero_limit" else 2**31
        else:
            invalid["pipelines"][0]["sharing"] = {}
        (path / f"invalid_{case}.json").write_text(json.dumps(invalid), encoding="utf-8")


def create(path, alternate=False):
    """The model oracle is in the test executor, not these dummy graph files."""
    path.mkdir(parents=True, exist_ok=True)
    assets = path / "assets"
    assets.mkdir(exist_ok=True)
    hidden, vocab, context, block = (4, 12, 48, 6) if alternate else (2, 8, 32, 4)
    capacity = 72 if alternate else 40
    manifest = make_manifest(
        hidden=hidden,
        vocab=vocab,
        head=hidden,
        heads=1,
        target_layers=2 if alternate else 1,
        draft_layers=2 if alternate else 1,
        features=hidden,
        context=context,
        capacity=capacity,
        chunk=8,
        block=block,
        mask=vocab - 1,
        quantized=False,
    )
    for graph in manifest["graphs"]:
        graph["backend"] = "test_dflash"
        for resource in (graph["file"], graph["weights"]):
            file = path / resource
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"fake executor resource")
    tokenizer = path / manifest["model"]["tokenizer"]
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.write_bytes(b"fake tokenizer resource")
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    invalid_manifests(path, manifest)

    def write(name, values):
        (assets / name).write_bytes(b"".join(struct.pack("<e", value) for value in values))

    write("embedding.bin", [token for token in range(vocab) for _ in range(hidden)])
    write("draft_embedding.bin", [token if col == 0 else token + 16
                                  for token in range(vocab) for col in range(hidden)])
    write("rope_cos.bin", [1] * (capacity * hidden))
    write("rope_sin.bin", [0] * (capacity * hidden))
    write("attention_mask.bin", [0 if col <= row else float("-inf")
                                 for row in range(capacity) for col in range(capacity)])


if __name__ == "__main__":
    create(Path(sys.argv[1]))
    create(Path(sys.argv[1]) / "alternate", alternate=True)
