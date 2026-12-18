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
"""Expand the two task adapters without changing their trained projection."""

from pathlib import Path

import gguf
import numpy as np

# GGUF matrices are stored as [output, input].
PROJECTIONS = {
    "attn_q": (896, 896), "attn_k": (896, 128), "attn_v": (896, 128),
    "attn_output": (896, 896), "ffn_gate": (896, 4864),
    "ffn_up": (896, 4864), "ffn_down": (4864, 896),
}
RANK = 16


class _RawMetadata(bytes):
    pass


class _MetadataWriter(gguf.GGUFWriter):
    def _pack_val(self, val, vtype, add_vtype, sub_type=None):
        if isinstance(val, _RawMetadata):
            return val
        return super()._pack_val(val, vtype, add_vtype, sub_type)


def _copy_metadata(reader, writer):
    """Copy source metadata verbatim except GGUF bookkeeping fields."""
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        writer.add_key_value(field.name, _RawMetadata(b"".join(p.tobytes() for p in field.parts[2:])),
                             field.types[0])
    writer.data_alignment = reader.alignment


def expand_adapter(source, destination):
    """Write 168 Q8_0/F16 pairs; preserve source metadata and task tensors."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("adapter output must differ from source")
    reader = gguf.GGUFReader(source)
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("adapter must be little-endian")
    original = {tensor.name: tensor for tensor in reader.tensors}
    expected_original = {f"blk.23.ffn_down.weight.lora_{part}" for part in ("a", "b")}
    if set(original) != expected_original:
        raise ValueError("expected the two task projection tensors")
    a, b = (original[f"blk.23.ffn_down.weight.lora_{part}"] for part in ("a", "b"))
    if a.tensor_type != gguf.GGMLQuantizationType.Q8_0 or tuple(a.shape) != (4864, RANK):
        raise ValueError("unexpected task adapter shape or type")
    if b.tensor_type != gguf.GGMLQuantizationType.F16 or tuple(b.shape) != (RANK, 896):
        raise ValueError("unexpected task adapter shape or type")
    writer = _MetadataWriter(str(destination), "qwen2", use_temp_file=True)
    try:
        _copy_metadata(reader, writer)
        for layer in range(24):
            for projection, (k, n) in PROJECTIONS.items():
                prefix = f"blk.{layer}.{projection}.weight.lora_"
                if layer == 23 and projection == "ffn_down":
                    for tensor in (a, b):
                        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
                    continue
                # Each Q8_0 group has FP16 scale followed by 32 signed bytes.
                blocks = np.empty((RANK, k // 32, 34), dtype=np.uint8)
                blocks[:, :, :2] = np.array([2 ** -12], dtype="<f2").view(np.uint8)
                blocks[:, :, 2:] = 1
                writer.add_tensor(prefix + "a", blocks.reshape(RANK, -1),
                                  raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                writer.add_tensor(prefix + "b", np.full((n, RANK), 2 ** -12, dtype=np.float16))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
