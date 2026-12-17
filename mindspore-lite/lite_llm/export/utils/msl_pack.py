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
"""msl_pack — pack/unpack single-file ``.msl`` (MindSpore Lite model) containers.

Single-file, self-contained model container: header + key-value region
(empty except for LoRA contracts) + resource table + data region.  The model
contract travels inside
the file as the ``manifest.json`` resource (access=read), a graph manifest
with ``format_version`` ``"1.0"`` that the runtime loads through
``ParseGraphManifest``.

Byte layout (little-endian), mirrors the C++ schema consumed by the
runtime (``src/manifest/msl_format.h``):

    MslHeader (24 bytes)
        magic[4]          ".MSL"
        version     u32   1
        kv_count    u32
        resource_count u32
        alignment   u32   payload offset alignment (default 4096)
        reserved    u32

    KV region: kv_count entries, each:
        key_len    u32
        key        UTF-8 bytes
        type       u32
        value_len  u32
        value      type-encoded bytes

    Resource table: resource_count entries, each 88 bytes:
        name[64]   fixed, NUL padded
        offset     u64   absolute file offset of the payload
        size       u64
        access     u32   0 = mmap, 1 = read
        reserved   u32

    Data region: payloads, each starting at an offset aligned to
    ``alignment`` and laid out consecutively by ``size``.

The key-value region is part of the container layout.  Regular model packages
write it empty (``kv_count`` 0); LoRA base-model and adapter packages write
the LoRA contract into it (``_validate_lora_meta`` / ``pack_lora_adapter_msl``),
which the runtime reads through ``ReadLoraKv``.  Its value types are a closed
set; unknown types are rejected on unpack:

    bool / uint32 / uint64 / float32 / string / string[]

Adding a value type or changing the layout requires a new header
``version`` (readers reject unknown versions).  The header version is the
constant ``VERSION`` (1); it is independent of the manifest's
``format_version`` string.

``build_manifest`` turns the export artifacts into the graph manifest the
runtime executes: the .omc graph is mmap'd at runtime (access 0);
tokenizer/rope/mask assets are read (access 1); the quantized embedding is
mmap'd too.
"""

import argparse
import hashlib
import json
import logging
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

MAGIC = b".MSL"
VERSION = 1
# Manifest schema version written into ``manifest.json``.  Matches the value
# accepted by the runtime's ``ParseGraphManifest`` (``kManifestFormatVersion``).
FORMAT_VERSION = "1.0"
HEADER_SIZE = 24
ENTRY_SIZE = 88
NAME_MAX = 64
DEFAULT_ALIGNMENT = 4096
U32_SIZE = 4
# Rows of the logit-bias tables of the in-graph sampler (MsSample OpDef).
SAMPLE_BIAS_MAX = 64

# ─── KV value types (closed set; LoRA packages only) ──────────────────────
TYPE_BOOL = 0
TYPE_UINT32 = 1
TYPE_UINT64 = 2
TYPE_FLOAT32 = 3
TYPE_STRING = 4
TYPE_STRING_ARRAY = 5

# Access modes (mspacker semantics).
ACCESS_MMAP = 0
ACCESS_READ = 1


class MslPackError(Exception):
    """Raised for any malformed input or format violation."""


# ─── value encoding ────────────────────────────────────────────────────────

def _encode_uint(value: Any, type_name: str, maximum: int, wire_format: str) -> bytes:
    """Validate and encode an unsigned integer of the requested wire width."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise MslPackError(f"expected {type_name}, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise MslPackError(f"{type_name} out of range: {value}")
    return struct.pack(wire_format, value)


def _encode_string_array(value: Any) -> bytes:
    """Encode validated strings with their count and UTF-8 byte lengths."""
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise MslPackError("expected string[] (list of str)")
    payload = bytearray()
    payload += struct.pack("<I", len(value))
    for item in value:
        encoded = item.encode("utf-8")
        payload += struct.pack("<I", len(encoded))
        payload += encoded
    return bytes(payload)


def encode_value(value_type: int, value: Any) -> bytes:
    """Encode a Python value into its wire format."""
    if value_type == TYPE_BOOL:
        if not isinstance(value, bool):
            raise MslPackError(f"expected bool, got {type(value).__name__}")
        return b"\x01" if value else b"\x00"
    if value_type == TYPE_UINT32:
        return _encode_uint(value, "uint32", 0xFFFFFFFF, "<I")
    if value_type == TYPE_UINT64:
        return _encode_uint(value, "uint64", 0xFFFFFFFFFFFFFFFF, "<Q")
    if value_type == TYPE_FLOAT32:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise MslPackError(f"expected float32, got {type(value).__name__}")
        return struct.pack("<f", float(value))
    if value_type == TYPE_STRING:
        if not isinstance(value, str):
            raise MslPackError(f"expected string, got {type(value).__name__}")
        return value.encode("utf-8")
    if value_type == TYPE_STRING_ARRAY:
        return _encode_string_array(value)
    raise MslPackError(f"unknown KV value type: {value_type}")


def decode_value(value_type: int, raw: bytes) -> Any:
    """Decode a wire-format value back into a Python object."""
    if value_type == TYPE_BOOL:
        if len(raw) != 1:
            raise MslPackError("bool value must be 1 byte")
        return raw != b"\x00"
    if value_type == TYPE_UINT32:
        if len(raw) != 4:
            raise MslPackError("uint32 value must be 4 bytes")
        return struct.unpack("<I", raw)[0]
    if value_type == TYPE_UINT64:
        if len(raw) != 8:
            raise MslPackError("uint64 value must be 8 bytes")
        return struct.unpack("<Q", raw)[0]
    if value_type == TYPE_FLOAT32:
        if len(raw) != 4:
            raise MslPackError("float32 value must be 4 bytes")
        return struct.unpack("<f", raw)[0]
    if value_type == TYPE_STRING:
        return raw.decode("utf-8")
    if value_type == TYPE_STRING_ARRAY:
        if len(raw) < U32_SIZE:
            raise MslPackError(f"string[] value must be at least {U32_SIZE} bytes")
        count = struct.unpack_from("<I", raw, 0)[0]
        pos = U32_SIZE
        items = []
        for _ in range(count):
            if pos + U32_SIZE > len(raw):
                raise MslPackError("string[] truncated")
            item_len = struct.unpack_from("<I", raw, pos)[0]
            pos += U32_SIZE
            if pos + item_len > len(raw):
                raise MslPackError("string[] element truncated")
            items.append(raw[pos:pos + item_len].decode("utf-8"))
            pos += item_len
        return items
    raise MslPackError(f"unknown KV value type: {value_type}")


def infer_type(value: Any) -> int:
    """Map a Python value to its KV type (used by the convenience API)."""
    if isinstance(value, bool):
        return TYPE_BOOL
    if isinstance(value, int):
        return TYPE_UINT64 if value > 0xFFFFFFFF else TYPE_UINT32
    if isinstance(value, float):
        return TYPE_FLOAT32
    if isinstance(value, str):
        return TYPE_STRING
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return TYPE_STRING_ARRAY
    raise MslPackError(f"cannot infer KV type for {type(value).__name__}")


# ─── resource name validation (full relative path incl. subdirs) ───────────

def validate_resource_name(name: str) -> None:
    """Entry names are full relative paths (e.g. ``npu_offline/x.omc``).

    The packer and the runtime both address resources by their full relative
    path.  Reject path traversal (``..``), backslashes and control characters.
    """
    encoded = name.encode("utf-8")
    if not name or len(encoded) >= NAME_MAX:
        raise MslPackError(f"resource name must be 1..{NAME_MAX - 1} bytes: {name!r}")
    for ch in name:
        code = ord(ch)
        if ch == "\\" or code < 0x20 or code == 0x7F:
            raise MslPackError(f"resource name contains forbidden character {code:#x}: {name!r}")
    for segment in name.split("/"):
        if segment in ("", ".", ".."):
            raise MslPackError(f"resource name has invalid path segment: {name!r}")


# ─── pack ──────────────────────────────────────────────────────────────────

def _validate_entries(entries: List[Tuple[str, str, int]]) -> None:
    """Validate resource names and access modes before packing."""
    for name, _, access in entries:
        validate_resource_name(name)
        if access not in (ACCESS_MMAP, ACCESS_READ):
            raise MslPackError(f"invalid access mode {access} for {name!r}")


def _encode_kv_region(kv: Dict[str, Any]) -> Tuple[int, bytearray]:
    """Encode the KV metadata dict into its wire region.

    Returns the entry count (for the header) and the serialized region.
    """
    kv_entries = []
    for key, value in kv.items():
        key_bytes = key.encode("utf-8")
        value_type = infer_type(value)
        value_bytes = encode_value(value_type, value)
        kv_entries.append((key_bytes, value_type, value_bytes))
    kv_region = bytearray()
    for key_bytes, value_type, value_bytes in kv_entries:
        kv_region += struct.pack("<I", len(key_bytes))
        kv_region += key_bytes
        kv_region += struct.pack("<II", value_type, len(value_bytes))
        kv_region += value_bytes
    return len(kv_entries), kv_region


def _layout_resources(entries: List[Tuple[str, str, int]], data_offset: int,
                      alignment: int) -> Tuple[bytearray, bytearray]:
    """Serialize the resource table and the aligned data-region payloads."""
    table = bytearray()
    payloads = bytearray()
    file_pos = data_offset
    for name, path, access in entries:
        with open(path, "rb") as f:
            data = f.read()
        aligned = ((file_pos + alignment - 1) // alignment) * alignment
        payloads += b"\x00" * (aligned - file_pos)
        table += _encode_entry(name, aligned, len(data), access)
        payloads += data
        file_pos = aligned + len(data)
    return table, payloads


def pack(output_path: str, kv: Dict[str, Any], resources: Iterable[Tuple[str, str, int]],
         alignment: int = DEFAULT_ALIGNMENT) -> str:
    """Write a ``.msl`` file.

    Args:
        output_path: destination file path.
        kv: metadata key -> Python value (type inferred per entry).
        resources: iterable of ``(name, file_path, access)`` triples.
        alignment: payload offset alignment (must be > 0).
    """
    if alignment <= 0:
        raise MslPackError(f"alignment must be > 0, got {alignment}")
    entries = list(resources)
    _validate_entries(entries)

    # Encode the KV region.
    kv_count, kv_region = _encode_kv_region(kv)

    # Layout: header | KV region | resource table | data region.
    table_offset = HEADER_SIZE + len(kv_region)
    data_offset = table_offset + ENTRY_SIZE * len(entries)

    header = struct.pack("<4sIIIII", MAGIC, VERSION, kv_count, len(entries), alignment, 0)
    table, payloads = _layout_resources(entries, data_offset, alignment)

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(kv_region)
        f.write(table)
        f.write(payloads)
    return output_path


def _encode_entry(name: str, offset: int, size: int, access: int) -> bytes:
    name_bytes = name.encode("utf-8")
    return name_bytes + b"\x00" * (NAME_MAX - len(name_bytes)) + struct.pack("<QQII", offset, size, access, 0)


def pack_lora_adapter_msl(output_path: str, meta_bytes: bytes, weights: bytes, lora_id: str,
                          alignment: int = DEFAULT_ALIGNMENT,
                          model_format_version: str = FORMAT_VERSION) -> str:
    """Pack a LoRA-only ``.msl``: shared layout plus packed weights, no graph.

    The adapter package is an ordinary v1 container (``VERSION``) whose
    key-value region carries the runtime's LoRA contract:
    ``model.format_version`` (the v1 baseline ``"1.0"``), ``package.kind``
    ``"lora"``, ``lora_id`` and ``lora.total_bytes``.  It ships
    ``lora_meta.json`` and ``lora_weights.bin`` as read resources and has no
    ``manifest.json``: the runtime loads the adapter layout from the embedded
    meta, not from a graph manifest.
    """
    directory = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lora_msl_", dir=directory) as tmp:
        meta_path = os.path.join(tmp, "lora_meta.json")
        bin_path = os.path.join(tmp, "lora_weights.bin")
        with open(meta_path, "wb") as handle:
            handle.write(meta_bytes)
        with open(bin_path, "wb") as handle:
            handle.write(weights)
        kv = {
            "model.format_version": model_format_version,
            "package.kind": "lora",
            "lora_id": lora_id,
            "lora.total_bytes": len(weights),
        }
        resources = [
            ("lora_meta.json", meta_path, ACCESS_READ),
            ("lora_weights.bin", bin_path, ACCESS_READ),
        ]
        return pack(output_path, kv, resources, alignment=alignment)


# ─── unpack ────────────────────────────────────────────────────────────────

def unpack(msl_path: str, out_dir: str, emit_kv: Optional[str] = None) -> Dict[str, Any]:
    """Parse a ``.msl`` file, write every resource under ``out_dir``.

    Returns the graph manifest parsed from the ``manifest.json`` resource.
    Unknown header versions and key-value value types are rejected.
    ``emit_kv``, if given, additionally writes the manifest as JSON to that
    path.
    """
    with open(msl_path, "rb") as f:
        data = f.read()
    return unpack_bytes(data, out_dir, emit_kv)


def _parse_kv_region(data: bytes, kv_count: int) -> Tuple[Dict[str, Any], int]:
    """Parse the KV region starting right after the header.

    Returns the decoded KV dict and the offset just past the region.
    """
    pos = HEADER_SIZE
    kv: Dict[str, Any] = {}
    for _ in range(kv_count):
        if pos + 4 > len(data):
            raise MslPackError("KV region truncated")
        key_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + key_len + 8 > len(data):
            raise MslPackError("KV key truncated")
        key = data[pos:pos + key_len].decode("utf-8")
        pos += key_len
        value_type, value_len = struct.unpack_from("<II", data, pos)
        pos += 8
        if pos + value_len > len(data):
            raise MslPackError(f"KV value truncated for {key!r}")
        # Unknown value types are a layout contract violation: reject.
        kv[key] = decode_value(value_type, data[pos:pos + value_len])
        pos += value_len
    return kv, pos


def _extract_resource(data: bytes, out_dir: str, base: int) -> None:
    """Validate one resource table entry at ``base`` and write its payload."""
    name_bytes = data[base:base + NAME_MAX].split(b"\x00", 1)[0]
    name = name_bytes.decode("utf-8")
    offset, size, access, _ = struct.unpack_from("<QQII", data, base + NAME_MAX)
    if offset > len(data) or size > len(data) - offset:
        raise MslPackError(f"resource {name!r} range out of file bounds")
    if access not in (ACCESS_MMAP, ACCESS_READ):
        raise MslPackError(f"resource {name!r} has invalid access mode {access}")
    payload = data[offset:offset + size]
    target = os.path.normpath(os.path.join(out_dir, name))
    if not target.startswith(os.path.normpath(out_dir) + os.sep) and target != os.path.normpath(out_dir):
        raise MslPackError(f"resource name escapes output dir: {name!r}")
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "wb") as f:
        f.write(payload)


def _extract_resources(data: bytes, out_dir: str, table_offset: int, resource_count: int) -> None:
    """Validate the resource table and write every payload under ``out_dir``."""
    if table_offset + ENTRY_SIZE * resource_count > len(data):
        raise MslPackError("resource table out of range")
    os.makedirs(out_dir, exist_ok=True)
    for i in range(resource_count):
        _extract_resource(data, out_dir, table_offset + ENTRY_SIZE * i)


def unpack_bytes(data: bytes, out_dir: str, emit_kv: Optional[str] = None) -> Dict[str, Any]:
    """Parse an in-memory ``.msl`` buffer and return its model contract.

    The key-value region is still parsed (unknown value types are rejected),
    then every resource is extracted.  The returned dict is the parsed
    ``manifest.json`` resource merged with the KV region — base packages
    carry their LoRA contract (``lora.*`` keys) in KV, so it stays visible.
    LoRA adapter packages carry no graph manifest — their contract is the
    KV region (``package.kind`` ``"lora"``) and it is returned instead.
    """
    if len(data) < HEADER_SIZE or data[:4] != MAGIC:
        raise MslPackError("not a .msl file (bad magic)")
    version, kv_count, resource_count, alignment, _ = struct.unpack_from("<IIIII", data, 4)
    if version != VERSION:
        raise MslPackError(f"unsupported .msl version {version} (this packer understands {VERSION})")
    if alignment <= 0:
        raise MslPackError(f"invalid alignment {alignment}")

    kv, table_offset = _parse_kv_region(data, kv_count)
    _extract_resources(data, out_dir, table_offset, resource_count)

    manifest_path = os.path.join(out_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        if kv.get("package.kind") == "lora":
            return kv
        raise MslPackError("package has no manifest.json resource")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.update(kv)
    if emit_kv is not None:
        with open(emit_kv, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


# ─── graph manifest builders ────────────────────────────────────────────────
# The runtime loads the ``manifest.json`` resource through ParseGraphManifest.
# Only fields that parser accepts are emitted; missing required values raise
# MslPackError instead of being invented.

_REQUIRED_DIMS = ("num_layers", "hidden_size", "num_kv_heads", "head_dim")
_EMBEDDING_FORMATS = {"fp16", "w4a16", "s16s4"}
_IMAGE_FIELDS = (
    ("image_size", "height"),
    ("image_width", "width"),
    ("patch_size", "patch_size"),
    ("temporal_patch_size", "temporal_patch_size"),
    ("spatial_merge_size", "spatial_merge_size"),
    ("in_channels", "in_channels"),
)


def _require_positive_int(source: Dict[str, Any], key: str, what: str) -> int:
    """Read a positive integer field, raising MslPackError when it is absent."""
    if key not in source:
        raise MslPackError(f"{what} is missing required field {key!r}")
    value = int(source[key])
    if value <= 0:
        raise MslPackError(f"{what}.{key} must be a positive integer, got {value}")
    return value


def _embedding_options(npu_config: Dict[str, Any]) -> Dict[str, Any]:
    """Graph ``options`` for the embedding format; omitted entirely for fp16."""
    raw = npu_config.get("embedding_format")
    if raw is None:
        quant = npu_config.get("embedding_quant")
        if isinstance(quant, dict):
            quant = quant.get("quant_method") == "q4_0"
        raw = "w4a16" if quant else "fp16"
    # Accept either a plain string or an EmbeddingFormat enum member.
    fmt = str(getattr(raw, "value", raw)).lower()
    if fmt not in _EMBEDDING_FORMATS:
        raise MslPackError(f"unsupported embedding_format {raw!r}")
    if fmt == "fp16":
        return {}
    options: Dict[str, Any] = {"embedding_format": fmt}
    if fmt == "s16s4":
        if "embedding_activation_scale" not in npu_config and "activation_scale" not in npu_config:
            raise MslPackError("s16s4 embedding requires embedding_activation_scale")
        scale = npu_config.get("embedding_activation_scale", npu_config.get("activation_scale"))
        options["embedding_activation_scale"] = float(scale)
    return options


def _common_inputs() -> List[Dict[str, Any]]:
    """Inputs shared by the generation and embedding text graphs."""
    return [
        {"name": "valid_seq_len", "role": "seq_len", "dtype": "int32", "shape": [1]},
        {"name": "lmhead_idx", "role": "lmhead_index", "dtype": "int32", "shape": [1]},
        {"name": "rope_cos", "role": "rope_cos", "dtype": "fp16",
         "table": "assets/rope_cos.bin", "shape": [1, "seq", "head_dim"]},
        {"name": "rope_sin", "role": "rope_sin", "dtype": "fp16",
         "table": "assets/rope_sin.bin", "shape": [1, "seq", "head_dim"]},
    ]


def _token_embeds(table: Optional[str]) -> Dict[str, Any]:
    tensor: Dict[str, Any] = {"name": "inputs_embeds", "role": "token_embeds", "dtype": "fp16",
                              "shape": [1, "seq", "hidden_size"]}
    if table is not None:
        tensor["table"] = table
    return tensor


def _attention_mask() -> Dict[str, Any]:
    return {"name": "attention_mask", "role": "attention_mask", "dtype": "fp16",
            "table": "assets/attention_mask.bin", "shape": [1, 1, "seq", "max_length"]}


def _kv_cache_repeat() -> Dict[str, Any]:
    shape = [1, "num_kv_heads", "max_length", "head_dim"]
    return {
        "repeat": {"var": "layer", "count": "num_layers"},
        "tensors": [
            {"name": "past_key_{layer}", "role": "kv_cache",
             "inplace": True, "dtype": "fp16", "shape": list(shape)},
            {"name": "past_val_{layer}", "role": "kv_cache",
             "inplace": True, "dtype": "fp16", "shape": list(shape)},
        ],
    }


def _text_dims(architecture: Dict[str, Any], npu_config: Dict[str, Any], *, vocab: bool) -> Dict[str, int]:
    """Decoder dims the text graph declares.  ``vocab`` adds ``vocab_size``."""
    dims = {key: _require_positive_int(architecture, key, "architecture") for key in _REQUIRED_DIMS}
    if vocab:
        dims["vocab_size"] = _require_positive_int(architecture, "vocab_size", "architecture")
    dims["max_length"] = _require_positive_int(npu_config, "max_length", "npu_config")
    return dims


def _text_graph(file_name: str, weights: Optional[str], dims: Dict[str, int],
                gears: Dict[str, Any], inputs: List[Dict[str, Any]],
                output: Dict[str, Any], options: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the ``text`` NNRT graph manifest."""
    graph: Dict[str, Any] = {
        "id": "text",
        "kind": "llm",
        "backend": "nnrt",
        "backend_options": {"extreme_performance": True},
        "file": file_name,
        "dims": dims,
        "gears": gears,
        "inputs": inputs,
        "outputs": [output],
    }
    if options:
        graph["options"] = options
    if weights is not None:
        graph["weights"] = weights
    return graph


def _mrope_section(architecture: Dict[str, Any]) -> Optional[List[int]]:
    """The 3-element mrope section, or None when the architecture has none."""
    section = architecture.get("mrope_section")
    if not isinstance(section, (list, tuple)) or len(section) != 3:
        return None
    values = [int(v) for v in section]
    if any(v <= 0 for v in values):
        raise MslPackError(f"mrope_section must be three positive integers, got {values}")
    return values


def _embedding_weight_inputs(embedding_format: str, vocab: int, hidden: int) -> List[Dict[str, Any]]:
    """Build the tied embedding inputs in graph order."""
    weight = {"name": "embedding_weight", "role": "embedding_weight", "dtype": "fp16",
              "table": "assets/embedding_quant.bin", "shape": ["vocab_size * hidden_size"]}
    if embedding_format == "w4a16":
        # Each group stores 32 four-bit weights and one FP16 scale in a single byte tensor.
        if hidden % 32:
            raise MslPackError("w4a16 embedding requires hidden_size divisible by 32")
        weight["dtype"] = "uint8"
        weight["shape"] = [vocab * (hidden // 32) * 18]
    elif embedding_format == "s16s4":
        if vocab % 128 or hidden % 128:
            raise MslPackError("s16s4 embedding requires vocab_size and hidden_size divisible by 128")
        weight["dtype"] = "int8"
        weight["shape"] = [vocab, hidden // 2]
        # The same table stores a separate two-byte scale per group of 128 weights.
        scale = {"name": "embedding_scale", "role": "embedding_scale", "dtype": "int8",
                 "table": weight["table"], "shape": [vocab // 128, hidden // 128, 128, 2]}
        return [weight, scale]
    return [weight]


def _generation_graph(architecture, npu_config, omc_name, weights, lora_kv):
    """The single text graph of a generation package."""
    dims = _text_dims(architecture, npu_config, vocab=True)
    chunk = _require_positive_int(npu_config, "chunk_size", "npu_config")
    options = _embedding_options(npu_config)
    inputs = _common_inputs()
    inputs.append(_token_embeds(None))
    inputs.append(_attention_mask())
    inputs.extend(_embedding_weight_inputs(options.get("embedding_format", "fp16"),
                                           dims["vocab_size"], dims["hidden_size"]))
    # Quantized graphs (s16s4 / w4a16) swap the tied lm_head to their shell
    # operator; its INT32 switch skips the head on non-tail prefill chunks.
    if options.get("embedding_format") in ("s16s4", "w4a16"):
        inputs.append({"name": "skip_lmhead", "role": "skip_lmhead", "dtype": "int32", "shape": [1]})
    if lora_kv and lora_kv.get("lora.present"):
        size = _require_positive_int(lora_kv, "lora.total_bytes", "lora_kv")
        inputs.append({"name": lora_kv["lora.input_name"], "role": "lora", "dtype": "int8", "shape": [size]})
    inputs.append(_kv_cache_repeat())
    output = {"name": "logits", "role": "logits"}
    if npu_config.get("backend_sampling"):
        # The fused MsSample op picks the token on-device: the graph takes the
        # sampler knobs as inputs (order mirrors SAMPLE_KNOB_INPUTS in
        # onnx_postprocess.py) and exports the picked id instead of logits.
        for name, role in (("do_sample", "int32"), ("temperature", "fp16"), ("top_k", "int32"),
                           ("top_p", "fp16"), ("repetition_penalty", "fp16"), ("presence_penalty", "fp16"),
                           ("frequency_penalty", "fp16")):
            inputs.append({"name": f"sample_{name}", "role": f"sample_{name}", "dtype": role, "shape": [1]})
        inputs.append({"name": "sample_generated_tokens", "role": "sample_generated_tokens", "dtype": "int32",
                       "shape": ["max_length"]})
        inputs.append({"name": "sample_valid_len", "role": "sample_valid_len", "dtype": "int32", "shape": [1]})
        inputs.append({"name": "sample_bias_tokens", "role": "sample_bias_tokens", "dtype": "int32",
                       "shape": [SAMPLE_BIAS_MAX]})
        inputs.append({"name": "sample_bias_values", "role": "sample_bias_values", "dtype": "fp16",
                       "shape": [SAMPLE_BIAS_MAX]})
        inputs.append({"name": "sample_bias_len", "role": "sample_bias_len", "dtype": "int32", "shape": [1]})
        inputs.append({"name": "sample_random", "role": "sample_random", "dtype": "fp16", "shape": [1]})
        output = {"name": "token_id", "role": "token"}
    return _text_graph(f"npu_offline/{omc_name}", weights, dims,
                       {"prefill": {"seq": chunk}, "decode": {"seq": 1}},
                       inputs, output, options)


def _generation_pipeline() -> Dict[str, Any]:
    return {
        "id": "generation",
        "request": {},
        "stages": [
            {"id": "prefill", "graph": "text", "gear": "prefill", "iterate": "per_chunk"},
            {"id": "decode", "graph": "text", "gear": "decode", "iterate": "per_step"},
        ],
    }


def _image_spec(vision: Dict[str, Any]) -> Dict[str, int]:
    """The ``image`` object of the vision graph's request input."""
    if "image_size" not in vision:
        raise MslPackError("vision config is missing required field 'image_size'")
    image: Dict[str, int] = {}
    for src, dst in _IMAGE_FIELDS:
        if src in vision:
            image[dst] = _require_positive_int(vision, src, "vision")
    return image


def _image_tokens(vision: Dict[str, Any]) -> Dict[str, int]:
    tokens = {}
    for key in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        if key not in vision:
            raise MslPackError(f"vision config is missing required token id {key!r}")
        tokens[key.removesuffix("_token_id")] = int(vision[key])
    return tokens


def _embedding_graphs(architecture, npu_config, omc_name, weights, vision_omc, vision_weights):
    """Text plus vision graphs of an embedding package."""
    vision = architecture.get("vision")
    if not isinstance(vision, dict):
        raise MslPackError("embedding package requires architecture['vision']")
    num_deepstack = int(architecture.get("num_deepstack", 0))
    dims = _text_dims(architecture, npu_config, vocab=False)
    if num_deepstack > 0:
        dims["num_deepstack"] = num_deepstack
    chunk = _require_positive_int(npu_config, "chunk_size", "npu_config")

    options = {"rope_type": "mrope"}
    options.update(_embedding_options(npu_config))
    section = _mrope_section(architecture)
    if section is not None:
        options["mrope_section"] = section

    inputs = _common_inputs()
    inputs.append(_token_embeds("assets/embedding_quant.bin"))
    inputs.append(_attention_mask())
    if num_deepstack > 0:
        inputs.append({
            "repeat": {"var": "k", "count": "num_deepstack"},
            "tensors": [{"name": "deepstack_embeds_{k}", "role": "zero_fill",
                         "dtype": "fp16", "shape": [1, "seq", "hidden_size"]}],
        })
    inputs.append(_kv_cache_repeat())
    text = _text_graph(f"npu_offline/{omc_name}", weights, dims, {"prefill": {"seq": chunk}},
                       inputs, {"name": "embedding", "role": "embedding"}, options)

    vision_graph: Dict[str, Any] = {
        "id": "vision",
        "kind": "vision",
        "backend": "nnrt",
        "backend_options": {"extract_sibling_weights": True},
        "file": vision_omc,
        "inputs": [{"name": "pixel_values", "role": "pixels", "dtype": "fp16",
                    "image": _image_spec(vision)}],
        "outputs": [{"name": "image_embeds", "role": "feature"}],
    }
    if vision_weights is not None:
        vision_graph["weights"] = vision_weights
    if num_deepstack > 0:
        vision_graph["dims"] = {"num_deepstack": num_deepstack}
        vision_graph["outputs"].append({
            "repeat": {"var": "k", "count": "num_deepstack"},
            "tensors": [{"name": "deepstack_embeds_{k}", "role": "feature"}],
        })
    return [text, vision_graph]


def _embedding_pipeline(architecture: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the embedding pipeline (vision→prefill stages with bindings)."""
    vision = architecture["vision"]
    instruction = architecture.get("embedding_instruction")
    if not instruction:
        raise MslPackError("embedding package requires architecture['embedding_instruction']")
    num_deepstack = int(architecture.get("num_deepstack", 0))
    bindings: List[Dict[str, Any]] = [{
        "id": "vision_to_inputs_embeds",
        "from": {"stage": "vision", "output": "image_embeds"},
        "to": {"stage": "prefill", "input": "inputs_embeds"},
        "mode": "scatter_rows",
    }]
    if num_deepstack > 0:
        bindings.append({
            "id": "vision_to_deepstack",
            "from": {"stage": "vision", "output": "deepstack_embeds_{k}"},
            "to": {"stage": "prefill", "input": "deepstack_embeds_{k}"},
            "mode": "scatter_rows",
            "expand": {"var": "k", "count": "num_deepstack"},
        })
    return {
        "id": "embedding",
        "request": {"instruction": str(instruction), "image_tokens": _image_tokens(vision)},
        "stages": [
            {"id": "vision", "graph": "vision", "iterate": "per_image", "when": "has_images"},
            {"id": "prefill", "graph": "text", "gear": "prefill", "iterate": "per_chunk"},
        ],
        "bindings": bindings,
    }


def _generation_policy_section(generation_policy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The top-level ``generation`` object, or None when both id lists are empty."""
    policy = generation_policy or {}
    stop_ids = [int(v) for v in policy.get("stop_token_ids") or []]
    suppress_ids = [int(v) for v in policy.get("suppress_token_ids") or []]
    if not stop_ids and not suppress_ids:
        return None
    return {"stop_token_ids": stop_ids, "suppress_token_ids": suppress_ids}


logger = logging.getLogger(__name__)


# ─── CLI (pack_info.cfg) ────────────────────────────────────────────────────

def parse_config(config_text: str, base_dir: str) -> Tuple[str, List[Tuple[str, str, int]]]:
    """Parse the pack_info.cfg DSL.

    Lines: ``OUTPUT_PATH:<path>`` and ``ENTRY:<relpath> <access>``.  The
    resources must include ``manifest.json`` (access 1): unpack reads the
    model contract from that resource.
    """
    output_path: Optional[str] = None
    resources: List[Tuple[str, str, int]] = []
    for raw_line in config_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("OUTPUT_PATH:"):
            output_path = line[len("OUTPUT_PATH:"):]
        elif line.startswith("ENTRY:"):
            rest = line[len("ENTRY:"):].split()
            if len(rest) != 2:
                raise MslPackError(f"ENTRY expects '<name> <access>': {line!r}")
            name, access = rest[0], int(rest[1])
            resources.append((name, _join(base_dir, name), access))
        else:
            raise MslPackError(f"unrecognized config line: {line!r}")
    if output_path is None:
        raise MslPackError("OUTPUT_PATH is required")
    return output_path, resources


def _join(base_dir: str, name: str) -> str:
    if os.path.isabs(name) or not base_dir:
        return name
    return os.path.join(base_dir, name)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point: pack (-d) or unpack (-g) a single-file .msl container."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        prog="msl_pack",
        description="Pack/unpack single-file .msl model containers.")
    parser.add_argument("-d", metavar="CONFIG", help="pack according to pack_info.cfg")
    parser.add_argument("-g", metavar="PACK_FILE", help="unpack into the current directory")
    parser.add_argument("--out-dir", default=".", help="unpack destination (default: current dir)")
    args = parser.parse_args(argv)

    if args.d and args.g:
        parser.error("choose exactly one of -d / -g")
    if args.d:
        base_dir = _dirname(args.d)
        with open(args.d, encoding="utf-8") as f:
            output_path, resources = parse_config(f.read(), base_dir)
        packed_path = pack(output_path, {}, resources)
        logger.info("packed %s (%d resources)", packed_path, len(resources))
        return 0
    if args.g:
        manifest = unpack(args.g, args.out_dir)
        logger.info("unpacked %s into %s (model %s)", args.g, args.out_dir,
                    manifest.get("model", {}).get("name", "?"))
        return 0
    parser.error("need -d or -g")
    return 1  # unreachable (parser.error exits)


def _dirname(path: str) -> str:
    return os.path.dirname(path)


# ─── export artifacts -> graph manifest ─────────────────────────────────────

def build_manifest(package_name, architecture, npu_config, generation_policy, omc_name, *,
                   task=None, weights_name=None, vision_omc_name=None, vision_weights_name=None, lora_kv=None):
    """Build the graph manifest the runtime loads from the ``manifest.json`` resource.

    ``task`` ``"embedding"`` together with ``vision_omc_name`` produces the
    dual-graph embedding package; anything else produces the single text
    graph generation package.  Required architecture and vision fields that
    are absent raise :class:`MslPackError` rather than being filled in.
    """
    architecture = dict(architecture or {})
    task = task or "generation"
    if task not in ("generation", "embedding"):
        raise MslPackError(f"unsupported model task {task!r}")
    if task == "embedding" and vision_omc_name is None:
        raise MslPackError("embedding package requires a vision graph (vision_omc_name)")
    if task == "generation" and vision_omc_name is not None:
        raise MslPackError("a vision graph requires task 'embedding'")
    model: Dict[str, Any] = {
        "name": architecture.get("name") or package_name,
        "version": "1.0.0",
        "task": task,
        "tokenizer": "vocab/vocab.bin",
    }
    manifest: Dict[str, Any] = {"format_version": FORMAT_VERSION, "model": model}
    if task == "embedding":
        manifest["graphs"] = _embedding_graphs(
            architecture, npu_config, omc_name, weights_name, vision_omc_name, vision_weights_name)
        manifest["pipelines"] = [_embedding_pipeline(architecture)]
    else:
        manifest["graphs"] = [_generation_graph(architecture, npu_config, omc_name, weights_name, lora_kv)]
        manifest["pipelines"] = [_generation_pipeline()]
    generation = _generation_policy_section(generation_policy)
    if generation is not None:
        manifest["generation"] = generation
    return manifest


def _write_manifest_resource(manifest: Dict[str, Any], resources: List[Tuple[str, str, int]]) -> str:
    """Write ``manifest`` to a temp file and append it as the ``manifest.json`` resource.

    Returns the temp path; the caller removes it once packing is done.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    resources.append(("manifest.json", handle.name, ACCESS_READ))
    return handle.name


def _validate_lora_meta(req) -> None:
    """Fail fast unless the LoRA contract and its embedded layout agree.

    ``lora.present`` in the KV region is the only switch that makes a base
    package LoRA-aware (the runtime's ``ReadLoraKv``).  A LoRA-enabled base
    must embed the exact layout bytes of the first adapter export, because the
    runtime compares them byte-for-byte with every adapter; a plain base must
    not carry them.
    """
    present = bool((req.lora_kv or {}).get("lora.present"))
    if not present:
        if req.lora_meta_path is not None:
            raise MslPackError("lora_meta_path requires lora.present=true in lora_kv")
        return
    if not req.lora_meta_path:
        raise MslPackError("lora.present=true requires lora_meta_path (the shared layout snapshot)")
    if not os.path.isfile(req.lora_meta_path):
        raise MslPackError(f"lora_meta.json not found: {req.lora_meta_path}")
    with open(req.lora_meta_path, "rb") as handle:
        payload = handle.read()
    if not payload:
        raise MslPackError(f"lora_meta.json is empty: {req.lora_meta_path}")
    digest = hashlib.sha256(payload).hexdigest()
    expected = req.lora_kv.get("lora_id")
    if expected and digest != expected:
        raise MslPackError(
            f"lora_meta.json hash {digest} does not match lora_id {expected}; "
            "the layout snapshot changed after the contract was derived"
        )


@dataclass
class SingleFileMslRequest:
    """Named input bundle for :func:`build_single_file_msl` (artifact paths + packaging knobs)."""

    omc_path: str
    vocab_path: str
    embedding_path: str
    rope_cos: str
    rope_sin: str
    attention_mask: str
    architecture: str
    npu_config: Dict[str, Any]
    generation_policy: Dict[str, Any]
    package_name: str
    output_path: str
    external_weight_path: Optional[str] = None
    external_weight_dir: str = "weights"
    #: Dual-graph (multimodal embedding) packages: second mmap'd omc + its
    #: external weight blob.
    vision_omc_path: Optional[str] = None
    vision_external_weight_path: Optional[str] = None
    vision_external_weight_dir: str = "vision_weights"
    task: Optional[str] = None
    #: LoRA contract of a base model, written into the container KV region
    #: (``lora.present`` / ``lora.input_name`` / ``lora.rank`` /
    #: ``lora.total_bytes`` / ``lora_id``).  ``None`` keeps the KV empty.
    lora_kv: Optional[Dict[str, Any]] = None
    #: Byte-exact snapshot of the layout produced by the first adapter export
    #: (``--output-lora-meta``).  Required when ``lora_kv`` says
    #: ``lora.present=true``: the runtime reads it back from the package and
    #: compares it with every adapter's meta.  Must stay ``None`` for a plain
    #: (non-LoRA) base export.
    lora_meta_path: Optional[str] = None


def build_single_file_msl(req):
    """Pack the export artifacts described by ``req`` into a single-file ``.msl``.

    The .omc graph and the quantized embedding are mmap'd (access 0);
    tokenizer, rope, mask and the ``manifest.json`` resource are read
    (access 1).  Split weight blobs are stored under their weight directory
    and referenced by the graph's ``weights`` field.  The model contract is
    the graph manifest packed as the ``manifest.json`` resource; the
    container's key-value region carries ``req.lora_kv`` when the export is
    LoRA-enabled (the runtime reads the LoRA contract from the KV region,
    not from the manifest), and ``req.lora_meta_path`` is embedded as the
    ``lora_meta.json`` resource so the runtime can match adapters against the
    byte-exact shared layout.
    """
    _validate_lora_meta(req)
    omc_name = os.path.basename(req.omc_path)
    weights_name = None
    if req.external_weight_path:
        validate_resource_name(req.external_weight_dir)
        weights_name = f"{req.external_weight_dir}/SubGraph_0.weight"
    vision_omc_name = None
    if req.vision_omc_path is not None:
        vision_omc_name = f"npu_offline/{os.path.basename(req.vision_omc_path)}"
    vision_weights_name = None
    if req.vision_external_weight_path:
        validate_resource_name(req.vision_external_weight_dir)
        vision_weights_name = f"{req.vision_external_weight_dir}/SubGraph_0.weight"

    manifest = build_manifest(
        req.package_name, req.architecture, req.npu_config, req.generation_policy, omc_name,
        task=req.task, weights_name=weights_name, vision_omc_name=vision_omc_name,
        vision_weights_name=vision_weights_name, lora_kv=req.lora_kv)

    resources = [
        (f"npu_offline/{omc_name}", req.omc_path, ACCESS_MMAP),
        ("vocab/vocab.bin", req.vocab_path, ACCESS_READ),
        ("assets/embedding_quant.bin", req.embedding_path, ACCESS_MMAP),
        ("assets/rope_cos.bin", req.rope_cos, ACCESS_READ),
        ("assets/rope_sin.bin", req.rope_sin, ACCESS_READ),
        ("assets/attention_mask.bin", req.attention_mask, ACCESS_READ),
    ]
    if req.external_weight_path:
        resources.append((weights_name, req.external_weight_path, ACCESS_MMAP))
    if req.vision_omc_path is not None:
        resources.append((vision_omc_name, req.vision_omc_path, ACCESS_MMAP))
    if req.vision_external_weight_path:
        resources.append((vision_weights_name, req.vision_external_weight_path, ACCESS_MMAP))
    if req.lora_meta_path is not None:
        # The runtime reads this resource back at Build (engine.cc) and matches
        # it byte-for-byte with every adapter's meta; keep it read-only.
        resources.append(("lora_meta.json", req.lora_meta_path, ACCESS_READ))
    manifest_tmp = _write_manifest_resource(manifest, resources)
    try:
        logger.info("packing %d resources -> %s", len(resources), req.output_path)
        return pack(req.output_path, req.lora_kv or {}, resources)
    finally:
        os.unlink(manifest_tmp)


if __name__ == "__main__":
    sys.exit(main())
