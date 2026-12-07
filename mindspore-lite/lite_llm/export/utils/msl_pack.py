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
"""msl_pack — pack/unpack single-file ``.msl`` (MindSpore Lite model) format v1.

Single-file, self-contained model container: header + KV metadata +
resource table + data region.  There is no external ``manifest.json``:
metadata travels inside the file as key-value entries.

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

KV value types (v1 closed set; unknown types are rejected on unpack):
    bool / uint32 / uint64 / float32 / string / string[]

Extensibility: adding a *key* does not bump the version (readers skip
unknown keys); adding a *value type* or changing the layout requires a
new ``version`` (readers reject unknown versions).

Also maps the export artifacts onto the v1 KV schema (see
``build_manifest`` / ``manifest_to_kv``): the .omc graph is mmap'd at
runtime (access 0); tokenizer/rope/mask assets are read (access 1); the
quantized embedding is mmap'd too.
"""

import argparse
import json
import logging
import os
import struct
import tempfile
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

MAGIC = b".MSL"
VERSION = 1
LORA_CONTAINER_VERSION = 2
FORMAT_VERSION = "1.0"
LORA_FORMAT_VERSION = "1.1"
HEADER_SIZE = 24
ENTRY_SIZE = 88
NAME_MAX = 64
DEFAULT_ALIGNMENT = 4096
U32_SIZE = 4

# ─── KV value types (v1 closed set) ────────────────────────────────────────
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
    """Encode a Python value into its v1 wire format."""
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
    """Decode a v1 wire-format value back into a Python object."""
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
    """Map a Python value to its v1 KV type (used by the convenience API)."""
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


# ─── resource name validation (v1: full relative path incl. subdirs) ───────

def validate_resource_name(name: str) -> None:
    """Entry names are full relative paths (e.g. ``npu_offline/x.omc``).

    The old C++ mspacker stored only basenames while the runtime looked up
    full paths — a format inconsistency fixed in v1: both sides use the
    full relative path.  Reject path traversal (``..``), backslashes and
    control characters.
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
    """Encode the KV metadata dict into its v1 wire region.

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


def _requires_lora_version(kv: Dict[str, Any]) -> bool:
    """Identify LoRA packages using the manifest's explicit-presence precedence."""
    if "lora.present" in kv and not isinstance(kv["lora.present"], bool):
        raise MslPackError("lora.present must be a boolean")
    if kv.get("package.kind") == "lora":
        return True
    if "lora.present" in kv:
        return kv["lora.present"]
    return bool(kv.get("lora.total_bytes") or kv.get("lora.input_name"))


def pack(output_path: str, kv: Dict[str, Any], resources: Iterable[Tuple[str, str, int]],
         alignment: int = DEFAULT_ALIGNMENT, version: int = VERSION) -> str:
    """Write a ``.msl`` file.

    Non-LoRA packages keep container version 1. LoRA base packages use
    container version 2. The payload layout is otherwise unchanged.

    Args:
        output_path: destination file path.
        kv: metadata key -> Python value (type inferred per entry).
        resources: iterable of ``(name, file_path, access)`` triples.
        alignment: payload offset alignment (must be > 0).
        version: container version written into the file header.
    """
    if alignment <= 0:
        raise MslPackError(f"alignment must be > 0, got {alignment}")
    if version not in (VERSION, LORA_CONTAINER_VERSION):
        raise MslPackError(f"unsupported .msl version {version}")
    if _requires_lora_version(kv):
        if version != LORA_CONTAINER_VERSION or kv.get("model.format_version") != LORA_FORMAT_VERSION:
            raise MslPackError("LoRA packages require container version 2 and model format version 1.1")
    entries = list(resources)
    _validate_entries(entries)

    # Encode the KV region.
    kv_count, kv_region = _encode_kv_region(kv)

    # Layout: header | KV region | resource table | data region.
    table_offset = HEADER_SIZE + len(kv_region)
    data_offset = table_offset + ENTRY_SIZE * len(entries)

    header = struct.pack("<4sIIIII", MAGIC, version, kv_count, len(entries), alignment, 0)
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


# ─── unpack ────────────────────────────────────────────────────────────────

def unpack(msl_path: str, out_dir: str, emit_kv: Optional[str] = None) -> Dict[str, Any]:
    """Parse a v1 ``.msl`` file, write every resource under ``out_dir``.

    Returns the KV metadata dict.  Unknown KV keys are skipped (forward
    compatibility); unknown types and versions are rejected.  ``emit_kv``,
    if given, additionally writes the metadata as JSON to that path.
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
    """Parse an in-memory v1 ``.msl`` buffer, extracting its resources."""
    if len(data) < HEADER_SIZE or data[:4] != MAGIC:
        raise MslPackError("not a .msl file (bad magic)")
    version, kv_count, resource_count, alignment, _ = struct.unpack_from("<IIIII", data, 4)
    if version not in (VERSION, LORA_CONTAINER_VERSION):
        raise MslPackError(
            f"unsupported .msl version {version} (this packer understands "
            f"{VERSION} and {LORA_CONTAINER_VERSION})")
    if alignment <= 0:
        raise MslPackError(f"invalid alignment {alignment}")

    kv, table_offset = _parse_kv_region(data, kv_count)
    _extract_resources(data, out_dir, table_offset, resource_count)

    if emit_kv is not None:
        with open(emit_kv, "w", encoding="utf-8") as f:
            json.dump(kv, f, indent=2, sort_keys=True)
    return kv


# ─── manifest (export metadata dict) -> KV ────────────────────────────────
# v1 KV key list; the C++ runtime mirrors this in msl_format.h.  Adding a
# key here does NOT bump the version (readers skip unknown keys).  Only
# keys with runtime consumers are listed (verified against nnrt_backend/
# llm.cpp): architecture params, NPU config, resource assets and the eos
# token id (NNRTBackend reads stop_token_ids.front() as eos_id).

ARCH_U32_KEYS = {
    "num_layers": "arch.num_layers",
    "hidden_size": "arch.hidden_size",
    "intermediate_size": "arch.intermediate_size",
    "num_heads": "arch.num_heads",
    "num_kv_heads": "arch.num_kv_heads",
    "head_dim": "arch.head_dim",
    "vocab_size": "arch.vocab_size",
    "max_position_embeddings": "arch.max_position_embeddings",
    "tie_word_embeddings": "arch.tie_word_embeddings",
    "num_deepstack": "arch.num_deepstack",
}
ARCH_F32_KEYS = {
    "rope_theta": "arch.rope_theta",
    "norm_eps": "arch.norm_eps",
}
ARCH_STRING_KEYS = {
    # Default system instruction for embedding inputs.
    "embedding_instruction": "arch.embedding_instruction",
}
# Nested ``architecture["vision"]`` block (multimodal embedding packages):
# grid geometry for the runtime position table + the special token ids the
# MSLLMEmbed prompt expansion detects.
ARCH_VISION_U32_KEYS = {
    "image_size": "arch.vision.image_size",
    "image_width": "arch.vision.image_width",
    "patch_size": "arch.vision.patch_size",
    "temporal_patch_size": "arch.vision.temporal_patch_size",
    "spatial_merge_size": "arch.vision.spatial_merge_size",
    "in_channels": "arch.vision.in_channels",
    "image_token_id": "arch.vision.image_token_id",
    "vision_start_token_id": "arch.vision.vision_start_token_id",
    "vision_end_token_id": "arch.vision.vision_end_token_id",
}
ASSET_KEYS = {
    "tokenizer": "asset.tokenizer",
    "embedding": "asset.embedding",
    "embedding_fp16": "asset.embedding_fp16",
    "rope_sin": "asset.rope_sin",
    "rope_cos": "asset.rope_cos",
    "attention_mask": "asset.attention_mask",
}
NPU_U32_KEYS = {
    "max_length": "npu.max_length",
    "chunk_size": "npu.chunk_size",
    "scale_gp_size": "npu.scale_gp_size",
}
NPU_BOOL_KEYS = {
    "embedding_quant": "npu.embedding_quant",
    "skip_lmhead": "npu.skip_lmhead",
    "backend_sampling": "npu.backend_sampling",
}
NPU_STRING_KEYS = {
    "q4_0_weight_layout": "npu.q4_0_weight_layout",
    "embedding_format": "npu.embedding_format",
    "om_weight_dir": "npu.om_weight_dir",
}
LORA_BOOL_KEYS = {
    "present": "lora.present",
}
LORA_U32_KEYS = {
    "rank": "lora.rank",
}
LORA_U64_KEYS = {
    "total_bytes": "lora.total_bytes",
}
LORA_STRING_KEYS = {
    "input_name": "lora.input_name",
}


def _add_litert_kv(litert: Dict[str, Any], kv: Dict[str, Any]) -> None:
    """Append graph paths, sequence lengths, and decode variants in wire order."""
    if isinstance(litert.get("prefill"), str):
        kv["litert.prefill.path"] = litert["prefill"]
    if isinstance(litert.get("vision"), str):
        kv["litert.vision.path"] = litert["vision"]
    if isinstance(litert.get("vision_weight"), str):
        kv["litert.vision.weight.path"] = litert["vision_weight"]
    if "prefill_seq_len" in litert:
        kv["litert.prefill.seq_len"] = int(litert["prefill_seq_len"])
    decode = litert.get("decode")
    if isinstance(decode, str):
        kv["litert.decode.path"] = decode
    elif isinstance(decode, dict):
        for src, dst in (("path", "litert.decode.path"),
                         ("dynamic_past_len", "litert.decode.dynamic_past_len"),
                         ("past_len", "litert.decode.past_len"),
                         ("max_past_len", "litert.decode.max_past_len")):
            if src in decode:
                kv[dst] = decode[src]
    variants = litert.get("decode_variants")
    if variants is not None:
        kv["litert.decode_variants"] = json.dumps(variants, separators=(",", ":"))


def _add_npu_kv(npu: Dict[str, Any], kv: Dict[str, Any]) -> None:
    """Append recognized NPU fields with their existing schema conversions."""
    for src, dst in NPU_U32_KEYS.items():
        if src in npu:
            kv[dst] = int(npu[src])
    for src, dst in NPU_BOOL_KEYS.items():
        if src in npu:
            kv[dst] = bool(npu[src])
    for src, dst in NPU_STRING_KEYS.items():
        if src in npu:
            kv[dst] = str(npu[src])


def _add_lora_kv(lora: Dict[str, Any], kv: Dict[str, Any]) -> None:
    """Append the optional LoRA layout contract when a packed input is present."""
    if not lora:
        return
    for src, dst in LORA_BOOL_KEYS.items():
        if src in lora:
            kv[dst] = lora[src]
    for src, dst in LORA_U32_KEYS.items():
        if src in lora:
            kv[dst] = int(lora[src])
    for src, dst in LORA_U64_KEYS.items():
        if src in lora:
            kv[dst] = int(lora[src])
    for src, dst in LORA_STRING_KEYS.items():
        if src in lora:
            kv[dst] = str(lora[src])


def _add_architecture_kv(arch, kv):
    """Add decoder and vision architecture metadata to the runtime manifest."""
    if "name" in arch:
        kv["arch.name"] = arch["name"]
    for src, dst in ARCH_U32_KEYS.items():
        if src in arch:
            kv[dst] = int(arch[src])
    for src, dst in ARCH_F32_KEYS.items():
        if src in arch:
            kv[dst] = float(arch[src])
    for src, dst in ARCH_STRING_KEYS.items():
        if arch.get(src):
            kv[dst] = str(arch[src])
    vision = arch.get("vision") or {}
    for src, dst in ARCH_VISION_U32_KEYS.items():
        if src in vision:
            kv[dst] = int(vision[src])
    mrope_section = arch.get("mrope_section")
    if isinstance(mrope_section, (list, tuple)) and len(mrope_section) == 3:
        kv["arch.mrope_section"] = ",".join(str(int(v)) for v in mrope_section)


def manifest_to_kv(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Map an export manifest dict (the ``build_manifest`` shape) to v1 KV.

    Redundant sections with no runtime consumer are intentionally dropped:
    ``generation_policy`` (the tokenizer reads stop/suppress token strings
    from the embedded vocab.bin policy segment) and ``graph_io`` (the
    runtime contract check derives I/O from num_layers + NNRT descs).
    The one generation value the runtime does consume — the eos token id
    (NNRTBackend eos_id) — is kept as ``gen.eos_token_id``.
    """
    kv: Dict[str, Any] = {}
    if "model_name" in manifest:
        kv["model.name"] = manifest["model_name"]
    if "task" in manifest:
        kv["model.task"] = manifest["task"]
    if "version" in manifest:
        kv["model.version"] = manifest["version"]
    if "format_version" in manifest:
        kv["model.format_version"] = manifest["format_version"]
    pipeline = manifest.get("pipeline_config") or {}
    if "precision" in pipeline:
        kv["model.dtype"] = pipeline["precision"]

    _add_architecture_kv(manifest.get("architecture") or {}, kv)

    litert = manifest.get("litert") or {}
    _add_litert_kv(litert, kv)

    for src, dst in ASSET_KEYS.items():
        if src in (manifest.get("assets") or {}):
            kv[dst] = manifest["assets"][src]
    npu = manifest.get("npu") or {}
    _add_npu_kv(npu, kv)
    if manifest.get("package_kind"):
        kv["package.kind"] = str(manifest["package_kind"])
    if manifest.get("lora_id"):
        kv["lora_id"] = str(manifest["lora_id"])
    _add_lora_kv(manifest.get("lora") or {}, kv)
    generation = manifest.get("generation") or {}
    stop_ids = generation.get("stop_token_ids") or []
    if stop_ids:
        kv["gen.eos_token_id"] = int(stop_ids[0])
    return kv


logger = logging.getLogger(__name__)


# ─── CLI (pack_info.cfg DSL compatible with mspacker_tool) ─────────────────

def parse_config(config_text: str, base_dir: str) -> Tuple[str, Dict[str, Any], List[Tuple[str, str, int]]]:
    """Parse the pack_info.cfg DSL.

    Lines: ``OUTPUT_PATH:<path>``, ``ENTRY:<relpath> <access>``,
    ``KV:<key> <type> <value>`` (type in
    bool/uint32/uint64/float32/string/string[], string[] as JSON array),
    ``KVJSON:<manifest.json>`` (auto-mapped via :func:`manifest_to_kv`).
    """
    output_path: Optional[str] = None
    kv: Dict[str, Any] = {}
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
        elif line.startswith("KVJSON:"):
            manifest_path = _join(base_dir, line[len("KVJSON:"):])
            with open(manifest_path, encoding="utf-8") as f:
                kv.update(manifest_to_kv(json.load(f)))
        elif line.startswith("KV:"):
            rest = line[len("KV:"):].split(maxsplit=2)
            if len(rest) != 3:
                raise MslPackError(f"KV expects '<key> <type> <value>': {line!r}")
            key, type_name, raw_value = rest
            kv[key] = _parse_kv_scalar(type_name, raw_value)
        else:
            raise MslPackError(f"unrecognized config line: {line!r}")
    if output_path is None:
        raise MslPackError("OUTPUT_PATH is required")
    return output_path, kv, resources


def _join(base_dir: str, name: str) -> str:
    if os.path.isabs(name) or not base_dir:
        return name
    return os.path.join(base_dir, name)


def _parse_kv_scalar(type_name: str, raw: str) -> Any:
    """Parse a scalar config value for a given v1 KV type name."""
    if type_name == "bool":
        return raw.lower() in ("1", "true", "yes")
    if type_name == "uint32":
        return int(raw)
    if type_name == "uint64":
        return int(raw)
    if type_name == "float32":
        return float(raw)
    if type_name == "string":
        return raw
    if type_name == "string[]":
        return json.loads(raw)
    raise MslPackError(f"unknown KV type {type_name!r}")


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point: pack (-d) or unpack (-g) a single-file .msl container."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        prog="msl_pack",
        description="Pack/unpack single-file .msl (v1) model containers.")
    parser.add_argument("-d", metavar="CONFIG", help="pack according to pack_info.cfg")
    parser.add_argument("-g", metavar="PACK_FILE", help="unpack into the current directory")
    parser.add_argument("--out-dir", default=".", help="unpack destination (default: current dir)")
    args = parser.parse_args(argv)

    if args.d and args.g:
        parser.error("choose exactly one of -d / -g")
    if args.d:
        base_dir = _dirname(args.d)
        with open(args.d, encoding="utf-8") as f:
            output_path, kv, resources = parse_config(f.read(), base_dir)
        version = LORA_CONTAINER_VERSION if _requires_lora_version(kv) else VERSION
        packed_path = pack(output_path, kv, resources, version=version)
        logger.info("packed %s (%d resources, %d KV entries)", packed_path, len(resources), len(kv))
        return 0
    if args.g:
        kv = unpack(args.g, args.out_dir)
        logger.info("unpacked %s into %s (%d KV entries)", args.g, args.out_dir, len(kv))
        return 0
    parser.error("need -d or -g")
    return 1  # unreachable (parser.error exits)


def _dirname(path: str) -> str:
    return os.path.dirname(path)


# ─── export artifact -> v1 KV schema ───────────────────────────────────────

def build_manifest(package_name, architecture, npu_config, generation_policy, omc_name):
    """Build the export manifest dict consumed by ``manifest_to_kv``."""
    manifest = {
        "format_version": FORMAT_VERSION,
        "model_name": package_name,
        "version": "1.0.0",
        "pipeline_config": {"model_type": "llm", "precision": "fp16"},
        "architecture": dict(architecture),
        "litert": {
            "precision": "fp16",
            "prefill": f"npu_offline/{omc_name}",
        },
        "assets": {
            "tokenizer": "vocab/vocab.bin",
            "embedding": "assets/embedding_quant.bin",
            "rope_cos": "assets/rope_cos.bin",
            "rope_sin": "assets/rope_sin.bin",
            "attention_mask": "assets/attention_mask.bin",
        },
        "npu": {
            "max_length": int(npu_config["max_length"]),
            "chunk_size": int(npu_config["chunk_size"]),
            "embedding_quant": bool(npu_config["embedding_quant"]),
            "embedding_format": npu_config.get(
                "embedding_format", "W4A16" if npu_config["embedding_quant"] else "FP16"),
            "scale_gp_size": int(npu_config.get("scale_gp_size", 32)),
        },
    }
    if generation_policy:
        manifest["generation"] = dict(generation_policy)
    if npu_config.get("q4_0_weight_layout"):
        manifest["npu"]["q4_0_weight_layout"] = npu_config["q4_0_weight_layout"]
    if npu_config.get("skip_lmhead"):
        manifest["npu"]["skip_lmhead"] = True
    if npu_config.get("om_weight_dir"):
        manifest["npu"]["om_weight_dir"] = npu_config["om_weight_dir"]
    if npu_config.get("backend_sampling"):
        # Off exports omit the key entirely; readers default to off.
        manifest["npu"]["backend_sampling"] = True
    return manifest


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
    lora: Optional[Dict[str, Any]] = None
    package_kind: Optional[str] = None
    lora_id: Optional[str] = None
    lora_meta_path: Optional[str] = None


def build_single_file_msl(req):
    """Pack the export artifacts described by ``req`` into a single-file ``.msl`` (v1).

    The .omc graph is mmap'd at runtime (access 0); tokenizer/rope/mask
    assets are read (access 1); the quantized embedding is mmap'd too.
    ``req.vision_omc_path`` (dual-graph multimodal packages) adds a second
    mmap'd omc under ``npu_offline/`` referenced by the ``litert.vision.path``
    KV; ``req.vision_external_weight_path`` adds the vision graph's weight
    blob under ``req.vision_external_weight_dir`` (referenced by
    ``litert.vision.weight.path``, consumed by the runtime embed pipeline);
    ``req.task`` is stored as ``model.task`` when specified.
    """
    omc_name = os.path.basename(req.omc_path)
    effective_npu_config = dict(req.npu_config)
    effective_npu_config.pop("om_weight_dir", None)
    if req.external_weight_path:
        validate_resource_name(req.external_weight_dir)
        effective_npu_config["om_weight_dir"] = req.external_weight_dir
    manifest = build_manifest(req.package_name, req.architecture, effective_npu_config, req.generation_policy, omc_name)
    if req.task is not None:
        manifest["task"] = req.task
    container_version = VERSION
    if req.lora:
        manifest["lora"] = dict(req.lora)
        manifest["format_version"] = LORA_FORMAT_VERSION
        container_version = LORA_CONTAINER_VERSION
    if req.package_kind:
        manifest["package_kind"] = req.package_kind
    if req.lora_id:
        manifest["lora_id"] = req.lora_id
        container_version = LORA_CONTAINER_VERSION
        manifest["format_version"] = LORA_FORMAT_VERSION

    resources = [
        (f"npu_offline/{omc_name}", req.omc_path, ACCESS_MMAP),
        ("vocab/vocab.bin", req.vocab_path, ACCESS_READ),
        ("assets/embedding_quant.bin", req.embedding_path, ACCESS_MMAP),
        ("assets/rope_cos.bin", req.rope_cos, ACCESS_READ),
        ("assets/rope_sin.bin", req.rope_sin, ACCESS_READ),
        ("assets/attention_mask.bin", req.attention_mask, ACCESS_READ),
    ]
    if req.external_weight_path:
        resources.append(("SubGraph_0.weight", req.external_weight_path, ACCESS_MMAP))
    if req.vision_omc_path is not None:
        vision_name = f"npu_offline/{os.path.basename(req.vision_omc_path)}"
        resources.append((vision_name, req.vision_omc_path, ACCESS_MMAP))
        manifest["litert"]["vision"] = vision_name
    if req.vision_external_weight_path:
        validate_resource_name(req.vision_external_weight_dir)
        vision_weight_name = f"{req.vision_external_weight_dir}/SubGraph_0.weight"
        resources.append((vision_weight_name, req.vision_external_weight_path, ACCESS_MMAP))
        manifest["litert"]["vision_weight"] = vision_weight_name
    if req.lora_meta_path:
        resources.append(("lora_meta.json", req.lora_meta_path, ACCESS_READ))
    kv = manifest_to_kv(manifest)

    logger.info("packing %d resources, %d KV entries -> %s", len(resources), len(kv), req.output_path)
    return pack(req.output_path, kv, resources, version=container_version)


def pack_lora_adapter_msl(output_path, meta_bytes, weights, lora_id, alignment=DEFAULT_ALIGNMENT):
    """Pack a LoRA-only .msl: shared layout plus packed weights, no executable graph."""
    directory = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lora_msl_", dir=directory) as tmp:
        meta_path = os.path.join(tmp, "lora_meta.json")
        bin_path = os.path.join(tmp, "lora_weights.bin")
        with open(meta_path, "wb") as handle:
            handle.write(meta_bytes)
        with open(bin_path, "wb") as handle:
            handle.write(weights)
        manifest = {
            "format_version": LORA_FORMAT_VERSION,
            "package_kind": "lora",
            "lora_id": lora_id,
            "lora": {
                "present": False,
                "total_bytes": len(weights),
            },
        }
        kv = manifest_to_kv(manifest)
        resources = [
            ("lora_meta.json", meta_path, ACCESS_READ),
            ("lora_weights.bin", bin_path, ACCESS_READ),
        ]
        return pack(output_path, kv, resources, alignment=alignment, version=LORA_CONTAINER_VERSION)



if __name__ == "__main__":
    sys.exit(main())
