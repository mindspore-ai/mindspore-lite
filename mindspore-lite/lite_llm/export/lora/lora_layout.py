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
"""Shared LoRA layout contract used by packing and graph rewrite.

The shared layout file is ``lora_meta.json``. It records tensor name, shape,
dtype, offset, size, and ``total_bytes``. Offsets are 32-byte aligned.
End-to-end rank is 16. The file is RFC 8785 JCS, UTF-8, no BOM, and no
trailing newline. MsLoraA grouping uses the operator attribute ``group_size``
and is omitted from the shared meta and MSL package metadata.
"""

import hashlib
import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

ALIGNMENT = 32
GROUP_SIZE = 32
END_TO_END_RANK = 16
LORA_FORMAT_NAME = "mslite_lora"
LORA_LAYOUT_FORMAT_VERSION = "0.1"
# Backward-compatible alias used by older callers in this tree.
LORA_PACKAGE_FORMAT_VERSION = LORA_LAYOUT_FORMAT_VERSION
Q8_0_GROUP = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte FP16 scale + 32 INT8 values
LORA_WEIGHTS_INPUT = "lora_weights"
# Backward-compatible alias until remaining call sites are renamed.
PACKED_LORA_INPUT = LORA_WEIGHTS_INPUT
LORA_META_RESOURCE = "lora_meta.json"
LORA_WEIGHTS_RESOURCE = "lora_weights.bin"
PACKAGE_KIND_BASE = "base_model"
PACKAGE_KIND_LORA = "lora"
# Container ``model.format_version`` for adapter packages.  The runtime's LoRA
# loader pins this to the v1 baseline ("1.0") like every other package.
MODEL_FORMAT_VERSION_LORA = "1.0"

META_TOP_LEVEL_FIELDS = (
    "format_name",
    "format_version",
    "rank",
    "num_tensors",
    "total_bytes",
    "tensors",
)
TENSOR_FIELDS = ("name", "shape", "dtype", "offset", "size")

GGUF_PROJ_TO_MODEL = {
    "attn_q": "self_attn/q_proj",
    "attn_k": "self_attn/k_proj",
    "attn_v": "self_attn/v_proj",
    "attn_output": "self_attn/o_proj",
    "ffn_up": "mlp/up_proj",
    "ffn_gate": "mlp/gate_proj",
    "ffn_down": "mlp/down_proj",
}

PROJ_ORDER = {
    "self_attn/q_proj": 0,
    "self_attn/k_proj": 1,
    "self_attn/v_proj": 2,
    "self_attn/o_proj": 3,
    "mlp/up_proj": 4,
    "mlp/gate_proj": 5,
    "mlp/down_proj": 6,
}

SUFFIX_ORDER = {
    "lora_a/weight": 0,
    "lora_a/scale": 1,
    "lora_b/weight": 2,
}

GGUF_NAME_RE = re.compile(r"^blk\.(\d+)\.(\w+)\.weight\.(lora_a|lora_b)$")
TARGET_PROJ_RE = re.compile(
    r"(.*/(?:self_attn/(?:q_proj|k_proj|v_proj|o_proj)|mlp/(?:up_proj|gate_proj|down_proj)))/MatMul"
)

DTYPE_BYTES = {
    "int8": 1,
    "float16": 2,
}


def parse_gguf_tensor_name(name: str) -> Optional[Tuple[int, str, str]]:
    """Parse ``blk.<n>.<proj>.weight.lora_a/b``. Return (layer, model_proj, part)."""
    match = GGUF_NAME_RE.match(name)
    if match is None:
        return None
    gguf_proj = match.group(2)
    if gguf_proj not in GGUF_PROJ_TO_MODEL:
        raise ValueError(f"unsupported GGUF projection {gguf_proj!r} in tensor {name!r}")
    return int(match.group(1)), GGUF_PROJ_TO_MODEL[gguf_proj], match.group(3)


def meta_tensor_name(layer: int, model_proj: str, suffix: str) -> str:
    """Build the package tensor name for one A/B payload."""
    return f"/model/layers.{layer}/{model_proj}/{suffix}"


def parse_proj_prefix(node_name: str) -> Optional[str]:
    """Return the projection prefix if ``node_name`` is a target MatMul."""
    match = TARGET_PROJ_RE.match(node_name)
    return None if match is None else match.group(1)


def align_up(offset: int, alignment: int = ALIGNMENT) -> int:
    """Return the next multiple of ``alignment`` at or after ``offset``."""
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    remainder = offset % alignment
    return offset if remainder == 0 else offset + (alignment - remainder)


def dtype_width(dtype_name: str) -> int:
    """Return the element size in bytes for a packed dtype name."""
    if dtype_name not in DTYPE_BYTES:
        raise ValueError(f"unsupported LoRA dtype {dtype_name!r}")
    return DTYPE_BYTES[dtype_name]


def tensor_byte_size(shape: Sequence[int], dtype_name: str) -> int:
    """Compute packed byte size from shape and dtype."""
    if not shape:
        raise ValueError("LoRA tensor shape must not be empty")
    numel = 1
    for dim in shape:
        if dim <= 0:
            raise ValueError(f"LoRA tensor shape must be positive, got {list(shape)}")
        numel *= dim
    return numel * dtype_width(dtype_name)


def _jcs_escape(text: str) -> str:
    """Escape a string per RFC 8785 / RFC 8259."""
    chunks = ['"']
    for char in text:
        code = ord(char)
        if char == '"':
            chunks.append('\\"')
        elif char == '\\':
            chunks.append('\\\\')
        elif char == '\b':
            chunks.append('\\b')
        elif char == '\f':
            chunks.append('\\f')
        elif char == '\n':
            chunks.append('\\n')
        elif char == '\r':
            chunks.append('\\r')
        elif char == '\t':
            chunks.append('\\t')
        elif code < 0x20:
            chunks.append(f'\\u{code:04x}')
        else:
            chunks.append(char)
    chunks.append('"')
    return ''.join(chunks)


def _jcs_dump(value: Union[dict, list, str, int]) -> str:
    """Serialize a JSON value with RFC 8785 JCS rules for this meta schema."""
    if isinstance(value, dict):
        items = []
        # RFC 8785 sorts keys by UTF-16 code units; ASCII names match UTF-8 order.
        for key in sorted(value.keys(), key=lambda item: item.encode('utf-16-be')):
            if not isinstance(key, str):
                raise TypeError(f"JCS object keys must be strings, got {type(key)!r}")
            items.append(_jcs_escape(key) + ':' + _jcs_dump(value[key]))
        return '{' + ','.join(items) + '}'
    if isinstance(value, list):
        return '[' + ','.join(_jcs_dump(item) for item in value) + ']'
    if isinstance(value, str):
        return _jcs_escape(value)
    if isinstance(value, bool) or value is None:
        raise TypeError("LoRA meta JCS does not use booleans or null")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"LoRA layout numbers must be non-negative, got {value}")
        return str(value)
    raise TypeError(f"unsupported LoRA meta JCS type {type(value)!r}")


def jcs_dumps(value: Union[dict, list]) -> bytes:
    """Return RFC 8785 JCS bytes: UTF-8, no BOM, no trailing newline."""
    return _jcs_dump(value).encode('utf-8')


def lora_id_from_meta_bytes(meta_bytes: bytes) -> str:
    """Return lowercase hex SHA-256 of the exact shared meta file bytes."""
    return hashlib.sha256(meta_bytes).hexdigest()


def write_lora_meta(path: str, meta: Dict) -> bytes:
    """Validate, canonicalize, and write ``lora_meta.json``. Return the exact bytes."""
    validated = validate_meta(meta)
    payload = jcs_dumps(canonical_meta(validated))
    with open(path, 'wb') as handle:
        handle.write(payload)
    return payload


def canonical_meta(meta: Dict) -> Dict:
    """Return a layout object with sorted tensors and only the allowed fields."""
    tensors = [canonical_tensor_entry(entry) for entry in meta['tensors']]
    tensors.sort(key=lambda entry: entry['name'].encode('ascii'))
    return {
        'format_name': LORA_FORMAT_NAME,
        'format_version': LORA_LAYOUT_FORMAT_VERSION,
        'rank': int(meta['rank']),
        'num_tensors': len(tensors),
        'total_bytes': int(meta['total_bytes']),
        'tensors': tensors,
    }


def canonical_tensor_entry(entry: Dict) -> Dict:
    """Return one tensor record with a stable field set."""
    return {
        'name': str(entry['name']),
        'shape': [int(dim) for dim in entry['shape']],
        'dtype': str(entry['dtype']),
        'offset': int(entry['offset']),
        'size': int(entry['size']),
    }


def load_lora_meta_bytes(meta_path: str) -> Tuple[Dict, bytes]:
    """Load a shared layout file, validate it, and return (meta, exact bytes)."""
    with open(meta_path, 'rb') as handle:
        payload = handle.read()
    if payload.startswith(b'\xef\xbb\xbf'):
        raise ValueError('LoRA meta must not include a UTF-8 BOM')
    try:
        meta = json.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'LoRA meta is not valid UTF-8 JSON: {exc}') from exc
    validate_meta(meta)
    if payload != jcs_dumps(canonical_meta(meta)):
        raise ValueError('LoRA meta must use canonical JCS bytes and sorted tensors')
    return meta, payload


def load_lora_meta(meta_path: str) -> Dict:
    """Load and validate a canonical shared ``lora_meta.json``."""
    return load_lora_meta_bytes(meta_path)[0]


def first_meta_difference(expected: Dict, actual: Dict) -> Optional[str]:
    """Describe the first structural difference between two layout objects."""
    for field in ('format_name', 'format_version', 'rank'):
        if expected.get(field) != actual.get(field):
            return f"field {field}: expected {expected.get(field)!r}, actual {actual.get(field)!r}"
    expected_tensors = expected.get('tensors') or []
    actual_tensors = actual.get('tensors') or []
    if len(expected_tensors) != len(actual_tensors):
        return (
            f"field num_tensors/tensors: expected {len(expected_tensors)} entries, "
            f"actual {len(actual_tensors)}"
        )
    for index, (want, got) in enumerate(zip(expected_tensors, actual_tensors)):
        name = got.get('name') or want.get('name') or f'tensors[{index}]'
        for field in TENSOR_FIELDS:
            if want.get(field) != got.get(field):
                return (
                    f"tensor {name} field {field}: expected {want.get(field)!r}, "
                    f"actual {got.get(field)!r}"
                )
    for field in ('num_tensors', 'total_bytes'):
        if expected.get(field) != actual.get(field):
            return f"field {field}: expected {expected.get(field)!r}, actual {actual.get(field)!r}"
    return None


def validate_meta(meta: Dict) -> Dict:
    """Validate a LoRA layout document and return it."""
    if not isinstance(meta, dict):
        raise ValueError('LoRA meta must be a JSON object')
    unknown = [key for key in meta if key not in META_TOP_LEVEL_FIELDS]
    if unknown:
        raise ValueError(f'LoRA meta has unknown fields: {unknown}')
    missing = [key for key in META_TOP_LEVEL_FIELDS if key not in meta]
    if missing:
        raise ValueError(f'LoRA meta is missing required fields: {missing}')
    total_bytes = int(meta['total_bytes'])
    tensors = meta['tensors']
    if total_bytes <= 0:
        raise ValueError(f'LoRA total_bytes must be positive, got {total_bytes}')
    if not isinstance(tensors, list) or not tensors:
        raise ValueError('LoRA meta tensors must be a non-empty list')
    if int(meta['num_tensors']) != len(tensors):
        raise ValueError(
            f"LoRA meta num_tensors {meta['num_tensors']} does not match "
            f"{len(tensors)} tensor entries"
        )

    names: List[str] = []
    intervals: List[Tuple[str, int, int]] = []
    for entry in tensors:
        _validate_meta_entry(entry, total_bytes, names, intervals)
    _reject_duplicates(names)
    _reject_overlaps(intervals)
    _validate_identity(meta)
    return meta


def _validate_identity(meta: Dict) -> None:
    """Require the shared layout protocol identity."""
    if meta.get('format_name') != LORA_FORMAT_NAME:
        raise ValueError('LoRA meta format_name must be mslite_lora')
    if meta.get('format_version') != LORA_LAYOUT_FORMAT_VERSION:
        raise ValueError('LoRA meta format_version must be 0.1')
    if int(meta['rank']) != END_TO_END_RANK:
        raise ValueError('LoRA meta rank must be 16')
    if 'group_size' in meta:
        raise ValueError('shared lora_meta.json must omit group_size')


def _validate_meta_entry(entry: Dict, total_bytes: int, names: List[str],
                         intervals: List[Tuple[str, int, int]]) -> None:
    """Validate one tensor record and collect its occupied range."""
    if not isinstance(entry, dict):
        raise ValueError('LoRA tensor entry must be a JSON object')
    unknown = [key for key in entry if key not in TENSOR_FIELDS]
    if unknown:
        raise ValueError(f'LoRA tensor entry has unknown fields: {unknown}')
    if any(key not in entry for key in TENSOR_FIELDS):
        raise ValueError(f'LoRA tensor entry is missing required fields {TENSOR_FIELDS}')
    name = entry['name']
    if not name or not isinstance(name, str):
        raise ValueError('LoRA tensor name must be a non-empty string')
    names.append(name)
    shape = [int(dim) for dim in entry['shape']]
    dtype_name = str(entry['dtype'])
    offset = int(entry['offset'])
    size = int(entry['size'])
    for suffix, required_dtype in (('/lora_a/weight', 'int8'), ('/lora_a/scale', 'float16'),
                                   ('/lora_b/weight', 'float16')):
        if name.endswith(suffix) and dtype_name != required_dtype:
            raise ValueError(f'LoRA tensor {name} must have dtype {required_dtype}, got {dtype_name}')
    if offset < 0 or size <= 0:
        raise ValueError(f'LoRA tensor {name} has invalid offset/size {offset}/{size}')
    if offset % ALIGNMENT != 0:
        raise ValueError(f'LoRA tensor {name} offset {offset} is not {ALIGNMENT}-byte aligned')
    if offset > total_bytes or size > total_bytes - offset:
        raise ValueError(
            f'LoRA tensor {name} range [{offset}, {offset + size}) exceeds total_bytes {total_bytes}'
        )
    expected = tensor_byte_size(shape, dtype_name)
    if size != expected:
        raise ValueError(
            f'LoRA tensor {name} size {size} does not match shape {shape} dtype {dtype_name}'
        )
    intervals.append((name, offset, offset + size))


def _reject_duplicates(names: Iterable[str]) -> None:
    """Reject duplicate tensor names."""
    seen = set()
    for name in names:
        if name in seen:
            raise ValueError(f'duplicate LoRA tensor {name}')
        seen.add(name)


def _reject_overlaps(intervals: List[Tuple[str, int, int]]) -> None:
    """Reject overlapping packed ranges."""
    ordered = sorted(intervals, key=lambda item: (item[1], item[2], item[0]))
    for index in range(1, len(ordered)):
        prev_name, _, prev_end = ordered[index - 1]
        name, start, _ = ordered[index]
        if start < prev_end:
            raise ValueError(f'LoRA tensors {prev_name} and {name} have overlapping ranges')


def tensor_map(meta: Dict) -> Dict[str, Dict]:
    """Index meta tensors by name."""
    return {entry['name']: entry for entry in meta['tensors']}


def validate_ab_shapes(weight_shape: Sequence[int], scale_shape: Sequence[int],
                       b_shape: Sequence[int], group_size: int = GROUP_SIZE) -> None:
    """Check A/B shapes against the official MsLoraA/MsLoraB contract."""
    if len(weight_shape) != 2 or len(scale_shape) != 2 or len(b_shape) != 2:
        raise ValueError('LoRA A/B tensors must be rank-2')
    in_features, rank = int(weight_shape[0]), int(weight_shape[1])
    if rank != END_TO_END_RANK:
        raise ValueError(f'end-to-end LoRA rank must be {END_TO_END_RANK}, got {rank}')
    if in_features % 128 != 0 or in_features % group_size != 0:
        raise ValueError(
            f'LoRA A input features {in_features} must be divisible by 128 and group_size {group_size}'
        )
    if list(scale_shape) != [in_features // group_size, rank]:
        raise ValueError(
            f'LoRA A scale shape {list(scale_shape)} does not match {[in_features // group_size, rank]}'
        )
    if int(b_shape[0]) != rank:
        raise ValueError(f'LoRA B rank {b_shape[0]} must equal {rank}')
    out_features = int(b_shape[1])
    if out_features % 128 != 0:
        raise ValueError(f'LoRA B output features {out_features} must be divisible by 128')
