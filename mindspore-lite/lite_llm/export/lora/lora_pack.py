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
"""Pack a LoRA adapter GGUF into a layout file and a LoRA ``.msl``.

A weights are Q8_0, unpacked and transposed to INT8 ``[K, rank]`` plus FP16
scale ``[K/32, rank]``. B weights are F16, transposed to ``[rank, N]``.
Training scale ``s`` (``alpha/r``, or ``alpha/sqrt(r)`` when rsLoRA is set)
is folded into the B weights. Each tensor starts at a 32-byte aligned
offset. Tensors are stored in ASCII name order. Missing, duplicate, or
mismatched tensors are rejected; missing modules are not filled in.
"""

import json
import logging
import math
import os
import tempfile
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lora.lora_layout import (
    ALIGNMENT,
    GROUP_SIZE,
    LORA_FORMAT_NAME,
    LORA_LAYOUT_FORMAT_VERSION,
    LORA_META_RESOURCE,
    LORA_WEIGHTS_RESOURCE,
    MODEL_FORMAT_VERSION_LORA,
    Q8_0_BLOCK_BYTES,
    Q8_0_GROUP,
    canonical_meta,
    first_meta_difference,
    jcs_dumps,
    lora_id_from_meta_bytes,
    load_lora_meta_bytes,
    meta_tensor_name,
    parse_gguf_tensor_name,
    tensor_byte_size,
    validate_ab_shapes,
    validate_meta,
)

logger = logging.getLogger(__name__)

_ALPHA_FIELD_NAMES = (
    "adapter.lora.alpha",
    "lora.alpha",
    "adapter.lora_alpha",
    "general.lora_alpha",
)
_RSLORA_FIELD_NAMES = (
    "adapter.lora.use_rslora",
    "lora.use_rslora",
    "adapter.use_rslora",
    "general.use_rslora",
)


def extract_q8_0_weight_and_scale(raw_uint8: np.ndarray, logical_shape: Sequence[int],
                                  byte_order: str = "I") -> Tuple[np.ndarray, np.ndarray]:
    """Unpack Q8_0 blocks using GGUFReader's host-relative byte order."""
    rows, cols = int(logical_shape[0]), int(logical_shape[1])
    if cols % Q8_0_GROUP != 0:
        raise ValueError(f"Q8_0 logical columns {cols} must be divisible by {Q8_0_GROUP}")
    blocks = cols // Q8_0_GROUP
    data = np.asarray(raw_uint8, dtype=np.uint8).reshape(rows, blocks, Q8_0_BLOCK_BYTES)
    scales = data[:, :, :2].view(np.dtype(np.float16).newbyteorder(byte_order)).reshape(rows, blocks)
    qweight = data[:, :, 2:].view(np.int8).reshape(rows, cols)
    return qweight.T.copy(), scales.T.astype(np.float16, order="C", copy=True)


def _gguf_logical_shape(tensor) -> Tuple[int, ...]:
    """Convert a GGUF tensor's reversed shape to the numpy logical shape."""
    return tuple(reversed(tensor.shape.tolist()))


def _field_contents(field):
    """Return the raw contents list from a GGUF metadata field, if present."""
    if field is None:
        return None
    contents = getattr(field, "contents", None)
    if callable(contents):
        return contents()
    return contents


def _read_gguf_scalar(reader, names: Sequence[str]):
    """Return the first matching GGUF scalar, or None."""
    for name in names:
        field = reader.get_field(name)
        value = _field_contents(field)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            value = value[0]
        return value
    return None


def read_lora_scaling(reader) -> Tuple[float, bool]:
    """Read LoRA alpha and rsLoRA flag from adapter GGUF metadata."""
    alpha = _read_gguf_scalar(reader, _ALPHA_FIELD_NAMES)
    if alpha is None:
        raise ValueError(
            "LoRA GGUF is missing lora alpha; expected one of: " + ", ".join(_ALPHA_FIELD_NAMES)
        )
    use_rslora = _read_gguf_scalar(reader, _RSLORA_FIELD_NAMES)
    return float(alpha), bool(use_rslora)


def lora_scale_factor(alpha: float, rank: int, use_rslora: bool = False) -> float:
    """Return the training scale folded into exported B weights."""
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    if use_rslora:
        return float(alpha) / math.sqrt(rank)
    return float(alpha) / float(rank)


def fold_lora_scale(tensors: "OrderedDict[str, np.ndarray]", scale: float) -> "OrderedDict[str, np.ndarray]":
    """Fold training scale into each B weight tensor."""
    scaled: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for name, array in tensors.items():
        if name.endswith("lora_b/weight"):
            with np.errstate(over="ignore", invalid="ignore"):
                folded = np.asarray(array, dtype=np.float64) * scale
            if not np.all(np.isfinite(folded)) or np.any(np.abs(folded) > np.finfo(np.float16).max):
                raise ValueError(f"scaled LoRA B tensor {name} contains non-finite or float16 out-of-range values")
            scaled[name] = np.ascontiguousarray(folded, dtype=np.float16)
        else:
            scaled[name] = array
    return scaled


def _lora_entries_for_tensor(tensor, reader, seen):
    """Convert one GGUF tensor into zero or more packed LoRA entries."""
    from gguf.constants import GGMLQuantizationType

    parsed = parse_gguf_tensor_name(tensor.name)
    if parsed is None:
        if tensor.name.endswith((".lora_a", ".lora_b")):
            raise ValueError(f"unsupported LoRA tensor name {tensor.name!r}")
        logger.info("skipping non-LoRA GGUF tensor %s", tensor.name)
        return []
    if tensor.name in seen:
        raise ValueError(f"duplicate GGUF tensor {tensor.name}")
    seen.add(tensor.name)
    layer, model_proj, lora_part = parsed
    logical_shape = _gguf_logical_shape(tensor)
    if lora_part == "lora_a":
        if tensor.tensor_type != GGMLQuantizationType.Q8_0:
            raise ValueError(f"{tensor.name} must be Q8_0, got {tensor.tensor_type}")
        qweight, scale = extract_q8_0_weight_and_scale(tensor.data, logical_shape, reader.byte_order)
        return [
            (meta_tensor_name(layer, model_proj, "lora_a/weight"),
             layer, model_proj, "lora_a/weight", qweight),
            (meta_tensor_name(layer, model_proj, "lora_a/scale"),
             layer, model_proj, "lora_a/scale", scale),
        ]
    if lora_part == "lora_b":
        if tensor.tensor_type != GGMLQuantizationType.F16:
            raise ValueError(f"{tensor.name} must be F16, got {tensor.tensor_type}")
        data = np.asarray(tensor.data, dtype=np.float16).T.copy()
        return [(meta_tensor_name(layer, model_proj, "lora_b/weight"),
                 layer, model_proj, "lora_b/weight", data)]
    raise ValueError(f"unsupported LoRA part in {tensor.name}")


def collect_lora_tensors_from_gguf(gguf_path: str, fold_scale: bool = True) -> "OrderedDict[str, np.ndarray]":
    """Read LoRA A/B tensors from a GGUF adapter and return an ordered map."""
    from utils.gguf_mapping import open_gguf_reader

    reader = open_gguf_reader(gguf_path)
    entries: List[Tuple[str, int, str, str, np.ndarray]] = []
    seen = set()
    for tensor in reader.tensors:
        entries.extend(_lora_entries_for_tensor(tensor, reader, seen))

    if not entries:
        raise ValueError(
            f"no LoRA tensors found in {gguf_path}; expected "
            "blk.<n>.<proj>.weight.lora_a (Q8_0) and .lora_b (F16)"
        )
    _validate_collected_modules(entries)
    ordered: "OrderedDict[str, np.ndarray]" = OrderedDict()
    # ASCII name order is the layout contract; collection order is not kept.
    for name, _, _, _, array in sorted(entries, key=lambda item: item[0].encode("ascii")):
        if name in ordered:
            raise ValueError(f"duplicate packed tensor {name}")
        ordered[name] = np.ascontiguousarray(array)
    if fold_scale:
        alpha, use_rslora = read_lora_scaling(reader)
        rank = _infer_rank_from_tensors(ordered)
        scale = lora_scale_factor(alpha, rank, use_rslora)
        logger.info("folding LoRA scale %s (alpha=%s, rank=%s, use_rslora=%s)",
                    scale, alpha, rank, use_rslora)
        ordered = fold_lora_scale(ordered, scale)
    return ordered


def _validate_collected_modules(entries: Sequence[Tuple[str, int, str, str, np.ndarray]]) -> None:
    """Require each projection to provide A weight, A scale, and B weight."""
    grouped: Dict[Tuple[int, str], Dict[str, np.ndarray]] = {}
    for _, layer, model_proj, suffix, array in entries:
        grouped.setdefault((layer, model_proj), {})[suffix] = array
    required = ("lora_a/weight", "lora_a/scale", "lora_b/weight")
    for (layer, model_proj), parts in grouped.items():
        missing = [name for name in required if name not in parts]
        if missing:
            raise ValueError(f"incomplete LoRA module layers.{layer}/{model_proj}, missing {missing}")
        validate_ab_shapes(parts["lora_a/weight"].shape, parts["lora_a/scale"].shape,
                           parts["lora_b/weight"].shape, GROUP_SIZE)


def _numpy_dtype_name(array: np.ndarray) -> str:
    """Map a numpy dtype to the package dtype name."""
    if array.dtype == np.int8:
        return "int8"
    if array.dtype == np.float16:
        return "float16"
    raise ValueError(f"unsupported LoRA numpy dtype {array.dtype}")


def _infer_rank_from_tensors(tensors: Dict[str, np.ndarray]) -> int:
    for name, array in tensors.items():
        shape = [int(dim) for dim in array.shape]
        if name.endswith("lora_b/weight"):
            return int(shape[0])
        if name.endswith("lora_a/weight"):
            return int(shape[-1])
    raise ValueError("cannot infer LoRA rank from packed tensors")


def _infer_rank(entries: Sequence[Dict]) -> int:
    for entry in entries:
        name = entry["name"]
        shape = entry["shape"]
        if name.endswith("lora_b/weight") or name.endswith(".lora_b"):
            return int(shape[0])
        if name.endswith("lora_a/weight") or name.endswith(".lora_a"):
            return int(shape[-1])
    raise ValueError("cannot infer LoRA rank from packed tensors")


def pack_tensor_map(tensors: Dict[str, np.ndarray]) -> Tuple[bytes, Dict, bytes]:
    """Independently derive a 32-byte-aligned bin and JCS layout from a tensor map."""
    ordered = OrderedDict(sorted(
        ((name, np.ascontiguousarray(array)) for name, array in tensors.items()),
        key=lambda item: item[0].encode("ascii"),
    ))
    chunks: List[bytes] = []
    entries = []
    offset = 0
    for name, array in ordered.items():
        dtype_name = _numpy_dtype_name(array)
        shape = [int(dim) for dim in array.shape]
        size = tensor_byte_size(shape, dtype_name)
        padding = align_padding(offset)
        if padding:
            chunks.append(b"\x00" * padding)
            offset += padding
        raw = array.tobytes()
        if len(raw) != size:
            raise ValueError(f"tensor {name} byte size {len(raw)} != {size}")
        chunks.append(raw)
        entries.append({
            "name": name,
            "shape": shape,
            "dtype": dtype_name,
            "offset": offset,
            "size": size,
        })
        offset += size
    blob = b"".join(chunks)
    if len(blob) != offset:
        raise ValueError(f"packed LoRA bin size {len(blob)} != {offset}")
    meta = {
        "format_name": LORA_FORMAT_NAME,
        "format_version": LORA_LAYOUT_FORMAT_VERSION,
        "rank": _infer_rank(entries),
        "num_tensors": len(entries),
        "total_bytes": offset,
        "tensors": entries,
    }
    meta = canonical_meta(validate_meta(meta))
    return blob, meta, jcs_dumps(meta)


def _same_file(path: str, other: str) -> bool:
    """Whether two paths resolve to the same file."""
    if os.path.realpath(path).casefold() == os.path.realpath(other).casefold():
        return True
    return os.path.exists(path) and os.path.exists(other) and os.path.samefile(path, other)


def _validate_distinct_paths(paths: Sequence[str]) -> None:
    """Reject paths referring to the same output or input file."""
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if _same_file(path, other):
                raise ValueError(f"paths refer to the same file: {other} and {path}")


def pack_tensors(tensors: Dict[str, np.ndarray], output_dir: str) -> Dict:
    """Write ``lora_weights.bin`` and ``lora_meta.json`` from a tensor map."""
    blob, meta, meta_bytes = pack_tensor_map(tensors)
    return _write_packed(output_dir, blob, meta, meta_bytes)


def _write_packed(output_dir: str, blob: bytes, meta: Dict, meta_bytes: bytes) -> Dict:
    """Write one packed tensor map to ``lora_weights.bin`` and ``lora_meta.json``."""
    bin_path = os.path.join(output_dir, LORA_WEIGHTS_RESOURCE)
    meta_path = os.path.join(output_dir, LORA_META_RESOURCE)
    _validate_distinct_paths((bin_path, meta_path))
    os.makedirs(output_dir, exist_ok=True)
    _write_bytes_atomic(bin_path, blob)
    _write_bytes_atomic(meta_path, meta_bytes)
    logger.info("packed %d LoRA tensors (%d bytes) into %s", len(meta["tensors"]), meta["total_bytes"], output_dir)
    return meta


def _write_bytes_atomic(path: str, payload: bytes) -> None:
    """Write ``payload`` to ``path`` without leaving a truncated file on failure."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".lora_", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def compare_layout_to_ref(meta_bytes: bytes, ref_path: str) -> None:
    """Compare an independently derived layout with a reference file.

    Raises ValueError on the first difference. Neither caller output should be
    written when this fails.
    """
    ref_bytes = load_lora_meta_bytes(ref_path)[1]
    if meta_bytes == ref_bytes:
        return
    actual = validate_meta(canonical_meta(json.loads(meta_bytes.decode("utf-8"))))
    expected = validate_meta(canonical_meta(json.loads(ref_bytes.decode("utf-8"))))
    detail = first_meta_difference(expected, actual)
    if detail is None:
        detail = (
            f"layout bytes differ (expected {len(ref_bytes)} bytes, "
            f"actual {len(meta_bytes)} bytes)"
        )
    raise ValueError(f"--input-lora-meta mismatch at {detail}")


def pack_tensors_with_meta(tensors: Dict[str, np.ndarray], meta_path: str, output_dir: str) -> Dict:
    """Derive a new layout and accept it only when it matches ``meta_path`` exactly."""
    _validate_distinct_paths((meta_path, os.path.join(output_dir, LORA_WEIGHTS_RESOURCE)))
    _validate_distinct_paths((meta_path, os.path.join(output_dir, LORA_META_RESOURCE)))
    blob, meta, meta_bytes = pack_tensor_map(tensors)
    compare_layout_to_ref(meta_bytes, meta_path)
    return _write_packed(output_dir, blob, meta, meta_bytes)


def pack_gguf(gguf_path: str, output_dir: str, ref_meta_path: Optional[str] = None) -> Dict:
    """Pack a LoRA GGUF and optionally require a byte-identical reference layout."""
    bin_path = os.path.join(output_dir, LORA_WEIGHTS_RESOURCE)
    meta_path = os.path.join(output_dir, LORA_META_RESOURCE)
    _validate_distinct_paths((gguf_path, bin_path, meta_path))
    if ref_meta_path:
        _validate_distinct_paths((ref_meta_path, bin_path, meta_path))
    tensors = collect_lora_tensors_from_gguf(gguf_path)
    blob, meta, meta_bytes = pack_tensor_map(tensors)
    if ref_meta_path:
        compare_layout_to_ref(meta_bytes, ref_meta_path)
    os.makedirs(output_dir, exist_ok=True)
    _write_bytes_atomic(bin_path, blob)
    _write_bytes_atomic(meta_path, meta_bytes)
    return meta


def align_padding(offset: int, alignment: int = ALIGNMENT) -> int:
    """Return the padding required to reach the next alignment boundary."""
    remainder = offset % alignment
    return 0 if remainder == 0 else alignment - remainder


def _publish_lora_pair(tmp_msl: str, output_msl: str, tmp_meta: str, output_meta: str) -> None:
    """Publish both files, restoring the package if layout publication fails."""
    directory = os.path.dirname(os.path.abspath(output_msl))
    backup_fd, backup_msl = tempfile.mkstemp(prefix=".lora_backup_", dir=directory)
    os.close(backup_fd)
    retain_backup = False
    try:
        os.unlink(backup_msl)
        try:
            os.link(output_msl, backup_msl, follow_symlinks=False)
        except FileNotFoundError:
            backup_msl = None
        os.replace(tmp_msl, output_msl)
        try:
            os.replace(tmp_meta, output_meta)
        except BaseException as publish_error:
            try:
                if backup_msl:
                    os.replace(backup_msl, output_msl)
                    backup_msl = None
                else:
                    os.unlink(output_msl)
            except OSError as restore_error:
                retain_backup = True
                raise RuntimeError(
                    f"failed to publish layout and restore {output_msl}; "
                    f"original package backup: {backup_msl or 'none'}; "
                    f"restore error: {restore_error}"
                ) from publish_error
            raise
    finally:
        if backup_msl and not retain_backup and os.path.lexists(backup_msl):
            os.unlink(backup_msl)


def _write_lora_meta_temp(output_meta: str, meta_bytes: bytes) -> str:
    """Write layout bytes to a temporary file beside the final metadata path."""
    meta_dir = os.path.dirname(os.path.abspath(output_meta))
    os.makedirs(meta_dir, exist_ok=True)
    meta_fd, tmp_meta = tempfile.mkstemp(prefix=".lora_meta_", dir=meta_dir)
    owned_fd = meta_fd
    try:
        with os.fdopen(meta_fd, "wb") as handle:
            owned_fd = -1
            handle.write(meta_bytes)
    except Exception:
        if owned_fd >= 0:
            try:
                os.close(owned_fd)
            except OSError:
                pass
        try:
            os.remove(tmp_meta)
        except FileNotFoundError:
            pass
        raise
    return tmp_meta


def export_lora_package(gguf_path: str, output_msl: str, output_meta: Optional[str] = None,
                        ref_meta_path: Optional[str] = None) -> Dict:
    """Pack a LoRA GGUF into a LoRA ``.msl`` and optional shared layout file.

    If ``ref_meta_path`` is set, the independently derived layout is compared
    with the reference file before either output is written. When publishing two
    outputs, a failed second replacement restores the first. If restoration
    fails, the error identifies the retained backup. Two file replacements are
    not a transaction: concurrent readers can observe a mixed pair, and crashes
    or concurrent writers can prevent restoration. Callers must serialize writers.
    """
    from utils.msl_pack import pack_lora_adapter_msl

    if not os.path.isfile(gguf_path):
        raise ValueError(f"--lora file not found: {gguf_path}")
    _validate_distinct_paths((gguf_path, output_msl, output_meta) if output_meta else (gguf_path, output_msl))
    if ref_meta_path:
        _validate_distinct_paths((ref_meta_path, output_msl, output_meta) if output_meta
                                 else (ref_meta_path, output_msl))
    tensors = collect_lora_tensors_from_gguf(gguf_path)
    blob, meta, meta_bytes = pack_tensor_map(tensors)
    if ref_meta_path:
        if not os.path.isfile(ref_meta_path):
            raise ValueError(f"--input-lora-meta file not found: {ref_meta_path}")
        compare_layout_to_ref(meta_bytes, ref_meta_path)
    directory = os.path.dirname(os.path.abspath(output_msl))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_msl = tempfile.mkstemp(prefix=".lora_msl_", dir=directory)
    os.close(fd)
    tmp_meta = None
    try:
        pack_lora_adapter_msl(
            output_path=tmp_msl,
            meta_bytes=meta_bytes,
            weights=blob,
            lora_id=lora_id_from_meta_bytes(meta_bytes),
            model_format_version=MODEL_FORMAT_VERSION_LORA,
        )
        if output_meta:
            tmp_meta = _write_lora_meta_temp(output_meta, meta_bytes)
        if tmp_meta:
            _publish_lora_pair(tmp_msl, output_msl, tmp_meta, output_meta)
        else:
            os.replace(tmp_msl, output_msl)
    finally:
        for path in (tmp_msl, tmp_meta):
            if path and os.path.exists(path):
                os.remove(path)
    logger.info(
        "packed LoRA adapter %s (%d bytes, lora_id=%s)",
        output_msl, len(blob), lora_id_from_meta_bytes(meta_bytes),
    )
    return meta
