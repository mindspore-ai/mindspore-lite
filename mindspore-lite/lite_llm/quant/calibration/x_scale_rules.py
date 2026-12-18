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
"""Shared S16S4 activation scale constraints for calibration and replay.

Scale selection uses activation MSE in act_scale; this module validates
stored multipliers, numerical limits and shared-input groups, including
lm_head. It does not load models or collect statistics.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

# Power-of-two candidate grid for offline activation-scale calibration.
# Power-of-two keeps ``x * x_scale`` exact in fp16 before the s16 convert
# (kernel: ``op_kernel/ms_matmul_s16_s4_l31x_impl.cce:18,103-104``).
CANDIDATE_SCALES = tuple(float(2.0 ** power) for power in range(-1, 11))

# Hard lower bound for every activation scale (decoder and lm_head alike).
# Reject both stored multipliers and manifest floors below this limit.
HARD_SCALE_FLOOR = 32.0

# Lower bound applied to the calibration grid: smaller scales inflate the
# XOR-compensation bias (``bias = 128 * sum(w * scale_g) / x_scale``) and risk
# fp16 overflow, so the effective candidate set is {32, 64, 128, 256, 512,
# 1024}. The floor reduces, but cannot eliminate, overflow risk.
DEFAULT_SCALE_FLOOR = HARD_SCALE_FLOOR

#: Group name used for the ``lm_head`` activation; it has no layer index and
#: feeds a single projection, but it is calibrated exactly like a decoder group.
LM_HEAD_GROUP = "lm_head"


def projection_role(projection_key: str) -> str:
    """Classify a weight key as ``lm_head`` or ``decoder``.

    Used by the quantizer, the weight-dir writer and the replay loader.
    """
    key = projection_key.strip()
    if key in (
        "lm_head.weight",
        "head.weight",
        "model.embed_tokens.weight",
    ) or key.endswith("/lm_head.weight"):
        return "lm_head"
    if "lm_head" in key and key.endswith(".weight"):
        return "lm_head"
    return "decoder"


# ---------------------------------------------------------------------------
# weight-dir ``x_scale`` validation
# ---------------------------------------------------------------------------

#: Only schema 2 weight-dirs ("量化权重目录") are written and accepted.
WEIGHT_DIR_SCHEMA_VERSION = 2

# Projections fed by one activation share one scale.
_GROUP_SUFFIXES = (
    ("self_attn.q_proj.weight", "qkv"),
    ("self_attn.k_proj.weight", "qkv"),
    ("self_attn.v_proj.weight", "qkv"),
    ("self_attn.o_proj.weight", "o"),
    ("mlp.gate_proj.weight", "gate_up"),
    ("mlp.up_proj.weight", "gate_up"),
    ("mlp.down_proj.weight", "down"),
)


def _layer_index(key: str) -> Optional[str]:
    """Layer number of a projection key, or ``None`` when it has none."""
    parts = key.split(".")
    if "layers" in parts:
        position = parts.index("layers") + 1
        if position < len(parts) and parts[position].isdigit():
            return parts[position]
    return None


def shared_input_group(projection_key: str) -> Optional[str]:
    """``"<layer>:<kind>"`` for a decoder projection, ``"lm_head"`` for the head.

    ``None`` for anything else. ``lm_head`` is its own shared-input group: it
    reads one activation and is calibrated like any decoder group.
    """
    if projection_role(projection_key) == "lm_head":
        return LM_HEAD_GROUP
    layer = _layer_index(projection_key)
    if layer is None:
        return None
    for suffix, kind in _GROUP_SUFFIXES:
        if projection_key.endswith(suffix):
            return f"{layer}:{kind}"
    return None


def assert_grid_x_scale(x_scale, *, context: str) -> float:
    """Require a finite positive power-of-two fp16 scalar on the grid."""
    arr = np.asarray(x_scale)
    if arr.size != 1:
        raise ValueError(f"{context}: x_scale must be a scalar array, got shape {arr.shape}")
    value = float(arr.reshape(()))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{context}: x_scale must be finite and positive, got {value}")
    if float(np.float16(value)) != value:
        raise ValueError(f"{context}: x_scale {value} is not exactly representable in fp16")
    if value not in CANDIDATE_SCALES:
        raise ValueError(
            f"{context}: x_scale {value} is not a power of two on the S16S4 grid "
            f"{list(CANDIDATE_SCALES)}"
        )
    return value


def assert_finite_records(arrays: Mapping[str, Any], *, context: str) -> None:
    """Reject non-finite ``bias`` / ``w_scale`` (fp16 overflow at small scales)."""
    bias = np.asarray(arrays["bias"])
    if not np.isfinite(bias.astype(np.float32)).all():
        raise ValueError(
            f"{context}: bias contains NaN/Inf — the chosen x_scale overflows the "
            "fp16 XOR-compensation bias; re-calibrate with a higher scale floor"
        )
    records = np.asarray(arrays["w_scale"])
    decoded = records.view(np.float16) if records.dtype == np.int8 else records.astype(np.float32)
    if not np.isfinite(decoded.astype(np.float32)).all():
        raise ValueError(f"{context}: w_scale FP16 scale records contain NaN/Inf")


def _iter_weight_dir_tensors(quant_weights) -> Iterable[Tuple[str, Mapping[str, Any]]]:
    """Prefer public ``items()``; never poke ``_tensors``."""
    items_fn = getattr(quant_weights, "items", None)
    if callable(items_fn):
        return items_fn()
    raise ValueError(
        "quant-weights store must expose items() for x_scale validation "
        "(got no public items API)"
    )


def assert_weight_dir_schema(manifest: Mapping[str, Any], *, root: str = "") -> None:
    """Accept only schema 2 weight-dirs; tell the user how to regenerate."""
    version = manifest.get("schema_version")
    where = f" ({root})" if root else ""
    if version is None:
        raise ValueError(
            f"quant-weights manifest{where} has no schema_version; regenerate the "
            f"weight-dir with python -m quant.cli quantize (schema {WEIGHT_DIR_SCHEMA_VERSION})"
        )
    try:
        version = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"quant-weights manifest{where} has invalid schema_version") from exc
    if version == 1:
        raise ValueError(
            f"quant-weights{where} uses weight-dir schema 1, which carried a single "
            "hard-coded activation scale. Regenerate it with 'python -m quant.cli quantize'."
        )
    if version != WEIGHT_DIR_SCHEMA_VERSION:
        raise ValueError(
            f"quant-weights{where} has unsupported weight-dir schema_version "
            f"{version}; this reader supports {WEIGHT_DIR_SCHEMA_VERSION} only"
        )


def _declared_scales_and_floor(manifest) -> Tuple[Dict, float]:
    """Return ``manifest.x_scales`` and the validated ``x_scale_floor``."""
    declared = manifest.get("x_scales")
    if not isinstance(declared, dict) or not declared:
        raise ValueError(
            "quant-weights manifest.x_scales must list the per-projection scales"
        )
    floor = manifest.get("x_scale_floor")
    if floor is None:
        raise ValueError(
            "quant-weights manifest.x_scale_floor is missing; regenerate the "
            "weight-dir with python -m quant.cli quantize"
        )
    floor = float(floor)
    if floor < HARD_SCALE_FLOOR:
        raise ValueError(
            f"quant-weights manifest.x_scale_floor={floor} is below the S16S4 "
            f"hard minimum {HARD_SCALE_FLOOR}; a weight-dir may tighten the "
            "activation-scale floor but never lower it (small scales overflow "
            "the fp16 XOR-compensation bias). Regenerate the weight-dir with a "
            f"floor >= {HARD_SCALE_FLOOR}."
        )
    return declared, floor


def _check_tensor_x_scale(key: str, arrays, declared, floor: float) -> float:
    """Validate one tensor's stored ``x_scale`` against grid, manifest and floors."""
    context = f"quant-weights {key}"
    actual = assert_grid_x_scale(arrays["x_scale"], context=context)
    assert_finite_records(arrays, context=context)
    if key not in declared:
        raise ValueError(f"{context}: missing from manifest.x_scales")
    if float(declared[key]) != actual:
        raise ValueError(
            f"{context}: manifest.x_scales={float(declared[key])} disagrees with "
            f"the value stored in the tensor file ({actual})"
        )
    if actual < HARD_SCALE_FLOOR:
        raise ValueError(
            f"{context}: x_scale={actual} is below the S16S4 hard minimum "
            f"{HARD_SCALE_FLOOR}; regenerate the weight-dir"
        )
    if actual < floor:
        raise ValueError(
            f"{context}: x_scale={actual} is below the calibrated floor {floor} "
            "recorded in the manifest; regenerate the weight-dir"
        )
    return actual


def _check_shared_input_groups(groups: Dict[str, List[Tuple[str, float]]]) -> None:
    """Projections reading one activation must share a single ``x_scale``."""
    for group, members in sorted(groups.items()):
        values = {value for _, value in members}
        if len(values) > 1:
            detail = ", ".join(f"{key}={value}" for key, value in sorted(members))
            raise ValueError(
                f"quant-weights shared-input group {group} has mixed x_scale values "
                f"({detail}); projections reading one activation must share a scale"
            )


def validate_weight_dir_x_scales(quant_weights) -> None:
    """Hard-fail when the weight-dir ``x_scale`` values are not executable.

    Every projection, ``lm_head`` included, must carry a calibrated scale on
    the candidate grid, at or above the hard floor, finite and positive.
    """
    if quant_weights is None:
        return
    manifest = getattr(quant_weights, "manifest", {}) or {}
    assert_weight_dir_schema(manifest, root=getattr(quant_weights, "root", ""))
    tensors = list(_iter_weight_dir_tensors(quant_weights))
    if not tensors:
        raise ValueError("quant-weights store has no tensors to validate")
    declared, floor = _declared_scales_and_floor(manifest)

    groups: Dict[str, List[Tuple[str, float]]] = {}
    for key, arrays in tensors:
        actual = _check_tensor_x_scale(key, arrays, declared, floor)
        group = shared_input_group(key)
        if group is not None:
            groups.setdefault(group, []).append((key, actual))
    _check_shared_input_groups(groups)
