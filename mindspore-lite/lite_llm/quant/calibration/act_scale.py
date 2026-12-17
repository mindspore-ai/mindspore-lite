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
"""Online activation-scale selection for S16S4 (numpy only, no torch).

One ``x_scale`` per *shared input*: projections fed by the same activation
tensor must use the same scale, so ``q/k/v`` share one value and
``gate/up`` share one value, while ``o`` and ``down`` are their own groups.
For each group the scale is the power-of-two candidate minimising the
round/clamp MSE of the s16 input quantisation

    mse(s) = mean( (clamp(round(x * s), -32768, 32767) / s - x)^2 )

measured on sampled calibration activations. Candidates below ``floor`` are
excluded (see :data:`DEFAULT_SCALE_FLOOR`); ties pick the larger scale.

Calibration feeds per-projection statistics to this module without requiring torch.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .x_scale_rules import (
    CANDIDATE_SCALES,
    DEFAULT_SCALE_FLOOR,
    shared_input_group,
)

S16_MIN = -32768
S16_MAX = 32767


def group_key(projection_key):
    """Shared-input group of a projection key (see ``x_scale_rules``)."""
    return shared_input_group(projection_key)


def shared_input_groups(keys: Iterable[str]) -> Dict[str, List[str]]:
    """Map ``"<layer>:<kind>"`` → sorted projection keys sharing one input."""
    groups: Dict[str, List[str]] = {}
    for key in keys:
        name = group_key(key)
        if name is None:
            continue
        groups.setdefault(name, []).append(key)
    return {name: sorted(members) for name, members in sorted(groups.items())}


def is_power_of_two(value: float) -> bool:
    """True for a finite positive power of two (0.5, 1, 2, ... 1024)."""
    if not math.isfinite(value) or value <= 0:
        return False
    with np.errstate(over="ignore"):
        representable = float(np.float16(value)) == value
    return representable and math.log2(value).is_integer()


def effective_candidates(floor: float = DEFAULT_SCALE_FLOOR) -> Tuple[float, ...]:
    """Candidate scales actually selectable at ``floor`` (default 32…1024)."""
    if not is_power_of_two(floor):
        raise ValueError(f"scale floor must be a power of two, got {floor}")
    eligible = tuple(scale for scale in CANDIDATE_SCALES if scale >= floor)
    if not eligible:
        raise ValueError(
            f"scale floor {floor} excludes every candidate {list(CANDIDATE_SCALES)}"
        )
    return eligible


def accumulate_mse(
    activations: np.ndarray, candidates: Sequence[float] = CANDIDATE_SCALES
) -> np.ndarray:
    """Summed squared s16 round/clamp error of ``activations`` per candidate.

    Reference implementation used by the calibrator and by tests; returns a
    ``float64`` vector aligned with ``candidates`` (sums, not means, so
    batches can be accumulated).
    """
    x = np.asarray(activations, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("activations contain NaN/Inf")
    out = np.zeros(len(candidates), dtype=np.float64)
    for offset, scale in enumerate(candidates):
        quantized = np.clip(np.round(x * scale), S16_MIN, S16_MAX) / scale
        out[offset] = float(np.square(quantized - x).sum())
    return out


def select_scale(
    mse_by_scale: Mapping[float, float], *, floor: float = DEFAULT_SCALE_FLOOR
) -> Dict[str, float]:
    """Pick one scale from a frozen MSE table.

    Returns the chosen scale plus the unfloored argmin, so a later analysis
    can show whether a smaller scale would have helped::

        {"scale", "mse", "best_unfloored_scale", "best_unfloored_mse"}
    """
    table = {float(scale): float(value) for scale, value in mse_by_scale.items()}
    if not table:
        raise ValueError("empty MSE table")
    for scale, value in table.items():
        if not is_power_of_two(scale):
            raise ValueError(f"MSE table has non power-of-two candidate {scale}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"MSE table has invalid score {value} for scale {scale}")
    eligible = {scale: value for scale, value in table.items() if scale >= floor}
    if not eligible:
        raise ValueError(f"no candidate >= floor {floor} in MSE table {sorted(table)}")
    # Ties pick the larger scale (more bias headroom for the same error).
    best = min(eligible, key=lambda scale: (eligible[scale], -scale))
    unfloored = min(table, key=lambda scale: (table[scale], -scale))
    return {
        "scale": float(best),
        "mse": float(eligible[best]),
        "best_unfloored_scale": float(unfloored),
        "best_unfloored_mse": float(table[unfloored]),
    }


def select_scales(
    diagnostics: Mapping[str, Mapping], *, floor: float = DEFAULT_SCALE_FLOOR
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Select per-group scales and broadcast them to each group's members.

    ``diagnostics`` maps ``group`` → ``{"consumers": [...],
    "mse_by_scale": {...}}``. Returns ``(scales_by_projection, per_group)``.
    """
    scales: Dict[str, float] = {}
    per_group: Dict[str, Dict[str, float]] = {}
    for group, spec in diagnostics.items():
        consumers = list(spec["consumers"])
        if not consumers:
            raise ValueError(f"group {group!r} has no consumers")
        chosen = select_scale(spec["mse_by_scale"], floor=floor)
        per_group[group] = chosen
        for key in consumers:
            scales[key] = chosen["scale"]
    return scales, per_group


def scale_histogram(scales: Mapping[str, float]) -> Dict[float, int]:
    """Count projections per selected scale (sorted by scale)."""
    counts: Dict[float, int] = {}
    for value in scales.values():
        counts[float(value)] = counts.get(float(value), 0) + 1
    return dict(sorted(counts.items()))
