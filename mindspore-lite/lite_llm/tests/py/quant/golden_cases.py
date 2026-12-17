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
"""S16S4 inputs derived from element indices and frozen reference fingerprints."""

from __future__ import annotations

__all__ = ["CASES", "GOLDEN_SHA256", "build_input"]

import numpy as np


def _indices(k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return row and column indices for broadcasting to [K, N]."""
    return np.arange(k, dtype=np.float32)[:, None], np.arange(n, dtype=np.float32)[None, :]


def normal_pattern(k: int, n: int, amplitude: float = 0.1) -> np.ndarray:
    """Smooth bounded pattern: exercises the ordinary RTN path."""
    rows, cols = _indices(k, n)
    return (np.sin(rows * 0.7 + 0.3) * np.cos(cols * 1.3 - 0.1) * amplitude).astype(np.float16)


def wide_range_pattern(k: int, n: int) -> np.ndarray:
    """Rows span 0.005..8.0 so groups differ by three orders of magnitude."""
    base = normal_pattern(k, n, amplitude=1.0).astype(np.float32)
    return (base * np.geomspace(0.005, 8.0, k, dtype=np.float32)[:, None]).astype(np.float16)


def zeros_pattern(k: int, n: int) -> np.ndarray:
    """Exercise zero-range groups without any nonzero scale."""
    return np.zeros((k, n), dtype=np.float16)


def logical_pattern(k: int, n: int) -> np.ndarray:
    """Every signed-S4 value, in a fixed permutation (pure packing coverage)."""
    rows, cols = (np.arange(k, dtype=np.int64)[:, None], np.arange(n, dtype=np.int64)[None, :])
    return (((rows * 7 + cols * 13) % 16) - 8).astype(np.int8)


#: ``(name, K, N, kind)``.
CASES = (
    ("rtn_256x128", 256, 128, "normal"),
    ("rtn_384x128", 384, 128, "wide"),
    ("rtn_128x256", 128, 256, "normal"),
    ("rtn_zeros_128x128", 128, 128, "zeros"),
    ("logical_256x128", 256, 128, "logical"),
)


# SHA256 of each original C-order, little-endian tensor (Git blob 77947b28cceb992b54bb5182a48c676aca6a0bf6).
GOLDEN_SHA256 = {
    "rtn_256x128": {
        "w": "35cecf0cf8113d6240d6dd80dffb9531f85ebff19ec6f0a70d5f07e67fb9654d",
        "bias": "cd8042b4079881fa2472e2624821df5af348cbdd278c4a735216b5a6c531a237",
        "w_scale": "7512aeba319e088f9d4616db31ae1c1eb905027d4841fd03b275b824e0ec64fd",
        "x_scale": "d070dc5b8da9aea7dc0f5ad4c29d89965200059c9a0ceca3abd5da2492dcb71d"
    },
    "rtn_384x128": {
        "w": "4dede749eb55c95fd972434b4a3d3fc6dbe37a1daaf42a5a95d350a8244ff5e6",
        "bias": "5a497378d2238c6086f63c15e57d641801d388949bacf92bdf2ea516154b7767",
        "w_scale": "f64ecad886291dafec524d7f84a4b914860641748c6a15a1b4a38c4bc4758137",
        "x_scale": "d070dc5b8da9aea7dc0f5ad4c29d89965200059c9a0ceca3abd5da2492dcb71d"
    },
    "rtn_128x256": {
        "w": "f3fe4fb7f892643ccdaaa1bf85b87938787ee09db61bba24e611297fe7dce4b7",
        "bias": "d9a177c96c37e2bc18c3794cbb84acd8d2c7b2ae76a500c415783c241fd04945",
        "w_scale": "b214bbe02ff7230b4fa358feb7f882f722a598b793bfefab2d96092366fc50f3",
        "x_scale": "d070dc5b8da9aea7dc0f5ad4c29d89965200059c9a0ceca3abd5da2492dcb71d"
    },
    "rtn_zeros_128x128": {
        "w": "9f1dcbc35c350d6027f98be0f5c8b43b42ca52b7604459c0c42be3aa88913d47",
        "bias": "5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1",
        "w_scale": "3e62521bbd0e5a7b224c13b996478934c13ca9e642ac317fa777eda1cbedfea5",
        "x_scale": "d070dc5b8da9aea7dc0f5ad4c29d89965200059c9a0ceca3abd5da2492dcb71d"
    },
    "logical_256x128": {
        "w": "5a35fa0b09bed4b784183006ff6e22777e36dfe97656754c6db17e2c7e3100fa",
        "bias": "d74f4f2f674aba22f2cdf55850882c4f8cc230ad7c6ebb55fa5f8ca502dda5aa",
        "w_scale": "e064d3eb24ad8282490c0f9c80a8511c5bb03c5df12dc584f49b656cbd5d2cc5",
        "x_scale": "d070dc5b8da9aea7dc0f5ad4c29d89965200059c9a0ceca3abd5da2492dcb71d"
    }
}


def build_input(k: int, n: int, kind: str) -> np.ndarray:
    """Construct the deterministic input for a reference case."""
    if kind == "normal":
        return normal_pattern(k, n)
    if kind == "wide":
        return wide_range_pattern(k, n)
    if kind == "zeros":
        return zeros_pattern(k, n)
    if kind == "logical":
        return logical_pattern(k, n)
    raise ValueError(f"unknown case kind: {kind}")
