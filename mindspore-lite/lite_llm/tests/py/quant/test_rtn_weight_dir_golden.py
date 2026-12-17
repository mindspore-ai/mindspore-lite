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
"""RTN → 量化权重目录 golden bytes + loader smoke (quant must not import export)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest

from mslite_llm_quant.operators.s16s4 import (
    corrected_bias,
    materialize_rtn_group128,
    pack_s4_nz,
    scale_records,
)
from mslite_llm_quant.model.quantized_weights import load_quant_weights, write_weight_dir
from .golden_cases import CASES, GOLDEN_SHA256, build_input

#: Scale the frozen golden bytes were produced with. The library has no default
#: activation scale any more (every caller passes one), so the golden fixture
#: pins its own value here.
GOLDEN_ACTIVATION_SCALE = 1024.0

QUANT_ROOT = Path(__file__).resolve().parents[3] / "quant"
TESTS_ROOT = Path(__file__).resolve().parent


def _check_golden(name, k, n, arrays):
    """Verify each record's type, packed layout and canonical little-endian bytes."""
    layout = {
        "w": (np.int8, (n, k // 2)),
        "bias": (np.float16, (n,)),
        "w_scale": (np.int8, (n // 128, k // 128, 128, 2)),
        "x_scale": (np.float16, (1,)),
    }
    for key, (dtype, shape) in layout.items():
        actual = arrays[key]
        assert actual.dtype == dtype, f"{name}/{key}: dtype differs"
        assert actual.shape == shape, f"{name}/{key}: shape differs"
        data = actual.astype(actual.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
        assert hashlib.sha256(data).hexdigest() == GOLDEN_SHA256[name][key], f"{name}/{key}: bytes differ"


@pytest.mark.parametrize("name,k,n,kind", CASES, ids=[case[0] for case in CASES])
def test_artifacts_match_golden(name, k, n, kind):
    """Materialized RTN arrays match the frozen golden bytes."""
    weight = build_input(k, n, kind)
    if kind == "logical":
        logical_nk = np.ascontiguousarray(weight.T, dtype=np.int8)
        scales = np.ones((k // 128, n), dtype=np.float16)
        produced = {
            "w": pack_s4_nz(weight),
            "bias": corrected_bias(logical_nk, scales, GOLDEN_ACTIVATION_SCALE),
            "w_scale": scale_records(scales, GOLDEN_ACTIVATION_SCALE),
            "x_scale": np.array([GOLDEN_ACTIVATION_SCALE], dtype=np.float16),
        }
    else:
        produced = materialize_rtn_group128(
            weight, activation_scale=GOLDEN_ACTIVATION_SCALE
        ).as_legacy_dict()
    _check_golden(name, k, n, produced)


def test_weight_dir_roundtrip_matches_golden(tmp_path):
    """A written 量化权重目录 reloads with golden bytes intact."""
    artifacts = {}
    for name, k, n, kind in CASES:
        if kind == "logical":
            continue
        key = f"model.layers.0.self_attn.q_proj.weight__{name}"
        artifacts[key] = materialize_rtn_group128(
            build_input(k, n, kind), activation_scale=GOLDEN_ACTIVATION_SCALE
        )
    out = write_weight_dir(str(tmp_path / "wd"), artifacts, algo="rtn")

    store = load_quant_weights(out)
    assert store.manifest["schema_version"] == 2
    assert store.manifest["algo"] == "rtn"
    assert store.manifest["quant_type"] == "s16s4"
    assert store.manifest["group_size"] == 128
    for name, k, n, kind in CASES:
        if kind == "logical":
            continue
        key = f"model.layers.0.self_attn.q_proj.weight__{name}"
        _check_golden(name, k, n, store.lookup(key))


def test_quant_tree_does_not_import_export():
    """No module of the quant package imports the export tree (export -> quant only)."""
    banned = ("mslite_llm_export", "export", "models", "utils")
    offenders = []
    for path in QUANT_ROOT.rglob("*.py"):
        if TESTS_ROOT in path.parents or path.parent == TESTS_ROOT:
            continue
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned:
                        offenders.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0] if mod else ""
                if node.level == 0 and root in banned:
                    offenders.append(f"{path}:{node.lineno}: from {mod}")
    assert not offenders, "quant must not import export:\n" + "\n".join(offenders)
