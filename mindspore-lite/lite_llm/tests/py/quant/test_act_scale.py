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
"""Online activation-scale selection: grid, floor, ties and shared inputs."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mslite_llm_quant.calibration.act_scale import (
    accumulate_mse,
    effective_candidates,
    group_key,
    is_power_of_two,
    scale_histogram,
    select_scale,
    select_scales,
    shared_input_groups,
)
from mslite_llm_quant.calibration.x_scale_rules import CANDIDATE_SCALES, DEFAULT_SCALE_FLOOR


def _reference_mse(x, scale):
    """Prototype formula: ((x*s).round().clamp(-32768,32767)/s - x)^2 summed."""
    q = np.clip(np.round(x * scale), -32768, 32767) / scale
    return float(np.square(q - x).sum())


def test_accumulate_mse_matches_reference_formula():
    """Compare every candidate against direct S16 round, clamp and reconstruction."""
    rng = np.random.default_rng(3)
    x = rng.normal(0, 2.0, (16, 64)).astype(np.float64)
    produced = accumulate_mse(x, CANDIDATE_SCALES)
    for offset, scale in enumerate(CANDIDATE_SCALES):
        assert produced[offset] == pytest.approx(_reference_mse(x, scale), rel=1e-12)


def test_accumulate_mse_rejects_non_finite():
    """Reject nonfinite samples before they contaminate candidate scores."""
    with pytest.raises(ValueError, match="NaN/Inf"):
        accumulate_mse(np.array([1.0, np.inf]))


def test_effective_candidate_set_at_default_floor():
    """The default grid starts at 32 and rejects non-power-of-two floors."""
    assert effective_candidates() == (32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
    assert effective_candidates(8.0)[0] == 8.0
    with pytest.raises(ValueError, match="power of two"):
        effective_candidates(100.0)


def test_floor_excludes_smaller_candidates_even_when_better():
    """Report the unconstrained minimum without selecting an ineligible scale."""
    table = {scale: 1.0 for scale in CANDIDATE_SCALES}
    table[8.0] = 0.0  # best overall, but below the floor
    chosen = select_scale(table, floor=DEFAULT_SCALE_FLOOR)
    assert chosen["scale"] >= DEFAULT_SCALE_FLOOR
    assert chosen["best_unfloored_scale"] == 8.0
    assert chosen["best_unfloored_mse"] == 0.0
    # Evidence for a later "would <32 help?" review is recorded, not acted on.
    assert chosen["mse"] == 1.0
    assert select_scale(table, floor=8.0)["scale"] == 8.0


def test_ties_pick_the_larger_scale():
    """Break equal-error ties in favor of the larger eligible multiplier."""
    table = {32.0: 0.5, 128.0: 0.5, 1024.0: 2.0}
    assert select_scale(table, floor=32.0)["scale"] == 128.0


def test_select_scale_rejects_bad_tables():
    """Malformed scores and grids with no eligible candidate must fail explicitly."""
    with pytest.raises(ValueError, match="empty MSE table"):
        select_scale({})
    with pytest.raises(ValueError, match="non power-of-two"):
        select_scale({100.0: 1.0}, floor=32.0)
    with pytest.raises(ValueError, match="invalid score"):
        select_scale({128.0: float("nan")}, floor=32.0)
    with pytest.raises(ValueError, match="no candidate >= floor"):
        select_scale({0.5: 1.0}, floor=32.0)


def test_shared_input_groups_cover_qkv_and_gate_up():
    """q/k/v and gate/up share one input each; o, down and lm_head stand alone."""
    keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "lm_head.weight",
    ]
    groups = shared_input_groups(keys)
    assert set(groups) == {"0:qkv", "0:o", "0:gate_up", "0:down", "lm_head"}
    assert groups["lm_head"] == ["lm_head.weight"]
    assert len(groups["0:qkv"]) == 3
    assert len(groups["0:gate_up"]) == 2
    assert group_key("lm_head.weight") == "lm_head"


def test_select_scales_broadcasts_within_group():
    """The per-group MSE winner is applied to every consumer of that group."""
    diagnostics = {
        "0:qkv": {
            "consumers": [
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.v_proj.weight",
            ],
            "mse_by_scale": {32.0: 2.0, 128.0: 1.0, 1024.0: 3.0},
        },
        "0:down": {
            "consumers": ["model.layers.0.mlp.down_proj.weight"],
            "mse_by_scale": {32.0: 0.5, 128.0: 1.0, 1024.0: 3.0},
        },
    }
    scales, per_group = select_scales(diagnostics, floor=DEFAULT_SCALE_FLOOR)
    assert scales["model.layers.0.self_attn.k_proj.weight"] == 128.0
    assert scales["model.layers.0.mlp.down_proj.weight"] == 32.0
    assert per_group["0:qkv"]["scale"] == 128.0
    assert scale_histogram(scales) == {32.0: 1, 128.0: 3}


def test_is_power_of_two():
    """Accept finite positive powers of two representable as FP16."""
    assert is_power_of_two(32.0)
    assert is_power_of_two(0.5)
    assert not is_power_of_two(100.0)
    assert not is_power_of_two(0.0)
    assert not is_power_of_two(float("inf"))
    assert not is_power_of_two(2.0 ** 20)  # not representable exactly in fp16


def test_act_scale_module_is_torch_free():
    """Scale selection is importable without the model runtime."""
    quant_dir = Path(__file__).resolve().parents[3] / "quant"
    code = (
        "import importlib.util, sys;"
        f"spec=importlib.util.spec_from_file_location('q', r'{quant_dir}/__init__.py',"
        f" submodule_search_locations=[r'{quant_dir}']);"
        "m=importlib.util.module_from_spec(spec);"
        f"m.__path__=[r'{quant_dir}'];sys.modules['q']=m;spec.loader.exec_module(m);"
        "import q.calibration.act_scale;"
        "assert 'torch' not in sys.modules, 'act_scale pulled in torch';"
        "print('ok')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert math.isfinite(DEFAULT_SCALE_FLOOR)
