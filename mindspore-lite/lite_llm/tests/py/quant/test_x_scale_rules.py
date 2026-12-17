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
"""Shared projection and activation-scale rules for S16S4."""

from __future__ import annotations

import numpy as np

from mslite_llm_quant.calibration import x_scale_rules
from mslite_llm_quant.calibration.x_scale_rules import (
    CANDIDATE_SCALES,
    DEFAULT_SCALE_FLOOR,
    HARD_SCALE_FLOOR,
    LM_HEAD_GROUP,
    projection_role,
    shared_input_group,
)


def test_projection_role_decoder_vs_lm_head():
    """A tied HF embedding and an explicit projection both identify the head."""
    assert projection_role("model.layers.0.self_attn.q_proj.weight") == "decoder"
    assert projection_role("lm_head.weight") == "lm_head"
    assert projection_role("model.embed_tokens.weight") == "lm_head"
    assert projection_role("head.weight") == "lm_head"


def test_candidate_grid_is_power_of_two_half_to_1024():
    """Candidate scales are powers of two exactly representable by FP16."""
    assert CANDIDATE_SCALES[0] == 0.5
    assert CANDIDATE_SCALES[-1] == 1024.0
    assert DEFAULT_SCALE_FLOOR == 32.0
    assert all(float(np.float16(value)) == value for value in CANDIDATE_SCALES)


def test_no_hard_coded_lm_head_rule_remains():
    """The 36-layer-Qwen3 -> 128 / else -> 1024 rule is gone, not deprecated."""
    for removed in (
        "lm_head_x_scale",
        "expected_lm_head_x_scale",
        "QWEN3_SHARED_HEAD_LAYERS",
        "QWEN3_SHARED_HEAD_SCALE",
        "DEFAULT_LM_HEAD_SCALE",
    ):
        assert not hasattr(x_scale_rules, removed), removed


def test_lm_head_is_its_own_shared_input_group():
    """lm_head is calibrated like any group, under the same floor and grid."""
    assert shared_input_group("lm_head.weight") == LM_HEAD_GROUP
    assert shared_input_group("model.layers.3.mlp.down_proj.weight") == "3:down"
    assert HARD_SCALE_FLOOR == 32.0
    assert min(scale for scale in CANDIDATE_SCALES if scale >= HARD_SCALE_FLOOR) == 32.0
