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
"""Optimization presets shared by the accuracy and performance runners.

Every entry must apply the same fused path: the accuracy case judges the
numbers the benchmark documents, and those numbers only mean anything if the
case that guards them ran the same flags. Defining the presets once turns
that into a fact of the import graph instead of something to keep in sync by
hand.

There is one shipped preset, ``fp16``: the 300IDUO tuned set from
``python/model/qwen3_5_35b_a3b/README.md``. The adapter has a single
deployment path, so an ablation level would only add a second configuration
the PR does not document. ``BoostOptions.world_size`` is filled in by the
runner and is therefore not part of the dictionary.
"""
# `shard_tp=False`: `load_qwen3_5_moe_tp` already sliced the checkpoint, so the
# boost call only has to install the all-reduce wrappers and fused forwards.
TUNED_OPS = {
    "fuse_rms_norm": True,
    "fuse_rms_norm_gated": True,
    "fuse_moe": True,
    "fuse_moe_router": True,
    "shard_tp": False,
}

OPTS = {
    "fp16": TUNED_OPS,
}
