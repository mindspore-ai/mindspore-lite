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

``--opts`` on any runner picks one; ``mid`` is the default and the shared
out-of-the-box baseline for 1P, TP and CP. ``none`` and ``new`` are ablation
levels rather than deployment choices: when ``mid`` regresses they isolate
which fused-op group is responsible. ``1p`` stacks the 1P-only additions on
top of ``mid``; multi-card runs stay on ``mid``. The adapter also offers
``fuse_vision_attn``, which belongs to no preset.
"""
# The fused q/k-L2-norm CGDR kernel is an experiment, not the deployment
# path: the default keeps the vendor chunk CGDR op and normalizes q/k in
# Python. opt_chunk_out_zero_pad is an argument of that same fused kernel, so
# it only has an effect when the sink is enabled explicitly.
NEW_OPS = {
    "opt_fused_conv_silu": True,
    "opt_full_attn_proj_fuse": True,
}
MID_OPS = {
    **NEW_OPS,
    "fuse_rms_norm": True,
    "fuse_rms_norm_gated": True,
    "fuse_inproj_ba": True,
    "opt_a_log_precompute": True,
}
OPTS = {
    "none": {},
    "new": NEW_OPS,
    "mid": MID_OPS,
    # 1P-only stacking: fuse_ffn merges gate/up into one GEMM and replaces the
    # silu*mul pair with npu_swiglu. Multi-card runs stay on mid. The other
    # 1P experiments (opt_inproj_4way, opt_recurrent_op_f2) stay explicit:
    # 4way costs 46 ms at the 2048 prefill bucket, f2 measures no gain once the
    # decode step runs inside the captured graph.
    "1p": {**MID_OPS, "fuse_ffn": True},
}
