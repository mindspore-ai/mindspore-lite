#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""LiteBoost adapter for Qwen3.5-35B-A3B (hybrid GDN + full attention MoE LLM)."""
from .boost import BoostOptions, boost_qwen3_5_35b_a3b
from .decode_graph_300iduo import DecodeGraph, StaticKVCache, build_static_cache
from .hf_loader import load_qwen3_5_moe_tp
from .mtp import (
    MtpHead,
    boost_mtp_head,
    convert_mtp_weights_to_nz,
    load_mtp_head,
    mtp_nz_modules,
)
from .prefix_cache import PrefixCache, PrefixEntry, PrefixMatch, text_forward
from .spec_decode import MtpKVCache, SpecCache, SpecDecoder
from .model import (
    _chunk_wrapper,
    _recurrent_wrapper,
    convert_linear_weights_to_nz,
    convert_moe_weights_to_nz,
    fuse_gdn_projections,
    fuse_moe_projections,
    fuse_qkv_projections,
    qwen3_5_moe_full_attn_forward,
    shard_qwen3_5_moe_tp,
    wrap_sharded_qwen3_5_moe_tp,
)

__all__ = [
    "BoostOptions",
    "boost_qwen3_5_35b_a3b",
    "DecodeGraph",
    "StaticKVCache",
    "build_static_cache",
    "load_qwen3_5_moe_tp",
    "shard_qwen3_5_moe_tp",
    "wrap_sharded_qwen3_5_moe_tp",
    "qwen3_5_moe_full_attn_forward",
    "fuse_qkv_projections",
    "fuse_gdn_projections",
    "fuse_moe_projections",
    "convert_linear_weights_to_nz",
    "convert_moe_weights_to_nz",
    "MtpHead",
    "load_mtp_head",
    "boost_mtp_head",
    "mtp_nz_modules",
    "convert_mtp_weights_to_nz",
    "SpecDecoder",
    "SpecCache",
    "MtpKVCache",
    "PrefixCache",
    "PrefixEntry",
    "PrefixMatch",
    "text_forward",
    "_chunk_wrapper",
    "_recurrent_wrapper",
]
