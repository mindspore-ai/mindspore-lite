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
"""Named requests for the Qwen3-VL embedding export stages."""

from dataclasses import dataclass
from typing import Optional, Union


@dataclass
class EmbeddingExportOptions:
    """Geometry, quantization and artifact names for a dual-graph export."""
    max_length: int = 1024
    chunk_size: int = 64
    embedding_quant: Optional[str] = None
    decoder_quant: Optional[str] = None
    model_name: str = "qwen3-vl-embedding-2b"
    onnx_name: str = "qwen3_vl_embed_text.onnx"
    vision_onnx_name: str = "qwen3_vl_embed_vision.onnx"
    vision_image_size: Union[int, str] = 448
    vision_quant: Optional[str] = None


@dataclass
class EmbeddingWeightRequest:
    """GGUF sources, destination graphs and fixed-grid injection geometry."""
    gguf_path: str
    mmproj_path: str
    onnx_input_path: str
    vision_onnx_input_path: str
    onnx_output_path: str
    vision_onnx_output_path: str
    embedding_weight_save_path: str
    deepstack_visual_indexes: tuple
    layers: int = 28
    grid_h: int = 28
    grid_w: int = 28
    merge_size: int = 2
    num_grid_per_side: int = 48
    embedding_quantize_config: str = "W4A16"
    decoder_quantize_config: str = "W4A16"
