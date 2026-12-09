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
"""Shared export helpers for decoder graph names and packaged constants."""

import json
import os
from typing import NamedTuple

from utils.export_quant import EmbeddingAsset


class DecoderGraph(NamedTuple):
    """Validated ONNX graph and the embedding removed from it."""

    onnx_path: str
    embedding: EmbeddingAsset


def decoder_trace_names(num_layers):
    """Return the input and output names in the NNRT tracing order."""
    inputs = ["valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "inputs_embeds", "attention_mask"]
    outputs = ["logits"]
    for layer in range(num_layers):
        inputs.extend((f"past_key_{layer}", f"past_val_{layer}"))
        outputs.extend((f"out_key_{layer}", f"out_val_{layer}"))
    return inputs, outputs


def write_decoder_assets(exporter, directory, max_length, config, embedding_asset, quantized):
    """Write decoder constants and the matching packager configuration fragments."""
    with open(os.path.join(directory, "architecture.json"), "w", encoding="utf-8") as stream:
        json.dump(config["architecture"], stream, indent=2)
    with open(os.path.join(directory, "generation_policy.json"), "w", encoding="utf-8") as stream:
        json.dump(config["generation"], stream, indent=2)

    assets = {
        "embedding": "embedding_quant.bin" if quantized else "embedding.bin",
        "rope_sin": "rope_sin.bin",
        "rope_cos": "rope_cos.bin",
        "attention_mask": "attention_mask.bin",
    }
    exporter.embedding_weight_save(os.path.join(directory, assets["embedding"]), embedding_asset)
    exporter.rope_sin_cos_save(
        os.path.join(directory, assets["rope_cos"]), os.path.join(directory, assets["rope_sin"]), max_length
    )
    exporter.attention_mask_save(os.path.join(directory, assets["attention_mask"]), max_length)
    config["assets"] = assets


def write_decoder_config(directory, filename, config, onnx_path):
    """Save the model configuration and return its path."""
    config["onnx"] = os.path.basename(onnx_path)
    path = os.path.join(directory, filename)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    return path
