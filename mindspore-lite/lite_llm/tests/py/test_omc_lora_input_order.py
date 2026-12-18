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
"""Host tests for LoRA lora-weights placement in omg --input_shape."""

import pytest

from utils.omc_compiler import OmgOptions, build_omg_command, validate_generation_input_shape_order


def _tiny_config():
    return {
        "vocab_size": 1024,
        "num_layers": 2,
        "hidden_size": 64,
        "num_kv_heads": 2,
        "num_heads": 4,
        "head_dim": 16,
    }


def _shape_names(cmd):
    shape = [part for part in cmd if part.startswith("--input_shape=")][0]
    items = shape.split("=", 1)[1].split(";")
    return items, [item.split(":", 1)[0] for item in items]


def _build(config=None, embedding_quant=None, lora_total_bytes=None, chunk_sizes=(1, 32),
          platform="kirin9020", backend_sampling=False):
    return build_omg_command(
        "m.onnx", "out", config if config is not None else _tiny_config(),
        max_seq_len=64, chunk_sizes=chunk_sizes, embedding_quant=embedding_quant,
        options=OmgOptions(platform=platform, omg="/fake/omg",
                           lora_total_bytes=lora_total_bytes, backend_sampling=backend_sampling),
    )


def test_q4_0_places_packed_lora_after_skip_lmhead():
    """Q4_0 places LoRA after the skip switch and immediately before KV."""
    items, names = _shape_names(_build(embedding_quant="q4_0", lora_total_bytes=13910016))
    assert names[6:10] == ["embedding_weight", "skip_lmhead", "lora_weights", "past_key_0"]
    assert items[8] == "lora_weights:13910016"


def test_s16s4_places_packed_lora_after_embedding_scale():
    """S16S4 places LoRA after the embedding scale and skip switch."""
    items, names = _shape_names(_build(embedding_quant="s16s4", lora_total_bytes=16, platform="kirin9030"))
    assert names[7:11] == ["embedding_scale", "skip_lmhead", "lora_weights", "past_key_0"]
    assert items[9] == "lora_weights:16"


@pytest.mark.parametrize("embedding_quant,platform", [("q4_0", "kirin9020"), ("s16s4", "kirin9030")])
def test_lora_and_backend_sampling_preserve_input_order(embedding_quant, platform):
    """Cover: lora and backend sampling preserve input order."""
    _, names = _shape_names(_build(embedding_quant=embedding_quant, platform=platform,
                                  lora_total_bytes=16, backend_sampling=True))
    lora_index = names.index("lora_weights")
    assert names[lora_index - 1:lora_index + 2] == ["skip_lmhead", "lora_weights", "past_key_0"]
    assert names.index("past_val_1") < names.index("sample_do_sample")


def test_generation_shapes_without_lora_unchanged():
    """The non-LoRA --input_shape list still starts KV at the first past_key."""
    _, names = _shape_names(_build())
    assert "lora_weights" not in names
    assert names[7] == "past_key_0"


def test_config_lora_total_bytes_is_used():
    """Export config may carry total_bytes when the explicit argument is omitted."""
    config = _tiny_config()
    config["lora"] = {"present": True, "input_name": "lora_weights", "total_bytes": 32}
    items, names = _shape_names(_build(config=config))
    assert names[7] == "lora_weights"
    assert items[7] == "lora_weights:32"


def test_explicit_lora_total_bytes_overrides_config():
    """Cover: explicit lora total bytes overrides config."""
    config = _tiny_config()
    config["lora"] = {"total_bytes": 8}
    items, _ = _shape_names(_build(config=config, lora_total_bytes=24))
    assert items[7] == "lora_weights:24"


def test_rejects_non_positive_lora_size():
    """Cover: rejects non positive lora size."""
    with pytest.raises(ValueError, match="positive"):
        _ = _build(lora_total_bytes=0)


def test_validate_rejects_packed_lora_after_kv():
    """The previous OMG omission (packed weight after all KV) is rejected on host."""
    items, _ = _shape_names(_build())
    items.append("lora_weights:16")
    with pytest.raises(ValueError, match="immediately before KV"):
        validate_generation_input_shape_order(items)


def test_build_omg_command_keeps_dynamic_rank_without_lora_blob():
    """lora_weights is a static INT8 blob; dynamic dims stay rope, embeds, and mask."""
    cmd = _build(lora_total_bytes=13910016)
    dims = [part for part in cmd if part.startswith("--dynamic_dims=")][0]
    assert dims == "--dynamic_dims=1,1,1,1;32,32,32,32"
