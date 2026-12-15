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
"""Tests for the Qwen3-VL-Embedding NNRT wrappers, exporter and GGUF mapping.

The numerical reference is a tiny random-weight ``Qwen3VLForConditionalGeneration``
(transformers built-in, constructed from a dict config — transformers 4.57
silently ignores sub-config *objects*).  The tiny vision config uses
``deepstack_visual_indexes=[1]`` so K=1 deepstack inputs are exercised.

Covers, in order:
* text numerics — wrapper embedding/KV vs the HF ``language_model`` reference
  under multimodal (3-section MRoPE) position ids and deepstack injection
* vision numerics — vision wrapper outputs vs the HF ``visual`` reference
* traced graphs — node-name scope + Ms* op multiset + embedding contract
* quant chain — W4A16 apply_quant and GGUF loader map key resolvability

Requires the export extras (``pip install -r ../requirements.txt``).
"""


from types import SimpleNamespace

import numpy as np
import pytest


# Imports use the export path registered by conftest.py.
from models.qwen3_vl_embedding.config import EmbeddingExportOptions, EmbeddingWeightRequest
from models.qwen3_vl_embedding.export_helpers import validate_embedding_contract  # noqa: E402
from models.qwen3_vl_embedding.qwen3_vl_embedding_wrapper import (  # noqa: E402
    Qwen3VlEmbeddingNnrtWrapper,
)
from models.qwen3_vl_embedding.qwen3_vl_vision_wrapper import Qwen3VlVisionWrapper  # noqa: E402

onnx = pytest.importorskip("onnx")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

SEQ_LEN, MAX_SEQ_LEN, NUM_LAYERS = 32, 64, 2
HIDDEN, HEAD_DIM, N_HEADS, KV_HEADS = 64, 16, 4, 2
DEEPSTACK_K = 1  # vision deepstack_visual_indexes=[1]
V_DEPTH, V_HIDDEN, V_HEADS = 2, 96, 4
PATCH, MERGE, OUT_HIDDEN = 16, 2, 64
IMG_SIZE = 32  # grid 2x2 patches


@pytest.mark.parametrize("quant_type", ["q4_0", "W4A16"])
def test_embedding_asset_uses_q4_packing_for_canonical_and_alias_names(tmp_path, monkeypatch, quant_type):
    """Canonical Q4_0 must store packed bytes rather than raw fp16 weights."""
    from models.qwen3_vl_embedding import qwen3_vl_embedding_exporter as exporter_module

    weight = torch.arange(64, dtype=torch.float16).reshape(2, 32)
    packed = np.array([0x12, 0x34, 0x56], dtype=np.uint8)

    def quantize(actual):
        np.testing.assert_array_equal(actual, weight.numpy().T)
        return packed

    monkeypatch.setattr(exporter_module, "load_custom_op",
                        lambda name: SimpleNamespace(quantize_weight_g32_4bit=quantize))
    exporter = exporter_module.Qwen3VlEmbeddingOnnx()
    exporter.model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=weight))
    destination = tmp_path / "embedding_quant.bin"
    exporter.embedding_weight_save(str(destination), quant_type)
    assert destination.read_bytes() == packed.tobytes()


@pytest.mark.parametrize("quant_type", ["q3_0", "s16s4", "w2a16"])
def test_embedding_asset_rejects_unsupported_quantization(tmp_path, quant_type):
    """Unsupported formats must fail before writing a misleading fp16 asset."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import Qwen3VlEmbeddingOnnx

    destination = tmp_path / "embedding_quant.bin"
    with pytest.raises(ValueError, match="unsupported Qwen3-VL embedding quantization"):
        Qwen3VlEmbeddingOnnx().embedding_weight_save(str(destination), quant_type)
    assert not destination.exists()


def _tiny_qwen3vl():
    """Build the tiny random-weight Qwen3-VL reference model (fp16, eager)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
    )

    torch.manual_seed(7)
    config = Qwen3VLConfig(
        text_config={
            "hidden_size": HIDDEN, "num_hidden_layers": NUM_LAYERS, "num_attention_heads": N_HEADS,
            "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "intermediate_size": 128,
            "vocab_size": 1008, "max_position_embeddings": MAX_SEQ_LEN,
            "rope_scaling": {"mrope_section": [4, 4, 4], "rope_type": "default"},
        },
        vision_config={
            "hidden_size": V_HIDDEN, "depth": V_DEPTH, "num_heads": V_HEADS, "head_dim": HEAD_DIM,
            "intermediate_size": 192, "patch_size": PATCH, "spatial_merge_size": MERGE,
            "out_hidden_size": OUT_HIDDEN, "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [1],
        },
    )
    config.text_config._attn_implementation = "eager"  # pylint: disable=protected-access
    config.vision_config._attn_implementation = "eager"  # pylint: disable=protected-access
    model = Qwen3VLForConditionalGeneration(config).to(torch.float16).eval()
    return model, config


def _cache_kv(past_key_values, layer_idx):
    """Layer (key, value) from a transformers KV cache (4.x and 5.x layouts)."""
    if hasattr(past_key_values, "key_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    layer = past_key_values.layers[layer_idx]
    return layer.keys, layer.values


def _mrope_position_ids(seq_len):
    """Multimodal-style 3-section position ids: text arange, w stalls then advances."""
    pos = torch.zeros(3, 1, seq_len, dtype=torch.long)
    pos[0] = torch.arange(seq_len)
    pos[1] = torch.arange(seq_len)
    pos[2] = torch.cat([torch.zeros(seq_len // 4, dtype=torch.long),
                        torch.arange(seq_len - seq_len // 4, dtype=torch.long)])
    return pos


def _text_wrapper_inputs(lang, embeds, pos, visual_pos_masks, deepstack):
    """Prepare padded cache, mask and dense image features for the text wrapper."""
    dummy = torch.zeros(1, SEQ_LEN, HIDDEN, dtype=torch.float16)
    rope_cos, rope_sin = lang.rotary_emb(dummy, pos)  # [1, S, head_dim]
    full = torch.full((SEQ_LEN, MAX_SEQ_LEN), torch.finfo(torch.float16).min,
                      dtype=torch.float16)
    # NNRT attention faces the FULL cache: [1, 1, chunk, max_seq_len].
    mask = torch.triu(full, diagonal=1)[None, None]
    past = [[torch.zeros(1, KV_HEADS, MAX_SEQ_LEN, HEAD_DIM, dtype=torch.float16)
             for _ in range(2)] for _ in range(NUM_LAYERS)]
    dense_deepstack = []
    for feat in deepstack:
        dense = torch.zeros(1, SEQ_LEN, HIDDEN, dtype=torch.float16)
        dense[visual_pos_masks] = feat
        dense_deepstack.append(dense)
    return {
        "input_ids": None,
        "valid_seq_len": torch.tensor([0], dtype=torch.int32),
        "lmhead_idx": torch.tensor([SEQ_LEN - 1], dtype=torch.int32),
        "rope_cos": rope_cos, "rope_sin": rope_sin, "inputs_embeds": embeds,
        "attention_mask": mask, "past_key_values": past,
        "deepstack_embeds": dense_deepstack,
    }


def test_qwen3_vl_text_wrapper_matches_hf_reference():
    """Wrapper embedding/KV match the HF text reference (mrope + deepstack)."""
    model, config = _tiny_qwen3vl()
    lang = model.model.language_model
    embeds = lang.embed_tokens(torch.randint(0, 1008, (1, SEQ_LEN)))
    pos = _mrope_position_ids(SEQ_LEN)
    visual_pos_masks = torch.zeros(1, SEQ_LEN, dtype=torch.bool)
    visual_pos_masks[0, 4:12] = True
    deepstack = [torch.randn(8, HIDDEN).to(torch.float16) for _ in range(DEEPSTACK_K)]

    with torch.no_grad():
        reference = lang(
            inputs_embeds=embeds, position_ids=pos, use_cache=True,
            visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack,
        )
        wrapper = Qwen3VlEmbeddingNnrtWrapper(
            model, config.text_config, num_deepstack=DEEPSTACK_K
        ).eval()
        out = wrapper(**_text_wrapper_inputs(lang, embeds, pos, visual_pos_masks, deepstack))

    ref_hidden = reference.last_hidden_state[0, -1].float()
    wrapper_embedding = out[0][0].float()

    rel_err = ((wrapper_embedding - ref_hidden).abs().max().item()
               / (ref_hidden.abs().max().item() + 1e-6))
    assert rel_err < 2e-2, f"embedding rel_err {rel_err:.3e}"

    _assert_text_cache(reference.past_key_values, out)


def _assert_text_cache(past_key_values, out):
    """Compare every emitted cache key and value with the HF reference."""
    for i in range(NUM_LAYERS):
        ref_key, ref_val = _cache_kv(past_key_values, i)
        out_key = out[1 + 2 * i][:, :, :SEQ_LEN, :]
        out_val = out[2 + 2 * i][:, :, :SEQ_LEN, :]
        assert torch.allclose(out_key.float(), ref_key.float(), atol=5e-3)
        assert torch.allclose(out_val.float(), ref_val.float(), atol=5e-3)


def test_qwen3_vl_vision_wrapper_matches_hf_reference():
    """Vision wrapper image_embeds/deepstack match the HF visual reference."""
    model, config = _tiny_qwen3vl()
    visual = model.model.visual
    grid_h, grid_w = IMG_SIZE // PATCH, IMG_SIZE // PATCH  # 2x2 patch grid
    grid_thw = torch.tensor([[1, grid_h, grid_w]])
    pixel_values = torch.randn(
        grid_h * grid_w,
        visual.patch_embed.in_channels * visual.patch_embed.temporal_patch_size * PATCH * PATCH,
        dtype=torch.float16,
    )

    with torch.no_grad():
        ref_embeds, ref_deepstack = visual(pixel_values, grid_thw)

        wrapper = Qwen3VlVisionWrapper(model, config.vision_config, grid_thw).eval()
        out_embeds, out_deepstack = wrapper(pixel_values)

    assert out_embeds.shape == ref_embeds.shape
    assert out_deepstack.shape == (DEEPSTACK_K, *ref_deepstack[0].shape)
    assert torch.allclose(out_embeds.float(), ref_embeds.float(), atol=5e-3), \
        f"image_embeds max diff {(out_embeds.float() - ref_embeds.float()).abs().max().item():.3e}"
    for k in range(DEEPSTACK_K):
        assert torch.allclose(
            out_deepstack[k].float(), ref_deepstack[k].float(), atol=5e-3
        ), f"deepstack[{k}] max diff {(out_deepstack[k].float() - ref_deepstack[k].float()).abs().max().item():.3e}"


def _tiny_exporter():
    """A Qwen3VlEmbeddingOnnx bound to the tiny reference model."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import Qwen3VlEmbeddingOnnx

    model, _ = _tiny_qwen3vl()
    exporter = Qwen3VlEmbeddingOnnx()
    exporter.load("", skeleton_model=model)
    return exporter


def test_qwen3_vl_text_export_traces_embedding_contract(tmp_path):
    """The traced text graph keeps /model/... scopes and the embedding contract."""
    exporter = _tiny_exporter()
    onnx_path = str(tmp_path / "qwen3_vl_embed_text.onnx")
    exporter.export_text(onnx_path, max_seq_len=MAX_SEQ_LEN, chunk_size=SEQ_LEN)

    graph = onnx.load(onnx_path).graph
    node_names = [node.name for node in graph.node]
    op_counts = {}
    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    assert any(name.startswith("/model/layers.0/self_attn/q_proj/") for name in node_names), \
        "module scope lost — GGUF loaders map by node name"
    assert any(name.startswith("/model/layers.0/self_attn/q_norm/") for name in node_names), \
        "per-head Q/K norm scope lost"
    # Per layer: 1 rotary + 2 scatter (k, v) + 2 group matmul (qk, pv) + 1
    # add-softmax.  MsRmsNorm 5 = q/k norms (2 layers) + layer0 input_layernorm
    # (fed by the graph input, unfusable) + final norm; MsAddRmsNorm 4 = the
    # other layernorms, including layer1's input fused with the deepstack Add
    # (mathematically equivalent).  Add 1 = layer0 residual feeding the
    # deepstack Add; Gather 1 = last-token pooling.
    expected = {
        "MsRotaryPosEmb": NUM_LAYERS,
        "MsScatterND": 2 * NUM_LAYERS,
        "MsGroupMatmul": 2 * NUM_LAYERS,
        "MsAddSoftmax": NUM_LAYERS,
        "MsRmsNorm": 2 * NUM_LAYERS + 1,
        "MsAddRmsNorm": 2 * NUM_LAYERS,
        "Add": DEEPSTACK_K,
        "Gather": 1,
    }
    for op_type, count in expected.items():
        assert op_counts.get(op_type, 0) == count, f"{op_type}: {op_counts.get(op_type, 0)} != {count}"

    input_names = [vi.name for vi in graph.input]
    assert "embedding_weight" not in input_names, "embedding task has no in-graph lm_head"
    assert input_names[5] == "attention_mask"
    assert input_names[6] == f"deepstack_embeds_{DEEPSTACK_K - 1}"
    assert graph.output[0].name == "embedding"
    # The legacy exporter binds input_names positionally to the flattened
    # dummy tuple; a tuple/names order mismatch silently permutes the I/O
    # (e.g. a deepstack input wired as a KV cache).  Guard the binding.
    scatter = next(node for node in graph.node if node.op_type == "MsScatterND")
    assert scatter.input[0].startswith("past_"), \
        f"MsScatterND past bound to {scatter.input[0]} (expected a past_key/val input)"
    rope = next(node for node in graph.node if node.op_type == "MsRotaryPosEmb")
    assert rope.input[2].startswith("rope_cos"), f"rope_cos bound to {rope.input[2]}"
    validate_embedding_contract(onnx_path, NUM_LAYERS,
                      num_deepstack=DEEPSTACK_K)


def test_qwen3_vl_vision_export_traces_scopes(tmp_path):
    """The traced vision graph keeps /visual/... scopes and fixed-shape I/O."""
    exporter = _tiny_exporter()
    onnx_path = str(tmp_path / "qwen3_vl_embed_vision.onnx")
    exporter.export_vision(onnx_path, image_size=IMG_SIZE)

    graph = onnx.load(onnx_path).graph
    input_names = [vi.name for vi in graph.input]
    output_names = [output.name for output in graph.output]
    assert input_names == ["pixel_values"]
    assert output_names == ["image_embeds", "deepstack_embeds"]

    node_names = [node.name for node in graph.node]
    init_names = {init.name for init in graph.initializer}
    # GGUF v.* tensors map by these node/initializer names.
    for scope in (
        "/visual/patch_embed/proj/Gemm",  # Conv3D rewritten as per-patch Linear
        "/visual/blocks.0/attn/qkv/Gemm",
        "/visual/blocks.0/attn/proj/Gemm",
        "/visual/blocks.0/norm1/LayerNormalization",
        "/visual/blocks.0/mlp/linear_fc1/Gemm",
        "/visual/merger/norm/LayerNormalization",
        "/visual/merger/linear_fc1/Gemm",
        "/visual/deepstack_merger_list.0/linear_fc1/Gemm",
    ):
        assert any(name.startswith(scope) for name in node_names), f"scope lost: {scope}"
    for init_name in (
        "visual.patch_embed.proj.weight",
        "visual.blocks.0.attn.qkv.weight",
        "visual.blocks.0.mlp.linear_fc2.weight",
        "visual.merger.linear_fc1.weight",
        "visual.deepstack_merger_list.0.norm.weight",
    ):
        assert init_name in init_names, f"initializer lost: {init_name}"
    assert any("pos_embed" in name for name in init_names), \
        "folded pos_embeds constant missing (GGUF loader recomputes it from v.position_embd)"


def test_qwen3_vl_vision_export_ms_attention(tmp_path):
    """Export attention products as Ms* kernels on both platforms.

    The plain BatchMatMul/Softmax path is gone — kirin9030's mixed-store partitioner
    rejects it, and the Ms path is validated on kirin9020 as well.
    """
    exporter = _tiny_exporter()
    onnx_path = str(tmp_path / "vision_ms.onnx")
    exporter.export_vision(onnx_path, image_size=IMG_SIZE)
    op_types = {node.op_type for node in onnx.load(onnx_path).graph.node}
    assert "MsGroupMatmul" in op_types
    assert "MsAddSoftmax" in op_types
    assert "MatMul" not in op_types
    assert "Softmax" not in op_types


def test_qwen3_vl_vision_export_rectangular_grid(tmp_path):
    """'HxW' exports a rectangular grid_thw=[[1, H/P, W/P]] vision graph."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import _parse_image_size
    from utils.export_quant import QuantizationConfig

    assert _parse_image_size(448) == (448, 448)
    assert _parse_image_size("448") == (448, 448)
    assert _parse_image_size("224x448") == (224, 448)
    with pytest.raises(ValueError):
        _parse_image_size("0x448")

    exporter = _tiny_exporter()
    onnx_path = str(tmp_path / "qwen3_vl_embed_vision_rect.onnx")
    exporter.export_vision(onnx_path, image_size="32x64")

    graph = onnx.load(onnx_path).graph
    # patch grid 2x4 (32/16 x 64/16): 8 pixel rows x in_dim (3*2*16*16=1536).
    dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    assert dims == [8, 1536], dims
    # merged grid 1x2 (2/2 x 4/2): 2 image rows.
    out_dims = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
    assert out_dims == [2, OUT_HIDDEN], out_dims
    deep_dims = [d.dim_value for d in graph.output[1].type.tensor_type.shape.dim]
    assert deep_dims == [DEEPSTACK_K, 2, OUT_HIDDEN], deep_dims

    config = exporter.build_config(
        MAX_SEQ_LEN, SEQ_LEN, QuantizationConfig(None), QuantizationConfig(None),
        "tiny", "32x64",
    )
    vision = config["architecture"]["vision"]
    assert vision["image_size"] == 32
    assert vision["image_width"] == 64


def test_qwen3_vl_full_export_with_quant(tmp_path):
    """Full orchestration (W4A16 text quant + fp16 vision) produces the contract."""
    import json

    from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import (
        export_qwen3_vl_embedding,
    )

    model, _ = _tiny_qwen3vl()
    output_dir = str(tmp_path / "out")
    config_path = export_qwen3_vl_embedding(
                      model_dir="",
                      output_dir=output_dir,
                      skeleton_model=model,
                      options=EmbeddingExportOptions(
                          max_length=MAX_SEQ_LEN,
                          chunk_size=SEQ_LEN,
                          embedding_quant="W4A16",
                          decoder_quant="W4A16",
                          vision_image_size=IMG_SIZE,
                      ),
                  )

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    assert config["task"] == "embedding"
    assert config["architecture"]["name"] == "qwen3_vl"
    assert config["architecture"]["num_deepstack"] == DEEPSTACK_K
    assert config["architecture"]["mrope_section"] == [4, 4, 4]
    assert config["architecture"]["vision"]["image_size"] == IMG_SIZE
    assert config["architecture"]["vision"]["image_token_id"] == 151655
    assert config["architecture"]["vision"]["vision_start_token_id"] == 151652
    assert config["architecture"]["vision"]["vision_end_token_id"] == 151653

    quant_onnx = onnx.load(str(tmp_path / "out" / "qwen3_vl_embed_text_quant.onnx"))
    op_types = {node.op_type for node in quant_onnx.graph.node}
    assert "MsQuant4N0Group32" in op_types, "quant kernel missing"
    validate_embedding_contract(str(tmp_path / "out" / "qwen3_vl_embed_text_quant.onnx"),
                      NUM_LAYERS, num_deepstack=DEEPSTACK_K)
    for asset in ("embedding_quant.bin", "rope_cos.bin", "rope_sin.bin",
                  "attention_mask.bin", "qwen3_vl_embed_vision.onnx",
                  "architecture.json", "generation_policy.json"):
        assert (tmp_path / "out" / asset).exists(), f"asset missing: {asset}"


def _init_arrays(model):
    """Map initializer name -> numpy array for a loaded ONNX model."""
    from onnx import numpy_helper

    return {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}


def _fake_q4_0(rows, cols, seed):
    """Shape-correct random Q4_0 blocks (mechanics-only test data)."""
    rng = np.random.default_rng(seed)
    num_blocks = rows * cols // 32
    return rng.integers(0, 256, size=num_blocks * 18, dtype=np.uint8)


def _write_tiny_gguf_pair(tmp_path, model):
    """Write a synthetic qwen3vl text GGUF + clip mmproj matching the tiny model.

    Text weights are shape-correct random Q4_0 (mechanics only); vision
    weights carry the tiny model's real fp16 values for value assertions.
    """
    return _write_tiny_text_gguf(tmp_path), _write_tiny_vision_gguf(tmp_path, model.model.visual)


def _write_tiny_text_gguf(tmp_path):
    """Write metadata and shape-correct quantized text weights."""
    from gguf import GGUFWriter
    from gguf.constants import GGMLQuantizationType

    text_gguf = str(tmp_path / "tiny_qwen3vl.gguf")
    writer = GGUFWriter(text_gguf, "qwen3vl")
    writer.add_embedding_length(HIDDEN)
    writer.add_block_count(NUM_LAYERS)
    writer.add_head_count(N_HEADS)
    writer.add_head_count_kv(KV_HEADS)
    writer.add_feed_forward_length(128)
    writer.add_key_length(HEAD_DIM)
    writer.add_rope_freq_base(5000000.0)
    writer.add_context_length(MAX_SEQ_LEN)
    writer.add_token_list(["<pad>"] * 1008)

    def q4(name, rows, cols):
        # raw_dtype treats the array shape as the *byte* shape and derives the
        # logical shape ([rows, cols]) from it — do not pass raw_shape.
        data = _fake_q4_0(rows, cols, seed=hash(name) % 2**31)
        writer.add_tensor(name, data.reshape(rows, -1),
                          raw_dtype=GGMLQuantizationType.Q4_0)

    q4("token_embd.weight", 1008, HIDDEN)
    for i in range(NUM_LAYERS):
        q4(f"blk.{i}.attn_q.weight", HIDDEN, HIDDEN)
        q4(f"blk.{i}.attn_k.weight", KV_HEADS * HEAD_DIM, HIDDEN)
        q4(f"blk.{i}.attn_v.weight", KV_HEADS * HEAD_DIM, HIDDEN)
        q4(f"blk.{i}.attn_output.weight", HIDDEN, HIDDEN)
        q4(f"blk.{i}.ffn_gate.weight", 128, HIDDEN)
        q4(f"blk.{i}.ffn_up.weight", 128, HIDDEN)
        q4(f"blk.{i}.ffn_down.weight", HIDDEN, 128)
        for stem in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
            writer.add_tensor(f"blk.{i}.{stem}.weight",
                              np.ones(HEAD_DIM if "q_norm" in stem or "k_norm" in stem else HIDDEN,
                                      dtype=np.float32))
    writer.add_tensor("output_norm.weight", np.ones(HIDDEN, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return text_gguf


def _write_tiny_vision_gguf(tmp_path, visual):
    """Write the real fp16 vision weights and deepstack metadata."""
    from gguf import GGUFWriter

    mmproj = str(tmp_path / "tiny_mmproj.gguf")
    vision = GGUFWriter(mmproj, "clip")
    vision.add_clip_has_vision_encoder(True)
    vision.add_vision_embedding_length(V_HIDDEN)
    vision.add_vision_block_count(V_DEPTH)
    vision.add_vision_head_count(V_HEADS)
    vision.add_vision_feed_forward_length(192)
    vision.add_vision_patch_size(PATCH)
    vision.add_vision_spatial_merge_size(MERGE)
    flags = [False] * V_DEPTH
    flags[1] = True  # deepstack_visual_indexes=[1]
    vision.add_array("clip.vision.is_deepstack_layers", flags)

    def f16(name, tensor):
        arr = tensor.detach().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
        vision.add_tensor(name, arr.astype(np.float16))

    f16("v.position_embd.weight", visual.pos_embed.weight)
    conv_w = visual.patch_embed.proj.weight.detach().numpy()
    f16("v.patch_embd.weight", conv_w[:, :, 0])
    f16("v.patch_embd.weight.1", conv_w[:, :, 1])
    f16("v.patch_embd.bias", visual.patch_embed.proj.bias)
    for i in range(V_DEPTH):
        block = visual.blocks[i]
        f16(f"v.blk.{i}.attn_qkv.weight", block.attn.qkv.weight)
        f16(f"v.blk.{i}.attn_qkv.bias", block.attn.qkv.bias)
        f16(f"v.blk.{i}.attn_out.weight", block.attn.proj.weight)
        f16(f"v.blk.{i}.attn_out.bias", block.attn.proj.bias)
        f16(f"v.blk.{i}.ln1.weight", block.norm1.weight)
        f16(f"v.blk.{i}.ln1.bias", block.norm1.bias)
        f16(f"v.blk.{i}.ln2.weight", block.norm2.weight)
        f16(f"v.blk.{i}.ln2.bias", block.norm2.bias)
        f16(f"v.blk.{i}.ffn_up.weight", block.mlp.linear_fc1.weight)
        f16(f"v.blk.{i}.ffn_up.bias", block.mlp.linear_fc1.bias)
        f16(f"v.blk.{i}.ffn_down.weight", block.mlp.linear_fc2.weight)
        f16(f"v.blk.{i}.ffn_down.bias", block.mlp.linear_fc2.bias)
    for name, module in (
        ("v.post_ln", visual.merger.norm),
        ("mm.0", visual.merger.linear_fc1),
        ("mm.2", visual.merger.linear_fc2),
        ("v.deepstack.1.norm", visual.deepstack_merger_list[0].norm),
        ("v.deepstack.1.fc1", visual.deepstack_merger_list[0].linear_fc1),
        ("v.deepstack.1.fc2", visual.deepstack_merger_list[0].linear_fc2),
    ):
        f16(f"{name}.weight", module.weight)
        if module.bias is not None:
            f16(f"{name}.bias", module.bias)
    vision.write_header_to_file()
    vision.write_kv_data_to_file()
    vision.write_tensors_to_file()
    vision.close()
    return mmproj


def test_qwen3_vl_pos_embed_interpolation_matches_hf():
    """The numpy interpolation port matches HF ``fast_pos_embed_interpolate``."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_gguf_loader import (
        interpolate_pos_embeds,
    )

    model, _ = _tiny_qwen3vl()
    visual = model.model.visual
    grid = torch.tensor([[1, IMG_SIZE // PATCH, IMG_SIZE // PATCH]])
    with torch.no_grad():
        reference = visual.fast_pos_embed_interpolate(grid).float().numpy()

    table = visual.pos_embed.weight.detach().numpy()
    ours = interpolate_pos_embeds(
        table, IMG_SIZE // PATCH, IMG_SIZE // PATCH, MERGE,
        int(2304 ** 0.5),
    ).astype(np.float32)
    assert ours.shape == reference.shape
    assert np.allclose(ours, reference, atol=2e-3), \
        f"max diff {np.abs(ours - reference).max():.3e}"


def _expected_vision_weights(visual):
    """Collect reference linear weights by their ONNX initializer names."""

    def np_(tensor):
        return tensor.detach().numpy()

    expected = {"visual.patch_embed.proj.weight":
                np_(visual.patch_embed.proj.weight).reshape(
                    visual.patch_embed.proj.weight.shape[0], -1)}
    for i in range(V_DEPTH):
        block = visual.blocks[i]
        expected[f"visual.blocks.{i}.attn.qkv.weight"] = np_(block.attn.qkv.weight)
        expected[f"visual.blocks.{i}.attn.proj.weight"] = np_(block.attn.proj.weight)
        expected[f"visual.blocks.{i}.mlp.linear_fc1.weight"] = np_(block.mlp.linear_fc1.weight)
        expected[f"visual.blocks.{i}.mlp.linear_fc2.weight"] = np_(block.mlp.linear_fc2.weight)
    expected["visual.merger.linear_fc1.weight"] = np_(visual.merger.linear_fc1.weight)
    expected["visual.merger.linear_fc2.weight"] = np_(visual.merger.linear_fc2.weight)
    for idx, mod in enumerate(visual.deepstack_merger_list):
        expected[f"visual.deepstack_merger_list.{idx}.linear_fc1.weight"] = np_(mod.linear_fc1.weight)
        expected[f"visual.deepstack_merger_list.{idx}.linear_fc2.weight"] = np_(mod.linear_fc2.weight)

    return expected


def _assert_dense_vision_weights(model, vision_out):
    """Verify dense vision projections, positions and normalization weights."""
    # Real fp16 vision weights land in the right initializers.
    inits = _init_arrays(onnx.load(vision_out))

    def by_prefix(prefix):
        return {n: a for n, a in inits.items() if n.startswith(prefix)}

    qkv = by_prefix("visual.blocks.0.attn.qkv.weight")
    assert qkv, "qkv initializer missing"
    expected = model.model.visual.blocks[0].attn.qkv.weight.detach().numpy().astype(np.float16)
    # The exporter-normalized graph folds linears as MatMul: weight [in, out].
    assert all(np.array_equal(arr, expected.T) for arr in qkv.values())

    pos = by_prefix("visual.pos_embeds")
    assert pos, "pos_embeds initializer missing"
    from models.qwen3_vl_embedding.qwen3_vl_embedding_gguf_loader import (
        interpolate_pos_embeds,
    )
    expected_pos = interpolate_pos_embeds(
        model.model.visual.pos_embed.weight.detach().numpy(),
        IMG_SIZE // PATCH, IMG_SIZE // PATCH, MERGE, int(2304 ** 0.5),
    )
    assert all(np.array_equal(arr, expected_pos) for arr in pos.values())

    conv_w = by_prefix("visual.patch_embed.proj.weight")
    assert conv_w, "patch conv weight missing"
    expected_conv = model.model.visual.patch_embed.proj.weight.detach().numpy().astype(np.float16)
    # The per-patch Linear weight flattened from [O, C, T, P, P], folded to
    # MatMul's [C*T*P*P, O] by the exporter normalization.
    expected_conv = expected_conv.reshape(expected_conv.shape[0], -1)
    assert all(np.array_equal(arr, expected_conv.T) for arr in conv_w.values())

    deepstack_fc1 = by_prefix("visual.deepstack_merger_list.0.linear_fc1.weight")
    assert deepstack_fc1, "deepstack fc1 initializer missing"
    expected_ds = model.model.visual.deepstack_merger_list[0].linear_fc1.weight.detach().numpy().astype(np.float16)
    assert all(np.array_equal(arr, expected_ds.T) for arr in deepstack_fc1.values())

    # LN weights land (fp16, untransposed) on the fused MsLayerNorm inputs.
    ln1 = by_prefix("visual.blocks.0.norm1.weight")
    assert ln1, "norm1 initializer missing"
    expected_ln = model.model.visual.blocks[0].norm1.weight.detach().numpy().astype(np.float16)
    assert all(np.array_equal(arr, expected_ln) for arr in ln1.values())


def _assert_quantized_vision_weights(model, vision_q):
    """Verify each packed vision initializer against direct quantization."""
    qmodel = onnx.load(vision_q)
    qnodes = [n for n in qmodel.graph.node if n.op_type == "MsQuant4N0Group32"]
    assert qnodes, "no MatMul_quant nodes in the W4A16 vision skeleton"
    qinits = _init_arrays(qmodel)
    from mslite_llm_ops.ms_quant4_n0_group32 import MsQuant4N0Group32 as MQ

    expected = _expected_vision_weights(model.model.visual)

    seen = set()
    for node in qnodes:
        stem = node.input[1][: -len("_quant")]
        assert stem in expected, f"unexpected quant initializer {stem}"
        seen.add(stem)
        ref = expected[stem].astype(np.float32)
        blob = MQ.quantize_weight_g32_4bit(np.ascontiguousarray(ref.T))
        assert np.array_equal(qinits[node.input[1]], blob), f"{stem}: NZF blob mismatch"
    assert seen == set(expected), f"uncovered quant weights: {set(expected) - seen}"


def _assert_vision_biases(visual, vision_path):
    """Verify real biases; only zeros may be folded after weight injection."""
    expected = {f"visual.{name}": tensor.detach().numpy()
                for name, tensor in visual.named_parameters() if name.endswith(".bias")}
    model = onnx.load(vision_path)
    initializers = _init_arrays(model)
    seen = set()
    for node in model.graph.node:
        if node.name.endswith("/Add_bias"):
            bias_input = 1
        elif node.op_type == "MsLayerNorm":
            bias_input = 2
        else:
            continue
        name = node.name.rsplit("/", 1)[0].strip("/").replace("/", ".") + ".bias"
        np.testing.assert_array_equal(initializers[node.input[bias_input]], expected[name])
        seen.add(name)
    for name in set(expected) - seen:
        assert not np.any(expected[name]), f"missing nonzero bias: {name}"


@pytest.mark.parametrize("nonzero_bias", [False, True])
def test_qwen3_vl_gguf_injection_resolves_maps(tmp_path, nonzero_bias):
    """GGUF pair injection resolves every map key and injects real values."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import (
        export_qwen3_vl_embedding,
    )
    from models.qwen3_vl_embedding.qwen3_vl_embedding_gguf_loader import (
        gguf_loader,
    )

    model, _ = _tiny_qwen3vl()
    if nonzero_bias:
        _set_nonzero_vision_biases(model.model.visual)
    text_gguf, mmproj = _write_tiny_gguf_pair(tmp_path, model)

    # Metadata-driven skeleton reproduces the tiny architecture.
    skeleton = _validated_gguf_skeleton(text_gguf, mmproj)

    out_dir = tmp_path / "skeleton"
    export_qwen3_vl_embedding(
        model_dir="",
        output_dir=str(out_dir),
        skeleton_model=skeleton,
        options=EmbeddingExportOptions(
            max_length=MAX_SEQ_LEN,
            chunk_size=SEQ_LEN,
            embedding_quant="W4A16",
            decoder_quant="W4A16",
            vision_image_size=IMG_SIZE,
        ),
    )

    text_out = str(tmp_path / "text_gguf.onnx")
    vision_out = str(tmp_path / "vision_gguf.onnx")
    gguf_loader(
        EmbeddingWeightRequest(
            gguf_path=text_gguf,
            mmproj_path=mmproj,
            onnx_input_path=str(out_dir / "qwen3_vl_embed_text_quant.onnx"),
            vision_onnx_input_path=str(out_dir / "qwen3_vl_embed_vision.onnx"),
            onnx_output_path=text_out,
            vision_onnx_output_path=vision_out,
            embedding_weight_save_path=str(tmp_path / "embedding_quant.bin"),
            layers=NUM_LAYERS,
            deepstack_visual_indexes=[1],
            grid_h=IMG_SIZE // PATCH,
            grid_w=IMG_SIZE // PATCH,
            merge_size=MERGE,
            num_grid_per_side=int(2304 ** 0.5),
        ),
    )
    validate_embedding_contract(text_out, NUM_LAYERS,
                      num_deepstack=DEEPSTACK_K)

    _assert_dense_vision_weights(model, vision_out)
    _assert_vision_biases(model.model.visual, vision_out)

    # W4A16 vision skeleton (the CLI GGUF path): every MatMul_quant blob must
    # equal the direct group-32 quantization of the real mmproj weight.
    out_dir_q = tmp_path / "skeleton_quant"
    export_qwen3_vl_embedding(
        model_dir="",
        output_dir=str(out_dir_q),
        skeleton_model=skeleton,
        options=EmbeddingExportOptions(
            max_length=MAX_SEQ_LEN,
            chunk_size=SEQ_LEN,
            embedding_quant="W4A16",
            decoder_quant="W4A16",
            vision_image_size=IMG_SIZE,
            vision_quant="W4A16",
        ),
    )
    vision_q = str(tmp_path / "vision_gguf_q.onnx")
    gguf_loader(
        EmbeddingWeightRequest(
            gguf_path=text_gguf,
            mmproj_path=mmproj,
            onnx_input_path=str(out_dir_q / "qwen3_vl_embed_text_quant.onnx"),
            vision_onnx_input_path=str(out_dir_q / "qwen3_vl_embed_vision_quant.onnx"),
            onnx_output_path=str(tmp_path / "text_gguf_q.onnx"),
            vision_onnx_output_path=vision_q,
            embedding_weight_save_path=str(tmp_path / "embedding_quant2.bin"),
            layers=NUM_LAYERS,
            deepstack_visual_indexes=[1],
            grid_h=IMG_SIZE // PATCH,
            grid_w=IMG_SIZE // PATCH,
            merge_size=MERGE,
            num_grid_per_side=int(2304 ** 0.5),
        ),
    )
    _assert_quantized_vision_weights(model, vision_q)
    _assert_vision_biases(model.model.visual, vision_q)


def _set_nonzero_vision_biases(visual):
    """Give every bias a distinct nonzero value to verify bias injection."""
    with torch.no_grad():
        for index, (name, parameter) in enumerate(visual.named_parameters()):
            if name.endswith(".bias"):
                parameter.fill_((index + 1) / 128)


def _validated_gguf_skeleton(text_gguf, mmproj):
    """Check that metadata-driven construction preserves the tiny architecture."""
    from models.qwen3_vl_embedding.qwen3_vl_embedding_gguf_loader import build_skeleton_from_gguf

    skeleton, config = build_skeleton_from_gguf(text_gguf, mmproj)
    assert config.text_config.num_hidden_layers == NUM_LAYERS
    assert config.text_config.hidden_size == HIDDEN
    assert config.vision_config.deepstack_visual_indexes == [1]
    assert config.vision_config.num_position_embeddings == 2304
    return skeleton


def test_msl_pack_with_vision_graph(tmp_path):
    """The dual-graph package carries text and vision graphs plus both omcs."""
    from utils.msl_pack import build_single_file_msl, unpack

    def fake_asset(name, size=8):
        path = tmp_path / name
        path.write_bytes(b"\x01" * size)
        return str(path)

    architecture = {
        "task": "embedding", "num_layers": NUM_LAYERS,
        "hidden_size": HIDDEN, "num_kv_heads": KV_HEADS, "num_heads": N_HEADS,
        "head_dim": HEAD_DIM, "vocab_size": 1008, "num_deepstack": DEEPSTACK_K,
        "mrope_section": [24, 20, 20],
        "name": "qwen3_vl",
        "embedding_instruction": "Represent the user's input.",
        "vision": {
            "image_size": IMG_SIZE, "image_width": IMG_SIZE, "patch_size": PATCH,
            "temporal_patch_size": 2, "spatial_merge_size": MERGE,
            "in_channels": 3, "image_token_id": 151655,
            "vision_start_token_id": 151652, "vision_end_token_id": 151653,
        },
    }
    msl = str(tmp_path / "tiny.msl")
    from utils.msl_pack import SingleFileMslRequest
    build_single_file_msl(SingleFileMslRequest(
        omc_path=fake_asset("text.omc", 16),
        vocab_path=fake_asset("vocab.bin"),
        embedding_path=fake_asset("embedding.bin"),
        rope_cos=fake_asset("rope_cos.bin"),
        rope_sin=fake_asset("rope_sin.bin"),
        attention_mask=fake_asset("attention_mask.bin"),
        architecture=architecture,
        npu_config={"max_length": 64, "chunk_size": 32, "embedding_quant": False,
                    "scale_gp_size": 32},
        generation_policy={"stop_token_ids": []},
        package_name="tiny",
        output_path=msl,
        external_weight_path=fake_asset("SubGraph_0.weight", 16),
        vision_omc_path=fake_asset("vision.omc", 16),
        vision_external_weight_path=fake_asset("vision_SubGraph_0.weight", 16),
        task="embedding",
    ))

    out_dir = tmp_path / "unpacked"
    manifest = unpack(msl, str(out_dir))
    assert manifest["model"]["task"] == "embedding"

    graphs = {graph["id"]: graph for graph in manifest["graphs"]}
    text, vision = graphs["text"], graphs["vision"]
    # Deepstack repeat count surfaces as a graph dim on both graphs.
    assert text["dims"]["num_deepstack"] == DEEPSTACK_K
    assert vision["dims"]["num_deepstack"] == DEEPSTACK_K
    assert text["options"]["rope_type"] == "mrope"
    assert text["options"]["mrope_section"] == [24, 20, 20]
    assert manifest["model"]["name"] == "qwen3_vl"

    # Vision geometry travels on the vision graph's image input.
    image = next(inp for inp in vision["inputs"] if inp.get("image"))["image"]
    assert image["height"] == IMG_SIZE
    assert image["width"] == IMG_SIZE
    assert image["patch_size"] == PATCH
    assert image["spatial_merge_size"] == MERGE

    # Image delimiter tokens and the default instruction live in the pipeline.
    pipeline = manifest["pipelines"][0]
    assert pipeline["request"]["instruction"] == "Represent the user's input."
    tokens = pipeline["request"]["image_tokens"]
    assert tokens["image"] == 151655
    assert tokens["vision_start"] == 151652
    assert tokens["vision_end"] == 151653

    # Both omcs and their weight blobs are addressable by the names the graphs use.
    assert text["file"] == "npu_offline/text.omc"
    assert vision["file"] == "npu_offline/vision.omc"
    assert text["weights"] == "weights/SubGraph_0.weight"
    assert vision["weights"] == "vision_weights/SubGraph_0.weight"
    assert (out_dir / text["file"]).exists()
    assert (out_dir / vision["file"]).exists()
    assert (out_dir / "weights" / "SubGraph_0.weight").exists()
    assert (out_dir / "vision_weights" / "SubGraph_0.weight").exists()
