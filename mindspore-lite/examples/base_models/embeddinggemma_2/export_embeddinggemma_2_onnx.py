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

"""Export EmbeddingGemma 2 text/vision/audio encoders to ONNX.

The exported graphs follow the fixed shapes of the 10-second audio deployment case
(`input_features [1, 999, 128]` -> 250 audio soft tokens):

  text  : input_ids [1, 512], attention_mask [1, 512],
          image_embeds [280, 512], audio_embeds [250, 512] -> embeddings [1, 768]
  vision: pixel_values [1, 2520, 768], image_position_ids [1, 2520, 2]
          -> image_embeds [1, 280, 512]
  audio : input_features [1, 999, 128], input_features_mask [1, 999]
          -> audio_embeds [1, 250, 512]

With `--fuse-asr` the exporter instead emits a single model for the ASR deployment case,
where the text request is fixed:

  asr   : input_features [1, 999, 128], input_features_mask [1, 999] -> embeddings [1, 768]

The fixed request (`--asr-text`, `Transcribe the spoken sentence. <|audio|>` by default) is
tokenized once with a 10 s dummy waveform, so the 250 audio placeholders sit at fixed
positions, and the token ids / attention mask are baked into the graph as constants. The
audio tower, soft-token injection, text backbone, mean pooling and L2 normalization all run
inside the single graph.

The text encoder injects the image/audio soft tokens at the placeholder positions
(`image_token_id` / `audio_token_id`), runs the bidirectional Gemma text backbone and
performs mean pooling. Soft tokens past the number of placeholders in a request are
ignored, so a text-only request simply passes all-zero soft-token blocks.

For the three-tower export L2 normalization is intentionally kept outside ONNX (numpy) to
match the SentenceTransformers pipeline and to avoid ReduceL2 compatibility issues in the
Ascend graph compiler. The fused ASR graph computes the same normalization with primitive
Mul/ReduceSum/Sqrt/Div nodes.
"""

import argparse
import os

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx.external_data_helper import convert_model_to_external_data
from PIL import Image
from transformers import AutoModel, AutoProcessor, masking_utils
from transformers.models.gemma4 import modeling_gemma4

POOLING_KERNEL_SQUARED = 3**2  # Gemma 4 vision pooling kernel size
VISION_PATCHES = 2520
IMAGE_SOFT_TOKENS = VISION_PATCHES // POOLING_KERNEL_SQUARED  # 280
AUDIO_FRAMES = 999  # 10.000 s at 16 kHz -> 999 mel frames
AUDIO_SOFT_TOKENS = 250  # 999 frames -> two stride-2 subsampling layers -> 250 tokens
AUDIO_MEL_BINS = 128
AUDIO_SAMPLE_RATE = 16000
AUDIO_SAMPLES = 160000  # 10.000 s
TEXT_HIDDEN_SIZE = 512


def _extract_block_context_static(self, hidden_states):
    """Static-shape replacement for `unfold`, which the legacy ONNX exporter cannot trace."""
    seq_len = hidden_states.shape[1]
    padded = F.pad(
        hidden_states,
        (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon + self.chunk_size - 1),
    )
    num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
    windows = [
        padded[:, i * self.chunk_size : i * self.chunk_size + self.context_size]
        for i in range(num_blocks)
    ]
    return torch.stack(windows, dim=1)


def _causal_conv1d_fp32(self, x):
    """Run the depthwise causal conv in float32 (see `_patch_gemma4_for_export`)."""
    padded = F.pad(x, (self.left_pad, 0))
    out = torch.conv1d(
        padded.float(), self.weight.float(), None,
        self.stride, 0, self.dilation, self.groups,
    )
    return out.to(x.dtype)


def _patch_gemma4_for_export():
    """Apply the tracing workarounds needed by the Gemma 4 audio tower.

    1. The audio tower always ANDs its sliding-window mask with the padding mask, which makes
       `create_bidirectional_mask` take the `vmap` path; `vmap` cannot be traced by the legacy
       exporter. Forcing the broadcast path builds the same mask without `vmap`.
    2. `Gemma4AudioAttention._extract_block_context` relies on `Tensor.unfold`, whose ONNX export
       needs a statically inferred input shape. Slicing static windows and stacking them is
       numerically identical and traceable.
    3. The depthwise causal Conv1d (groups=hidden_size, kernel 5) is miscompiled by the Ascend
       bf16 graph compiler: its output is uncorrelated with the reference (cosine 0.005), while
       the same op in fp32 is exact. Casting the activations and weights to float32 keeps the
       graph accurate; in the fp32 export both casts are no-ops.
    """
    eager_mask = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["eager"]

    def eager_mask_no_vmap(**kwargs):
        """Force the broadcast (non-vmap) mask builder."""
        kwargs["use_vmap"] = False
        return eager_mask(**kwargs)

    masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["eager"] = eager_mask_no_vmap
    setattr(
        modeling_gemma4.Gemma4AudioAttention,
        "_extract_block_context",
        _extract_block_context_static,
    )
    modeling_gemma4.Gemma4AudioCausalConv1d.forward = _causal_conv1d_fp32


def _inject_soft_tokens(inputs_embeds, token_mask, soft_tokens):
    """Scatter soft tokens into the placeholder positions of one modality (left to right)."""
    select = token_mask[0]
    select_int = select.long()
    # Multiplying by the mask keeps non-placeholder indices at 0 without a Clip, which the
    # Ascend bf16 graph compiler rejects when it sees mismatched int/float constants.
    source_index = (torch.cumsum(select_int, dim=0) - 1) * select_int
    gathered = soft_tokens[source_index].unsqueeze(0).to(inputs_embeds.dtype)
    return torch.where(select.view(1, -1, 1), gathered, inputs_embeds)


class TextEmbeddingWrapper(torch.nn.Module):
    """Language model + image/audio soft-token injection + mean pooling."""

    def __init__(self, model, image_token_id, audio_token_id, pad_token_id):
        """Keep only the submodules required by the exported graph."""
        super().__init__()
        self.language_model = model.language_model
        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)
        self.pad_token_id = int(pad_token_id)

    def forward(self, input_ids, attention_mask, image_embeds, audio_embeds):
        """Return mean-pooled sentence embeddings in the 768-d text space."""
        image_mask = input_ids == self.image_token_id
        audio_mask = input_ids == self.audio_token_id
        multimodal_mask = image_mask | audio_mask

        llm_input_ids = torch.where(multimodal_mask, self.pad_token_id, input_ids)
        inputs_embeds = self.language_model.embed_tokens(llm_input_ids)
        inputs_embeds = _inject_soft_tokens(inputs_embeds, image_mask, image_embeds)
        inputs_embeds = _inject_soft_tokens(inputs_embeds, audio_mask, audio_embeds)

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1)


class VisionEmbeddingWrapper(torch.nn.Module):
    """Gemma 4 vision tower + projection into the text hidden space (no padding stripping)."""

    def __init__(self, model):
        """Reuse the parent model's vision submodules so weights stay shared."""
        super().__init__()
        self.patch_embedder = model.vision_tower.patch_embedder
        self.encoder = model.vision_tower.encoder
        self.pooler = model.vision_tower.pooler
        self.embed_vision = model.embed_vision

    def forward(self, pixel_values, pixel_position_ids):
        """Return pooled image soft tokens with shape [batch, 280, 512]."""
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        outputs = self.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,
            pixel_position_ids=pixel_position_ids,
        )
        output_length = pixel_values.shape[-2] // POOLING_KERNEL_SQUARED
        soft_tokens, _ = self.pooler(
            outputs.last_hidden_state,
            pixel_position_ids,
            padding_positions,
            output_length=output_length,
        )
        # The pooler always returns float32 (the sqrt(hidden_size) scaling would overflow fp16);
        # the upstream vision tower casts back to the working dtype before the embedder, and so
        # must we, otherwise the bf16 projection weight and the fp32 activations clash.
        return self.embed_vision(inputs_embeds=soft_tokens.to(inputs_embeds.dtype))


class AudioEmbeddingWrapper(torch.nn.Module):
    """Gemma 4 audio tower + projection into the text hidden space."""

    def __init__(self, model):
        """Reuse the parent model's audio submodules so weights stay shared."""
        super().__init__()
        self.audio_tower = model.audio_tower
        self.embed_audio = model.embed_audio

    def forward(self, input_features, input_features_mask):
        """Return audio soft tokens with shape [batch, 250, 512]."""
        outputs = self.audio_tower(
            input_features, attention_mask=input_features_mask.bool(), return_dict=True
        )
        return self.embed_audio(inputs_embeds=outputs.last_hidden_state.to(input_features.dtype))


class AsrEmbeddingWrapper(torch.nn.Module):
    """Fixed text request + audio tower fused into one [1, 768] embedding model."""

    def __init__(self, model, input_ids, attention_mask, audio_token_id, pad_token_id):
        """Bake the tokenized fixed request into buffers and keep the audio/text submodules."""
        super().__init__()
        self.audio_tower = model.audio_tower
        self.embed_audio = model.embed_audio
        self.language_model = model.language_model
        self.audio_token_id = int(audio_token_id)
        self.pad_token_id = int(pad_token_id)

        audio_placeholders = input_ids == self.audio_token_id
        llm_input_ids = np.where(audio_placeholders, self.pad_token_id, input_ids)
        # The request is fixed, so its embedding table lookups are constants. Baking them in
        # drops the 262k x 512 embedding table from the graph and keeps the fp32 fused model
        # below the 2 GB protobuf limit of the Ascend OM builder.
        with torch.no_grad():
            inputs_embeds = model.language_model.embed_tokens(torch.from_numpy(llm_input_ids))
        self.register_buffer("inputs_embeds", inputs_embeds)
        self.register_buffer("attention_mask", torch.from_numpy(attention_mask))
        self.register_buffer("audio_placeholders", torch.from_numpy(audio_placeholders))

    def forward(self, input_features, input_features_mask):
        """Run the audio tower, inject its soft tokens and pool the text backbone output."""
        audio_outputs = self.audio_tower(
            input_features, attention_mask=input_features_mask.bool(), return_dict=True
        )
        audio_embeds = self.embed_audio(
            inputs_embeds=audio_outputs.last_hidden_state.to(input_features.dtype)
        )

        inputs_embeds = _inject_soft_tokens(
            self.inputs_embeds, self.audio_placeholders, audio_embeds[0]
        )

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=self.attention_mask,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        mask = self.attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = ((hidden_states * mask).sum(dim=1) / mask.sum(dim=1)).float()
        # Decomposed L2 normalization; ReduceL2 is rejected by the Ascend graph compiler.
        norm = torch.sqrt((pooled * pooled).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
        return pooled / norm


def _parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Export EmbeddingGemma 2 to ONNX")
    parser.add_argument("--model-dir", default="google/embeddinggemma-2",
                        help="local model directory or hub id")
    parser.add_argument("--output-dir", default="./outputs", help="ONNX output directory")
    parser.add_argument("--max-length", type=int, default=512, help="fixed text sequence length")
    parser.add_argument("--device", default="cpu", help="export device (cpu recommended)")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                        help="model dtype; bf16 halves the weights and uses the Ascend bf16 path")
    parser.add_argument("--skip-vision", action="store_true", help="skip the vision encoder")
    parser.add_argument("--skip-audio", action="store_true", help="skip the audio encoder")
    parser.add_argument("--fuse-asr", action="store_true",
                        help="export only the fused ASR model (fixed text + audio -> [1, 768])")
    parser.add_argument("--asr-text", default="Transcribe the spoken sentence. <|audio|>",
                        help="fixed text request baked into the fused ASR model")
    return parser.parse_args()


def _make_text_dummies(max_length, float_dtype):
    """Build a fixed-shape text-only dummy input (no placeholders)."""
    input_ids = torch.arange(3, 3 + max_length, dtype=torch.long).unsqueeze(0) % 2000
    attention_mask = torch.ones((1, max_length), dtype=torch.long)
    image_embeds = torch.zeros((IMAGE_SOFT_TOKENS, TEXT_HIDDEN_SIZE), dtype=float_dtype)
    audio_embeds = torch.zeros((AUDIO_SOFT_TOKENS, TEXT_HIDDEN_SIZE), dtype=float_dtype)
    return input_ids, attention_mask, image_embeds, audio_embeds


def _make_vision_dummies(processor, float_dtype):
    """Build fixed-shape vision dummies using the model's own image processor."""
    image = Image.new("RGB", (224, 224), "white")
    features = processor(images=image, return_tensors="pt")
    return features["pixel_values"].to(float_dtype), features["image_position_ids"]


def _make_audio_dummies(float_dtype):
    """Build a fixed-shape 10 s audio dummy (999 mel frames, all valid)."""
    input_features = torch.zeros((1, AUDIO_FRAMES, AUDIO_MEL_BINS), dtype=float_dtype)
    input_features_mask = torch.ones((1, AUDIO_FRAMES), dtype=torch.long)
    return input_features, input_features_mask


def _make_asr_text_inputs(processor, asr_text, max_length, audio_token_id):
    """Tokenize the fixed ASR request, expanding <|audio|> for a 10 s clip."""
    if "<|audio|>" not in asr_text:
        raise ValueError(f"--asr-text must contain <|audio|>, got {asr_text!r}")
    encoded = processor(
        text=[asr_text],
        audio=[np.zeros(AUDIO_SAMPLES, dtype=np.float32)],
        sampling_rate=AUDIO_SAMPLE_RATE,
        text_kwargs={"padding": "max_length", "truncation": True, "max_length": max_length},
        return_tensors="np",
    )
    input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
    attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
    num_audio = int((input_ids == int(audio_token_id)).sum())
    print(f"fused ASR request: {int(attention_mask.sum())} valid tokens, "
          f"{num_audio} audio placeholders")
    if input_ids.shape != (1, max_length):
        raise RuntimeError(f"unexpected fused ASR token shape {input_ids.shape}")
    if num_audio != AUDIO_SOFT_TOKENS:
        raise RuntimeError(f"expected {AUDIO_SOFT_TOKENS} audio placeholders, got {num_audio}")
    return input_ids, attention_mask


def _export(wrapper, dummy_inputs, output_dir, name):
    """Run the legacy ONNX exporter with fixed shapes and external weights."""
    output_path = os.path.join(output_dir, f"{name}.onnx")
    os.makedirs(output_dir, exist_ok=True)
    # A previous run leaves `<name>.data` behind; loading it while re-exporting would
    # duplicate every weight inside the new external data file.
    for stale in (output_path, os.path.splitext(output_path)[0] + ".data"):
        if os.path.exists(stale):
            os.remove(stale)
    with torch.no_grad():
        torch.onnx.utils.export(
            wrapper,
            tuple(dummy_inputs),
            output_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=False,
            input_names=wrapper.input_names,
            output_names=wrapper.output_names,
        )
    _fix_bfloat16_cast_types(output_path)
    _make_external_data(output_path)
    print(f"exported {name}: {output_path}")
    return output_path


def _fix_bfloat16_cast_types(onnx_path):
    """Repair the Cast nodes the legacy exporter labels with an invalid target type.

    The exporter's type-promotion pass writes `torch.onnx._type_utils.JitScalarType.BFLOAT16`
    (15) instead of `onnx.TensorProto.DataType.BFLOAT16` (16), which makes converter_lite
    reject the graph as `unsupported onnx data type: 15`. A Cast to 15 (= COMPLEX128) never
    appears legitimately in these encoders, so rewriting 15 -> 16 is unambiguous.
    """
    data_type = onnx.TensorProto.DataType
    onnx_model = onnx.load_model(onnx_path, load_external_data=True)
    fixed = 0
    for node in onnx_model.graph.node:
        if node.op_type != "Cast":
            continue
        for attribute in node.attribute:
            if attribute.name == "to" and attribute.i == data_type.COMPLEX128:
                attribute.i = data_type.BFLOAT16
                fixed += 1
    if fixed:
        onnx.save_model(onnx_model, onnx_path)
        print(f"fixed {fixed} Cast node(s) with an invalid bf16 target dtype in {onnx_path}")


def _make_external_data(onnx_path):
    """Move large initializers into a single sibling .data file."""
    onnx_model = onnx.load_model(onnx_path, load_external_data=True)
    data_name = os.path.basename(onnx_path).replace(".onnx", ".data")
    convert_model_to_external_data(
        onnx_model,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    onnx.save_model(onnx_model, onnx_path)


def _export_text(model, args, float_dtype):
    """Export the text encoder with a fixed [1, max_length] shape."""
    config = model.config
    wrapper = TextEmbeddingWrapper(
        model, config.image_token_id, config.audio_token_id, config.text_config.pad_token_id
    )
    wrapper.input_names = ["input_ids", "attention_mask", "image_embeds", "audio_embeds"]
    wrapper.output_names = ["embeddings"]
    dummies = tuple(tensor.to(args.device) for tensor in
                    _make_text_dummies(args.max_length, float_dtype))
    return _export(wrapper.to(args.device).eval(), dummies, args.output_dir, "text")


def _export_vision(model, processor, args, float_dtype):
    """Export the vision encoder with fixed 2520-patch input."""
    wrapper = VisionEmbeddingWrapper(model)
    wrapper.input_names = ["pixel_values", "image_position_ids"]
    wrapper.output_names = ["image_embeds"]
    dummies = tuple(tensor.to(args.device) for tensor in
                    _make_vision_dummies(processor, float_dtype))
    return _export(wrapper.to(args.device).eval(), dummies, args.output_dir, "vision")


def _export_audio(model, args, float_dtype):
    """Export the audio encoder with fixed 999-frame input."""
    wrapper = AudioEmbeddingWrapper(model)
    wrapper.input_names = ["input_features", "input_features_mask"]
    wrapper.output_names = ["audio_embeds"]
    dummies = tuple(tensor.to(args.device) for tensor in _make_audio_dummies(float_dtype))
    return _export(wrapper.to(args.device).eval(), dummies, args.output_dir, "audio")


def _export_asr(model, processor, args, float_dtype):
    """Export the fused ASR model: fixed text request + audio -> [1, 768]."""
    config = model.config
    input_ids, attention_mask = _make_asr_text_inputs(
        processor, args.asr_text, args.max_length, config.audio_token_id
    )
    wrapper = AsrEmbeddingWrapper(
        model, input_ids, attention_mask, config.audio_token_id, config.text_config.pad_token_id
    )
    wrapper.input_names = ["input_features", "input_features_mask"]
    wrapper.output_names = ["embeddings"]
    dummies = tuple(tensor.to(args.device) for tensor in _make_audio_dummies(float_dtype))
    return _export(wrapper.to(args.device).eval(), dummies, args.output_dir, "asr")


def _check_input_shapes():
    """Fail fast if the upstream constants no longer match the checkpoint layout."""
    assert VISION_PATCHES % POOLING_KERNEL_SQUARED == 0, "vision patch count must be divisible by 9"
    assert (AUDIO_FRAMES + 2 - 3) // 2 + 1 == 500, "unexpected first audio subsampling length"
    assert (500 + 2 - 3) // 2 + 1 == AUDIO_SOFT_TOKENS, "unexpected audio soft token count"
    print(f"vision soft tokens per image: {IMAGE_SOFT_TOKENS}")
    print(f"audio frames: {AUDIO_FRAMES}, audio soft tokens: {AUDIO_SOFT_TOKENS}")


def main():
    """Export all requested components and print the resulting file tree."""
    args = _parse_args()
    _check_input_shapes()
    _patch_gemma4_for_export()
    float_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    print(f"loading {args.model_dir} in {args.dtype} for ONNX export")
    model = AutoModel.from_pretrained(args.model_dir, dtype=float_dtype, attn_implementation="eager")
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_dir)

    if args.fuse_asr:
        outputs = [_export_asr(model, processor, args, float_dtype)]
    else:
        outputs = [_export_text(model, args, float_dtype)]
        if not args.skip_vision:
            outputs.append(_export_vision(model, processor, args, float_dtype))
        if not args.skip_audio:
            outputs.append(_export_audio(model, args, float_dtype))

    print("\nexport completed:")
    for path in outputs:
        print(f"  {path}  ({os.path.getsize(path) / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
