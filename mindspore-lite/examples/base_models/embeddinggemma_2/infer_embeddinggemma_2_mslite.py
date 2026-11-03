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

"""Infer EmbeddingGemma 2 with MindSpore Lite on Ascend/CPU.

The script has two modes.

Three-graph mode (default) loads the MindIR models produced by `converter_lite` from
`export_embeddinggemma_2_onnx.py`:

  - vision model: `pixel_values [1, 2520, 768]`, `image_position_ids [1, 2520, 2]`
                  -> `image_embeds [1, 280, 512]`
  - audio model:  `input_features [1, 999, 128]`, `input_features_mask [1, 999]`
                  -> `audio_embeds [1, 250, 512]`
  - text model:   `input_ids [1, 512]`, `attention_mask [1, 512]`,
                  `image_embeds [280, 512]`, `audio_embeds [250, 512]`
                  -> `embeddings [1, 768]`

Only the first N rows of a tower output are valid, where N is the number of placeholders
the processor expands in the prompt; the remaining rows are padding and are dropped before
they are fed to the text model.

Fused ASR mode (`--asr-model`) loads a single `asr.mindir` produced by
`export_embeddinggemma_2_onnx.py --fuse-asr`. The fixed text request is baked into the
graph, so only the audio clip is needed:

  input_features [1, 999, 128], input_features_mask [1, 999] -> embeddings [1, 768]

The audio tower is fixed to 999 mel frames (10.000 s at 16 kHz), so the waveform is always
padded/truncated to 160000 samples. Preprocessing uses numpy/PIL/soundfile and the HuggingFace
processor only (no torch), and L2 normalization stays on the host, matching the ONNX and
SentenceTransformers pipelines. Batch size is fixed to 1 by the export.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from io import BytesIO

import numpy as np
from PIL import Image

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

try:
    import soundfile
except ImportError:
    soundfile = None

try:
    import mindspore_lite as mslite
except ImportError:
    print("Error: mindspore_lite not installed.")
    sys.exit(1)

try:
    from transformers import AutoConfig, AutoProcessor
except ImportError:
    print("Error: transformers not installed.")
    sys.exit(1)

AUDIO_SAMPLE_RATE = 16000
AUDIO_SAMPLES = 160000  # 10.000 s -> 999 mel frames

_MSLITE_NP_DTYPE = {
    "BOOL": np.bool_,
    "INT8": np.int8,
    "INT16": np.int16,
    "INT32": np.int32,
    "INT64": np.int64,
    "UINT8": np.uint8,
    "UINT16": np.uint16,
    "UINT32": np.uint32,
    "UINT64": np.uint64,
    "FLOAT16": np.float16,
    "FLOAT32": np.float32,
    "FLOAT64": np.float64,
}
if ml_dtypes is not None:  # needed only for the bf16 MindIR export
    _MSLITE_NP_DTYPE["BFLOAT16"] = ml_dtypes.bfloat16


def _load_prompts(model_dir):
    """Load the task prompts shipped with the SentenceTransformers config."""
    path = os.path.join(model_dir, "config_sentence_transformers.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as file:
        return json.load(file).get("prompts", {})


def _load_image(path_or_url):
    """Load an image from a local path or URL as RGB."""
    if path_or_url.startswith(("http://", "https://")):
        with urllib.request.urlopen(path_or_url) as response:
            return Image.open(BytesIO(response.read())).convert("RGB")
    return Image.open(path_or_url).convert("RGB")


def _load_audio(path_or_url, num_samples):
    """Load a waveform (mono, 16 kHz) and pad/truncate it to the fixed frame budget."""
    if soundfile is None:
        print("Error: soundfile not installed (pip install soundfile).")
        sys.exit(1)

    if path_or_url.startswith(("http://", "https://")):
        with urllib.request.urlopen(path_or_url) as response:
            waveform, sample_rate = soundfile.read(BytesIO(response.read()), dtype="float32")
    else:
        waveform, sample_rate = soundfile.read(path_or_url, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != AUDIO_SAMPLE_RATE:
        raise ValueError(f"expected {AUDIO_SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    if len(waveform) >= num_samples:
        waveform = waveform[:num_samples]
    else:
        waveform = np.pad(waveform, (0, num_samples - len(waveform)))
    return np.ascontiguousarray(waveform, dtype=np.float32)


def _normalize(embeddings):
    """L2-normalize the last axis with a floor to avoid division by zero."""
    embeddings = np.asarray(embeddings, dtype=np.float32)  # also converts bf16 outputs
    norms = np.maximum(np.linalg.norm(embeddings, axis=-1, keepdims=True), 1e-12)
    return (embeddings / norms).astype(np.float32, copy=False)


def _np_dtype_of(data_type):
    """Map a MindSpore Lite DataType (or its string form) to a numpy dtype."""
    name = str(getattr(data_type, "name", data_type)).rsplit(".", maxsplit=1)[-1]
    return _MSLITE_NP_DTYPE.get(name.upper())


def _declared_dtype(tensor):
    """Return the numpy dtype a MindIR model declares for one input tensor."""
    for attr in ("dtype", "data_type"):
        dtype = _np_dtype_of(getattr(tensor, attr, None))
        if dtype is not None:
            return dtype
    return None


class MindSporeLiteModel:
    """Thin wrapper around one MindIR model built on a MindSpore Lite context."""

    def __init__(self, model_path, context):
        """Build the MindIR model and remember its input names and dtypes."""
        print(f"loading model from {model_path}...")
        self.model = mslite.Model()
        self.model.build_from_file(model_path, mslite.ModelType.MINDIR, context)
        self.inputs = [(tensor.name, _declared_dtype(tensor), list(tensor.shape))
                       for tensor in self.model.get_inputs()]
        print("  inputs: " + ", ".join(f"{name}{tuple(shape)}" for name, _, shape in self.inputs))

    def static_dim(self, name, axis):
        """Return one statically known input dimension, or None when it is dynamic."""
        for input_name, _, shape in self.inputs:
            if input_name == name:
                dim = int(shape[axis])
                return dim if dim > 0 else None
        return None

    def run(self, feed):
        """Feed a name -> numpy mapping and return the first output with its latency."""
        tensors = []
        for name, dtype, _ in self.inputs:
            array = np.ascontiguousarray(feed[name])
            if dtype is not None and array.dtype != dtype:
                array = array.astype(dtype)
            tensors.append(mslite.Tensor(array))
        start = time.perf_counter()
        outputs = self.model.predict(tensors)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return outputs[0].get_data_to_numpy(), elapsed_ms


class EmbeddingGemmaMsliteInferencer:
    """EmbeddingGemma 2 text/image/audio encoder on MindSpore Lite."""

    def __init__(self, text_model, vision_model, audio_model, model_dir,
                 device="ascend", device_id=0):
        """Create the context, load the MindIR models and the processor."""
        self.config = AutoConfig.from_pretrained(model_dir)
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.prompts = _load_prompts(model_dir)
        self.image_token_id = int(self.config.image_token_id)
        self.audio_token_id = int(self.config.audio_token_id)
        self.hidden_size = int(self.config.text_config.hidden_size)

        context = mslite.Context()
        context.target = [device]
        if device == "ascend":
            context.ascend.device_id = int(device_id)

        self.text_model = MindSporeLiteModel(text_model, context)
        self.vision_model = MindSporeLiteModel(vision_model, context)
        self.audio_model = MindSporeLiteModel(audio_model, context)
        self.max_length = self.text_model.static_dim("input_ids", 1)
        self.max_image_tokens = self.text_model.static_dim("image_embeds", 0)
        self.max_audio_tokens = self.text_model.static_dim("audio_embeds", 0)
        if self.max_length is None or self.max_image_tokens is None or self.max_audio_tokens is None:
            raise RuntimeError("the text MindIR model must have fixed sequence and soft-token shapes")
        self.audio_frames = self.audio_model.static_dim("input_features", 1)
        if self.audio_frames is None:
            raise RuntimeError("the audio MindIR model must have a fixed frame count")
        print(f"text seq_len={self.max_length}, image_tokens={self.max_image_tokens}, "
              f"audio_tokens={self.max_audio_tokens}, audio_frames={self.audio_frames}")

    def encode_image_soft_tokens(self, image):
        """Run the vision model and return its soft tokens and latency."""
        features = self.processor(images=image, return_tensors="np")
        feed = {
            "pixel_values": np.asarray(features["pixel_values"], dtype=np.float32),
            "image_position_ids": np.asarray(features["image_position_ids"], dtype=np.int64),
        }
        return self.vision_model.run(feed)

    def encode_audio_soft_tokens(self, waveform):
        """Run the audio model and return its soft tokens and latency."""
        features = self.processor(
            audio=waveform, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="np"
        )
        if features["input_features"].shape[1] != self.audio_frames:
            raise RuntimeError(
                f"audio has {features['input_features'].shape[1]} mel frames but the model "
                f"expects {self.audio_frames}; pass a {AUDIO_SAMPLES / AUDIO_SAMPLE_RATE:.1f} s clip"
            )
        feed = {
            "input_features": np.asarray(features["input_features"], dtype=np.float32),
            "input_features_mask": np.asarray(features["input_features_mask"], dtype=np.int64),
        }
        return self.audio_model.run(feed)

    def _build_request(self, text, prompt, image, audio):
        """Assemble one request with the placeholders the processor expects."""
        request = "<|image|>" if image is not None and "<|image|>" not in text else ""
        request += prompt + text
        if audio is not None and "<|audio|>" not in text:
            request += "<|audio|>"
        return request

    def _tokenize(self, request, image, waveform):
        """Tokenize one request, expanding the image/audio placeholders."""
        kwargs = {
            "text": [request],
            "text_kwargs": {
                "padding": "max_length",
                "truncation": True,
                "max_length": self.max_length,
            },
            "return_tensors": "np",
        }
        if image is not None:
            kwargs["images"] = [image]
        if waveform is not None:
            kwargs["audio"] = [waveform]
            kwargs["sampling_rate"] = AUDIO_SAMPLE_RATE

        encoded = self.processor(**kwargs)
        input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
        if input_ids.shape != (1, self.max_length):
            raise RuntimeError(f"unexpected token shape {input_ids.shape}")
        return input_ids, attention_mask, encoded

    def encode(self, text="", image=None, audio=None, prompt_name=None, prompt=None):
        """Embed one request and return the normalized embedding plus latencies."""
        prompt_text = prompt if prompt is not None else self.prompts.get(prompt_name or "", "")
        request = self._build_request(text, prompt_text, image, audio)
        input_ids, attention_mask, _ = self._tokenize(request, image, audio)

        image_embeds = np.zeros((self.max_image_tokens, self.hidden_size), dtype=np.float32)
        audio_embeds = np.zeros((self.max_audio_tokens, self.hidden_size), dtype=np.float32)
        vision_ms = audio_ms = 0.0

        num_image_tokens = int((input_ids == self.image_token_id).sum())
        if num_image_tokens:
            soft_tokens, vision_ms = self.encode_image_soft_tokens(image)
            image_embeds[:num_image_tokens] = soft_tokens[0][:num_image_tokens]

        num_audio_tokens = int((input_ids == self.audio_token_id).sum())
        if num_audio_tokens:
            soft_tokens, audio_ms = self.encode_audio_soft_tokens(audio)
            if num_audio_tokens > soft_tokens.shape[1]:
                raise RuntimeError(
                    f"prompt has {num_audio_tokens} audio placeholders but the audio model "
                    f"returned only {soft_tokens.shape[1]} soft tokens"
                )
            audio_embeds[:num_audio_tokens] = soft_tokens[0][:num_audio_tokens]

        pooled, text_ms = self.text_model.run({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_embeds": image_embeds,
            "audio_embeds": audio_embeds,
        })
        num_soft_tokens = num_image_tokens + num_audio_tokens
        return _normalize(pooled)[0], vision_ms, audio_ms, text_ms, num_soft_tokens


class FusedAsrMsliteInferencer:
    """EmbeddingGemma 2 fused ASR model: audio mel features in, [1, 768] embedding out."""

    def __init__(self, model_path, model_dir, device="ascend", device_id=0):
        """Build the fused MindIR model and load the audio processor."""
        self.processor = AutoProcessor.from_pretrained(model_dir)
        context = mslite.Context()
        context.target = [device]
        if device == "ascend":
            context.ascend.device_id = int(device_id)
        self.model = MindSporeLiteModel(model_path, context)
        self.audio_frames = self.model.static_dim("input_features", 1)
        if self.audio_frames is None:
            raise RuntimeError("the fused ASR MindIR model must have a fixed frame count")
        print(f"fused ASR model: {self.audio_frames} mel frames per request")

    def encode(self, waveform):
        """Embed one waveform and return (embedding, feature shape, preprocess ms, infer ms)."""
        start = time.perf_counter()
        features = self.processor(
            audio=waveform, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="np"
        )
        input_features = np.asarray(features["input_features"], dtype=np.float32)
        input_features_mask = np.asarray(features["input_features_mask"], dtype=np.int64)
        preprocess_ms = (time.perf_counter() - start) * 1000.0
        if input_features.shape[1] != self.audio_frames:
            raise RuntimeError(
                f"audio has {input_features.shape[1]} mel frames but the model expects "
                f"{self.audio_frames}; pass a {AUDIO_SAMPLES / AUDIO_SAMPLE_RATE:.1f} s clip"
            )
        embedding, inference_ms = self.model.run({
            "input_features": input_features,
            "input_features_mask": input_features_mask,
        })
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        return embedding, input_features.shape, preprocess_ms, inference_ms


def _parse_args():
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description="EmbeddingGemma 2 inference with MindSpore Lite")
    parser.add_argument("--text-model", default=None, help="path to text.mindir (three-graph mode)")
    parser.add_argument("--vision-model", default=None, help="path to vision.mindir (three-graph mode)")
    parser.add_argument("--audio-model", default=None, help="path to audio.mindir (three-graph mode)")
    parser.add_argument("--asr-model", default=None,
                        help="path to the fused asr.mindir (ASR mode; only --audio is used)")
    parser.add_argument("--model-dir", required=True, help="model directory holding processor/tokenizer")
    parser.add_argument("--texts", nargs="+", default=["What is the capital of China?", "Explain gravity"],
                        help="texts to embed as queries (ignored with --asr-model)")
    parser.add_argument("--documents", nargs="+",
                        default=["The capital of China is Beijing.",
                                 "Gravity is a fundamental force of nature.",
                                 "The Eiffel Tower is located in Paris, France."],
                        help="documents to compare the queries against (ignored with --asr-model)")
    parser.add_argument("--image", default=None, help="optional image embedded together with each query")
    parser.add_argument("--audio", default=None,
                        help="16 kHz wav; required with --asr-model, optional in three-graph mode")
    parser.add_argument("--audio-seconds", type=float, default=10.0,
                        help="audio window fed to the encoder (fixed by the MindIR export)")
    parser.add_argument("--query-prompt", default="query", help="prompt name used for the queries")
    parser.add_argument("--document-prompt", default="Document", help="prompt name used for the documents")
    parser.add_argument("--raw-prompt", default=None, help="raw prompt string overriding the prompt names")
    parser.add_argument("--device", default="ascend", choices=["ascend", "cpu"], help="device used for inference")
    parser.add_argument("--device-id", type=int, default=0, help="Ascend device id")
    args = parser.parse_args()

    three_graph = (args.text_model, args.vision_model, args.audio_model)
    if args.asr_model is None:
        if not all(three_graph):
            parser.error("--text-model, --vision-model and --audio-model are required "
                         "unless --asr-model is given")
    else:
        if any(three_graph):
            parser.error("--asr-model cannot be combined with the three-graph model paths")
        if args.audio is None:
            parser.error("--audio is required with --asr-model")
        if args.image is not None:
            parser.error("--image is not used with --asr-model")
        if abs(args.audio_seconds - AUDIO_SAMPLES / AUDIO_SAMPLE_RATE) > 1e-6:
            parser.error("--audio-seconds must be 10.0 with --asr-model "
                         "(the fused graph is exported for 999 mel frames)")
    return args


def _run_fused_asr(args):
    """Embed one audio clip with the fused ASR model and print the embedding and latency."""
    inferencer = FusedAsrMsliteInferencer(
        args.asr_model, args.model_dir, args.device, args.device_id
    )
    load_start = time.perf_counter()
    waveform = _load_audio(args.audio, AUDIO_SAMPLES)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    embedding, feature_shape, preprocess_ms, inference_ms = inferencer.encode(waveform)
    preprocess_ms += load_ms

    print("=" * 60)
    print(f"input features:  {feature_shape} ({feature_shape[1]} mel frames)")
    print(f"embedding:       {embedding.shape}")
    print(f"embedding norm:  {np.linalg.norm(embedding):.6f}")
    print(f"embedding[:4]:   {np.array2string(embedding[:4], precision=6)}")
    print("=" * 60)
    print("--- Performance ---")
    print(f"  Preprocess:       {preprocess_ms:.2f} ms")
    print(f"  Model inference:  {inference_ms:.2f} ms")
    print(f"  Total:            {preprocess_ms + inference_ms:.2f} ms")


def main():
    """Embed queries/documents, or one audio clip in fused ASR mode."""
    args = _parse_args()
    if args.asr_model:
        _run_fused_asr(args)
        return

    inferencer = EmbeddingGemmaMsliteInferencer(
        args.text_model, args.vision_model, args.audio_model, args.model_dir,
        args.device, args.device_id
    )

    image = _load_image(args.image) if args.image else None
    waveform = _load_audio(args.audio, int(args.audio_seconds * AUDIO_SAMPLE_RATE)) if args.audio else None

    start = time.perf_counter()
    query_embeddings = []
    vision_ms = audio_ms = text_ms = 0.0
    for text in args.texts:
        embedding, vision_ms, audio_ms, text_ms, _ = inferencer.encode(
            text, image=image, audio=waveform, prompt_name=args.query_prompt, prompt=args.raw_prompt
        )
        query_embeddings.append(embedding)
    query_embeddings = np.stack(query_embeddings, axis=0)

    document_embeddings = np.stack(
        [inferencer.encode(text, prompt_name=args.document_prompt, prompt=args.raw_prompt)[0]
         for text in args.documents],
        axis=0,
    )
    total_ms = (time.perf_counter() - start) * 1000.0

    multimodal_embedding = None
    multimodal_tokens = 0
    if image is not None or waveform is not None:
        multimodal_embedding, _, _, _, multimodal_tokens = inferencer.encode(
            image=image, audio=waveform
        )

    print("=" * 60)
    print(f"query embeddings:    {query_embeddings.shape}")
    print(f"document embeddings: {document_embeddings.shape}")
    if multimodal_embedding is not None:
        source = "image" if image is not None else "audio"
        print(f"{source} embedding:     {multimodal_embedding.shape} ({multimodal_tokens} soft tokens)")
    print("=" * 60)

    similarity = query_embeddings @ document_embeddings.T
    for index, text in enumerate(args.texts):
        print(f"\nQuery: {text}")
        for doc_index in np.argsort(similarity[index])[::-1]:
            print(f"  [{similarity[index, doc_index]:.4f}] {args.documents[doc_index]}")

    if multimodal_embedding is not None:
        print("\nMultimodal-to-document similarity (cosine):")
        for doc_index, text in enumerate(args.documents):
            print(f"  [{float(multimodal_embedding @ document_embeddings[doc_index]):.4f}] {text}")

    print("\n--- Performance ---")
    if image is not None:
        print(f"  Vision inference: {vision_ms:.2f} ms")
    if waveform is not None:
        print(f"  Audio inference:  {audio_ms:.2f} ms")
    print(f"  Text inference:   {text_ms:.2f} ms (per call)")
    print(f"  Total:            {total_ms:.2f} ms")


if __name__ == "__main__":
    main()
