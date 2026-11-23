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

"""
Infer Qwen3.5-4B on Ascend with MindSpore Lite.

Qwen3.5-4B is a multimodal VL model with hybrid linear attention
(GatedDeltaNet) and full attention architecture. This script runs
inference using three MindIR models:
  - Vision Tower (dynamic patch axis, 128/256/512 px)
  - LLM Prefill (host-merged inputs_embeds, dynamic sequence gears)
  - LLM Decode (fixed 4608 KV capacity, conv/recurrent/KV states)

This script does NOT depend on torch -- all computation uses numpy.
"""

import sys
import argparse
import gc
import glob
import json
import os
import urllib.request
import itertools
import time
from io import BytesIO

import numpy as np
from PIL import Image

try:
    import mindspore_lite as mslite
    from transformers import AutoConfig, AutoProcessor
except ImportError:
    print("Error: mindspore_lite or transformers package not found.")
    print("Please install them first.")
    sys.exit(1)


def _load_image(image_path_or_url: str) -> Image.Image:
    """
    Load image from local path or URL.
    """
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith("https://"):
        with urllib.request.urlopen(image_path_or_url) as resp:
            data = resp.read()
        return Image.open(BytesIO(data)).convert("RGB")
    return Image.open(image_path_or_url).convert("RGB")


def _pad_to_square(image: Image.Image) -> Image.Image:
    """
    Pad image to square.
    """
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    out = Image.new("RGB", (side, side), (0, 0, 0))
    out.paste(image, ((side - w) // 2, (side - h) // 2))
    return out


def _get_vision_position_ids(start_position, grid_thw, spatial_merge_size):
    """
    Get vision position ids.
    """
    llm_grid_t = int(grid_thw[0])
    llm_grid_h = int(grid_thw[1]) // spatial_merge_size
    llm_grid_w = int(grid_thw[2]) // spatial_merge_size

    position_temporal = np.arange(llm_grid_t, dtype=np.int64)
    position_width = np.arange(llm_grid_w, dtype=np.int64) + start_position
    position_height = np.arange(llm_grid_h, dtype=np.int64) + start_position

    position_width = np.tile(position_width, llm_grid_h * llm_grid_t)
    position_height = np.repeat(position_height, llm_grid_w)
    position_height = np.tile(position_height, llm_grid_t)
    position_temporal = np.repeat(position_temporal, llm_grid_h * llm_grid_w) + start_position

    return np.stack([position_temporal, position_height, position_width], axis=0)


def _get_rope_index(input_ids, mm_token_type_ids, image_grid_thw, attention_mask,
                    spatial_merge_size):
    """
    Get rope index.
    """
    bsz, seq_len = input_ids.shape
    position_ids = np.zeros((3, bsz, seq_len), dtype=np.int64)
    mrope_position_deltas = []
    image_iter = iter(image_grid_thw) if image_grid_thw is not None else iter([])

    for b in range(bsz):
        cur_types = mm_token_type_ids[b]
        if attention_mask is not None:
            cur_mask = attention_mask[b].astype(bool)
            cur_types = cur_types[cur_mask]

        input_type_group = []
        for key, group in itertools.groupby(enumerate(cur_types.tolist()), lambda x: x[1]):
            grp = list(group)
            start_index = grp[0][0]
            end_index = grp[-1][0] + 1
            input_type_group.append((key, start_index, end_index))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                text_pos = np.arange(text_len, dtype=np.int64)
                text_pos = np.broadcast_to(text_pos.reshape(1, -1), (3, text_len)) + current_pos
                llm_pos_ids_list.append(text_pos)
                current_pos += text_len
            elif modality_type in (1, 2):
                grid = next(image_iter)
                vision_pos = _get_vision_position_ids(
                    current_pos, grid, spatial_merge_size
                )
                llm_pos_ids_list.append(vision_pos)
                current_pos += max(int(grid[1]), int(grid[2])) // spatial_merge_size
            else:
                raise ValueError(f"Unsupported modality_type: {modality_type}")

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        if attention_mask is not None:
            mask_bool = attention_mask[b].astype(bool)
            position_ids[:, b, mask_bool] = llm_positions
        else:
            position_ids[:, b] = llm_positions

        n_tokens = int(attention_mask[b].sum()) if attention_mask is not None else seq_len
        mrope_position_deltas.append(int(llm_positions.max()) + 1 - n_tokens)

    mrope_position_deltas = np.array(
        mrope_position_deltas, dtype=np.int64
    ).reshape(-1, 1)
    return position_ids, mrope_position_deltas


def _build_position_ids(cfg, input_ids, attention_mask, mm_token_type_ids, image_grid_thw):
    """
    Build position ids.
    """
    position_ids_3, rope_deltas = _get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        spatial_merge_size=cfg.vision_config.spatial_merge_size,
    )
    text_pos = attention_mask.astype(np.int64).cumsum(axis=-1) - 1
    text_pos = np.where(attention_mask == 0, 0, text_pos)
    position_ids_4 = np.concatenate(
        [text_pos.reshape(1, *text_pos.shape), position_ids_3], axis=0
    ).astype(np.int64)
    return position_ids_4, rope_deltas


# Sequence buckets compiled into the dynamic prefill graph (configs/config_prefill.ini).
PREFILL_BUCKETS = (256, 512, 1024, 2048, 4096)
# Patch counts compiled into the dynamic Vision tower (configs/config_vision.ini).
# 64/256/1024 correspond to 128/256/512 px square images.
VISION_PATCH_GEARS = (64, 256, 1024)


def _prefill_bucket_for(seq):
    """Return the smallest compiled Prefill gear covering ``seq`` tokens."""
    bucket = next((b for b in PREFILL_BUCKETS if b >= seq), None)
    if bucket is None:
        raise ValueError(
            f"sequence {seq} exceeds the largest prefill bucket {PREFILL_BUCKETS[-1]}"
        )
    return bucket


def _pad_prefill_inputs(input_ids, attention_mask, position_ids_4, pad_id, bucket):
    """Right-pad the prefill inputs to ``bucket``.

    Padding rows use attention_mask=0 and position 0; the first generated token must therefore be
    read from ``logits[real_len-1]``, not ``logits[-1]``. Position ids are computed on the real
    tokens first and extended with 0.
    """
    seq = input_ids.shape[1]
    if bucket < seq:
        raise ValueError(f"sequence {seq} exceeds the prefill length {bucket}")
    if bucket == seq:
        return input_ids, attention_mask, position_ids_4, int(attention_mask.sum())
    pad = bucket - seq
    input_ids = np.concatenate(
        [input_ids, np.full((input_ids.shape[0], pad), pad_id, dtype=input_ids.dtype)],
        axis=1,
    )
    attention_mask = np.concatenate(
        [attention_mask, np.zeros((attention_mask.shape[0], pad), dtype=attention_mask.dtype)],
        axis=1,
    )
    pad_shape = position_ids_4.shape[:-1] + (pad,)
    position_ids_4 = np.concatenate(
        [position_ids_4, np.zeros(pad_shape, dtype=position_ids_4.dtype)], axis=-1
    )
    return input_ids, attention_mask, position_ids_4, int(seq)


def _force_processor_image_size(processor, image_size):
    """
    Force processor image size.
    """
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        size_pixels = int(image_size) * int(image_size)
        processor.image_processor.size = {
            "shortest_edge": size_pixels,
            "longest_edge": size_pixels,
        }


def _mslite_tensor(np_array):
    """
    Convert numpy array to MindSpore Lite tensor.
    """
    if isinstance(np_array, mslite.Tensor):
        return np_array
    return mslite.Tensor(np_array)


_MSLITE_NP_DTYPE = {
    "BFLOAT16": np.float32,   # NumPy has no bf16; keep values in fp32.
    "BOOL": np.bool_,
    "FLOAT16": np.float16,
    "FLOAT32": np.float32,
    "FLOAT64": np.float64,
    "INT8": np.int8,
    "INT16": np.int16,
    "INT32": np.int32,
    "INT64": np.int64,
    "UINT8": np.uint8,
    "UINT16": np.uint16,
    "UINT32": np.uint32,
    "UINT64": np.uint64,
}


def _mslite_dtype_name(dtype):
    """Canonical DataType name (``DataType.FLOAT32`` or ``FLOAT32``)."""
    return getattr(dtype, "name", str(dtype)).split(".")[-1].upper()


def _np_dtype_for_mslite(dtype):
    """Map a MindSpore Lite DataType to a NumPy dtype."""
    name = _mslite_dtype_name(dtype)
    if name not in _MSLITE_NP_DTYPE:
        raise TypeError(f"unsupported MindSpore Lite dtype {dtype}")
    return np.dtype(_MSLITE_NP_DTYPE[name])


def _mslite_tensor_like(value, dtype):
    """Convert a feed value to a tensor whose dtype matches the model input.

    Device-resident tensors are passed through untouched.  Converter versions
    disagree on the exposed dtype of some inputs (for example a Decode graph
    may declare FLOAT32 states while Prefill emits FLOAT16), so host arrays
    must be cast per input descriptor or ``input data type not match`` is
    raised at run time.
    """
    if isinstance(value, mslite.Tensor):
        return value
    np_dtype = _np_dtype_for_mslite(dtype)
    return _mslite_tensor(np.ascontiguousarray(value, dtype=np_dtype))


def _read_safetensors_header(path):
    """Return the byte offset of the data section and the parsed header."""
    with open(path, "rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_size))
    return 8 + header_size, header


class _TextEmbeddingTable:
    """Memory-mapped text embedding table for host-side image merging.

    The image prefill graph consumes ``inputs_embeds`` so the image-token
    merge stays outside GE.  Only the rows referenced by a prompt are read
    from the safetensors file and converted to the fp16 embedding dtype.
    """

    def __init__(self, model_dir):
        """
        Locate the token embedding tensor in the model directory.
        """
        self.path = None
        self.offset = 0
        self.info = None
        for path in sorted(glob.glob(os.path.join(str(model_dir), "*.safetensors"))):
            offset, header = _read_safetensors_header(path)
            for key, info in header.items():
                if key.endswith("embed_tokens.weight"):
                    self.path = path
                    self.offset = offset + info["data_offsets"][0]
                    self.info = info
                    break
            if self.path is not None:
                break
        if self.path is None:
            raise RuntimeError(
                f"cannot find embed_tokens.weight in {model_dir}/*.safetensors"
            )
        self.shape = tuple(int(dim) for dim in self.info["shape"])
        self.dtype = self.info["dtype"]

    def lookup(self, input_ids):
        """Return the fp16 embedding rows for a 1-D int64 token array."""
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        dtype_map = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
        if self.dtype not in dtype_map:
            raise RuntimeError(f"unsupported embedding dtype {self.dtype}")
        raw = np.memmap(
            self.path, dtype=dtype_map[self.dtype], mode="r", offset=self.offset,
            shape=self.shape,
        )
        rows = np.array(raw[ids])
        del raw
        if self.dtype == "BF16":
            rows = (rows.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        elif self.dtype == "F32":
            rows = rows.astype(np.float16)
        return rows

    def merge(self, input_ids, image_embeds=None, image_token_id=None):
        """Embed tokens and scatter the vision embeddings into image slots."""
        embeds = self.lookup(input_ids.reshape(-1)).astype(np.float16)
        embeds = embeds.reshape(*np.shape(input_ids), self.shape[-1])
        if image_embeds is not None:
            positions = np.nonzero(
                np.asarray(input_ids).reshape(-1) == int(image_token_id)
            )[0]
            if len(positions) != len(image_embeds):
                raise RuntimeError(
                    f"image_embeds length mismatch: embeds={len(image_embeds)} "
                    f"vs image token count={len(positions)}"
                )
            embeds = embeds.reshape(-1, self.shape[-1])
            embeds[positions] = np.asarray(image_embeds, dtype=np.float16)
            embeds = embeds.reshape(*np.shape(input_ids), self.shape[-1])
        return embeds


def _build_vision_tensors(grid_thw, num_grid_per_side, spatial_merge_size):
    """Build the host-side position tensors for the dynamic vision tower.

    Mirrors ``get_vision_bilinear_indices_and_weights`` and
    ``get_vision_position_ids`` for a single packed image.
    """
    _, grid_h, grid_w = (int(dim) for dim in np.asarray(grid_thw).reshape(-1)[:3])
    side = int(num_grid_per_side)
    merge = int(spatial_merge_size)
    h_grid = np.linspace(0, side - 1, grid_h, dtype=np.float32)
    w_grid = np.linspace(0, side - 1, grid_w, dtype=np.float32)
    h_floor = h_grid.astype(np.int32)
    w_floor = w_grid.astype(np.int32)
    h_ceil = np.minimum(h_floor + 1, side - 1)
    w_ceil = np.minimum(w_floor + 1, side - 1)
    h_frac = h_grid - h_floor
    w_frac = w_grid - w_floor
    h_floor_offset = h_floor * side
    h_ceil_offset = h_ceil * side
    indices = np.stack([
        (h_floor_offset[:, None] + w_floor[None, :]).reshape(-1),
        (h_floor_offset[:, None] + w_ceil[None, :]).reshape(-1),
        (h_ceil_offset[:, None] + w_floor[None, :]).reshape(-1),
        (h_ceil_offset[:, None] + w_ceil[None, :]).reshape(-1),
    ])
    weights = np.stack([
        ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).reshape(-1),
        ((1 - h_frac)[:, None] * w_frac[None, :]).reshape(-1),
        (h_frac[:, None] * (1 - w_frac)[None, :]).reshape(-1),
        (h_frac[:, None] * w_frac[None, :]).reshape(-1),
    ]).astype(np.float32)
    h_idx = np.arange(grid_h).reshape(grid_h // merge, merge)
    w_idx = np.arange(grid_w).reshape(grid_w // merge, merge)
    reorder = (
        h_idx[:, :, None, None] * grid_w + w_idx[None, None, :, :]
    ).transpose(0, 2, 1, 3).reshape(-1)
    indices = indices[:, reorder]
    weights = weights[:, reorder]

    hrow = np.arange(grid_h).reshape(-1, 1)
    wcol = np.arange(grid_w).reshape(1, -1)
    h_pos = np.broadcast_to(hrow, (grid_h, grid_w)).reshape(
        grid_h // merge, merge, grid_w // merge, merge
    ).transpose(0, 2, 1, 3).reshape(-1)
    w_pos = np.broadcast_to(wcol, (grid_h, grid_w)).reshape(
        grid_h // merge, merge, grid_w // merge, merge
    ).transpose(0, 2, 1, 3).reshape(-1)
    position_ids = np.stack([h_pos, w_pos], axis=-1)
    # mslite.Tensor rejects non C-contiguous numpy arrays; the fancy-indexed
    # ``indices``/``weights`` keep the transposed base strides.
    return (np.ascontiguousarray(indices, dtype=np.int32),
            np.ascontiguousarray(weights, dtype=np.float32),
            np.ascontiguousarray(position_ids, dtype=np.int32))


def _device_output_tensor(template, shape, device):
    """Create an Ascend output tensor matching a model output descriptor."""
    tensor = mslite.Tensor(shape=list(shape), dtype=template.dtype, device=device)
    tensor.name = template.name
    tensor.format = template.format
    return tensor


def _state_numpy_dtype(descriptor, default):
    """Return the numpy dtype a Decode input descriptor declares."""
    if descriptor is None:
        return default
    try:
        return _np_dtype_for_mslite(descriptor.dtype)
    except TypeError:
        return default


def _as_device_state(state, dtype, device):
    """Reuse a Prefill output that already lives on device, else upload it.

    Prefill can predict straight into device buffers, so the Conv/Recurrent/KV
    states never have to cross PCIe; the host round trip is only needed for the
    ``--host-state-roundtrip`` debugging path.
    """
    if isinstance(state, mslite.Tensor):
        return state
    return mslite.Tensor(np.ascontiguousarray(state, dtype=dtype), device=device)


def _build_mslite_inputs(model, feed_dict, preferred_order=None):
    """
    Build MindSpore Lite model inputs.
    """
    inputs = model.get_inputs()
    if not inputs:
        if preferred_order:
            return [_mslite_tensor(feed_dict[k]) for k in preferred_order]
        return [_mslite_tensor(v) for v in feed_dict.values()]
    tensors = []
    ok_by_name = True
    for t in inputs:
        name = getattr(t, "name", None)
        if name is None or name not in feed_dict:
            ok_by_name = False
            break
    if ok_by_name:
        for t in inputs:
            tensors.append(_mslite_tensor_like(feed_dict[t.name], t.dtype))
        return tensors
    if preferred_order:
        return [
            _mslite_tensor_like(feed_dict[k], t.dtype)
            for k, t in zip(preferred_order, inputs)
        ]
    raise RuntimeError(
        f"input mismatch. model inputs={[getattr(x, 'name', '') for x in inputs]} "
        f"feed keys={list(feed_dict.keys())}"
    )


def _resize_dynamic_model_inputs(model, feed_dict, preferred_order=None):
    """Resize a dynamic MindSpore Lite model to the current input shapes."""
    inputs = model.get_inputs()
    if not inputs:
        return
    input_names = [getattr(tensor, "name", "") for tensor in inputs]
    if all(name in feed_dict for name in input_names):
        ordered_values = [feed_dict[name] for name in input_names]
    elif preferred_order and len(inputs) == len(preferred_order):
        ordered_values = [feed_dict[name] for name in preferred_order]
    else:
        raise RuntimeError(
            f"input mismatch. model inputs={input_names} "
            f"feed keys={list(feed_dict.keys())}"
        )
    target_shapes = [list(value.shape) for value in ordered_values]
    current_shapes = [list(tensor.shape) for tensor in inputs]
    if current_shapes != target_shapes:
        print(f"Resizing model inputs: {current_shapes} -> {target_shapes}")
        model.resize(inputs, target_shapes)


def _find_model_tensor(tensors, name, fallback_index):
    """Find a model tensor by name, with an order-based fallback."""
    for tensor in tensors:
        if getattr(tensor, "name", "") == name:
            return tensor
    if len(tensors) > fallback_index:
        return tensors[fallback_index]
    return None


class Qwen354BInferencer:
    """Qwen3.5-4B MindSpore Lite inferencer with Vision + Prefill + Decode pipeline."""

    def __init__(self, vision_model_path, prefill_model_path, decode_model_path,
                 processor_id, device="ascend", device_id=0, image_size=128,
                 no_image=False, vision_patch_gears=VISION_PATCH_GEARS,
                 pad_token_id=220, device_resident_states=True):
        """
        Initialize the inferencer.

        ``vision_patch_gears`` lists the patch counts compiled into the dynamic
        Vision tower; it is checked only when the loaded MindIR actually
        exposes a dynamic patch axis.  Decode is a fixed-capacity graph whose
        KV length is detected from the loaded model.

        ``device_resident_states`` keeps the Prefill -> Decode state handover on
        device: the caches total ~180 MB and crossing PCIe twice per request is
        pure latency.  A host round trip is kept as a debugging fallback.
        """
        if device not in ["cpu", "ascend"]:
            raise ValueError("device must be cpu or ascend")

        if device == "ascend":
            print("Initializing MindSpore Lite context for Ascend...")
        else:
            print("Initializing MindSpore Lite context for CPU...")

        self.context = mslite.Context()
        self.context.target = [device]
        if device == "ascend":
            self.context.ascend.device_id = device_id
        self.device = device
        self.device_id = device_id
        self.device_resident_states = bool(device_resident_states and device == "ascend")
        self.no_image = bool(no_image)
        self.vision_patch_gears = tuple(int(gear) for gear in vision_patch_gears)
        # Filler id for masked padding rows.  The exported Prefill graph keeps
        # those rows out of the GatedDeltaNet state (beta is masked), so the id
        # only has to be a valid token; 220 is the one the reference runs used.
        self.pad_token_id = int(pad_token_id)
        self._text_embedding = None

        # These three large models can exceed host memory when they are built
        # concurrently on a shared server.  Keep only one model alive at a
        # time; the NumPy outputs are sufficient to bridge the stages.
        self.vision_model_path = vision_model_path
        self.prefill_model_path = prefill_model_path
        self.decode_model_path = decode_model_path
        self.vision_model = None
        self.prefill_model = None
        self.decode_model = None
        self.fixed_decode_max_seq_len = None

        print(f"Loading processor from {processor_id}...")
        self.processor_id = str(processor_id)
        self.cfg = AutoConfig.from_pretrained(processor_id)
        self.processor = AutoProcessor.from_pretrained(processor_id)
        _force_processor_image_size(self.processor, image_size)

    def _prepare_inputs(self, image_path_or_url, prompt):
        """
        Prepare inputs for the inferencer.
        """
        if self.no_image:
            messages = [{"role": "user", "content": [
                {"type": "text", "text": prompt}]}]
        else:
            image = _pad_to_square(_load_image(image_path_or_url))
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]}
            ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        input_ids = inputs.input_ids.numpy().astype(np.int64)
        attention_mask = inputs.attention_mask.numpy().astype(np.int64)
        mm_token_type_ids = inputs.mm_token_type_ids.numpy().astype(np.int64)
        if self.no_image:
            return input_ids, attention_mask, mm_token_type_ids, None, None
        pixel_values = inputs.pixel_values.numpy().astype(np.float16)
        image_grid_thw = inputs.image_grid_thw.numpy().astype(np.int64)
        return input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw

    def _get_text_embedding(self):
        """Load (once) the memory-mapped text embedding table."""
        if self._text_embedding is None:
            print(f"Loading text embedding for host-side merge from "
                  f"{self.processor_id}...")
            self._text_embedding = _TextEmbeddingTable(self.processor_id)
        return self._text_embedding

    def _build_vision_feed(self, pixel_values, image_grid_thw):
        """Build the vision input feed for fixed or dynamic-resolution models."""
        input_tensors = self.vision_model.get_inputs()
        names = {getattr(tensor, "name", "") for tensor in input_tensors}
        dynamic = any(
            int(dim) < 0
            for tensor in input_tensors
            for dim in np.asarray(tensor.shape).reshape(-1)
        )
        patch_count = int(np.prod(np.asarray(image_grid_thw).reshape(-1)))
        if dynamic and patch_count not in self.vision_patch_gears:
            raise ValueError(
                f"vision patch count {patch_count} is not one of the compiled "
                f"gears {self.vision_patch_gears}; pick another --image-size "
                f"(128/256/512) or re-export the Vision tower"
            )
        feed = {"pixel_values": np.asarray(pixel_values, dtype=np.float16)}
        order = ["pixel_values"]
        if "pos_indices" in names:
            vision_cfg = self.cfg.vision_config
            side = int(round(int(vision_cfg.num_position_embeddings) ** 0.5))
            indices, weights, position_ids = _build_vision_tensors(
                image_grid_thw, side, int(vision_cfg.spatial_merge_size)
            )
            feed["pos_indices"] = indices
            feed["pos_weights"] = weights
            feed["vision_position_ids"] = position_ids
            order += ["pos_indices", "pos_weights", "vision_position_ids"]
        return feed, order

    def _stream_print_token(self, token_id: int):
        """
        Stream print token.
        """
        token_text = self.processor.tokenizer.decode(
            [token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if token_text:
            print(token_text, end="", flush=True)

    _DECODE_INPUT_ORDER = ("input_ids", "attention_mask", "position_ids",
                           "past_conv_states", "past_recurrent_states",
                           "past_kv_cache")

    def _decode_input_dtype(self, name, default=None):
        """MindSpore Lite dtype advertised for a Decode input."""
        inputs = self.decode_model.get_inputs()
        for tensor in inputs:
            if getattr(tensor, "name", "") == name:
                return tensor.dtype
        try:
            index = self._DECODE_INPUT_ORDER.index(name)
        except ValueError:
            index = -1
        if 0 <= index < len(inputs):
            return inputs[index].dtype
        if default is None:
            raise RuntimeError(f"Decode input {name} not found")
        return default

    def _initialize_decode_device_states(self, logits, past_conv, past_recurrent, past_kv):
        """Upload decode states and allocate reusable device output tensors."""
        decode_inputs = {t.name: t for t in self.decode_model.get_inputs()}
        state_dtypes = {
            "past_conv_states": _state_numpy_dtype(
                decode_inputs.get("past_conv_states"), np.float16),
            # Ascend 300IDUO exports an FP32 recurrent cache, Atlas 800I A2 an FP16 one.
            "past_recurrent_states": _state_numpy_dtype(
                decode_inputs.get("past_recurrent_states"), np.float32),
            "past_kv_cache": _state_numpy_dtype(
                decode_inputs.get("past_kv_cache"), np.float16),
        }
        self.decode_state_dtypes = state_dtypes
        if not self.device_resident_states:
            return past_conv, past_recurrent, past_kv, 0.0, None

        conv_dtype = state_dtypes["past_conv_states"]
        rec_dtype = state_dtypes["past_recurrent_states"]
        kv_dtype = state_dtypes["past_kv_cache"]
        conv_ms_dtype = self._decode_input_dtype("past_conv_states")
        rec_ms_dtype = self._decode_input_dtype("past_recurrent_states")
        kv_ms_dtype = self._decode_input_dtype("past_kv_cache")
        device_name = f"ascend:{self.device_id}"
        state_init_start = time.perf_counter()
        aligned = []
        for name, state in (("past_conv_states", past_conv),
                            ("past_recurrent_states", past_recurrent),
                            ("past_kv_cache", past_kv)):
            expect = decode_inputs.get(name)
            if isinstance(state, mslite.Tensor):
                if expect is not None and state.dtype != expect.dtype:
                    # Prefill emitted another dtype than Decode takes (the Ascend 300IDUO
                    # profile mixes FP16 Prefill with an FP32 Decode cache), so
                    # this state cannot stay on device.
                    state = state.get_data_to_numpy()
                else:
                    aligned.append(state)
                    continue
            aligned.append(_as_device_state(state, state_dtypes[name], device_name))
        past_conv, past_recurrent, past_kv = aligned
        for name, state in (("past_conv_states", past_conv),
                            ("past_recurrent_states", past_recurrent),
                            ("past_kv_cache", past_kv)):
            expect = decode_inputs.get(name)
            if expect is None:
                continue
            known = [(want, got) for want, got in zip(expect.shape, state.shape)
                     if int(want) > 0]
            if any(int(want) != int(got) for want, got in known):
                raise RuntimeError(
                    f"{name} shape {list(state.shape)} from Prefill does not match "
                    f"Decode's {list(expect.shape)}; re-export both graphs with the "
                    "same --max-seq-len"
                )
        output_templates = self.decode_model.get_outputs()
        if len(output_templates) != 4:
            raise RuntimeError(
                f"expected 4 Decode outputs, got {len(output_templates)}"
            )
        device_outputs = {
            "device_name": device_name,
            "templates": output_templates,
            "conv": [
                _device_output_tensor(output_templates[1], past_conv.shape, device_name),
                _device_output_tensor(output_templates[1], past_conv.shape, device_name),
            ],
            "recurrent": [
                _device_output_tensor(
                    output_templates[2], past_recurrent.shape, device_name
                ),
                _device_output_tensor(
                    output_templates[2], past_recurrent.shape, device_name
                ),
            ],
            "logits": _device_output_tensor(
                output_templates[0], [1, 1, logits.shape[-1]], device_name
            ),
        }
        device_outputs["kv"] = [
            _device_output_tensor(output_templates[3], past_kv.shape, device_name),
            _device_output_tensor(output_templates[3], past_kv.shape, device_name),
        ]
        # Some converters advertise FLOAT32 state inputs but emit FLOAT16 state
        # outputs.  Output buffers must keep the descriptor dtype, so mismatched
        # states are copied into input-dtype device tensors between steps.
        shadow = {}
        for name, tensor, np_dtype, ms_dtype in (
            ("conv", output_templates[1], conv_dtype, conv_ms_dtype),
            ("recurrent", output_templates[2], rec_dtype, rec_ms_dtype),
            ("kv", output_templates[3], kv_dtype, kv_ms_dtype),
        ):
            if _mslite_dtype_name(tensor.dtype) != _mslite_dtype_name(ms_dtype):
                shape = past_kv.shape if name == "kv" else (
                    past_conv.shape if name == "conv" else past_recurrent.shape)
                shadow[name] = (
                    mslite.Tensor(shape=list(shape), dtype=ms_dtype,
                                  device=device_name),
                    np.dtype(np_dtype),
                )
        device_outputs["shadow"] = shadow or None
        device_state_init_ms = (time.perf_counter() - state_init_start) * 1000
        print(f"Decode state upload time: {device_state_init_ms:.2f} ms")
        return past_conv, past_recurrent, past_kv, device_state_init_ms, device_outputs

    def _build_decode_step_io(self, step_id, attention_mask, position_ids,
                              past_conv, past_recurrent, past_kv, step_index,
                              device_outputs):
        """Build one decode step's inputs and optional reusable output tensors."""
        decode_feed = {
            "input_ids": step_id,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_conv_states": past_conv,
            "past_recurrent_states": past_recurrent,
            "past_kv_cache": past_kv,
        }
        if not self.device_resident_states:
            return decode_feed, None
        output_index = step_index & 1
        kv_output = device_outputs["kv"][output_index]
        output_buffers = [
            device_outputs["logits"],
            device_outputs["conv"][output_index],
            device_outputs["recurrent"][output_index],
            kv_output,
        ]
        return decode_feed, output_buffers

    def _detect_fixed_decode_capacity(self):
        """Return the fixed Decode cache capacity, or None for a growing cache."""
        input_list = self.decode_model.get_inputs()
        output_list = self.decode_model.get_outputs()
        attention = _find_model_tensor(input_list, "attention_mask", 1)
        past_kv = _find_model_tensor(input_list, "past_kv_cache", 5)
        present_kv = _find_model_tensor(output_list, "present_kv_cache", 3)
        if attention is None or past_kv is None or present_kv is None:
            return None
        attention_shape = [int(dim) for dim in attention.shape]
        past_shape = [int(dim) for dim in past_kv.shape]
        present_shape = [int(dim) for dim in present_kv.shape]
        if len(attention_shape) < 2 or len(past_shape) < 4 or len(present_shape) < 4:
            return None
        capacity = attention_shape[-1]
        if capacity > 0 and past_shape[-2] == capacity and present_shape[-2] == capacity:
            return capacity
        return None

    def _prepare_decode_attention_mask(self, attention_mask, past_kv):
        """Validate and pad the initial Decode attention mask when required."""
        capacity = self.fixed_decode_max_seq_len
        if capacity is None:
            raise RuntimeError("Decode graph does not declare a fixed KV capacity")
        if attention_mask.shape[0] != 1:
            raise ValueError("fixed Decode currently supports batch=1 only")
        if attention_mask.shape[1] > capacity:
            raise ValueError(
                f"prompt length {attention_mask.shape[1]} exceeds fixed Decode "
                f"capacity {capacity}"
            )
        if int(past_kv.shape[-2]) != capacity:
            raise ValueError(
                f"Prefill KV capacity {past_kv.shape[-2]} does not match Decode "
                f"capacity {capacity}"
            )
        if not np.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("fixed Decode attention mask must contain only 0 or 1")
        valid_tokens = int(attention_mask.sum())
        expected_mask = np.arange(attention_mask.shape[1]) < valid_tokens
        if not np.array_equal(attention_mask[0].astype(bool), expected_mask):
            raise ValueError("fixed Decode requires a contiguous prefix attention mask")
        padded_mask = np.zeros((1, capacity), dtype=np.int32)
        padded_mask[:, :attention_mask.shape[1]] = attention_mask.astype(np.int32)
        return padded_mask

    def _advance_decode_attention_mask(self, attention_mask):
        """Append or expose one valid Decode position and return its index."""
        capacity = self.fixed_decode_max_seq_len
        if capacity is None:
            raise RuntimeError("Decode graph does not declare a fixed KV capacity")
        next_pos = int(attention_mask.sum())
        if next_pos >= capacity:
            raise ValueError(f"Decode reached fixed capacity {capacity}")
        attention_mask[0, next_pos] = 1
        return attention_mask, next_pos

    def _decode_generate(self, logits, past_conv, past_recurrent, past_kv,
                         attention_mask, rope_deltas, max_new_tokens, eos_token_id,
                         stream=True, logits_pos=-1):
        """
        Decode and generate text.
        """
        generated = []
        generated.append(int(np.argmax(logits[0, logits_pos])))
        if stream:
            self._stream_print_token(generated[-1])

        attn_mask_np = self._prepare_decode_attention_mask(attention_mask, past_kv)
        rope_deltas_np = rope_deltas.astype(np.int32)

        past_conv, past_recurrent, past_kv, device_state_init_ms, device_outputs = (
            self._initialize_decode_device_states(
                logits, past_conv, past_recurrent, past_kv
            )
        )

        print("Running LLM decode...")
        decode_times = []
        decode_wall_times = []
        for step_index in range(max_new_tokens - 1):
            if eos_token_id is not None and generated[-1] == int(eos_token_id):
                break

            wall_start = time.perf_counter()
            step_id = np.array([[generated[-1]]], dtype=np.int32)
            attn_mask_np, next_pos = self._advance_decode_attention_mask(attn_mask_np)

            text_pos_step = np.array([[[next_pos]]], dtype=np.int32)
            mm_pos_step = np.broadcast_to(
                text_pos_step + rope_deltas_np.reshape(1, 1, 1), (3, 1, 1)
            ).copy()
            position_ids_step = np.concatenate(
                [text_pos_step, mm_pos_step], axis=0
            ).astype(np.int32)

            decode_feed, output_buffers = self._build_decode_step_io(
                step_id, attn_mask_np, position_ids_step,
                past_conv, past_recurrent, past_kv, step_index, device_outputs,
            )
            t_step = time.time()
            decode_inputs = _build_mslite_inputs(
                self.decode_model, decode_feed,
                preferred_order=["input_ids", "attention_mask", "position_ids",
                                 "past_conv_states", "past_recurrent_states",
                                 "past_kv_cache"],
            )
            if output_buffers is None:
                decode_out = self.decode_model.predict(decode_inputs)
            else:
                decode_out = self.decode_model.predict(decode_inputs, output_buffers)
            decode_times.append((time.time() - t_step) * 1000)
            logits = decode_out[0].get_data_to_numpy()
            past_conv, past_recurrent, past_kv = decode_out[1:]
            shadow = (device_outputs or {}).get("shadow")
            if shadow:
                carried = []
                for name, tensor in (
                    ("conv", past_conv), ("recurrent", past_recurrent),
                    ("kv", past_kv),
                ):
                    entry = shadow.get(name)
                    if entry is None:
                        carried.append(tensor)
                        continue
                    target, np_dtype = entry
                    target.set_data_from_numpy(
                        tensor.get_data_to_numpy().astype(np_dtype))
                    carried.append(target)
                past_conv, past_recurrent, past_kv = carried
            generated.append(int(np.argmax(logits[0, -1])))
            decode_wall_times.append((time.perf_counter() - wall_start) * 1000)
            if stream:
                self._stream_print_token(generated[-1])

        if stream:
            print()

        total_decode_ms = sum(decode_times)
        avg_decode_ms = total_decode_ms / len(decode_times) if decode_times else 0
        print(f"Total decode time: {total_decode_ms:.2f} ms, "
              f"avg decode step: {avg_decode_ms:.2f} ms, "
              f"steps: {len(decode_times)}")
        total_decode_wall_ms = device_state_init_ms + sum(decode_wall_times)
        avg_decode_wall_ms = (
            sum(decode_wall_times) / len(decode_wall_times) if decode_wall_times else 0
        )
        print(f"Total decode wall time: {total_decode_wall_ms:.2f} ms, "
              f"avg decode wall step: {avg_decode_wall_ms:.2f} ms")
        return generated, total_decode_wall_ms

    def _run_vision(self, input_ids, pixel_values, image_grid_thw):
        """Run the vision tower once and return the image embeddings and time."""
        print(f"Loading vision model from {self.vision_model_path}...")
        self.vision_model = mslite.Model()
        try:
            self.vision_model.build_from_file(
                self.vision_model_path, mslite.ModelType.MINDIR, self.context
            )
            print("Running vision tower...")
            t0 = time.time()
            vision_feed, vision_order = self._build_vision_feed(
                pixel_values, image_grid_thw
            )
            _resize_dynamic_model_inputs(
                self.vision_model, vision_feed, preferred_order=vision_order
            )
            vision_out = self.vision_model.predict(
                _build_mslite_inputs(self.vision_model, vision_feed,
                                     preferred_order=vision_order)
            )
            image_embeds = vision_out[0].get_data_to_numpy()
            vision_ms = (time.time() - t0) * 1000
            print(f"Vision time: {vision_ms:.2f} ms")
            del vision_out
        finally:
            self.vision_model = None
            gc.collect()

        image_token_cnt = int((input_ids == int(self.cfg.image_token_id)).sum())
        if int(image_embeds.shape[0]) != image_token_cnt:
            raise RuntimeError(
                f"image_embeds length mismatch: embeds={image_embeds.shape[0]} "
                f"vs image_token_cnt={image_token_cnt}"
            )
        return image_embeds, vision_ms

    def _run_prefill(self, input_ids, attention_mask, position_ids_4, image_embeds):
        """Run the prefill graph and return its outputs, real length and time."""
        print(f"Loading prefill model from {self.prefill_model_path}...")
        self.prefill_model = mslite.Model()
        try:
            self.prefill_model.build_from_file(
                self.prefill_model_path, mslite.ModelType.MINDIR, self.context
            )
            print("Running LLM prefill...")
            t0 = time.time()
            bucket = _prefill_bucket_for(input_ids.shape[1])
            input_ids, attention_mask, position_ids_4, real_len = _pad_prefill_inputs(
                input_ids, attention_mask, position_ids_4, self.pad_token_id, bucket
            )
            image_token_cnt = (
                0 if image_embeds is None else int(np.shape(image_embeds)[0])
            )
            print(
                f"Prefill: {real_len} real tokens padded to {bucket} "
                f"(image tokens {image_token_cnt})"
            )
            merged_embeds = self._get_text_embedding().merge(
                input_ids, image_embeds, int(self.cfg.image_token_id)
            )
            prefill_feed = {
                "inputs_embeds": merged_embeds,
                "attention_mask": attention_mask.astype(np.int32),
                "position_ids": position_ids_4.astype(np.int32),
            }
            prefill_order = ["inputs_embeds", "attention_mask", "position_ids"]
            _resize_dynamic_model_inputs(
                self.prefill_model, prefill_feed, preferred_order=prefill_order
            )
            prefill_inputs = _build_mslite_inputs(
                self.prefill_model, prefill_feed, preferred_order=prefill_order
            )
            if self.device_resident_states:
                # The states total ~180 MB: predicting into device buffers keeps
                # them off PCIe between Prefill and Decode.
                device_name = f"ascend:{self.device_id}"
                prefill_out = [
                    _device_output_tensor(t, t.shape, device_name)
                    for t in self.prefill_model.get_outputs()
                ]
                self.prefill_model.predict(prefill_inputs, prefill_out)
                logits = prefill_out[0].get_data_to_numpy()
                past_conv, past_recurrent, past_kv = prefill_out[1:]
            else:
                prefill_out = self.prefill_model.predict(prefill_inputs)
                logits = prefill_out[0].get_data_to_numpy()
                past_conv = prefill_out[1].get_data_to_numpy()
                past_recurrent = prefill_out[2].get_data_to_numpy()
                past_kv = prefill_out[3].get_data_to_numpy()
            prefill_ms = (time.time() - t0) * 1000
            print(f"Prefill time: {prefill_ms:.2f} ms")
            del prefill_out
        finally:
            self.prefill_model = None
            gc.collect()
        return logits, past_conv, past_recurrent, past_kv, real_len, prefill_ms

    def _run_decode(self, logits, past_conv, past_recurrent, past_kv,
                    attention_mask, rope_deltas, max_new_tokens, real_len, stream):
        """Run the decode graph and return the generated tokens and wall time."""
        print(f"Loading decode model from {self.decode_model_path}...")
        self.decode_model = mslite.Model()
        try:
            self.decode_model.build_from_file(
                self.decode_model_path, mslite.ModelType.MINDIR, self.context
            )
            self.fixed_decode_max_seq_len = self._detect_fixed_decode_capacity()
            if self.fixed_decode_max_seq_len is not None:
                print(
                    "Detected fixed Decode cache capacity: "
                    f"{self.fixed_decode_max_seq_len}"
                )
            eos_token_id = getattr(self.processor.tokenizer, "eos_token_id", None)
            # A graph exported with last-position-only logits (the Atlas 800I A2 profile)
            # returns a single row whatever the padded sequence length is.
            logits_pos = -1 if int(logits.shape[1]) == 1 else real_len - 1
            generated, total_decode_ms = self._decode_generate(
                logits, past_conv, past_recurrent, past_kv,
                attention_mask, rope_deltas, max_new_tokens, eos_token_id,
                stream=stream, logits_pos=logits_pos,
            )
        finally:
            self.decode_model = None
            self.fixed_decode_max_seq_len = None
            gc.collect()
        return generated, total_decode_ms

    def infer(self, image_path_or_url, text_prompt, max_new_tokens=128, stream=True):
        """
        Infer text from image.
        """
        input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw = \
            self._prepare_inputs(image_path_or_url, text_prompt)
        position_ids_4, rope_deltas = _build_position_ids(
            self.cfg, input_ids, attention_mask, mm_token_type_ids, image_grid_thw
        )
        # Padding is deferred until the prefill model is built: a static graph dictates its exact
        # sequence length while the dynamic graph only accepts the compiled buckets.

        if self.no_image:
            # Text-only: skip vision.  The inputs-embeds Prefill graph has no
            # image input at all; the legacy id-based graph gets 16 dummy rows.
            image_embeds = None
            vision_ms = 0.0
            print("No image input: skipping vision tower.")
        else:
            image_embeds, vision_ms = self._run_vision(
                input_ids, pixel_values, image_grid_thw
            )

        logits, past_conv, past_recurrent, past_kv, real_len, prefill_ms = \
            self._run_prefill(input_ids, attention_mask, position_ids_4, image_embeds)

        generated, total_decode_ms = self._run_decode(
            logits, past_conv, past_recurrent, past_kv, attention_mask, rope_deltas,
            max_new_tokens, real_len, stream
        )

        total_ms = vision_ms + prefill_ms + total_decode_ms
        throughput = len(generated) / (total_ms / 1000) if total_ms > 0 else 0
        print(f"Total time: {total_ms:.2f} ms, throughput: {throughput:.2f} tok/s")

        return self.processor.tokenizer.decode(generated, skip_special_tokens=True)


def main():
    """
    Main function.
    """
    parser = argparse.ArgumentParser(
        description="Qwen3.5-4B MindSpore Lite inference (vision + prefill + decode)"
    )
    parser.add_argument("--vision-model", type=str, default="",
                        help="Path to qwen3_5_vision.mindir (unused with --no-image)")
    parser.add_argument("--prefill-model", type=str, required=True,
                        help="Path to qwen3_5_llm_prefill.mindir")
    parser.add_argument("--decode-model", type=str, required=True,
                        help="Path to qwen3_5_llm_decode.mindir")
    parser.add_argument("--processor", type=str,
                        default="./Qwen3.5-4B",
                        help="Processor ID or local path")
    parser.add_argument("--image", type=str,
                        default="./demo.jpeg",
                        help="Image path or URL")
    parser.add_argument("--no-image", action="store_true",
                        help="Text-only: skip the vision tower (the Prefill graph "
                             "is shared with the image path)")
    parser.add_argument("--prompt", type=str, default="Describe this image.", help="Text prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=128,
                        help="Processor image size; 128/256/512 map to the three "
                             "compiled Vision patch gears")
    parser.add_argument("--device-id", type=int, default=0, help="Ascend device ID")
    parser.add_argument("--host-state-roundtrip", action="store_true",
                        help="Copy the Prefill -> Decode states through host memory "
                             "instead of keeping them on device (debugging aid)")

    args = parser.parse_args()

    inferencer = Qwen354BInferencer(
        vision_model_path=args.vision_model,
        prefill_model_path=args.prefill_model,
        decode_model_path=args.decode_model,
        processor_id=args.processor,
        device="ascend",
        device_id=args.device_id,
        image_size=args.image_size,
        no_image=args.no_image,
        device_resident_states=not args.host_state_roundtrip,
    )
    result = inferencer.infer(args.image, args.prompt, max_new_tokens=args.max_new_tokens)

    print("\n" + "=" * 50)
    print(f"Input Prompt: {args.prompt}")
    print(f"Generated Response: {result}")
    print("=" * 50)


if __name__ == "__main__":
    main()
