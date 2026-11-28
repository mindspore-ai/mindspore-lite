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
"""Build the processor tensors for one image request.

The accuracy runner freezes these tensors into its fixture; the performance
runner rebuilds them for each resolution it times.  Sharing the builder keeps
the benchmark and the case that guards the same request from describing
different inputs -- in particular the chat template, prompt and tensor set are
defined once.
"""
from __future__ import annotations

# The documented sample image is cann-recipes-infer's carrots.jpeg (Apache-2.0,
# see the test README). It is not checked in and no path is baked in: the image
# is always an explicit ``--image`` argument.  A real photograph is what the
# vision tower sees in service; a synthetic shape pair does not exercise the
# same activation range.
DEFAULT_IMAGE_PROMPT = "Describe the main objects in the image in one sentence."

# Fixture key for every tensor the image request hands to the model.  The keys
# are prefixed so one npz can hold both request kinds; the processor's own
# names stay visible after the prefix.
IMAGE_KEY_MAP = {
    "input_ids": "image_input_ids",
    "attention_mask": "image_attention_mask",
    "pixel_values": "image_pixel_values",
    "image_grid_thw": "image_grid_thw",
    "mm_token_type_ids": "image_mm_token_type_ids",
}


def load_processor(model_dir):
    """Load the checkpoint's processor (tokenizer + image processor)."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_dir)


def build_image_request(processor, image, prompt=DEFAULT_IMAGE_PROMPT):
    """Return the processor tensors for one image and one question.

    ``image`` is a PIL image.  The chat template is applied here, so the fused
    path sees the same text the stock pipeline would: no truncation and no
    caller-side templating.
    """
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    if set(inputs.keys()) != set(IMAGE_KEY_MAP):
        raise ValueError(
            f"processor returned {sorted(inputs.keys())}, but the fixture only "
            f"knows {sorted(IMAGE_KEY_MAP)}; update IMAGE_KEY_MAP and the "
            f"fused path together")
    return dict(inputs.items())


def build_image_inputs(model_dir, image_path, prompt=DEFAULT_IMAGE_PROMPT):
    """Load the processor and build the tensors for an image file."""
    from PIL import Image

    processor = load_processor(model_dir)
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
        inputs = build_image_request(processor, image.copy(), prompt)
    return processor, inputs
