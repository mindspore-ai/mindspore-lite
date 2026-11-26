#!/usr/bin/env python3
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
"""Generate golden files for tests/ut/test_image_preprocess.cc.

Writes into tests/data/image_preprocess/:
  input_96x64.rgb   raw RGB bytes, used to test preprocessing without a decoder
  input_96x64.png   deterministic RGB test image (lossless — the C++ system
                    decode is byte-identical to PIL's)
  input_96x64.jpg   same image re-encoded as JPEG (decode smoke test only;
                    JPEG decoder rounding may differ, so no bitwise golden)
  golden_64x64.bin  expected pixel_values fp16 LE for target 64x64
  golden_64x32.bin  expected pixel_values fp16 LE for target 64x32 (rect grid)

The goldens mirror the HF Qwen2VL/Qwen3VL image processor numerics for a
forced target size: PIL BICUBIC resize (uint8) -> /255 -> (x-0.5)/0.5 ->
[C, T, P, P] patchify with the frame duplicated (patch 16, merge 2, tp 2 —
the reshape/transpose lines are verbatim from
transformers/models/qwen2_vl/image_processing_qwen2_vl.py::_preprocess).

Run:  python3 gen_image_preprocess_golden.py   (needs numpy + Pillow only)
"""
import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

PATCH, MERGE, TP, CHANNELS = 16, 2, 2, 3
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "image_preprocess"
SRC_H, SRC_W = 96, 64  # deliberately patch-unaligned, non-square


def make_image():
    """Create a deterministic RGB source image for golden tests."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(SRC_H, SRC_W, 3), dtype=np.uint8)


def golden_pixels(img, target_h, target_w):
    """PIL BICUBIC resize -> normalize -> patchify, mirroring HF _preprocess."""
    resized = img.resize((target_w, target_h), Image.BICUBIC)
    x = np.asarray(resized, dtype=np.float32) / 255.0  # [H, W, C]
    x = (x - 0.5) / 0.5
    x = x.transpose(2, 0, 1)  # [C, H, W] channels-first (HF data_format FIRST)
    x = np.stack([x, x])  # duplicate the frame up to temporal_patch_size [T, C, H, W]

    grid_h, grid_w = target_h // PATCH, target_w // PATCH
    patches = x.reshape(
        1, TP, CHANNELS, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    rows = patches.reshape(grid_h * grid_w, CHANNELS * TP * PATCH * PATCH)
    return rows.astype(np.float16)


def main():
    """Generate decoder inputs and reference patch tensors."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(make_image(), "RGB")
    (OUT_DIR / "input_96x64.rgb").write_bytes(img.tobytes())
    img.save(OUT_DIR / "input_96x64.png")
    img.save(OUT_DIR / "input_96x64.jpg", quality=90)

    for target_h, target_w in ((64, 64), (64, 32)):
        pixels = golden_pixels(img, target_h, target_w)
        out = OUT_DIR / f"golden_{target_h}x{target_w}.bin"
        pixels.tofile(out)
        logger.info("%s: %s fp16, %d bytes", out.name, pixels.shape, out.stat().st_size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
