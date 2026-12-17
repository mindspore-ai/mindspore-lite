/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MSLLM_VISION_IMAGE_PREPROCESS_H
#define MSLLM_VISION_IMAGE_PREPROCESS_H

#include <cstdint>
#include <string>
#include <vector>

namespace mslite {
namespace vision {

/// On-device image preprocessing contract: replicate the HF
/// Qwen2VL/Qwen3VL image processor numerics for a fixed target grid —
/// PIL-equivalent antialiased BICUBIC resize (uint8 quantized) ->
/// /255 rescale -> per-channel normalize -> [C, T, P, P] patchify with the
/// single frame duplicated to temporal_patch_size.  The output is the exact
/// pixel_values tensor the vision graph consumes: IEEE fp16 bits (uint16),
/// [(H/P)*(W/P), C*T*P*P] row-major.
struct PreprocessConfig {
  int32_t target_height = 224;  // fixed grid height in pixels (package arch.vision.image_size)
  int32_t target_width = 224;   // fixed grid width (package arch.vision.image_width; square fallback)
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;
  int32_t spatial_merge_size = 2;  // patches per merge block side (row order groups by merge block)
  int32_t in_channels = 3;
  // Qwen3-VL family checkpoint values (preprocessor_config.json image_mean/std).
  float mean[3] = {0.5f, 0.5f, 0.5f};
  float std_dev[3] = {0.5f, 0.5f, 0.5f};
};

/// RGB uint8 image view (row-major [height*width*3], top row first).
struct PreprocessImageInput {
  const uint8_t *rgb = nullptr;
  int32_t height = 0;
  int32_t width = 0;
};

/// Preprocess an RGB uint8 image into the vision graph's pixel_values fp16
/// tensor.  Returns false with \p error set on invalid geometry.
bool PreprocessRgbImage(const PreprocessImageInput &image, const PreprocessConfig &cfg,
                        std::vector<uint16_t> *pixel_values, std::string *error);

}  // namespace vision
}  // namespace mslite

#endif  // MSLLM_VISION_IMAGE_PREPROCESS_H
