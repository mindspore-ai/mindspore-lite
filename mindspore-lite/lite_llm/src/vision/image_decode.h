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
#ifndef MSLLM_VISION_IMAGE_DECODE_H
#define MSLLM_VISION_IMAGE_DECODE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mslite {
namespace vision {

/// Decode an image file into RGB uint8, row-major [height*width*3], top row
/// first. HarmonyOS dynamically loads the system ImageSource/PixelMap APIs
/// (API 20+, including decoded alpha-mode metadata). Formats depend on the
/// system decoder. EXIF orientation is not applied. RGBA inputs are composited
/// onto white per Qwen's to_rgb; LA/palette PNGs and GIFs discard alpha, preserving
/// hidden colors. Only built on HarmonyOS. Failures leave outputs unchanged.
bool LoadImageFileRgb(const char *path, std::vector<uint8_t> *rgb, int32_t *height, int32_t *width, std::string *error);

struct DecodedRgbImage {
  std::vector<uint8_t> pixels;
  int32_t height = 0;
  int32_t width = 0;
};

/// Decode encoded image bytes; no filesystem access.
bool DecodeImageRgb(const void *bytes, size_t size, DecodedRgbImage *decoded, std::string *error);

}  // namespace vision
}  // namespace mslite

#endif  // MSLLM_VISION_IMAGE_DECODE_H
