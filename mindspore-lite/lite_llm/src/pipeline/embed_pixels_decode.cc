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
#include "pipeline/embed_pixels.h"

#include <string>
#include <vector>

#include "graph/graph_node_log.h"
#include "vision/image_decode.h"
#include "vision/image_preprocess.h"

namespace mslite_llm {
namespace pipeline {

// Compiled only when MSLITE_LLM_IMAGE_DECODE is on (src/CMakeLists.txt drops
// embed_pixels_stub.cc and keeps vision/image_decode.cc), so the decoder path
// exists exactly when the system image decoder is linked.
MSLLMStatus PrepareEmbedPixels(InternalEngine *e, const std::vector<MSLLMImageBytes> &images,
                               std::vector<std::vector<uint16_t>> *pixels) {
  const VisionConfig vision = EmbedVisionConfig(e);
  mslite::vision::PreprocessConfig cfg;
  cfg.target_height = vision.image_size;
  cfg.target_width = vision.Width();
  cfg.patch_size = vision.patch_size;
  cfg.temporal_patch_size = vision.temporal_patch_size;
  cfg.spatial_merge_size = vision.spatial_merge_size;
  cfg.in_channels = vision.in_channels;
  pixels->reserve(images.size());
  for (const auto &image : images) {
    mslite::vision::DecodedRgbImage decoded;
    std::string decode_error;
    if (!mslite::vision::DecodeImageRgb(image.data, image.size, &decoded, &decode_error)) {
      GraphLogError() << decode_error;
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    std::vector<uint16_t> pixel_values;
    std::string preprocess_error;
    const mslite::vision::PreprocessImageInput preprocess_input{decoded.pixels.data(), decoded.height, decoded.width};
    if (!mslite::vision::PreprocessRgbImage(preprocess_input, cfg, &pixel_values, &preprocess_error)) {
      GraphLogError() << preprocess_error;
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    pixels->push_back(std::move(pixel_values));
  }
  return kMSLLM_SUCCESS;
}

}  // namespace pipeline
}  // namespace mslite_llm
