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
#ifndef LITE_LLM_SRC_PIPELINE_EMBED_PIXELS_H
#define LITE_LLM_SRC_PIPELINE_EMBED_PIXELS_H

#include <cstdint>
#include <vector>

#include "llm/embed.h"
#include "manifest/graph_manifest.h"
#include "pipeline/engine_internal.h"

namespace mslite_llm {
namespace pipeline {

/// Vision parameters for preprocessing, mapped live from the pipeline's
/// vision graph image input and image tokens.
VisionConfig EmbedVisionConfig(const InternalEngine *e);

/// Decodes \p images and preprocesses them into one patch-pixel vector per
/// image, ready for the multimodal embed run. Defined by a CMake-selected TU:
/// the real decoder path when MSLITE_LLM_IMAGE_DECODE is on, a stub returning
/// NOT_SUPPORTED otherwise.
MSLLMStatus PrepareEmbedPixels(InternalEngine *e, const std::vector<MSLLMImageBytes> &images,
                               std::vector<std::vector<uint16_t>> *pixels);

}  // namespace pipeline
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_PIPELINE_EMBED_PIXELS_H
