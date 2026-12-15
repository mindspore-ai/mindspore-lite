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
#ifndef LITE_LLM_SRC_GRAPH_PIPELINE_IMAGE_H
#define LITE_LLM_SRC_GRAPH_PIPELINE_IMAGE_H

#include <cstddef>
#include <cstdint>

namespace mslite_llm {

/// One image of a request, already preprocessed. ``size`` must equal the byte
/// size of the ``image`` input of the vision graph.
struct PipelineImage {
  const uint16_t *data = nullptr;
  size_t size = 0;
  int32_t token_start = 0;  // position in input_ids
  int32_t token_len = 0;    // must equal the rows of one image
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_PIPELINE_IMAGE_H
