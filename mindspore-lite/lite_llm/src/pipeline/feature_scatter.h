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
#ifndef LITE_LLM_SRC_PIPELINE_FEATURE_SCATTER_H
#define LITE_LLM_SRC_PIPELINE_FEATURE_SCATTER_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph/graph_node_base.h"

namespace mslite_llm {
namespace pipeline {

/// Runtime of the ``scatter_rows`` bindings: the per-image feature buffer the
/// source stage copies into, its slot layout, and the token -> feature row
/// table of the current request. Created only when the entry pipeline declares
/// scatter bindings; the layout is fixed once by Pipeline::Compile (Plan),
/// Run* only rebuilds the per-request tables (PrepareRequest).
class FeatureScatter {
 public:
  FeatureScatter() = default;
  ~FeatureScatter() = default;
  FeatureScatter(const FeatureScatter &) = delete;
  FeatureScatter &operator=(const FeatureScatter &) = delete;

  // Fixes the layout from the row spans of the scatter bindings, in their
  // final order (slot 0 is the base); \p hidden is the row width shared by
  // all scatter targets, \p context_limit sizes the token table.
  MSLlmStatus Plan(const std::vector<size_t> &slot_rows, int64_t hidden, int64_t context_limit);

  // Maps the image tokens of this request to consecutive rows of their
  // image's base slot and grows the feature buffer to hold every image.
  MSLlmStatus PrepareRequest(const PipelineRequest &request);

  // Marks every token text again; feature rows stay until overwritten.
  void Reset();

  // Scatter slots, the row offset where each slot starts inside one image
  // block, and the uint16 elements of one image block.
  size_t slots() const { return slot_offsets_.size(); }
  size_t slot_offset(size_t slot) const { return slot_offsets_[slot]; }
  size_t stride() const { return stride_; }
  // Token span of one image: the rows of the base slot (slot 0).
  size_t base_rows() const { return base_rows_; }

  // Runtime views handed to the nodes through PipelineContext.
  uint16_t *buf() { return buf_.data(); }
  const int32_t *row_of_token() const { return row_of_token_.data(); }

 private:
  // One slot per scatter binding, in order; the buffer is image-major:
  // image * stride_ + row * hidden_.
  std::vector<size_t> slot_offsets_;   // rows, per slot
  std::vector<uint16_t> buf_;          // grows to request.image_count * stride_
  std::vector<int32_t> row_of_token_;  // [absolute token position] -> row, -1 for text
  int64_t hidden_ = 0;                 // row width of the feature buffer
  size_t stride_ = 0;                  // uint16 elements per image
  size_t base_rows_ = 0;               // token span of one image
};

}  // namespace pipeline
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_PIPELINE_FEATURE_SCATTER_H
