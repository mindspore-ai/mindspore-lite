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
#include "pipeline/feature_scatter.h"

#include <algorithm>

#include "graph/graph_node_log.h"

namespace mslite_llm {
namespace pipeline {

MSLlmStatus FeatureScatter::Plan(const std::vector<size_t> &slot_rows, int64_t hidden, int64_t context_limit) {
  hidden_ = hidden;
  base_rows_ = slot_rows.empty() ? 0 : slot_rows[0];
  size_t rows = 0;
  slot_offsets_.clear();
  for (const size_t slot : slot_rows) {
    slot_offsets_.push_back(rows);
    rows += slot;
  }
  stride_ = rows * static_cast<size_t>(hidden_);
  if (context_limit > 0) {
    row_of_token_.assign(static_cast<size_t>(context_limit), -1);
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus FeatureScatter::PrepareRequest(const PipelineRequest &request) {
  const size_t end = static_cast<size_t>(request.position) + request.input_len;
  // Image tokens map to consecutive rows of the base slot of their image.
  std::fill(row_of_token_.begin() + request.position, row_of_token_.begin() + end, -1);
  const size_t total_rows = stride_ / static_cast<size_t>(hidden_);
  size_t previous_end = static_cast<size_t>(request.position);
  for (size_t n = 0; n < request.image_count; ++n) {
    const PipelineImage &image = request.images[n];
    const size_t start = static_cast<size_t>(image.token_start);
    const size_t len = static_cast<size_t>(image.token_len);
    if (len != base_rows_ || start < previous_end || start + len > end) {
      GraphLogError() << "image " << n << " covers " << len << " tokens at " << start << "; expected " << base_rows_
                      << " ordered tokens inside the sequence";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    for (size_t i = 0; i < len; ++i) {
      row_of_token_[start + i] = static_cast<int32_t>(n * total_rows + i);
    }
    previous_end = start + len;
  }
  const size_t needed = request.image_count * stride_;
  if (needed > buf_.size()) {
    buf_.assign(needed, 0);  // grows only; the capacity is kept
  }
  return MSLLM_SUCCESS;
}

void FeatureScatter::Reset() { std::fill(row_of_token_.begin(), row_of_token_.end(), -1); }

}  // namespace pipeline
}  // namespace mslite_llm
