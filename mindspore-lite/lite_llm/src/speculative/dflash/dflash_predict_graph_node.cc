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
#include "speculative/dflash/dflash_predict_graph_node.h"
#include <algorithm>
namespace mslite_llm {
namespace {
// A predict block holds the anchor token plus at least one drafted token.
constexpr int64_t kMinPredictSeq = 2;
}  // namespace

MSLlmStatus DFlashPredictGraphNode::OnBuild() {
  const auto status = DFlashGraphNode::OnBuild();
  if (status != MSLLM_SUCCESS) return status;
  mask_ = decl().options.mask_token_id;
  if (gear_count() != 1 || gear_seq(0) < kMinPredictSeq || mask_ < 0 || mask_ >= vocab_size()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (size_t slot = 0; slot < decl().inputs.size(); ++slot) {
    if (decl().inputs[slot].role == kRoleKvCache &&
        std::find(plan().imported_inputs.begin(), plan().imported_inputs.end(), slot) == plan().imported_inputs.end())
      return MSLLM_ERROR_INVALID_ARGS;
  }
  block_size_ = static_cast<size_t>(gear_seq(0));
  tokens_.resize(block_size_);
  return MSLLM_SUCCESS;
}
MSLlmStatus DFlashPredictGraphNode::OnPrepareInput(PipelineContext *ctx, size_t gear) {
  if (!ctx->output || ctx->request == nullptr || ctx->request->input_ids == nullptr || ctx->request->input_len != 1 ||
      ctx->request->input_ids[0] < 0 || ctx->request->input_ids[0] >= vocab_size())
    return MSLLM_ERROR_INVALID_ARGS;
  if (ctx->position < 0 || ctx->position >= SequenceLimit()) return MSLLM_ERROR_INVALID_ARGS;
  valid_count_ = std::min(block_size_, static_cast<size_t>(SequenceLimit() - ctx->position));
  std::fill(tokens_.begin(), tokens_.end(), mask_);
  tokens_[0] = ctx->request->input_ids[0];
  PipelineRequest block = *ctx->request;
  block.input_ids = tokens_.data();
  block.input_len = valid_count_;
  PipelineContext prepared = *ctx;
  prepared.request = &block;
  prepared.valid = valid_count_;
  return DFlashGraphNode::OnPrepareInput(&prepared, gear);
}
MSLlmStatus DFlashPredictGraphNode::OnCollectOutput(PipelineContext *ctx, size_t gear) {
  if (ctx->output == nullptr) return MSLLM_ERROR_INVALID_ARGS;
  *ctx->output = {};
  ctx->output->logits = static_cast<const float *>(Logits(gear).data);
  ctx->output->logits_size = sample_vocab();
  ctx->output->logits_rows = block_size_;
  return MSLLM_SUCCESS;
}
}  // namespace mslite_llm
