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
#include "speculative/dflash/dflash_target_graph_node.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include "sampler/sampler.h"
#include "sampler/sampling_params.h"
namespace mslite_llm {
MSLlmStatus DFlashTargetGraphNode::OnBuild() {
  const auto status = DFlashGraphNode::OnBuild();
  if (status != MSLLM_SUCCESS) return status;
  candidates_.resize(static_cast<size_t>(chunk_size()));
  generated_.resize(candidates_.size());
  return MSLLM_SUCCESS;
}
MSLlmStatus DFlashTargetGraphNode::Reset() {
  prefill_complete_ = false;
  return DFlashGraphNode::Reset();
}
MSLlmStatus DFlashTargetGraphNode::OnPrepareInput(PipelineContext *ctx, size_t gear) {
  if (!ctx->request || !ctx->output || ctx->request->image_count != 0) return MSLLM_ERROR_INVALID_ARGS;
  if (prefill_complete_) {
    const auto status = PrepareCandidates(ctx, gear);
    if (status != MSLLM_SUCCESS) return status;
  }
  return DFlashGraphNode::OnPrepareInput(ctx, gear);
}
MSLlmStatus DFlashTargetGraphNode::PrepareCandidates(PipelineContext *ctx, size_t gear) {
  if (ctx->position < 0 || ctx->position >= SequenceLimit()) return MSLLM_ERROR_INVALID_ARGS;
  const auto &draft = *ctx->output;
  const auto valid = static_cast<size_t>(std::min(gear_seq(gear), SequenceLimit() - ctx->position));
  if (!draft.logits || draft.logits_size != sample_vocab() ||
      draft.logits_rows != static_cast<size_t>(gear_seq(gear)) || valid > candidates_.size() ||
      !ctx->request->input_ids || ctx->request->input_len != 1)
    return MSLLM_ERROR_INVALID_ARGS;
  candidates_[0] = ctx->request->input_ids[0];
  for (size_t row = 1; row < valid; ++row) {
    const float *logits = draft.logits + row * draft.logits_size;
    const int32_t token = GreedyArgMax(logits, draft.logits_size);
    if (token < 0 || !std::isfinite(logits[token])) return MSLLM_ERROR_INFERENCE;
    candidates_[row] = token;
  }
  block_request_ = *ctx->request;
  block_request_.input_ids = candidates_.data();
  block_request_.input_len = valid;
  ctx->request = &block_request_;
  ctx->valid = valid;
  return MSLLM_SUCCESS;
}
MSLlmStatus DFlashTargetGraphNode::CollectPrefill(PipelineContext *ctx, size_t gear) {
  const auto status = DFlashGraphNode::OnCollectOutput(ctx, gear);
  if (status != MSLLM_SUCCESS) return status;
  prefill_complete_ = ctx->tail_chunk;
  if (!ctx->sampling || !ctx->sampling->sample_logits || !prefill_complete_) return MSLLM_SUCCESS;
  if (sample_vocab() == 0 || sample_vocab() > INT32_MAX) return MSLLM_ERROR_INVALID_ARGS;
  prefill_token_ = ctx->sampling->sample_logits(ctx->output->logits, sample_vocab());
  if (prefill_token_ < 0 || static_cast<size_t>(prefill_token_) >= sample_vocab()) return MSLLM_ERROR_INFERENCE;
  ctx->output->generated_token_ids = &prefill_token_;
  ctx->output->generated_token_count = 1;
  return MSLLM_SUCCESS;
}
MSLlmStatus DFlashTargetGraphNode::OnCollectOutput(PipelineContext *ctx, size_t gear) {
  *ctx->output = {};
  if (!prefill_complete_) return CollectPrefill(ctx, gear);
  ctx->output->logits = static_cast<const float *>(Logits(gear).data);
  ctx->output->logits_size = sample_vocab();
  ctx->output->logits_rows = ctx->valid;
  if (!ctx->sampling || !ctx->sampling->sample_logits) return MSLLM_SUCCESS;
  const size_t limit = std::min(ctx->valid, static_cast<size_t>(SequenceLimit() - ctx->position - 1));
  if (limit == 0 || sample_vocab() > INT32_MAX) return MSLLM_ERROR_INVALID_ARGS;
  const size_t stride = static_cast<size_t>(Logits(gear).attr.shape.back());
  size_t count = 0;
  for (size_t row = 0; row < limit; ++row) {
    const int32_t token = ctx->sampling->sample_logits(ctx->output->logits + row * stride, sample_vocab());
    if (token < 0 || static_cast<size_t>(token) >= sample_vocab()) return MSLLM_ERROR_INFERENCE;
    generated_[count++] = token;
    // A mismatch emits the target replacement; the final row emits the bonus.
    if (row + 1 == ctx->valid || token != candidates_[row + 1]) break;
  }
  ctx->output->generated_token_ids = generated_.data();
  ctx->output->generated_token_count = count;
  return MSLLM_SUCCESS;
}
}  // namespace mslite_llm
