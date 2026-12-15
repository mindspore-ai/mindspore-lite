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
#ifndef LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_TARGET_GRAPH_NODE_H
#define LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_TARGET_GRAPH_NODE_H
#include "speculative/dflash/dflash_graph_node.h"
namespace mslite_llm {
// Executes target + injection and accepts verified tokens in output postprocessing.
class DFlashTargetGraphNode final : public DFlashGraphNode {
 public:
  MSLlmStatus Reset() override;

 protected:
  MSLlmStatus OnBuild() override;
  MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) override;
  MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t gear) override;

 private:
  MSLlmStatus CollectPrefill(PipelineContext *ctx, size_t gear);
  MSLlmStatus PrepareCandidates(PipelineContext *ctx, size_t gear);
  bool prefill_complete_ = false;
  int32_t prefill_token_ = -1;
  std::vector<int32_t> candidates_;
  std::vector<int32_t> generated_;
  PipelineRequest block_request_;
};
}  // namespace mslite_llm
#endif  // LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_TARGET_GRAPH_NODE_H
