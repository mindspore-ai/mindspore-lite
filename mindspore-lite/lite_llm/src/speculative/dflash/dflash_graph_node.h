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
#ifndef LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_GRAPH_NODE_H
#define LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_GRAPH_NODE_H

#include <vector>
#include "graph/llm_graph_node.h"

namespace mslite_llm {
// Input preparation shared by the DFlash target+inject and predict graphs.
// Ordinary LlmGraphNode retains its single-row causal graph contract.
class DFlashGraphNode : public LlmGraphNode {
 public:
  explicit DFlashGraphNode(bool bidirectional = false) : bidirectional_(bidirectional) {}
  int64_t HiddenSize() const override { return hidden_size_; }
  int64_t SequenceLimit() const override { return context_limit_; }
  int64_t ChunkSize() const override { return chunk_size_; }

 protected:
  MSLlmStatus OnInit() override;
  MSLlmStatus OnBuild() override;
  MSLlmStatus OnPrepareRequest(const PipelineRequest &request) override;
  MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) override;
  MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t gear) override;
  int64_t chunk_size() const { return chunk_size_; }
  int64_t vocab_size() const { return embedding_.vocab_size(); }
  size_t sample_vocab() const { return sample_vocab_; }
  const ExecutorBuffer &Logits(size_t gear) const { return logits_[gear]; }

 private:
  MSLlmStatus ConfigureShapes();
  MSLlmStatus ValidateGear(const GearDesc &gear) const;
  MSLlmStatus ConfigureEmbedding();
  MSLlmStatus ConfigureExecutorPlan();
  MSLlmStatus LoadTables();
  MSLlmStatus UploadEmbedding();
  MSLlmStatus CacheBuffers();
  MSLlmStatus WritePosition(PipelineContext *ctx, size_t gear);
  MSLlmStatus WriteRope(PipelineContext *ctx, size_t gear);
  MSLlmStatus WriteMask(PipelineContext *ctx, size_t gear);
  MSLlmStatus WriteEmbeddings(PipelineContext *ctx, size_t gear);

  size_t seq_len_slot_ = kNoSlot;
  size_t lmhead_slot_ = kNoSlot;
  size_t cos_slot_ = kNoSlot;
  size_t sin_slot_ = kNoSlot;
  size_t mask_slot_ = kNoSlot;
  size_t token_embeds_slot_ = kNoSlot;
  size_t weight_slot_ = kNoSlot;
  size_t scale_slot_ = kNoSlot;
  size_t logits_slot_ = kNoSlot;
  int64_t hidden_size_ = 0;
  int64_t head_dim_ = 0;
  int64_t max_length_ = 0;
  int64_t context_limit_ = 0;
  int64_t chunk_size_ = 0;
  size_t sample_vocab_ = 0;
  bool bidirectional_ = false;
  EmbeddingTable embedding_;
  std::vector<uint8_t> embedding_blob_;
  std::vector<uint16_t> cos_table_;
  std::vector<uint16_t> sin_table_;
  std::vector<uint16_t> mask_table_;
  std::vector<std::vector<ExecutorBuffer>> inputs_;
  std::vector<ExecutorBuffer> logits_;
};
}  // namespace mslite_llm
#endif  // LITE_LLM_SRC_SPECULATIVE_DFLASH_DFLASH_GRAPH_NODE_H
