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
#ifndef LITE_LLM_SRC_GRAPH_LLM_GRAPH_NODE_H
#define LITE_LLM_SRC_GRAPH_LLM_GRAPH_NODE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph/embedding_table.h"
#include "graph/graph_node_base.h"
#include "sampler/sampler_ingraph.h"

namespace mslite_llm {

/// Node of kind ``llm``: a decoder om with host-side token embedding. Reads
/// its properties from its own GraphDecl (inputs, gears, options) and from
/// the executor (output shapes). Logic of the former SingleGraphDecoder.
class LlmGraphNode : public GraphNodeBase {
 public:
  static constexpr size_t kNoSlot = static_cast<size_t>(-1);

  // Fixed by OnInit / OnBuild.
  int64_t chunk_size() const { return chunk_size_; }  // largest gear seq; 0 when no gear has one
  int64_t max_length() const { return max_length_; }
  int64_t hidden_size() const { return hidden_size_; }
  int64_t vocab_size() const { return vocab_size_; }
  bool has_logits() const { return logits_slot_ != kNoSlot; }
  bool has_embedding() const { return embedding_slot_ != kNoSlot; }
  // The graph samples on-device: it declares the sample_* inputs and exports
  // the picked id as its token output.
  bool has_token() const { return token_slot_ != kNoSlot; }
  // Width the sampler reads: the narrower of the table and the logits output.
  size_t sample_vocab() const { return sample_vocab_; }
  bool needs_mrope() const { return decl().options.rope_type == RopeType::kMrope; }
  // Cascade mode: the embeds input is a ``passthrough`` filled whole by an
  // upstream stage; the node looks no tokens up and needs no table.
  bool cascade() const { return cascade_; }

  // ---- GraphNodeBase capabilities ----
  bool FeatureSource() const override { return false; }
  int64_t HiddenSize() const override { return hidden_size_; }
  int64_t SequenceLimit() const override { return max_length_; }
  int64_t ChunkSize() const override { return chunk_size_; }
  bool NeedsMrope() const override { return needs_mrope(); }
  bool OnDeviceSampling() const override { return has_token(); }
  int64_t SampleVocab() const override { return static_cast<int64_t>(sample_vocab_); }
  void SetImageGrid(int64_t grid_h, int64_t grid_w) override {
    grid_h_ = grid_h;
    grid_w_ = grid_w;
  }

 protected:
  MSLlmStatus OnInit() override;
  MSLlmStatus OnBuild() override;
  MSLlmStatus OnPrepareRequest(const PipelineRequest &request) override;
  MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) override;
  MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t gear) override;

 private:
  MSLlmStatus LoadTables();
  MSLlmStatus UploadEmbedding();
  MSLlmStatus CacheOutputs();
  MSLlmStatus WriteRope(PipelineContext *ctx, size_t gear, int64_t seq);
  MSLlmStatus WriteBoundInputs(PipelineContext *ctx, size_t gear);
  // Knobs of the in-graph sampler into the sample_* inputs of one gear.
  MSLlmStatus WriteSampleInputs(PipelineContext *ctx, size_t gear);
  // Embedding rows (or image features) of the chunk's real tokens; pad rows zero.
  MSLlmStatus WriteTokenEmbeds(PipelineContext *ctx, size_t gear, int64_t seq);
  // Writes one INT32 scalar input; a kNoSlot slot is a silent no-op.
  MSLlmStatus WriteScalar(size_t gear, size_t slot, int32_t value);
  MSLlmStatus ValidateSkipLmhead(const GearDesc &first, const NodeOptions &options);
  // Maps every SampleSlot role to its input slot and checks the dtype / shape
  // contract in one pass; all 13 sample_* inputs or none.
  MSLlmStatus ResolveSampleFields();

  size_t seq_len_slot_ = kNoSlot;
  size_t lmhead_slot_ = kNoSlot;
  size_t cos_slot_ = kNoSlot;
  size_t sin_slot_ = kNoSlot;
  size_t mask_slot_ = kNoSlot;
  // The embeds input: ``token_embeds`` when the node looks tokens up itself,
  // the first ``passthrough`` input in cascade mode.
  size_t token_embeds_slot_ = kNoSlot;
  size_t weight_slot_ = kNoSlot;
  size_t scale_slot_ = kNoSlot;
  size_t skip_lmhead_slot_ = kNoSlot;
  std::vector<size_t> zero_fill_slots_;
  size_t logits_slot_ = kNoSlot;
  size_t embedding_slot_ = kNoSlot;
  size_t token_slot_ = kNoSlot;
  // The 13 sample_* inputs of the in-graph sampler, kSampleFields order; all
  // kNoSlot when the graph outputs logits instead of a token.
  std::vector<size_t> sample_slots_;
  // One writer per gear: its bias-table cache is only valid for the device
  // buffers of that gear.
  std::vector<SampleGraphInputs> sample_inputs_;

  int64_t chunk_size_ = 0;
  int64_t max_length_ = 0;
  int64_t head_dim_ = 0;
  int64_t hidden_size_ = 0;
  int64_t vocab_size_ = 0;
  size_t sample_vocab_ = 0;
  int64_t grid_h_ = 0;
  int64_t grid_w_ = 0;
  bool cascade_ = false;
  int32_t mrope_section_[kMropeAxisCount] = {0, 0, 0};

  std::vector<uint16_t> cos_table_;
  std::vector<uint16_t> sin_table_;
  std::vector<uint16_t> mask_table_;
  // mrope staging rows of one launch.
  std::vector<uint16_t> cos_rows_;
  std::vector<uint16_t> sin_rows_;
  // [absolute token position] -> MRoPE triple; filled by OnPrepareRequest.
  std::vector<MropePos> mrope_positions_;
  EmbeddingTable embedding_;
  // Host copy of the table; released once uploaded when the graph looks
  // tokens up itself.
  std::vector<uint8_t> embedding_blob_;
  std::vector<float> embedding_out_;
  TensorDtype embedding_dtype_ = TensorDtype::kFp16;

  // Cached addresses, [gear][slot].
  std::vector<std::vector<void *>> in_ptrs_;
  std::vector<std::vector<void *>> out_ptrs_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_LLM_GRAPH_NODE_H
