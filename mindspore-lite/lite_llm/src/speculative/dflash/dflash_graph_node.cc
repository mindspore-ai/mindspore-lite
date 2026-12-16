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
#include "speculative/dflash/dflash_graph_node.h"

#include <algorithm>
#include <numeric>
#include "graph/graph_node_log.h"
#include "include/securec.h"

namespace mslite_llm {
namespace {
constexpr size_t kFp16Bytes = sizeof(uint16_t);
// Logits are laid out as [batch=1, seq, vocab].
constexpr size_t kLogitsRank = 3;

// Every gear declares the same positive last dim for input \p index.
bool SameLastDim(const GraphBuildPlan &plan, size_t index, int64_t *dim) {
  if (plan.gears.empty() || index >= plan.gears[0].input_shapes.size()) {
    return false;
  }
  int64_t value = 0;
  for (const GearDesc &gear : plan.gears) {
    const std::vector<int64_t> &shape = gear.input_shapes[index];
    if (shape.empty() || shape.back() <= 0 || (value != 0 && shape.back() != value)) {
      return false;
    }
    value = shape.back();
  }
  *dim = value;
  return true;
}

bool IsFp16(const GraphBuildPlan &plan, size_t index) {
  return std::all_of(plan.gears.begin(), plan.gears.end(),
                     [index](const GearDesc &gear) { return gear.input_dtypes[index] == TensorDtype::kFp16; });
}

size_t DeclaredBytes(const GearDesc &gear, size_t index) {
  const auto &shape = gear.input_shapes[index];
  return std::accumulate(shape.begin(), shape.end(), TensorDtypeSize(gear.input_dtypes[index]),
                         [](size_t bytes, int64_t dim) { return bytes * static_cast<size_t>(dim); });
}

// Vocab implied by the byte size of the embedding_weight input.
int64_t VocabFromWeightBytes(EmbeddingFormat format, size_t bytes, int64_t hidden) {
  if (bytes == 0 || hidden <= 0) {
    return EmbeddingTable::kUnknownVocab;
  }
  const size_t hidden_bytes = static_cast<size_t>(hidden);
  switch (format) {
    case EmbeddingFormat::kFP16:
      return bytes % (kFp16Bytes * hidden_bytes) == 0 ? static_cast<int64_t>(bytes / (kFp16Bytes * hidden_bytes))
                                                      : EmbeddingTable::kUnknownVocab;
    case EmbeddingFormat::kW4A16: {
      // One blob: 18 bytes per group of 32, hidden / 32 groups per row.
      if (bytes % 18 != 0 || hidden % 32 != 0) {
        return EmbeddingTable::kUnknownVocab;
      }
      const size_t groups = bytes / 18;
      const size_t groups_per_row = static_cast<size_t>(hidden) / 32;
      return groups % groups_per_row == 0 ? static_cast<int64_t>(groups / groups_per_row)
                                          : EmbeddingTable::kUnknownVocab;
    }
    case EmbeddingFormat::kS16S4:
      // Weight input holds the packed int8 rows: V * H / 2 bytes.
      return hidden_bytes % 2 == 0 && bytes % (hidden_bytes / 2) == 0 ? static_cast<int64_t>(bytes / (hidden_bytes / 2))
                                                                      : EmbeddingTable::kUnknownVocab;
    default:
      return EmbeddingTable::kUnknownVocab;
  }
}

}  // namespace

MSLlmStatus DFlashGraphNode::OnInit() {
  if (plan().gears.empty() || decl().options.rope_type != RopeType::kDefault ||
      !FindInput(kRoleSeqLen, &seq_len_slot_) || !FindInput(kRoleAttentionMask, &mask_slot_) ||
      !FindInput(kRoleTokenEmbeds, &token_embeds_slot_) || !FindOutput(kRoleLogits, &logits_slot_))
    return MSLLM_ERROR_INVALID_ARGS;
  const bool cos = FindInput(kRoleRopeCos, &cos_slot_);
  const bool sin = FindInput(kRoleRopeSin, &sin_slot_);
  if (cos != sin) return MSLLM_ERROR_INVALID_ARGS;
  FindInput(kRoleLmheadIndex, &lmhead_slot_);
  FindInput(kRoleEmbeddingWeight, &weight_slot_);
  FindInput(kRoleEmbeddingScale, &scale_slot_);
  auto status = ConfigureShapes();
  if (status != MSLLM_SUCCESS) return status;
  status = ConfigureEmbedding();
  return status == MSLLM_SUCCESS ? ConfigureExecutorPlan() : status;
}

MSLlmStatus DFlashGraphNode::ConfigureShapes() {
  if (!SameLastDim(plan(), token_embeds_slot_, &hidden_size_) || !IsFp16(plan(), token_embeds_slot_) ||
      !SameLastDim(plan(), mask_slot_, &max_length_) || !IsFp16(plan(), mask_slot_))
    return MSLLM_ERROR_INVALID_ARGS;
  if (cos_slot_ != kNoSlot &&
      (!SameLastDim(plan(), cos_slot_, &head_dim_) || !IsFp16(plan(), cos_slot_) || !IsFp16(plan(), sin_slot_)))
    return MSLLM_ERROR_INVALID_ARGS;
  context_limit_ = decl().options.logical_context_length > 0 ? decl().options.logical_context_length : max_length_;
  if (context_limit_ > max_length_) return MSLLM_ERROR_INVALID_ARGS;
  for (const auto &gear : plan().gears) {
    const auto status = ValidateGear(gear);
    if (status != MSLLM_SUCCESS) return status;
    chunk_size_ = std::max(chunk_size_, gear.seq);
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::ValidateGear(const GearDesc &gear) const {
  const auto &shape = gear.input_shapes[token_embeds_slot_];
  if (shape != std::vector<int64_t>{1, gear.seq, hidden_size_} || gear.seq <= 0 ||
      max_length_ - context_limit_ < gear.seq - 1 || gear.input_dtypes[seq_len_slot_] != TensorDtype::kInt32 ||
      DeclaredBytes(gear, seq_len_slot_) != sizeof(int32_t) ||
      DeclaredBytes(gear, mask_slot_) != static_cast<size_t>(gear.seq * max_length_) * sizeof(uint16_t))
    return MSLLM_ERROR_INVALID_ARGS;
  if (cos_slot_ != kNoSlot && (gear.input_shapes[cos_slot_] != std::vector<int64_t>{1, gear.seq, head_dim_} ||
                               gear.input_shapes[sin_slot_] != gear.input_shapes[cos_slot_]))
    return MSLLM_ERROR_INVALID_ARGS;
  if (lmhead_slot_ != kNoSlot && (gear.input_dtypes[lmhead_slot_] != TensorDtype::kInt32 ||
                                  DeclaredBytes(gear, lmhead_slot_) != static_cast<size_t>(gear.seq) * sizeof(int32_t)))
    return MSLLM_ERROR_INVALID_ARGS;
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::ConfigureEmbedding() {
  if (scale_slot_ != kNoSlot && weight_slot_ == kNoSlot) return MSLLM_ERROR_INVALID_ARGS;
  const auto &options = decl().options;
  const size_t table_slot = weight_slot_ != kNoSlot ? weight_slot_ : token_embeds_slot_;
  const auto &table = decl().inputs[table_slot].table;
  if (table.empty() || (scale_slot_ != kNoSlot && decl().inputs[scale_slot_].table != table))
    return MSLLM_ERROR_INVALID_ARGS;
  const int64_t vocab =
    weight_slot_ == kNoSlot
      ? EmbeddingTable::kUnknownVocab
      : VocabFromWeightBytes(options.embedding_format, DeclaredBytes(plan().gears[0], weight_slot_), hidden_size_);
  if (weight_slot_ != kNoSlot && vocab == EmbeddingTable::kUnknownVocab) return MSLLM_ERROR_INVALID_ARGS;
  return embedding_.Configure(vocab, hidden_size_, options.embedding_format, options.embedding_activation_scale)
           ? MSLLM_SUCCESS
           : MSLLM_ERROR_INVALID_ARGS;
}

MSLlmStatus DFlashGraphNode::ConfigureExecutorPlan() {
  std::vector<std::string> names;
  if (decl().has_gears) {
    names.resize(decl().gears.size());
    std::transform(decl().gears.begin(), decl().gears.end(), names.begin(),
                   [](const auto &gear) { return gear.first; });
  } else {
    names.emplace_back();
  }
  for (size_t i = 0; i < names.size(); ++i) {
    auto &gear = mutable_plan().gears[i];
    for (const auto &output : decl().outputs) {
      std::vector<int64_t> shape;
      if (!output.shape.empty()) {
        GraphDecl graph = decl();
        graph.inputs = {output};
        std::vector<std::vector<int64_t>> resolved;
        std::string error;
        if (!ResolveInputShapes(graph, names[i], &resolved, &error)) return MSLLM_ERROR_INVALID_ARGS;
        shape = resolved[0];
      }
      gear.output_shapes.push_back(std::move(shape));
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::LoadTables() {
  // Rope: max_length rows of head_dim fp16; mask: a max_length x max_length
  // matrix. Sizes are fixed by the graph's own input declarations.
  const size_t rope_count = static_cast<size_t>(max_length_) * static_cast<size_t>(head_dim_);
  const size_t mask_count = static_cast<size_t>(max_length_) * static_cast<size_t>(max_length_);
  struct Table {
    size_t slot;
    std::vector<uint16_t> *dst;
    size_t count;
    const char *what;
  };
  const std::vector<Table> tables = {{cos_slot_, &cos_table_, rope_count, kRoleRopeCos},
                                     {sin_slot_, &sin_table_, rope_count, kRoleRopeSin},
                                     {mask_slot_, &mask_table_, mask_count, kRoleAttentionMask}};
  for (const Table &table : tables) {
    if (table.slot == kNoSlot) {
      continue;
    }
    std::vector<uint8_t> bytes;
    if (!ReadResource(decl().inputs[table.slot].table, &bytes) || bytes.size() != table.count * sizeof(uint16_t)) {
      GraphLogError() << "graph '" << decl().id << "': " << table.what << " table must hold " << table.count
                      << " fp16 values";
      return MSLLM_ERROR_MODEL_LOAD;
    }
    table.dst->resize(table.count);
    if (memcpy_s(table.dst->data(), table.count * sizeof(uint16_t), bytes.data(), bytes.size()) != EOK) {
      return MSLLM_ERROR_INTERNAL;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::UploadEmbedding() {
  const std::string &entry =
    weight_slot_ != kNoSlot ? decl().inputs[weight_slot_].table : decl().inputs[token_embeds_slot_].table;
  if (!ReadResource(entry, &embedding_blob_) || !embedding_.Load(embedding_blob_.data(), embedding_blob_.size())) {
    GraphLogError() << "graph '" << decl().id << "': embedding table '" << entry
                    << "' does not match its declared shape and embedding_format";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (weight_slot_ == kNoSlot) {
    // Host lookup only: the node keeps the blob.
    return MSLLM_SUCCESS;
  }
  // The graph looks rows up itself. Upload once, then read the rows from the
  // uploaded tensors so the host keeps no copy of the table.
  const uint8_t *weight_data = nullptr;
  const uint8_t *scale_data = nullptr;
  const ExecutorBuffer weight = ConstInput(weight_slot_);
  const size_t upload_bytes = embedding_.weight_bytes() + embedding_.scale_bytes();
  if (scale_slot_ == kNoSlot) {
    if (weight.attr.bytes != upload_bytes ||
        memcpy_s(weight.data, weight.attr.bytes, embedding_blob_.data(), upload_bytes) != EOK) {
      GraphLogError() << "graph '" << decl().id << "': embedding_weight does not hold the table (" << weight.attr.bytes
                      << " vs " << upload_bytes << " bytes)";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    weight_data = static_cast<const uint8_t *>(weight.data);
    scale_data = embedding_.scale_bytes() == 0 ? nullptr : weight_data + embedding_.weight_bytes();
  } else {
    const ExecutorBuffer scale = ConstInput(scale_slot_);
    if (weight.attr.bytes != embedding_.weight_bytes() || scale.attr.bytes != embedding_.scale_bytes() ||
        memcpy_s(weight.data, weight.attr.bytes, embedding_blob_.data(), embedding_.weight_bytes()) != EOK ||
        memcpy_s(scale.data, scale.attr.bytes, embedding_blob_.data() + embedding_.weight_bytes(),
                 embedding_.scale_bytes()) != EOK) {
      GraphLogError() << "graph '" << decl().id << "': embedding_weight / embedding_scale do not hold the table ("
                      << weight.attr.bytes << "+" << scale.attr.bytes << " vs " << upload_bytes << " bytes)";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    weight_data = static_cast<const uint8_t *>(weight.data);
    scale_data = static_cast<const uint8_t *>(scale.data);
  }
  if (!embedding_.Bind(weight_data, scale_data)) {
    return MSLLM_ERROR_INTERNAL;
  }
  std::vector<uint8_t>().swap(embedding_blob_);
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::CacheBuffers() {
  inputs_.resize(gear_count());
  logits_.resize(gear_count());
  for (size_t gear = 0; gear < gear_count(); ++gear) {
    for (size_t slot = 0; slot < decl().inputs.size(); ++slot) {
      const auto buffer = InputBuffer(gear, slot);
      if (!buffer.data || !buffer.attr.dtype_known || buffer.attr.dtype != plan().gears[gear].input_dtypes[slot] ||
          buffer.attr.bytes < DeclaredBytes(plan().gears[gear], slot))
        return MSLLM_ERROR_INVALID_ARGS;
      inputs_[gear].push_back(buffer);
    }
    if (lmhead_slot_ != kNoSlot) {
      auto *indices = static_cast<int32_t *>(inputs_[gear][lmhead_slot_].data);
      std::iota(indices, indices + gear_seq(gear), int32_t{0});
    }
    auto &logits = logits_[gear];
    logits = OutputBuffer(gear, logits_slot_);
    if (!logits.data || !logits.attr.dtype_known || logits.attr.dtype != TensorDtype::kFp32 ||
        logits.attr.shape.size() != kLogitsRank || logits.attr.shape[0] != 1 ||
        logits.attr.shape[1] != gear_seq(gear) || logits.attr.shape.back() != vocab_size())
      return MSLLM_ERROR_INVALID_ARGS;
  }
  sample_vocab_ = static_cast<size_t>(vocab_size());
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::OnBuild() {
  auto status = LoadTables();
  if (status != MSLLM_SUCCESS) return status;
  status = UploadEmbedding();
  return status == MSLLM_SUCCESS ? CacheBuffers() : status;
}

MSLlmStatus DFlashGraphNode::OnPrepareRequest(const PipelineRequest &request) {
  if (request.position < 0 || request.position > context_limit_ || request.image_count != 0 ||
      request.input_len > static_cast<size_t>(context_limit_ - request.position))
    return MSLLM_ERROR_INVALID_ARGS;
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::WritePosition(PipelineContext *ctx, size_t gear) {
  auto &input = inputs_[gear][seq_len_slot_];
  if (memcpy_s(input.data, input.attr.bytes, &ctx->position, sizeof(int32_t)) != EOK) return MSLLM_ERROR_INTERNAL;
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::WriteRope(PipelineContext *ctx, size_t gear) {
  if (cos_slot_ == kNoSlot) return MSLLM_SUCCESS;
  const size_t offset = static_cast<size_t>(ctx->position * head_dim_);
  const size_t bytes = static_cast<size_t>(gear_seq(gear) * head_dim_) * sizeof(uint16_t);
  const auto &cos = inputs_[gear][cos_slot_];
  const auto &sin = inputs_[gear][sin_slot_];
  if (memcpy_s(cos.data, cos.attr.bytes, cos_table_.data() + offset, bytes) != EOK ||
      memcpy_s(sin.data, sin.attr.bytes, sin_table_.data() + offset, bytes) != EOK)
    return MSLLM_ERROR_INTERNAL;
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::WriteMask(PipelineContext *ctx, size_t gear) {
  const auto &input = inputs_[gear][mask_slot_];
  const int64_t seq = gear_seq(gear);
  const size_t bytes = static_cast<size_t>(seq * max_length_) * sizeof(uint16_t);
  if (memcpy_s(input.data, input.attr.bytes, mask_table_.data() + ctx->position * max_length_, bytes) != EOK)
    return MSLLM_ERROR_INTERNAL;
  auto *mask = static_cast<uint16_t *>(input.data);
  const int64_t valid_end = ctx->position + static_cast<int64_t>(ctx->valid);
  for (int64_t row = 0; row < seq; ++row) {
    if (bidirectional_) std::fill(mask + row * max_length_, mask + row * max_length_ + valid_end, uint16_t{0});
    std::fill(mask + row * max_length_ + valid_end, mask + (row + 1) * max_length_, uint16_t{0xfbff});
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::WriteEmbeddings(PipelineContext *ctx, size_t gear) {
  auto *embeds = static_cast<uint16_t *>(inputs_[gear][token_embeds_slot_].data);
  for (size_t i = 0; i < ctx->valid; ++i) {
    if (!embedding_.Row(ctx->request->input_ids[i], embeds + i * hidden_size_)) return MSLLM_ERROR_INVALID_ARGS;
  }
  std::fill(embeds + ctx->valid * hidden_size_, embeds + gear_seq(gear) * hidden_size_, uint16_t{0});
  return MSLLM_SUCCESS;
}

MSLlmStatus DFlashGraphNode::OnPrepareInput(PipelineContext *ctx, size_t gear) {
  if (!ctx->request || !ctx->request->input_ids || !ctx->output || ctx->request->image_count != 0 || ctx->valid == 0 ||
      ctx->valid > static_cast<size_t>(gear_seq(gear)) || ctx->valid > ctx->request->input_len || ctx->position < 0 ||
      ctx->position + gear_seq(gear) > max_length_ || ctx->position + static_cast<int64_t>(ctx->valid) > context_limit_)
    return MSLLM_ERROR_INVALID_ARGS;
  auto status = WritePosition(ctx, gear);
  if (status != MSLLM_SUCCESS) return status;
  status = WriteRope(ctx, gear);
  if (status != MSLLM_SUCCESS) return status;
  status = WriteMask(ctx, gear);
  return status == MSLLM_SUCCESS ? WriteEmbeddings(ctx, gear) : status;
}

MSLlmStatus DFlashGraphNode::OnCollectOutput(PipelineContext *ctx, size_t gear) {
  *ctx->output = {};
  const auto &buffer = logits_[gear];
  const size_t width = static_cast<size_t>(buffer.attr.shape.back());
  ctx->output->logits = static_cast<const float *>(buffer.data) + (ctx->valid - 1) * width;
  ctx->output->logits_size = sample_vocab_;
  return MSLLM_SUCCESS;
}
}  // namespace mslite_llm
