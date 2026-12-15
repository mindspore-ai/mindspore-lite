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
#include "graph/llm_graph_node.h"

#include <algorithm>
#include <cstring>

#include "graph/graph_node_log.h"
#include "graph/sample_input_port.h"
#include "include/securec.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {
namespace {

constexpr size_t kFp16Bytes = 2;
constexpr size_t kTokenEmbedRank = 3;  // token_embeds is [1, seq, hidden]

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
  for (const GearDesc &gear : plan.gears) {
    if (gear.input_dtypes[index] != TensorDtype::kFp16) {
      return false;
    }
  }
  return true;
}

bool IsInt32(const GraphBuildPlan &plan, size_t index) {
  for (const GearDesc &gear : plan.gears) {
    if (gear.input_dtypes[index] != TensorDtype::kInt32) {
      return false;
    }
  }
  return true;
}

size_t ElementCount(const std::vector<int64_t> &shape) {
  size_t count = 1;
  for (const int64_t dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  return count;
}

size_t DeclaredBytes(const GearDesc &gear, size_t index) {
  size_t bytes = TensorDtypeSize(gear.input_dtypes[index]);
  for (const int64_t dim : gear.input_shapes[index]) {
    bytes *= static_cast<size_t>(dim);
  }
  return bytes;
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
    case EmbeddingFormat::kS16S4: {
      // Weight input holds the packed int8 rows: V * H / 2 bytes.
      if (hidden_bytes % 2 != 0) {
        return EmbeddingTable::kUnknownVocab;
      }
      const size_t row_bytes = hidden_bytes / 2;
      return bytes % row_bytes == 0 ? static_cast<int64_t>(bytes / row_bytes) : EmbeddingTable::kUnknownVocab;
    }
    default:
      return EmbeddingTable::kUnknownVocab;
  }
}

// Release mapped pages while uploading instead of keeping two full copies resident.
bool CopyEmbedding(const ExecutorBuffer &dst, const uint8_t *blob, size_t offset, const MslPackageReader *reader,
                   const std::string &entry) {
  constexpr size_t kChunkBytes = 4 * 1024 * 1024;
  auto *target = static_cast<uint8_t *>(dst.data);
  if (target == nullptr) {
    return false;
  }
  for (size_t pos = 0; pos < dst.attr.bytes;) {
    const size_t count = std::min(kChunkBytes, dst.attr.bytes - pos);
    if (memcpy_s(target + pos, dst.attr.bytes - pos, blob + offset + pos, count) != EOK) {
      return false;
    }
    if (reader != nullptr && !reader->Reclaim(entry, offset + pos, count)) {
      reader = nullptr;  // Range reclaim is best effort; retry the whole entry after upload.
    }
    pos += count;
  }
  return true;
}

// True when a sample_* input matches the dtype / shape contract of its kind.
bool MatchesSampleField(SampleSlotKind kind, const GraphBuildPlan &plan, size_t slot, int64_t max_length) {
  const std::vector<int64_t> &shape = plan.gears[0].input_shapes[slot];
  if (shape.empty()) {
    return false;
  }
  const size_t elements = ElementCount(shape);
  switch (kind) {
    case SampleSlotKind::kI32Scalar:
      return IsInt32(plan, slot) && elements == 1;
    case SampleSlotKind::kF16Scalar:
      return IsFp16(plan, slot) && elements == 1;
    case SampleSlotKind::kHistory:
      return IsInt32(plan, slot) && shape.back() == max_length;
    case SampleSlotKind::kBiasI32:
      return IsInt32(plan, slot) && shape.back() == kSampleBiasMax;
    case SampleSlotKind::kBiasF16:
      return IsFp16(plan, slot) && shape.back() == kSampleBiasMax;
  }
  return false;
}

}  // namespace

MSLlmStatus LlmGraphNode::ResolveSampleFields() {
  const GraphBuildPlan &plan = this->plan();
  sample_slots_.assign(kSampleSlotCount, kNoSlot);
  size_t found = 0;
  for (size_t i = 0; i < kSampleSlotCount; ++i) {
    if (FindInput(kSampleFields[i].role, &sample_slots_[i])) {
      ++found;
    }
  }
  if (found != 0 && found != kSampleSlotCount) {
    GraphLogError() << "graph '" << decl().id << "': the sample_* inputs go together (" << found << " of "
                    << kSampleSlotCount << " declared)";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (size_t i = 0; i < kSampleSlotCount; ++i) {
    const size_t slot = sample_slots_[i];
    if (slot == kNoSlot) {
      break;
    }
    if (!MatchesSampleField(kSampleFields[i].kind, plan, slot, max_length_)) {
      GraphLogError() << "graph '" << decl().id << "': sample input " << kSampleFields[i].role
                      << " does not match its dtype / shape contract";
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::OnInit() {
  const GraphBuildPlan &plan = this->plan();
  if (plan.gears.empty()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const GearDesc &first = plan.gears[0];
  if (!FindInput(kRoleSeqLen, &seq_len_slot_) || !FindInput(kRoleLmheadIndex, &lmhead_slot_) ||
      !FindInput(kRoleAttentionMask, &mask_slot_)) {
    GraphLogError() << "graph '" << decl().id << "': llm needs seq_len, lmhead_index and attention_mask inputs";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // The embeds input: token_embeds (host lookup) or, in a cascade, the
  // passthrough input an upstream stage fills whole.
  if (FindInput(kRoleTokenEmbeds, &token_embeds_slot_)) {
    cascade_ = false;
  } else if (FindInput(kRolePassthrough, &token_embeds_slot_)) {
    cascade_ = true;
  } else {
    GraphLogError() << "graph '" << decl().id << "': llm needs a token_embeds or passthrough embeds input";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const bool has_cos = FindInput(kRoleRopeCos, &cos_slot_);
  const bool has_sin = FindInput(kRoleRopeSin, &sin_slot_);
  if (has_cos != has_sin) {
    GraphLogError() << "graph '" << decl().id << "': rope_cos and rope_sin go together";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  FindInput(kRoleEmbeddingWeight, &weight_slot_);
  FindInput(kRoleEmbeddingScale, &scale_slot_);
  if (scale_slot_ != kNoSlot && weight_slot_ == kNoSlot) {
    GraphLogError() << "graph '" << decl().id << "': embedding_scale needs embedding_weight";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (size_t i = 0; i < decl().inputs.size(); ++i) {
    if (decl().inputs[i].role == kRoleZeroFill) {
      zero_fill_slots_.push_back(i);
    }
  }

  if (first.input_shapes[token_embeds_slot_].size() != kTokenEmbedRank ||
      first.input_shapes[token_embeds_slot_][0] != 1 || !SameLastDim(plan, token_embeds_slot_, &hidden_size_) ||
      !IsFp16(plan, token_embeds_slot_)) {
    GraphLogError() << "graph '" << decl().id << "': token_embeds must be fp16 [1, seq, hidden]";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (!SameLastDim(plan, mask_slot_, &max_length_) || !IsFp16(plan, mask_slot_)) {
    GraphLogError() << "graph '" << decl().id
                    << "': attention_mask must be fp16 with one fixed last dim over all gears";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (has_cos && (!SameLastDim(plan, cos_slot_, &head_dim_) || !IsFp16(plan, cos_slot_) || !IsFp16(plan, sin_slot_))) {
    GraphLogError() << "graph '" << decl().id << "': rope_cos / rope_sin must be fp16 with a fixed last dim";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // Chunks copy whole rows out of the max_length-row tables, so every gear
  // wider than one token must divide max_length.
  for (const GearDesc &gear : plan.gears) {
    const std::vector<int64_t> &shape = gear.input_shapes[token_embeds_slot_];
    if (shape.size() != kTokenEmbedRank || shape[0] != 1 || shape[1] <= 0) {
      GraphLogError() << "graph '" << decl().id << "': token_embeds must be [1, seq, hidden]";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    if (shape[1] > 1 && max_length_ % shape[1] != 0) {
      GraphLogError() << "graph '" << decl().id << "': max_length " << max_length_ << " must be a multiple of seq "
                      << shape[1];
      return MSLLM_ERROR_INVALID_ARGS;
    }
    chunk_size_ = std::max(chunk_size_, shape[1]);
  }
  for (const size_t slot : zero_fill_slots_) {
    int64_t dim = 0;
    if (first.input_shapes[slot].size() != kTokenEmbedRank || !SameLastDim(plan, slot, &dim) || dim != hidden_size_ ||
        !IsFp16(plan, slot)) {
      GraphLogError() << "graph '" << decl().id << "': zero_fill input " << slot << " must be fp16 [1, seq, hidden]";
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }

  // The in-graph sampler: all 13 sample_* inputs or none. The history buffer
  // spans max_length tokens (its length feeds the write clamp below).
  if (ResolveSampleFields() != MSLLM_SUCCESS) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  sample_inputs_.resize(sample_slots_[0] == kNoSlot ? 0 : plan.gears.size());

  const NodeOptions &options = decl().options;
  if (ValidateSkipLmhead(first, options) != MSLLM_SUCCESS) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (int i = 0; i < kMropeAxisCount; ++i) {
    mrope_section_[i] = options.mrope_section[i];
  }
  if (options.rope_type == RopeType::kMrope && !has_cos) {
    GraphLogError() << "graph '" << decl().id << "': mrope needs rope_cos / rope_sin inputs";
    return MSLLM_ERROR_INVALID_ARGS;
  }

  // Token rows are looked up on the host, so a table is needed unless the
  // graph is a cascade stage: its embeds input is the passthrough an upstream
  // stage fills with its own output (the table is that stage's business).
  if (!cascade_) {
    std::string table_entry = decl().inputs[token_embeds_slot_].table;
    int64_t vocab = EmbeddingTable::kUnknownVocab;
    if (weight_slot_ != kNoSlot) {
      table_entry = decl().inputs[weight_slot_].table;
      vocab = VocabFromWeightBytes(options.embedding_format, DeclaredBytes(first, weight_slot_), hidden_size_);
      if (vocab == EmbeddingTable::kUnknownVocab) {
        GraphLogError() << "graph '" << decl().id << "': embedding_weight size does not match embedding_format";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      if (scale_slot_ != kNoSlot && decl().inputs[scale_slot_].table != table_entry) {
        GraphLogError() << "graph '" << decl().id << "': embedding_scale must share the table of embedding_weight";
        return MSLLM_ERROR_NOT_SUPPORTED;
      }
    }
    if (table_entry.empty()) {
      GraphLogError() << "graph '" << decl().id << "': no embedding table (token_embeds.table)";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    if (!embedding_.Configure(vocab, hidden_size_, options.embedding_format, options.embedding_activation_scale)) {
      GraphLogError() << "graph '" << decl().id << "': embedding table does not fit embedding_format";
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }

  for (size_t i = 0; i < first.output_consumes.size(); ++i) {
    if (first.output_consumes[i] == Consume::kLogits) {
      logits_slot_ = i;
    } else if (first.output_consumes[i] == Consume::kEmbedding) {
      embedding_slot_ = i;
    } else if (first.output_consumes[i] == Consume::kToken) {
      token_slot_ = i;
    }
  }
  if (logits_slot_ == kNoSlot && embedding_slot_ == kNoSlot && token_slot_ == kNoSlot) {
    GraphLogError() << "graph '" << decl().id << "': a logits, embedding or token output is required";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (has_token() != (sample_slots_[0] != kNoSlot)) {
    GraphLogError() << "graph '" << decl().id << "': the sample_* inputs and the token output go together";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // A cascade stage owns no embedding table, so a token-producing stage that
  // exposes no logits output has no host-side vocab: CacheOutputs would leave
  // the sample width at 0 and PickToken would reject every sampled id. With no
  // width to fall back to, reject the configuration at load instead of failing
  // every decode step later.
  if (cascade_ && has_token() && logits_slot_ == kNoSlot) {
    GraphLogError() << "graph '" << decl().id
                    << "': a cascade token stage needs a logits output to bound the sampled id";
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::LoadTables() {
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

MSLlmStatus LlmGraphNode::UploadEmbedding() {
  const std::string &entry =
    weight_slot_ != kNoSlot ? decl().inputs[weight_slot_].table : decl().inputs[token_embeds_slot_].table;
  const uint8_t *blob = nullptr;
  size_t blob_size = 0;
  const auto *reader = resources() != nullptr ? resources()->package_reader.get() : nullptr;
  if (reader != nullptr) {
    if (!MapResource(entry, &blob, &blob_size)) {
      return MSLLM_ERROR_MODEL_LOAD;
    }
  } else {
    if (!ReadResource(entry, &embedding_blob_)) {
      return MSLLM_ERROR_MODEL_LOAD;
    }
    blob = embedding_blob_.data();
    blob_size = embedding_blob_.size();
  }
  if (!embedding_.Load(blob, blob_size)) {
    GraphLogError() << "graph '" << decl().id << "': embedding table '" << entry
                    << "' does not match its declared shape and embedding_format";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  vocab_size_ = embedding_.vocab_size();
  if (weight_slot_ == kNoSlot) {
    // Host lookup keeps the package mapping or the directory-backed buffer.
    return MSLLM_SUCCESS;
  }
  const uint8_t *weight_data = nullptr;
  const uint8_t *scale_data = nullptr;
  const ExecutorBuffer weight = ConstInput(weight_slot_);
  const size_t upload_bytes = embedding_.weight_bytes() + embedding_.scale_bytes();
  if (scale_slot_ == kNoSlot) {
    if (weight.attr.bytes != upload_bytes || !CopyEmbedding(weight, blob, 0, reader, entry)) {
      GraphLogError() << "graph '" << decl().id << "': embedding_weight does not hold the table (" << weight.attr.bytes
                      << " vs " << upload_bytes << " bytes)";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    weight_data = static_cast<const uint8_t *>(weight.data);
    scale_data = embedding_.scale_bytes() == 0 ? nullptr : weight_data + embedding_.weight_bytes();
  } else {
    const ExecutorBuffer scale = ConstInput(scale_slot_);
    if (weight.attr.bytes != embedding_.weight_bytes() || scale.attr.bytes != embedding_.scale_bytes() ||
        !CopyEmbedding(weight, blob, 0, reader, entry) ||
        !CopyEmbedding(scale, blob, embedding_.weight_bytes(), reader, entry)) {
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
  if (reader != nullptr) {
    reader->Reclaim(entry);
  }
  std::vector<uint8_t>().swap(embedding_blob_);
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::CacheOutputs() {
  const GraphBuildPlan &plan = this->plan();
  in_ptrs_.assign(plan.gears.size(), {});
  out_ptrs_.assign(plan.gears.size(), {});
  for (size_t gear = 0; gear < plan.gears.size(); ++gear) {
    for (size_t i = 0; i < plan.gears[gear].input_feeds.size(); ++i) {
      const ExecutorBuffer buffer = InputBuffer(gear, i);
      if (buffer.data == nullptr) {
        GraphLogError() << "graph '" << decl().id << "': input " << i << " has no buffer";
        return MSLLM_ERROR_MODEL_LOAD;
      }
      in_ptrs_[gear].push_back(buffer.data);
    }
    for (size_t i = 0; i < plan.gears[gear].output_consumes.size(); ++i) {
      const ExecutorBuffer buffer = OutputBuffer(gear, i);
      if (buffer.data == nullptr) {
        GraphLogError() << "graph '" << decl().id << "': output " << i << " has no buffer";
        return MSLLM_ERROR_MODEL_LOAD;
      }
      out_ptrs_[gear].push_back(buffer.data);
    }
  }
  // Every gear has its own output buffers; validate them all so Launch can
  // hand out the row of the gear it ran without further checks.
  for (size_t gear = 0; gear < plan.gears.size(); ++gear) {
    if (has_token()) {
      // The id the in-graph sampler picked, one INT32 scalar.
      const ExecutorBuffer token = OutputBuffer(gear, token_slot_);
      if (!token.attr.dtype_known) {
        GraphLogError() << "graph '" << decl().id << "': output dtype is unknown";
        return MSLLM_ERROR_NOT_SUPPORTED;
      }
      if (token.attr.dtype != TensorDtype::kInt32 || token.attr.ElementCount() != 1) {
        GraphLogError() << "graph '" << decl().id << "': token must be int32 [1], got " << token.attr.ElementCount()
                        << " elements of dtype " << token.attr.native_dtype;
        return MSLLM_ERROR_INVALID_ARGS;
      }
    }
    if (logits_slot_ == kNoSlot && embedding_slot_ == kNoSlot) {
      // Token-only graph: the sampler bounds the ids by the logits it read
      // on-device; the table vocab stays the host-side check width.
      sample_vocab_ = static_cast<size_t>(std::max<int64_t>(vocab_size_, 0));
      continue;
    }
    const ExecutorBuffer out = OutputBuffer(gear, logits_slot_ != kNoSlot ? logits_slot_ : embedding_slot_);
    if (!out.attr.dtype_known) {
      GraphLogError() << "graph '" << decl().id << "': output dtype is unknown";
      return MSLLM_ERROR_NOT_SUPPORTED;
    }
    const size_t elements = out.attr.ElementCount();
    if (logits_slot_ != kNoSlot) {
      // One fp32 row of the model's logits width.
      const int64_t model_vocab = out.attr.shape.back();
      if (out.attr.dtype != TensorDtype::kFp32 || model_vocab <= 0 || elements != static_cast<size_t>(model_vocab)) {
        GraphLogError() << "graph '" << decl().id << "': logits must be one fp32 row, got " << elements
                        << " elements of dtype " << out.attr.native_dtype;
        return MSLLM_ERROR_INVALID_ARGS;
      }
      // The table / tokenizer vocab may be wider than the on-graph lm_head
      // (cropped models); sampling reads the narrower one. A cascade stage
      // has no table, so its logits width rules.
      const size_t vocab =
        vocab_size_ > 0 ? static_cast<size_t>(std::min(vocab_size_, model_vocab)) : static_cast<size_t>(model_vocab);
      sample_vocab_ = gear == 0 ? vocab : std::min(sample_vocab_, vocab);
    } else {
      // The pooled hidden row: fp16 or fp32, one row of hidden_size.
      if ((out.attr.dtype != TensorDtype::kFp16 && out.attr.dtype != TensorDtype::kFp32) ||
          elements != static_cast<size_t>(hidden_size_)) {
        GraphLogError() << "graph '" << decl().id << "': embedding must be one row of " << hidden_size_
                        << " fp16 / fp32 values, got " << elements << " elements of dtype " << out.attr.native_dtype;
        return MSLLM_ERROR_INVALID_ARGS;
      }
      if (gear == 0) {
        embedding_out_.assign(elements, 0.0f);
        embedding_dtype_ = out.attr.dtype;
      } else if (embedding_dtype_ != out.attr.dtype) {
        GraphLogError() << "graph '" << decl().id << "': embedding dtype differs between gears";
        return MSLLM_ERROR_INVALID_ARGS;
      }
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::OnBuild() {
  if (needs_mrope() && (grid_h_ <= 0 || grid_w_ <= 0)) {
    GraphLogError() << "graph '" << decl().id << "': mrope needs the image grid of the vision graph";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  MSLlmStatus status = LoadTables();
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  if (!cascade_) {
    status = UploadEmbedding();
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  if (needs_mrope()) {
    mrope_positions_.assign(static_cast<size_t>(max_length_), MropePos{});
    if (chunk_size_ > 0) {
      cos_rows_.assign(static_cast<size_t>(chunk_size_) * static_cast<size_t>(head_dim_), 0);
      sin_rows_.assign(cos_rows_.size(), 0);
    }
  }
  return CacheOutputs();
}

MSLlmStatus LlmGraphNode::OnPrepareRequest(const PipelineRequest &request) {
  if (!needs_mrope()) {
    return MSLLM_SUCCESS;
  }
  if (request.position < 0 || static_cast<size_t>(request.position) + request.input_len > mrope_positions_.size()) {
    GraphLogError() << "graph '" << decl().id << "': sequence of "
                    << static_cast<size_t>(request.position) + request.input_len << " tokens exceeds max_length "
                    << max_length_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const MropeImageLayout layout{request.images, request.image_count, static_cast<int>(grid_h_),
                                static_cast<int>(grid_w_)};
  BuildMropePositions(request.position, request.input_len, layout, mrope_positions_.data() + request.position);
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::WriteRope(PipelineContext *ctx, size_t gear, int64_t seq) {
  if (cos_slot_ == kNoSlot) {
    return MSLLM_SUCCESS;
  }
  const size_t row_bytes = static_cast<size_t>(head_dim_) * sizeof(uint16_t);
  const size_t total = static_cast<size_t>(seq) * row_bytes;
  const uint16_t *cos_rows = cos_table_.data() + static_cast<size_t>(ctx->position) * static_cast<size_t>(head_dim_);
  const uint16_t *sin_rows = sin_table_.data() + static_cast<size_t>(ctx->position) * static_cast<size_t>(head_dim_);
  if (needs_mrope()) {
    // Gather each slot from the section's own position; pad rows stay zero.
    std::fill(cos_rows_.begin(), cos_rows_.end(), uint16_t{0});
    std::fill(sin_rows_.begin(), sin_rows_.end(), uint16_t{0});
    for (size_t i = 0; i < ctx->valid; ++i) {
      const MropePos &pos = mrope_positions_[static_cast<size_t>(ctx->position) + i];
      if (pos.t < 0 || pos.t >= max_length_ || pos.h < 0 || pos.h >= max_length_ || pos.w < 0 || pos.w >= max_length_) {
        GraphLogError() << "graph '" << decl().id << "': mrope position (" << pos.t << "," << pos.h << "," << pos.w
                        << ") is outside the rope tables of " << max_length_ << " rows";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      ComposeMropeRows(
        pos, {cos_table_.data(), sin_table_.data()}, static_cast<int>(head_dim_), mrope_section_,
        {cos_rows_.data() + i * static_cast<size_t>(head_dim_), sin_rows_.data() + i * static_cast<size_t>(head_dim_)});
    }
    cos_rows = cos_rows_.data();
    sin_rows = sin_rows_.data();
  }
  if (memcpy_s(in_ptrs_[gear][cos_slot_], total, cos_rows, total) != EOK ||
      memcpy_s(in_ptrs_[gear][sin_slot_], total, sin_rows, total) != EOK) {
    return MSLLM_ERROR_INTERNAL;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::WriteBoundInputs(PipelineContext *ctx, size_t gear) {
  const size_t row = static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
  for (size_t k = 0; k < ctx->input_count; ++k) {
    const InputPlan &input = ctx->inputs[k];
    if (!input.bound ||
        std::find(zero_fill_slots_.begin(), zero_fill_slots_.end(), input.index) == zero_fill_slots_.end()) {
      continue;
    }
    uint16_t *dst = static_cast<uint16_t *>(in_ptrs_[gear][input.index]);
    const size_t rows = plan().gears[gear].input_shapes[input.index][1];
    std::fill(dst, dst + rows * static_cast<size_t>(hidden_size_), uint16_t{0});
    if (ctx->image_row == nullptr) {
      continue;
    }
    for (size_t i = 0; i < ctx->valid; ++i) {
      const int32_t feature_row = ctx->image_row[static_cast<size_t>(ctx->position) + i];
      if (feature_row < 0) {
        continue;
      }
      const uint16_t *src =
        ctx->features + (static_cast<size_t>(feature_row) + static_cast<size_t>(input.slot_delta_rows)) *
                          static_cast<size_t>(hidden_size_);
      if (memcpy_s(dst + i * static_cast<size_t>(hidden_size_), row, src, row) != EOK) {
        return MSLLM_ERROR_INTERNAL;
      }
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::WriteScalar(size_t gear, size_t slot, int32_t value) {
  if (slot == kNoSlot) {
    return MSLLM_SUCCESS;
  }
  return memcpy_s(in_ptrs_[gear][slot], sizeof(int32_t), &value, sizeof(int32_t)) == EOK ? MSLLM_SUCCESS
                                                                                         : MSLLM_ERROR_INTERNAL;
}

MSLlmStatus LlmGraphNode::ValidateSkipLmhead(const GearDesc &first, const NodeOptions &options) {
  if (!FindInput(kRoleSkipLmhead, &skip_lmhead_slot_)) {
    return MSLLM_SUCCESS;
  }
  const std::vector<int64_t> &skip_shape = first.input_shapes[skip_lmhead_slot_];
  if (skip_shape.size() != 1 || skip_shape[0] != 1 || first.input_dtypes[skip_lmhead_slot_] != TensorDtype::kInt32) {
    GraphLogError() << "graph '" << decl().id << "': skip_lmhead must be int32 [1]";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (options.embedding_format != EmbeddingFormat::kS16S4 && options.embedding_format != EmbeddingFormat::kW4A16) {
    GraphLogError() << "graph '" << decl().id << "': skip_lmhead requires s16s4 or w4a16 embedding_format";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::OnPrepareInput(PipelineContext *ctx, size_t gear) {
  const std::vector<int64_t> &shape = plan().gears[gear].input_shapes[token_embeds_slot_];
  const int64_t seq = shape[1];
  if (ctx->position < 0 || static_cast<int64_t>(ctx->position) + seq > max_length_) {
    GraphLogError() << "graph '" << decl().id << "': position " << ctx->position << " + " << seq
                    << " exceeds max_length " << max_length_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (ctx->valid == 0 || static_cast<int64_t>(ctx->valid) > seq) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // valid_seq_len is the absolute write offset (MsScatterND); lmhead_idx is
  // chunk-local: the last real token of the padded chunk.
  const int32_t lmhead = static_cast<int32_t>(ctx->valid) - 1;
  // Only the tail chunk computes the lm head; earlier prefill chunks skip it.
  const int32_t skip = ctx->tail_chunk ? 0 : 1;
  if (WriteScalar(gear, seq_len_slot_, ctx->position) != MSLLM_SUCCESS ||
      WriteScalar(gear, lmhead_slot_, lmhead) != MSLLM_SUCCESS ||
      WriteScalar(gear, skip_lmhead_slot_, skip) != MSLLM_SUCCESS) {
    return MSLLM_ERROR_INTERNAL;
  }
  MSLlmStatus status = WriteRope(ctx, gear, seq);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  // attention_mask rows [position, position + seq)
  const size_t mask_bytes = static_cast<size_t>(seq) * static_cast<size_t>(max_length_) * sizeof(uint16_t);
  if (memcpy_s(in_ptrs_[gear][mask_slot_], mask_bytes,
               mask_table_.data() + static_cast<size_t>(ctx->position) * static_cast<size_t>(max_length_),
               mask_bytes) != EOK) {
    return MSLLM_ERROR_INTERNAL;
  }
  // token_embeds: embedding rows, replaced by image features where bound; pad
  // rows zero. In cascade mode the whole buffer arrives from the upstream
  // stage through a whole binding, the node leaves it untouched.
  if (!cascade_) {
    const MSLlmStatus embed_status = WriteTokenEmbeds(ctx, gear, seq);
    if (embed_status != MSLLM_SUCCESS) {
      return embed_status;
    }
  }
  if (has_token()) {
    const MSLlmStatus sample_status = WriteSampleInputs(ctx, gear);
    if (sample_status != MSLLM_SUCCESS) {
      return sample_status;
    }
  }
  return WriteBoundInputs(ctx, gear);
}

MSLlmStatus LlmGraphNode::WriteTokenEmbeds(PipelineContext *ctx, size_t gear, int64_t seq) {
  const size_t hidden = static_cast<size_t>(hidden_size_);
  uint16_t *embeds = static_cast<uint16_t *>(in_ptrs_[gear][token_embeds_slot_]);
  for (size_t i = 0; i < ctx->valid; ++i) {
    const int32_t token = ctx->request->input_ids[i];
    if (token < 0 || static_cast<int64_t>(token) >= vocab_size_) {
      GraphLogError() << "graph '" << decl().id << "': token " << token << " is outside the vocab of " << vocab_size_;
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const int32_t feature_row = ctx->image_row != nullptr ? ctx->image_row[static_cast<size_t>(ctx->position) + i] : -1;
    if (feature_row >= 0) {
      if (memcpy_s(embeds + i * hidden, hidden * sizeof(uint16_t), ctx->features + feature_row * hidden,
                   hidden * sizeof(uint16_t)) != EOK) {
        return MSLLM_ERROR_INTERNAL;
      }
    } else if (!embedding_.Row(token, embeds + i * hidden)) {
      GraphLogError() << "graph '" << decl().id << "': embedding row " << token << " failed";
      return MSLLM_ERROR_INFERENCE;
    }
  }
  std::fill(embeds + ctx->valid * hidden, embeds + static_cast<size_t>(seq) * hidden, uint16_t{0});
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::WriteSampleInputs(PipelineContext *ctx, size_t gear) {
  if (!ctx->tail_chunk) {
    return MSLLM_SUCCESS;  // only the tail launch runs the in-graph sampler
  }
  // A knob left unwritten would be read as whatever the previous step left
  // in the buffer.
  if (ctx->sampling == nullptr) {
    GraphLogError() << "graph '" << decl().id << "': sampling params are required by the in-graph sampler";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  SampleInputPort port(sample_slots_, in_ptrs_[gear].data());
  if (!sample_inputs_[gear].Write(*ctx->sampling, port, static_cast<int64_t>(sample_vocab_), max_length_)) {
    GraphLogError() << "graph '" << decl().id << "': writing the sample inputs failed";
    return MSLLM_ERROR_INTERNAL;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LlmGraphNode::OnCollectOutput(PipelineContext *ctx, size_t gear) {
  if (has_token()) {
    int32_t token_id = -1;
    if (memcpy_s(&token_id, sizeof(token_id), out_ptrs_[gear][token_slot_], sizeof(token_id)) != EOK) {
      GraphLogError() << "graph '" << decl().id << "': reading the token output failed";
      return MSLLM_ERROR_INTERNAL;
    }
    ctx->output->next_token_id = token_id;
  }
  if (logits_slot_ != kNoSlot) {
    ctx->output->logits = static_cast<const float *>(out_ptrs_[gear][logits_slot_]);
    ctx->output->logits_size = sample_vocab_;
    return MSLLM_SUCCESS;
  }
  if (embedding_slot_ == kNoSlot) {
    return MSLLM_SUCCESS;  // token-only graph
  }
  const void *raw = out_ptrs_[gear][embedding_slot_];
  for (size_t i = 0; i < embedding_out_.size(); ++i) {
    embedding_out_[i] = embedding_dtype_ == TensorDtype::kFp32 ? static_cast<const float *>(raw)[i]
                                                               : Fp16BitsToFp32(static_cast<const uint16_t *>(raw)[i]);
  }
  ctx->output->embedding = embedding_out_.data();
  ctx->output->embedding_size = embedding_out_.size();
  return MSLLM_SUCCESS;
}

}  // namespace mslite_llm
