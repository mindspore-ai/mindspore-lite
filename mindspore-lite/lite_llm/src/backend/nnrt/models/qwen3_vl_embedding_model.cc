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
#include "backend/nnrt/models/qwen3_vl_embedding_model.h"
#include <algorithm>
#include <cstring>
#include <iterator>
#include "backend/nnrt/models/mrope.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_log.h"
#include "backend/nnrt/models/deepstack_vision_encoder.h"

namespace mslite {
namespace backend {
namespace nnrt {
namespace {
constexpr int kMaxVisionAttempts = 2;
}  // namespace

Qwen3VlEmbeddingModel::Qwen3VlEmbeddingModel() = default;
Qwen3VlEmbeddingModel::~Qwen3VlEmbeddingModel() = default;

bool Qwen3VlEmbeddingModel::Build(const NnrtConfig &config) {
  if (config.task != "embedding" || config.num_deepstack < 0) {
    return false;
  }
  NnrtConfig text_config = config;
  text_config.auxiliary_input_names.clear();
  for (int k = 0; k < config.num_deepstack; ++k) {
    text_config.auxiliary_input_names.push_back("deepstack_embeds_" + std::to_string(k));
  }
  if (!text_.Build(text_config)) {
    return false;
  }
  num_deepstack_ = config.num_deepstack;
  chunk_context_ = text_.ChunkContext();
  std::copy(std::begin(config.mrope_section), std::end(config.mrope_section), std::begin(mrope_section_));
  return !config.has_vision || BuildVision(config);
}

bool Qwen3VlEmbeddingModel::Reset() { return text_.Reset(); }

bool Qwen3VlEmbeddingModel::Embed(const std::vector<int> &input_ids, std::vector<float> *embedding_out) {
  NnrtChunkPlan plan;
  plan.write_auxiliary = [this](int start, int valid, std::vector<uint16_t> *buffer) {
    return WriteZeroAuxiliary(start, valid, buffer);
  };
  return text_.EmbedWithPlan(input_ids, plan, embedding_out);
}

bool Qwen3VlEmbeddingModel::BuildVision(const NnrtConfig &config) {
  if (!config.single_file) {
    MS_LOG(ERROR) << "Vision graph is supported in single-file .msl packages only";
    return false;
  }
  const int image_h = config.vision_image_size;
  const int image_w = config.vision_image_width > 0 ? config.vision_image_width : image_h;
  const int patch = config.vision_patch_size;
  const int merge = config.vision_spatial_merge_size;
  if (image_h <= 0 || image_w <= 0 || patch <= 0 || merge <= 0 || image_h % patch != 0 || image_w % patch != 0 ||
      image_h / patch % merge != 0 || image_w / patch % merge != 0) {
    MS_LOG(ERROR) << "Invalid vision geometry (image " << image_h << "x" << image_w << ", patch " << patch << ", merge "
                  << merge << ")";
    return false;
  }
  vision_grid_h_ = image_h / patch / merge;
  vision_grid_w_ = image_w / patch / merge;
  pixel_rows_ = (image_h / patch) * (image_w / patch);
  pixel_cols_ = config.vision_in_channels * config.vision_temporal_patch_size * patch * patch;
  vision_ = std::make_unique<DeepStackVisionEncoder>();
  return vision_->Build(config.package_reader, config.vision_path, config.vision_weight_path, config.package_root,
                        chunk_context_.device_id, pixel_rows_, pixel_cols_, vision_grid_h_, vision_grid_w_,
                        config.hidden_size, config.num_deepstack);
}

bool Qwen3VlEmbeddingModel::PrepareRows(const VisionRows &rows, int start, int valid, std::vector<uint16_t> *embed,
                                        std::vector<uint16_t> *cos, std::vector<uint16_t> *sin) {
  const int chunk = chunk_context_.chunk_size;
  const int hidden = chunk_context_.hidden_size;
  const int head = chunk_context_.head_dim;
  std::fill(embed->begin(), embed->end(), 0);
  std::fill(cos->begin(), cos->end(), 0);
  std::fill(sin->begin(), sin->end(), 0);
  for (int i = 0; i < valid; ++i) {
    const int position = start + i;
    const int tid = rows.input_ids[position];
    if (tid < 0 || tid >= chunk_context_.vocab_size) {
      MS_LOG(ERROR) << "token oob tid=" << tid << " vocab=" << chunk_context_.vocab_size;
      return false;
    }
    const int image_row = rows.image_row[position];
    if (image_row >= 0) {
      std::copy_n(rows.image_embeds + static_cast<size_t>(image_row) * hidden, hidden,
                  embed->data() + static_cast<size_t>(i) * hidden);
    } else if (!chunk_context_.embedding_row(tid, embed->data() + static_cast<size_t>(i) * hidden)) {
      return false;
    }
    ComposeMropeRows(rows.positions[position], chunk_context_.cos_table, chunk_context_.sin_table, head, mrope_section_,
                     cos->data() + static_cast<size_t>(i) * head, sin->data() + static_cast<size_t>(i) * head);
  }
  return static_cast<int>(embed->size()) == chunk * hidden;
}

bool Qwen3VlEmbeddingModel::WriteDeepstack(const VisionRows &rows, int start, int valid,
                                           std::vector<uint16_t> *buffer) {
  const int hidden = chunk_context_.hidden_size;
  for (int k = 0; k < num_deepstack_; ++k) {
    std::fill(buffer->begin(), buffer->end(), 0);
    for (int i = 0; i < valid; ++i) {
      const int image_row = rows.image_row[start + i];
      if (image_row < 0 || image_row >= rows.n_img) {
        continue;
      }
      std::copy_n(rows.deepstack + (static_cast<size_t>(k) * rows.n_img + image_row) * hidden, hidden,
                  buffer->data() + static_cast<size_t>(i) * hidden);
    }
    if (!chunk_context_.write_auxiliary(k, buffer->data(), buffer->size())) {
      return false;
    }
  }
  return true;
}

bool Qwen3VlEmbeddingModel::WriteZeroAuxiliary(int start, int valid, std::vector<uint16_t> *buffer) {
  (void)start;
  (void)valid;
  std::fill(buffer->begin(), buffer->end(), 0);
  for (int k = 0; k < num_deepstack_; ++k) {
    if (!chunk_context_.write_auxiliary(k, buffer->data(), buffer->size())) {
      return false;
    }
  }
  return true;
}

bool Qwen3VlEmbeddingModel::EncodeVisionBatch(const uint16_t *pixel_values, size_t image_count,
                                              std::vector<uint16_t> *image_embeds_all,
                                              std::vector<uint16_t> *deepstack_all) {
  const int rows = vision_->image_rows();
  const int k_ds = vision_->num_deepstack();
  const size_t per_image = static_cast<size_t>(vision_->pixel_rows()) * vision_->pixel_cols();
  const size_t hs = static_cast<size_t>(chunk_context_.hidden_size);
  const size_t n_img_total = image_count * static_cast<size_t>(rows);
  const size_t row_elements = static_cast<size_t>(rows) * hs;
  const size_t row_bytes = row_elements * sizeof(uint16_t);
  image_embeds_all->resize(n_img_total * hs);
  deepstack_all->resize(static_cast<size_t>(k_ds) * n_img_total * hs);
  // The vision executor occasionally surfaces the previous run's output for
  // the second and later runs (observed on kirin9020: different inputs, bit-
  // identical outputs). Two different pixel buffers producing bit-identical
  // embeddings is statistically impossible, so verify and retry once; only
  // consecutive runs with the same input legitimately compare equal.
  auto pixels_equal = [pixel_values, per_image](size_t a, size_t b) {
    return std::memcmp(pixel_values + a * per_image, pixel_values + b * per_image, per_image * sizeof(uint16_t)) == 0;
  };
  for (size_t n = 0; n < image_count; ++n) {
    // One vision run per image (official per-image isolation; outputs
    // refresh on every run).
    bool ok = false;
    for (int attempt = 0; attempt < kMaxVisionAttempts && !ok; ++attempt) {
      if (!vision_->Run(pixel_values + n * per_image, per_image)) {
        return false;
      }
      if (n == 0 || pixels_equal(n - 1, n)) {
        ok = true;  // nothing to compare (identical inputs legitimately match)
      } else {
        // Different inputs must NOT produce bit-identical image_embeds;
        // equality means the executor surfaced the previous run's result
        // (observed once on kirin9020 — retry recovers).
        ok = std::memcmp(vision_->image_embeds(), image_embeds_all->data() + (n - 1) * static_cast<size_t>(rows) * hs,
                         row_bytes) != 0;
      }
      if (!ok) {
        MS_LOG(WARNING) << "EmbedMultimodal: vision run " << n << " surfaced the previous image's output (attempt "
                        << attempt << "); retrying";
      }
    }
    if (!ok) {
      MS_LOG(ERROR) << "EmbedMultimodal: vision output staleness persists after retry (image " << n << ")";
      return false;
    }
    std::copy_n(vision_->image_embeds(), row_elements, image_embeds_all->data() + n * row_elements);
    // Deepstack plane layout [K][N*rows][hs]: image n's rows land at offset
    // n*rows within every plane k.
    for (int k = 0; k < k_ds; ++k) {
      std::copy_n(vision_->deepstack_embeds() + static_cast<size_t>(k) * row_elements, row_elements,
                  deepstack_all->data() + (static_cast<size_t>(k) * n_img_total + n * static_cast<size_t>(rows)) * hs);
    }
  }

  return true;
}

static bool ValidateImageSpans(const std::vector<mslite_llm::EmbedImageSpan> &images, size_t token_count, int rows,
                               size_t per_image, size_t pixel_count) {
  if (pixel_count != per_image * images.size()) {
    MS_LOG(ERROR) << "EmbedMultimodal: pixel buffer " << pixel_count << " != " << images.size() << " images x "
                  << per_image << " values";
    return false;
  }
  for (const auto &span : images) {
    if (span.start < 0 || static_cast<size_t>(span.start) + static_cast<size_t>(span.len) > token_count ||
        span.len != rows) {
      MS_LOG(ERROR) << "EmbedMultimodal: image span [" << span.start << ", " << span.len
                    << ") inconsistent with vision output (" << rows << " rows)";
      return false;
    }
  }

  return true;
}

static std::vector<int32_t> ImageRowIndices(size_t token_count, const std::vector<mslite_llm::EmbedImageSpan> &images,
                                            int rows) {
  std::vector<int32_t> image_row(token_count, -1);
  for (size_t n = 0; n < images.size(); ++n) {
    for (int32_t i = 0; i < images[n].len; ++i) {
      image_row[static_cast<size_t>(images[n].start) + static_cast<size_t>(i)] =
        static_cast<int32_t>(n * static_cast<size_t>(rows) + static_cast<size_t>(i));
    }
  }

  return image_row;
}

bool Qwen3VlEmbeddingModel::EmbedMultimodal(const std::vector<int> &input_ids,
                                            const std::vector<mslite_llm::EmbedImageSpan> &images,
                                            const uint16_t *pixel_values, size_t pixel_count,
                                            std::vector<float> *embedding_out) {
  if (embedding_out == nullptr || input_ids.empty()) {
    MS_LOG(ERROR) << "Embed invalid params";
    return false;
  }
  if (vision_ == nullptr || vision_grid_h_ <= 0 || vision_grid_w_ <= 0) {
    MS_LOG(ERROR) << "EmbedMultimodal requires a vision graph";
    return false;
  }
  if (images.empty()) {
    MS_LOG(ERROR) << "EmbedMultimodal requires at least one image span";
    return false;
  }
  // One vision graph run per image (official semantics: images are isolated
  // inside the vision tower; they interact only in the text tower). The
  // executor keeps host copies of each run's outputs only until the next
  // Run, so every image's rows are accumulated immediately.
  const int rows = vision_->image_rows();
  const int k_ds = vision_->num_deepstack();
  // Per-image pixel_values size is patch rows (pre-merge), not the merged
  // image_rows the spans carry.
  const size_t per_image = static_cast<size_t>(vision_->pixel_rows()) * static_cast<size_t>(vision_->pixel_cols());
  if (!ValidateImageSpans(images, input_ids.size(), rows, per_image, pixel_count)) {
    return false;
  }

  const size_t n_img_total = images.size() * static_cast<size_t>(rows);
  std::vector<uint16_t> image_embeds_all;
  std::vector<uint16_t> deepstack_all;
  if (!EncodeVisionBatch(pixel_values, images.size(), &image_embeds_all, &deepstack_all)) {
    return false;
  }

  const std::vector<MropePos> positions = BuildMropePositions(input_ids.size(), images, vision_grid_h_, vision_grid_w_);
  if (positions.size() != input_ids.size()) {
    MS_LOG(ERROR) << "EmbedMultimodal: position table size mismatch";
    return false;
  }
  const auto image_row = ImageRowIndices(input_ids.size(), images, rows);

  const VisionRows vision_rows{positions,
                               image_row,
                               input_ids,
                               image_embeds_all.data(),
                               k_ds > 0 ? deepstack_all.data() : nullptr,
                               static_cast<int>(n_img_total)};
  NnrtChunkPlan plan;
  plan.prepare_rows = [this, &vision_rows](int start, int valid, std::vector<uint16_t> *embed,
                                           std::vector<uint16_t> *cos, std::vector<uint16_t> *sin) {
    return PrepareRows(vision_rows, start, valid, embed, cos, sin);
  };
  plan.write_auxiliary = [this, &vision_rows](int start, int valid, std::vector<uint16_t> *buffer) {
    return WriteDeepstack(vision_rows, start, valid, buffer);
  };
  return text_.EmbedWithPlan(input_ids, plan, embedding_out);
}

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
