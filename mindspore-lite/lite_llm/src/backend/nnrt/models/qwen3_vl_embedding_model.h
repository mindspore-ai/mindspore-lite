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
#ifndef MSLLM_NNRT_MODELS_QWEN3_VL_EMBEDDING_MODEL_H
#define MSLLM_NNRT_MODELS_QWEN3_VL_EMBEDDING_MODEL_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "backend/common/backend.h"
#include "backend/nnrt/models/deepstack_vision_encoder.h"
#include "backend/nnrt/models/mrope.h"
#include "backend/nnrt/models/single_graph_decoder.h"
#include "backend/nnrt/nnrt_config.h"

namespace mslite {
namespace backend {
namespace nnrt {

// Qwen3-VL image isolation, vision features, and multimodal position planning.
class Qwen3VlEmbeddingModel {
 public:
  Qwen3VlEmbeddingModel();
  ~Qwen3VlEmbeddingModel();
  bool Build(const NnrtConfig &config);
  bool Embed(const std::vector<int> &input_ids, std::vector<float> *embedding_out);
  bool EmbedMultimodal(const std::vector<int> &input_ids, const std::vector<mslite_llm::EmbedImageSpan> &images,
                       const uint16_t *pixel_values, size_t pixel_count, std::vector<float> *embedding_out);
  bool Reset();

 private:
  struct VisionRows {
    const std::vector<MropePos> &positions;
    const std::vector<int32_t> &image_row;
    const std::vector<int> &input_ids;
    const uint16_t *image_embeds;
    const uint16_t *deepstack;
    int n_img;
  };
  bool EncodeVisionBatch(const uint16_t *pixel_values, size_t image_count, std::vector<uint16_t> *image_embeds_all,
                         std::vector<uint16_t> *deepstack_all);
  bool BuildVision(const NnrtConfig &config);
  bool PrepareRows(const VisionRows &rows, int start, int valid, std::vector<uint16_t> *embed,
                   std::vector<uint16_t> *cos, std::vector<uint16_t> *sin);
  bool WriteDeepstack(const VisionRows &rows, int start, int valid, std::vector<uint16_t> *buffer);
  bool WriteZeroAuxiliary(int start, int valid, std::vector<uint16_t> *buffer);
  SingleGraphDecoder text_;
  NnrtChunkContext chunk_context_;
  std::unique_ptr<DeepStackVisionEncoder> vision_;
  int vision_grid_h_{0};
  int vision_grid_w_{0};
  int pixel_rows_{0};
  int pixel_cols_{0};
  int num_deepstack_{0};
  int32_t mrope_section_[3] = {24, 20, 20};
};

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_MODELS_QWEN3_VL_EMBEDDING_MODEL_H
