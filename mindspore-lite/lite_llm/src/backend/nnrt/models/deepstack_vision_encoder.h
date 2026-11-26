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
#ifndef MSLLM_NNRT_MODELS_DEEPSTACK_VISION_ENCODER_H
#define MSLLM_NNRT_MODELS_DEEPSTACK_VISION_ENCODER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/nnrt/nnrt_graph.h"
#include "manifest/msl_package_reader.h"

namespace mslite {
namespace backend {
namespace nnrt {
using ::mslite_llm::MslPackageReader;

/// Vision tower of a dual-graph multimodal embedding package. The graph is
/// fully static (one 448×448 image → [784,1536] pixel_values in, merged
/// image_embeds [grid², hidden] + deepstack_embeds [K, grid², hidden] out);
/// the executor loads the vision .omc entry plus its external weight blob and
/// runs one shot per image.
class DeepStackVisionEncoder {
 public:
  DeepStackVisionEncoder() = default;

  /// Build the second graph from the package entries.
  /// \param pixel_rows  patch rows ((H/patch)×(W/patch), e.g. 784 for 448×448)
  /// \param pixel_cols  packed channels (in_channels*tp*patch², e.g. 1536)
  /// \param grid_h      merged grid rows (H/patch/merge, e.g. 14)
  /// \param grid_w      merged grid columns (W/patch/merge)
  /// \param hidden_size LLM hidden size (row width of image_embeds)
  /// \param num_deepstack K deepstack outputs collected by the vision merger
  bool Build(const std::shared_ptr<MslPackageReader> &reader, const std::string &vision_omc_entry,
             const std::string &vision_weight_entry, const std::string &package_root, size_t device_id, int pixel_rows,
             int pixel_cols, int grid_h, int grid_w, int hidden_size, int num_deepstack);

  /// Run the vision graph on one preprocessed image (IEEE fp16 bits,
  /// pixel_rows×pixel_cols row-major). Host copies of both outputs are kept
  /// (fp16 rows) until the next Run. Multiple Runs on the same executor are
  /// supported (the multimodal path reuses one executor per image); a second
  /// executor off the same compilation fails RunSync (NNRT single-executor
  /// constraint). Rare staleness (a run surfacing the previous image's
  /// output) is detected and retried by the caller (EmbedMultimodal).
  bool Run(const uint16_t *pixel_values, size_t pixel_count);

  /// image_embeds rows × hidden (fp16 bits), valid after a successful Run.
  const uint16_t *image_embeds() const { return image_embeds_.data(); }
  /// deepstack_embeds [num_deepstack][image_rows][hidden] (fp16 bits).
  const uint16_t *deepstack_embeds() const { return deepstack_.data(); }
  int image_rows() const { return image_rows_; }
  int pixel_rows() const { return pixel_rows_; }
  int pixel_cols() const { return pixel_cols_; }
  int num_deepstack() const { return num_deepstack_; }

 private:
  // Output tensor for executor output `index` (0 = image_embeds,
  // 1 = deepstack), shape from the static omc desc with a grid-geometry
  // fallback. Returns nullptr and logs on failure.
  NN_Tensor *CreateOutputTensor(size_t index);

  int hidden_size_ = 0;
  int num_deepstack_ = 0;
  int pixel_rows_ = 0;
  int pixel_cols_ = 0;
  int image_rows_ = 0;

  NnrtGraph graph_;
  NN_Tensor *pixel_tensor_ = nullptr;
  NN_Tensor *image_out_tensor_ = nullptr;
  NN_Tensor *deepstack_out_tensor_ = nullptr;
  std::vector<NN_Tensor *> inputs_;
  std::vector<NN_Tensor *> outputs_;

  std::vector<uint16_t> image_embeds_;
  std::vector<uint16_t> deepstack_;
};

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_MODELS_DEEPSTACK_VISION_ENCODER_H
