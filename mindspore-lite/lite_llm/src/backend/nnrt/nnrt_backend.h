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
#ifndef MSLLM_NNRT_BACKEND_H
#define MSLLM_NNRT_BACKEND_H

#include <memory>

#include "backend/common/backend.h"
#include "backend/nnrt/models/qwen3_vl_embedding_model.h"
#include "backend/nnrt/models/single_graph_decoder.h"
#include "backend/nnrt/nnrt_config.h"

namespace mslite {
namespace backend {
namespace nnrt {
using ::MSLlmStatus;  // global C typedef
using ::mslite_llm::Backend;
using ::mslite_llm::BackendConfig;
using ::mslite_llm::BackendInput;
using ::mslite_llm::BackendOutput;

/// Selects the NNRT generation or embedding implementation when the package is loaded.
class NNRTBackend : public Backend {
 public:
  NNRTBackend();
  ~NNRTBackend() override;

  // ── Unified Backend interface ─────────────────────────────────────────

  /// Build the selected NNRT model from the manifest and resource paths in config.
  MSLlmStatus Init(const BackendConfig &config) override;

  /// Start a sequence and return logits for sampling the first generated token.
  MSLlmStatus Prefill(const BackendInput &input, BackendOutput *output) override;

  /// Append the sampled token and return logits for the next step.
  MSLlmStatus Decode(const BackendInput &input, BackendOutput *output) override;

  /// Evaluate text and optional images, returning the pooled hidden row in
  /// output->embedding (L2 normalization stays with the caller).
  MSLlmStatus Embed(const BackendInput &input, BackendOutput *output) override;

  /// Reset per-request KV cache state.
  MSLlmStatus Reset() override;

  MSLlmStatus BindLoraWeights(const uint8_t *data, size_t size) override;

 private:
  /// Populate NnrtConfig from BackendConfig.resources and BackendConfig.manifest.
  static bool BuildNnrtConfig(const BackendConfig &config, NnrtConfig *nnrt);

  std::unique_ptr<SingleGraphDecoder> text_model_;
  std::unique_ptr<Qwen3VlEmbeddingModel> vl_embedding_model_;
  bool built_ = false;
};

std::unique_ptr<Backend> CreateNNRTBackend();

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_BACKEND_H
