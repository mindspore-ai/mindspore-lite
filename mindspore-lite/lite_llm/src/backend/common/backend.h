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
#ifndef MSLLM_BACKEND_H
#define MSLLM_BACKEND_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../../llm_types_internal.h"
#include "manifest/model_manifest.h"

namespace mslite_llm {

enum class BackendExecutionPhase {
  kPrefill,
  kDecode,
};

// ─── Unified Backend Contract ──────────────────────────────────────────────

struct BackendConfig {
  const ModelResources *resources = nullptr;
  const ModelManifest *manifest = nullptr;
  int32_t num_threads = 2;
  int32_t npu_device_id = 0;
  bool has_lora = false;
  size_t lora_weight_bytes = 0;
};

// Per-step sampling knobs for the in-graph fused sampler (npu.backend_sampling
// exports). The backend copies them into the graph's sample_* input tensors.
struct SamplingParams {
  bool present = false;  // set by the pipeline when the engine runs backend sampling
  int32_t do_sample = 0;
  float temperature = 1.0f;
  int32_t top_k = 0;
  float top_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float random = 0.5f;  // host-generated uniform in [0,1)
  // Decode-step history for the penalty inputs; only the first valid_len
  // entries are written into the graph's generated_tokens buffer.
  const int32_t *generated_tokens = nullptr;
  int32_t valid_len = 0;
  // Sparse logit-bias table (token id -> additive bias), bias_len entries.
  const int32_t *bias_tokens = nullptr;
  const float *bias_values = nullptr;
  int32_t bias_len = 0;
};

// Fixed capacity of the in-graph sparse logit-bias tables.
inline constexpr int32_t kSampleBiasMax = 64;

// History entries the in-graph penalty stages cache (kernel-side kHistCache).
inline constexpr int32_t kSampleHistoryMax = 256;

// Largest fp16 value strictly below 1.0 (1 - 2^-11).
inline constexpr float kSampleRandomFp16Max = 0.99951171875f;

/// One image region inside BackendInput::input_ids for multimodal embedding.
struct EmbedImageSpan {
  int32_t start = 0;  // first image token index in input_ids
  int32_t len = 0;    // image token count (merged grid², e.g. 196)
};

struct BackendInput {
  std::vector<int32_t> input_ids;
  int32_t valid_seq_len = 0;  // length of valid input (excludes padding)
  bool is_prefill = false;
  SamplingParams sampling;
  // Multimodal embedding: image token spans (into input_ids) and the
  // preprocessed pixel_values to run through the vision graph (IEEE fp16
  // bits, [patch_rows, in_dim] row-major, e.g. [784,1536] for 448×448).
  std::vector<EmbedImageSpan> image_spans;
  std::vector<uint16_t> pixel_values;
};

struct BackendOutput {
  std::vector<float> logits;
  // Borrowed logits are valid only until this backend's next execution. The
  // generation loop must consume them before issuing another forward step.
  const float *logits_view = nullptr;
  size_t logits_view_size = 0;
  int32_t next_token_id = -1;
  // Embedding-task output: the pooled (not yet L2-normalized) hidden row.
  std::vector<float> embedding;
};

class Backend {
 public:
  virtual ~Backend() = default;

  /// One-time initialisation with backend configuration and resource references.
  virtual MSLlmStatus Init(const BackendConfig & /* config */) = 0;

  /// Start a fresh sequence with the full prompt and return logits for the next token.
  virtual MSLlmStatus Prefill(const BackendInput &input, BackendOutput *output) = 0;

  /// Run a decode step: feed a single token, produce logits for the next token.
  virtual MSLlmStatus Decode(const BackendInput &input, BackendOutput *output) = 0;

  /// Evaluate an independent sample with fresh sequence state, returning the pooled hidden row
  /// (output->embedding, not L2-normalized). Generation-task backends may
  /// return MSLLM_ERROR_NOT_SUPPORTED.
  virtual MSLlmStatus Embed(const BackendInput &input, BackendOutput *output) = 0;

  /// Reset per-request state (KV cache, sequence length, etc.). Failure leaves it unchanged.
  virtual MSLlmStatus Reset() = 0;

  /// Bind packed LoRA weights to the graph input named lora_weights.
  /// Default: not supported. Size must match the tensor created at Init.
  /// Does not reset sequence state. Failure may leave partially updated weights.
  virtual MSLlmStatus BindLoraWeights(const uint8_t *data, size_t size) {
    (void)data;
    (void)size;
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
};

}  // namespace mslite_llm

#endif
