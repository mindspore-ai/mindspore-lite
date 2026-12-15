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
#ifndef LITE_LLM_SRC_SAMPLER_SAMPLING_PARAMS_H
#define LITE_LLM_SRC_SAMPLER_SAMPLING_PARAMS_H

#include <cstddef>
#include <cstdint>
#include <functional>

namespace mslite_llm {

/// Borrowed for one RunPrompt / RunStep. On-device sampling uses the knobs
/// and history views below; CPU output processing uses sample_logits.
struct SamplingParams {
  // Sample one row and advance the owner's RNG / penalty history. Empty
  // when CPU output processing should return raw logits.
  std::function<int32_t(const float *, size_t)> sample_logits;
  bool present = false;
  int32_t do_sample = 0;
  float temperature = 1.0f;
  int32_t top_k = 0;
  float top_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float random = 0.5f;  // host-generated uniform in [0,1)
  const int32_t *generated_tokens = nullptr;
  int32_t valid_len = 0;
  const int32_t *bias_tokens = nullptr;
  const float *bias_values = nullptr;
  int32_t bias_len = 0;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_SAMPLER_SAMPLING_PARAMS_H
