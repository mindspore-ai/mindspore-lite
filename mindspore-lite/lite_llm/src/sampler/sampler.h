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
#ifndef LITE_LLM_SRC_SAMPLER_SAMPLER_H
#define LITE_LLM_SRC_SAMPLER_SAMPLER_H

#include <cstddef>
#include <vector>
#include <random>
#include <unordered_map>
#include "../llm_types_internal.h"

namespace mslite_llm {

// Shared by ordinary sampling and speculative proposal selection. Ties choose
// the first token; NaNs follow scalar comparison semantics. Invalid input is -1.
int32_t GreedyArgMax(const float *logits, size_t size);

class Sampler {
 public:
  explicit Sampler(const MSLlmGenerateConfig &config);
  ~Sampler();

  int32_t Sample(const std::vector<float> &logits);
  int32_t Sample(const float *logits, size_t size);
  void Reset();

  /// Draw one canonical double in [0,1) from the shared mt19937 stream,
  /// mirroring libc++/libstdc++ generate_canonical<double, 53> over a 32-bit
  /// engine (two draws, same op order: (w1 + w2*2^32)/2^64). The
  /// backend-sampling path sends it to the in-graph MsSample kernel, so the
  /// on-path consumes the stream at the same 2-words-per-step phase as the
  /// CPU-side discrete_distribution draw and both paths stay value-aligned
  /// per seed.
  double NextCanonical01();

  /// Read-only accessors for the backend-sampling path (the knobs are copied
  /// into the graph's sample_* input tensors each step).
  float temperature() const { return temperature_; }
  int32_t top_k() const { return top_k_; }
  float top_p() const { return top_p_; }
  float repetition_penalty() const { return repetition_penalty_; }
  float presence_penalty() const { return presence_penalty_; }
  float frequency_penalty() const { return frequency_penalty_; }
  const std::unordered_map<int32_t, float> &logit_bias() const { return logit_bias_; }
  MSLlmSamplerStrategy strategy() const { return strategy_; }

  void SetStrategy(MSLlmSamplerStrategy strategy);
  void SetTemperature(float temperature);
  void SetTopK(int32_t top_k);
  void SetTopP(float top_p);
  void SetRepetitionPenalty(float penalty);
  void SetPresencePenalty(float penalty);
  void SetFrequencyPenalty(float penalty);
  void SetSeed(int32_t seed);

  void ApplyConfigOverrides(const MSLlmGenerateConfig &config);
  void ApplyLogitBias(std::vector<float> &logits) const;

 private:
  // Sampling pipeline stages, in Sample() call order: flag computation,
  // repetition penalty, presence/frequency penalties, top-K and top-P
  // filtering. All are pure transforms of `work` (they never touch rng_,
  // so the random stream is consumed only by the final discrete draw).
  void ComputeSampleFlags(bool *has_repetition_penalty, bool *has_count_penalty, bool *has_temperature_scale,
                          bool *greedy_mode) const;
  void ApplyRepetitionPenalty(std::vector<float> &work) const;
  void ApplyCountPenalties(std::vector<float> &work) const;
  void ApplyTopKFilter(std::vector<float> &work) const;
  void ApplyTopPFilter(std::vector<float> &work) const;

  MSLlmSamplerStrategy strategy_;
  float temperature_;
  int32_t top_k_;
  float top_p_;
  float repetition_penalty_;
  float presence_penalty_;
  float frequency_penalty_;
  int32_t seed_;
  std::mt19937 rng_;
  std::vector<int32_t> generated_tokens_;
  std::unordered_map<int32_t, float> logit_bias_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_SAMPLER_SAMPLER_H
