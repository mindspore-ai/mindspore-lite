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
#include "sampler/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "backend/common/backend.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mslite_llm {

namespace {

void Softmax(std::vector<float> &logits) {
  float max_val = *std::max_element(logits.begin(), logits.end());
  float sum = 0.0f;
  for (auto &v : logits) {
    v = std::exp(v - max_val);
    sum += v;
  }
  if (sum > 0.0f) {
    std::transform(logits.begin(), logits.end(), logits.begin(), [sum](float v) { return v / sum; });
  }
}

#if defined(__aarch64__)
constexpr size_t kNeonVectorLanes = 4;
constexpr size_t kNeonThirdVectorOffset = kNeonVectorLanes + kNeonVectorLanes;
constexpr size_t kNeonFourthVectorOffset = kNeonThirdVectorOffset + kNeonVectorLanes;
constexpr size_t kNeonUnrolledLanes = kNeonFourthVectorOffset + kNeonVectorLanes;

float32x4_t MaxIgnoringNaN(float32x4_t maximum, float32x4_t values) {
  // FMAXNM propagates signaling NaNs and can erase an earlier lane maximum.
  // Select by ordered comparison instead, matching scalar `value > best`.
  return vbslq_f32(vcgtq_f32(values, maximum), values, maximum);
}
#endif

int32_t GreedyArgMax(const float *logits, size_t size) {
  float best_value = logits[0];
#if defined(__aarch64__)
  // Match scalar argmax: a leading NaN wins, later NaNs are ignored,
  // and equal maxima select the first index.
  if (std::isnan(best_value)) {
    return 0;
  }
  size_t index = 0;
  float32x4_t maximum0 = vdupq_n_f32(best_value);
  float32x4_t maximum1 = maximum0;
  float32x4_t maximum2 = maximum0;
  float32x4_t maximum3 = maximum0;
  for (; index + kNeonUnrolledLanes <= size; index += kNeonUnrolledLanes) {
    maximum0 = MaxIgnoringNaN(maximum0, vld1q_f32(logits + index));
    maximum1 = MaxIgnoringNaN(maximum1, vld1q_f32(logits + index + kNeonVectorLanes));
    maximum2 = MaxIgnoringNaN(maximum2, vld1q_f32(logits + index + kNeonThirdVectorOffset));
    maximum3 = MaxIgnoringNaN(maximum3, vld1q_f32(logits + index + kNeonFourthVectorOffset));
  }
  maximum0 = vmaxnmq_f32(vmaxnmq_f32(maximum0, maximum1), vmaxnmq_f32(maximum2, maximum3));
  for (; index + kNeonVectorLanes <= size; index += kNeonVectorLanes) {
    maximum0 = MaxIgnoringNaN(maximum0, vld1q_f32(logits + index));
  }
  best_value = vmaxvq_f32(maximum0);
  for (; index < size; ++index) {
    if (logits[index] > best_value) {
      best_value = logits[index];
    }
  }
  index = 0;
  const float32x4_t maximum = vdupq_n_f32(best_value);
  for (; index + kNeonVectorLanes <= size; index += kNeonVectorLanes) {
    if (vmaxvq_u32(vceqq_f32(vld1q_f32(logits + index), maximum)) != 0) {
      break;
    }
  }
  for (; index < size; ++index) {
    if (logits[index] == best_value) {
      return static_cast<int32_t>(index);
    }
  }
  return 0;
#else
  size_t best_index = 0;
  for (size_t index = 1; index < size; ++index) {
    if (logits[index] > best_value) {
      best_value = logits[index];
      best_index = index;
    }
  }
  return static_cast<int32_t>(best_index);
#endif
}

// Single source of truth for the sampler strategy, shared by the constructor
// and ApplyConfigOverrides. Priority: greedy (temperature <= 0) > top_k >
// top_p > pure temperature — the API contract ignores top_k/top_p once greedy
// is selected (llm_types.h), and a knob value of 0 means "disabled" and never
// claims the strategy. top_p == 1.0 is disabled too (API contract "0 or 1"):
// claiming TOP_P would route the in-graph kernel through the nucleus branch
// (full-vocab sort + renormalize) for no filtering effect, while the CPU path
// skips the filter outright (top_p_ < 1.0f guard in Sample).
MSLlmSamplerStrategy DeriveStrategy(float temperature, int32_t top_k, float top_p) {
  if (temperature <= 0.0f) {
    return MSLLM_SAMPLER_GREEDY;
  }
  if (top_k > 0) {
    return MSLLM_SAMPLER_TOP_K;
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    return MSLLM_SAMPLER_TOP_P;
  }
  return MSLLM_SAMPLER_TEMPERATURE;
}

}  // namespace

Sampler::Sampler(const MSLlmGenerateConfig &config)
    : strategy_(MSLLM_SAMPLER_GREEDY),
      temperature_(1.0f),
      top_k_(0),
      top_p_(0.0f),
      repetition_penalty_(1.0f),
      presence_penalty_(0.0f),
      frequency_penalty_(0.0f),
      seed_(0),
      rng_(std::random_device()()) {
  // Constructor always applies config — override_sampler guard is only for
  // mid-generation ApplyConfigOverrides calls.
  if (config.temperature >= 0.0f) {
    temperature_ = config.temperature;
  }
  if (config.top_k > 0) {
    top_k_ = config.top_k;
  }
  if (config.top_p > 0.0f) {
    top_p_ = config.top_p;
  }
  if (config.repetition_penalty > 0.0f) {
    repetition_penalty_ = config.repetition_penalty;
  }
  if (std::fabs(config.presence_penalty) > 1e-6f) {
    presence_penalty_ = config.presence_penalty;
  }
  if (std::fabs(config.frequency_penalty) > 1e-6f) {
    frequency_penalty_ = config.frequency_penalty;
  }
  if (config.seed > 0) {
    SetSeed(config.seed);
  }
  if (config.logit_bias_tokens && config.logit_bias_values && config.num_logit_biases > 0) {
    logit_bias_.clear();
    for (size_t i = 0; i < config.num_logit_biases; ++i) {
      logit_bias_[config.logit_bias_tokens[i]] = config.logit_bias_values[i];
    }
  }
  strategy_ = DeriveStrategy(temperature_, config.top_k, config.top_p);
}

Sampler::~Sampler() = default;

void Sampler::Reset() { generated_tokens_.clear(); }

int32_t Sampler::Sample(const std::vector<float> &logits) { return Sample(logits.data(), logits.size()); }

int32_t Sampler::Sample(const BackendOutput &output) {
  if (output.logits_view != nullptr) {
    return Sample(output.logits_view, output.logits_view_size);
  }
  return Sample(output.logits);
}

int32_t Sampler::Sample(const float *logits, size_t size) {
  if (logits == nullptr || size == 0) {
    return 0;
  }

  bool has_repetition_penalty = false;
  bool has_count_penalty = false;
  bool has_temperature_scale = false;
  bool greedy_mode = false;
  ComputeSampleFlags(&has_repetition_penalty, &has_count_penalty, &has_temperature_scale, &greedy_mode);
  if (greedy_mode && logit_bias_.empty() && !has_repetition_penalty && !has_count_penalty && !has_temperature_scale) {
    const int32_t argmax = GreedyArgMax(logits, size);
    generated_tokens_.push_back(argmax);
    return argmax;
  }

  std::vector<float> work(logits, logits + size);

  // Apply logit bias
  ApplyLogitBias(work);

  // Repetition penalty
  if (has_repetition_penalty) {
    ApplyRepetitionPenalty(work);
  }

  // Presence / frequency penalty
  if (has_count_penalty) {
    ApplyCountPenalties(work);
  }

  // Temperature
  if (has_temperature_scale) {
    std::transform(work.begin(), work.end(), work.begin(), [this](float v) { return v / temperature_; });
  }

  if (greedy_mode) {
    const int32_t argmax = GreedyArgMax(work.data(), work.size());
    generated_tokens_.push_back(argmax);
    return argmax;
  }

  Softmax(work);

  if (strategy_ == MSLLM_SAMPLER_TOP_K && top_k_ > 0 && top_k_ < static_cast<int32_t>(work.size())) {
    ApplyTopKFilter(work);
  } else if (strategy_ == MSLLM_SAMPLER_TOP_P && top_p_ > 0.0f && top_p_ < 1.0f) {
    ApplyTopPFilter(work);
  }

  std::discrete_distribution<int32_t> dist(work.begin(), work.end());
  int32_t token_id = dist(rng_);
  generated_tokens_.push_back(token_id);
  return token_id;
}

void Sampler::ComputeSampleFlags(bool *has_repetition_penalty, bool *has_count_penalty, bool *has_temperature_scale,
                                 bool *greedy_mode) const {
  const bool has_history = !generated_tokens_.empty();
  *has_repetition_penalty = has_history && repetition_penalty_ > 0.0f && std::fabs(repetition_penalty_ - 1.0f) > 1e-6f;
  *has_count_penalty = has_history && (std::fabs(presence_penalty_) > 1e-6f || std::fabs(frequency_penalty_) > 1e-6f);
  *has_temperature_scale = temperature_ > 0.0f && std::fabs(temperature_ - 1.0f) > 1e-6f;
  *greedy_mode = strategy_ == MSLLM_SAMPLER_GREEDY || temperature_ <= 0.0f;
}

void Sampler::ApplyRepetitionPenalty(std::vector<float> &work) const {
  for (auto tid : generated_tokens_) {
    if (tid >= 0 && static_cast<size_t>(tid) < work.size()) {
      if (work[tid] > 0.0f) {
        work[tid] /= repetition_penalty_;
      } else {
        work[tid] *= repetition_penalty_;
      }
    }
  }
}

void Sampler::ApplyCountPenalties(std::vector<float> &work) const {
  std::unordered_map<int32_t, int32_t> token_counts;
  for (auto tid : generated_tokens_) {
    token_counts[tid]++;
  }
  for (const auto &pair : token_counts) {
    int32_t tid = pair.first;
    if (tid >= 0 && static_cast<size_t>(tid) < work.size()) {
      work[tid] -= frequency_penalty_ * static_cast<float>(pair.second);
      work[tid] -= presence_penalty_;
    }
  }
}

void Sampler::ApplyTopKFilter(std::vector<float> &work) const {
  std::vector<size_t> indices(work.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::partial_sort(indices.begin(), indices.begin() + top_k_, indices.end(),
                    [&work](size_t a, size_t b) { return work[a] > work[b]; });

  std::vector<float> filtered(work.size(), 0.0f);
  for (int32_t i = 0; i < top_k_; ++i) {
    filtered[indices[i]] = work[indices[i]];
  }
  work = std::move(filtered);

  float sum = std::accumulate(work.begin(), work.end(), 0.0f);
  if (sum > 0.0f) {
    std::transform(work.begin(), work.end(), work.begin(), [sum](float v) { return v / sum; });
  }
}

void Sampler::ApplyTopPFilter(std::vector<float> &work) const {
  std::vector<size_t> indices(work.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&work](size_t a, size_t b) { return work[a] > work[b]; });

  float cumulative = 0.0f;
  size_t cutoff = 0;
  for (size_t i = 0; i < indices.size(); ++i) {
    cumulative += work[indices[i]];
    cutoff = i + 1;
    if (cumulative >= top_p_) {
      break;
    }
  }

  std::vector<float> filtered(work.size(), 0.0f);
  for (size_t i = 0; i < cutoff; ++i) {
    filtered[indices[i]] = work[indices[i]];
  }
  work = std::move(filtered);

  float sum = std::accumulate(work.begin(), work.end(), 0.0f);
  if (sum > 0.0f) {
    std::transform(work.begin(), work.end(), work.begin(), [sum](float v) { return v / sum; });
  }
}

void Sampler::SetStrategy(MSLlmSamplerStrategy strategy) { strategy_ = strategy; }

void Sampler::SetTemperature(float temperature) { temperature_ = temperature; }

void Sampler::SetTopK(int32_t top_k) { top_k_ = top_k; }

void Sampler::SetTopP(float top_p) { top_p_ = top_p; }

void Sampler::SetRepetitionPenalty(float penalty) { repetition_penalty_ = penalty; }

void Sampler::SetPresencePenalty(float penalty) { presence_penalty_ = penalty; }

void Sampler::SetFrequencyPenalty(float penalty) { frequency_penalty_ = penalty; }

void Sampler::SetSeed(int32_t seed) {
  seed_ = seed;
  if (seed != 0) {
    rng_.seed(static_cast<uint32_t>(seed));
  }
}

double Sampler::NextCanonical01() {
  // Mirrors libc++/libstdc++ generate_canonical<double, 53> over a 32-bit
  // engine with the same op order: Sp = w1 + w2*2^32; return Sp / 2^64.
  // Two draws per call keep the on-path stream phase-aligned with the CPU
  // path's discrete_distribution (also 2 draws/step), so a shared seed
  // produces value-identical draws on both paths.
  // The [0,1) contract is preserved down the fp16 graph channel by the
  // kSampleRandomFp16Max clamp in BuildSamplingParams / WriteSampleInputs —
  // this method itself can return values arbitrarily close to (but below) 1.
  const double base = 4294967296.0;  // 2^32
  double sp = static_cast<double>(rng_());
  sp += static_cast<double>(rng_()) * base;
  return sp / (base * base);
}

void Sampler::ApplyConfigOverrides(const MSLlmGenerateConfig &config) {
  if (!config.override_sampler) {
    return;
  }
  if (config.temperature >= 0.0f) {
    temperature_ = config.temperature;
  }
  // top_k/top_p latch-or-reset: the strategy is re-derived from the config
  // below, so the members must not keep a stale value from an earlier
  // generation when this config disables the knob (0 = disabled). The
  // constructor needs no reset — its defaults are already 0.
  top_k_ = config.top_k > 0 ? config.top_k : 0;
  top_p_ = config.top_p > 0.0f ? config.top_p : 0.0f;
  if (config.repetition_penalty > 0.0f) {
    repetition_penalty_ = config.repetition_penalty;
  }
  if (std::fabs(config.presence_penalty) > 1e-6f) {
    presence_penalty_ = config.presence_penalty;
  }
  if (std::fabs(config.frequency_penalty) > 1e-6f) {
    frequency_penalty_ = config.frequency_penalty;
  }
  if (config.seed > 0) {
    SetSeed(config.seed);
  }

  // Re-derive the strategy from the incoming config instead of mutating it
  // field-by-field: the only caller (pipeline PrepareGeneration) always sends
  // a full snapshot where top_k=0 / top_p=0 mean "disabled", so a strategy
  // latched by an earlier config must be released (0 would otherwise keep a
  // stale TOP_K from the constructor default and silently degrade nucleus /
  // temperature runs to k=1).
  strategy_ = DeriveStrategy(temperature_, config.top_k, config.top_p);

  // Rebuild logit bias map
  logit_bias_.clear();
  if (config.logit_bias_tokens && config.logit_bias_values && config.num_logit_biases > 0) {
    for (size_t i = 0; i < config.num_logit_biases; ++i) {
      logit_bias_[config.logit_bias_tokens[i]] = config.logit_bias_values[i];
    }
  }
}

void Sampler::ApplyLogitBias(std::vector<float> &logits) const {
  for (const auto &pair : logit_bias_) {
    if (pair.first >= 0 && static_cast<size_t>(pair.first) < logits.size()) {
      logits[pair.first] += pair.second;
    }
  }
}

}  // namespace mslite_llm
