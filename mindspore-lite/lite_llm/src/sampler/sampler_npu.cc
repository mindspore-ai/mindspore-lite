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
// Host side of the fused in-graph sampler; the MsSample kernel lives in the operator repository.

#include "sampler/sampler.h"
#include "sampler/sampler_npu.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace mslite_llm {

// ─── SampleGraphInputs ───────────────────────────────────────────────────────

bool SampleGraphInputs::Write(const SamplingParams &sampling, SampleTensorPort &port, int64_t vocab_size,
                              int64_t max_length, const WarnFn &warn) {
  // Bias tables first: their length feeds sample_bias_len below.
  if (sampling.bias_len > 0 && (sampling.bias_tokens == nullptr || sampling.bias_values == nullptr)) {
    return false;
  }
  int32_t bias_len = 0;
  if (!WriteBiasTables(sampling, port, vocab_size, &bias_len, warn)) {
    return false;
  }
  // The graph buffer spans max_length entries.
  const int32_t history_len = std::min(sampling.valid_len, static_cast<int32_t>(max_length));
  if (!WriteKnobs(sampling, port, history_len, bias_len)) {
    return false;
  }
  // History is only read when a penalty consumes it.
  const bool penalty_active =
    sampling.repetition_penalty != 1.0f || sampling.presence_penalty != 0.0f || sampling.frequency_penalty != 0.0f;
  if (penalty_active && history_len > kSampleHistoryMax && !warned_history_clip_) {
    warned_history_clip_ = true;
    if (warn) {
      const std::string message = "decode history reached " + std::to_string(history_len) +
                                  " tokens; the in-graph penalties cache only the most recent " +
                                  std::to_string(kSampleHistoryMax) + " (host CPU sampling applies all)";
      warn(message.c_str());
    }
  }
  if (history_len > 0) {
    if (sampling.generated_tokens == nullptr || !port.WriteSlot(kSampleSlotGeneratedTokens, sampling.generated_tokens,
                                                                static_cast<size_t>(history_len) * sizeof(int32_t))) {
      return false;
    }
  }
  // (1 - 2^-12, 1) rounds to 1.0 in fp16, breaking the kernel's [0,1) contract.
  const uint16_t random_bits = port.Fp16Bits(std::min(sampling.random, kSampleRandomFp16Max));
  return port.WriteSlot(kSampleSlotRandom, &random_bits, sizeof(random_bits));
}

bool SampleGraphInputs::WriteKnobs(const SamplingParams &sampling, SampleTensorPort &port, int32_t history_len,
                                   int32_t bias_len) {
  const int32_t do_sample = sampling.do_sample;
  const int32_t top_k = sampling.top_k;
  const int32_t valid_len = history_len;
  const int32_t blen = bias_len;
  if (!port.WriteSlot(kSampleSlotDoSample, &do_sample, sizeof(do_sample)) ||
      !port.WriteSlot(kSampleSlotTopK, &top_k, sizeof(top_k)) ||
      !port.WriteSlot(kSampleSlotValidLen, &valid_len, sizeof(valid_len)) ||
      !port.WriteSlot(kSampleSlotBiasLen, &blen, sizeof(blen))) {
    return false;
  }
  const uint16_t temperature = port.Fp16Bits(sampling.temperature);
  const uint16_t top_p = port.Fp16Bits(sampling.top_p);
  const uint16_t repetition_penalty = port.Fp16Bits(sampling.repetition_penalty);
  const uint16_t presence_penalty = port.Fp16Bits(sampling.presence_penalty);
  const uint16_t frequency_penalty = port.Fp16Bits(sampling.frequency_penalty);
  return port.WriteSlot(kSampleSlotTemperature, &temperature, sizeof(temperature)) &&
         port.WriteSlot(kSampleSlotTopP, &top_p, sizeof(top_p)) &&
         port.WriteSlot(kSampleSlotRepetitionPenalty, &repetition_penalty, sizeof(repetition_penalty)) &&
         port.WriteSlot(kSampleSlotPresencePenalty, &presence_penalty, sizeof(presence_penalty)) &&
         port.WriteSlot(kSampleSlotFrequencyPenalty, &frequency_penalty, sizeof(frequency_penalty));
}

bool SampleGraphInputs::WriteBiasTables(const SamplingParams &sampling, SampleTensorPort &port, int64_t vocab_size,
                                        int32_t *bias_len, const WarnFn &warn) {
  *bias_len = 0;
  // sample_bias_len must match the clamped table length.
  const int32_t raw_len = std::min(sampling.bias_len, kSampleBiasMax);
  if (sampling.bias_len > raw_len && !warned_bias_clip_) {
    warned_bias_clip_ = true;
    if (warn) {
      const std::string message = "logit_bias has " + std::to_string(sampling.bias_len) +
                                  " entries; the in-graph sampler applies only the first " + std::to_string(raw_len) +
                                  " (host CPU sampling applies all)";
      warn(message.c_str());
    }
  }
  if (raw_len <= 0) {
    return true;
  }
  // Drop ids that cannot index logits (the kernel reads logits[bias_token[i]]);
  // a cache hit means the on-device tables are already current.
  std::vector<int32_t> tokens;
  std::vector<uint16_t> values_f16;
  tokens.reserve(static_cast<size_t>(raw_len));
  values_f16.reserve(static_cast<size_t>(raw_len));
  for (int32_t i = 0; i < raw_len; ++i) {
    const int32_t id = sampling.bias_tokens[i];
    if (id < 0 || id >= vocab_size) {
      if (!warned_bias_id_) {
        warned_bias_id_ = true;
        if (warn) {
          const std::string message = "logit_bias token id " + std::to_string(id) + " outside vocab [0, " +
                                      std::to_string(vocab_size) +
                                      "); dropped on the in-graph path (host CPU sampling guards too)";
          warn(message.c_str());
        }
      }
      continue;
    }
    tokens.push_back(id);
    values_f16.push_back(port.Fp16Bits(sampling.bias_values[i]));
  }
  *bias_len = static_cast<int32_t>(tokens.size());
  if (tokens.empty() || (bias_tokens_cache_ == tokens && bias_values_f16_cache_ == values_f16)) {
    return true;
  }
  if (!port.WriteSlot(kSampleSlotBiasTokens, tokens.data(), tokens.size() * sizeof(int32_t)) ||
      !port.WriteSlot(kSampleSlotBiasValues, values_f16.data(), values_f16.size() * sizeof(uint16_t))) {
    return false;
  }
  bias_tokens_cache_ = std::move(tokens);
  bias_values_f16_cache_ = std::move(values_f16);
  return true;
}

// ─── SamplerNpu ──────────────────────────────────────────────────────────────

SamplerNpu::SamplerNpu(bool enabled) : enabled_(enabled) {}

const SamplingParams *SamplerNpu::PrepareStep(Sampler &sampler) {
  if (!enabled_) {
    return nullptr;
  }
  if (bias_tokens_.empty() && !sampler.logit_bias().empty()) {
    for (const auto &entry : sampler.logit_bias()) {
      bias_tokens_.push_back(entry.first);
      bias_values_.push_back(entry.second);
    }
  }
  storage_ = BuildParams(sampler);
  return &storage_;
}

SamplingParams SamplerNpu::BuildParams(Sampler &sampler) {
  SamplingParams sp;
  sp.present = true;
  sp.temperature = sampler.temperature();
  // The in-graph filter chooses by value (top_k > 0); zeroing the unselected knob matches the host strategy.
  sp.top_k = sampler.strategy() == MSLLM_SAMPLER_TOP_K ? sampler.top_k() : 0;
  sp.top_p = sampler.strategy() == MSLLM_SAMPLER_TOP_P ? sampler.top_p() : 0.0f;
  sp.repetition_penalty = sampler.repetition_penalty();
  sp.presence_penalty = sampler.presence_penalty();
  sp.frequency_penalty = sampler.frequency_penalty();
  // random is drawn only on the stochastic branch so greedy never touches the shared rng stream.
  sp.do_sample = sampler.temperature() > 0.0f ? 1 : 0;
  if (sp.do_sample != 0) {
    // fp16 input: values in (1 - 2^-12, 1) round to 1.0 and break the [0,1) contract.
    sp.random = std::min(static_cast<float>(sampler.NextCanonical01()), kSampleRandomFp16Max);
  }
  sp.generated_tokens = generated_tokens_.data();
  sp.valid_len = static_cast<int32_t>(generated_tokens_.size());
  sp.bias_tokens = bias_tokens_.data();
  sp.bias_values = bias_values_.data();
  sp.bias_len = std::min<int32_t>(static_cast<int32_t>(bias_values_.size()), kSampleBiasMax);
  return sp;
}

void SamplerNpu::RecordToken(int32_t token_id) {
  if (enabled_) {
    generated_tokens_.push_back(token_id);
  }
}

bool SamplerNpu::PickToken(Sampler &sampler, const BackendOutput &output, int32_t vocab_size, int32_t *token_id) const {
  if (token_id == nullptr) {
    return false;
  }
  if (enabled_ && output.next_token_id >= 0) {
    *token_id = output.next_token_id;
    return *token_id < vocab_size;
  }
  *token_id = sampler.Sample(output);
  return true;
}

}  // namespace mslite_llm
