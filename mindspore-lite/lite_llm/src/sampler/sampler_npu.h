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
#ifndef MSLLM_SAMPLER_NPU_H
#define MSLLM_SAMPLER_NPU_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "backend/common/backend.h"

namespace mslite_llm {

class Sampler;

// ─── In-graph sampling contract (npu.backend_sampling exports) ──────────────

// Order mirrors SAMPLE_KNOB_INPUTS (onnx_postprocess.py) and the MsSample OpDef —
// three declarations, one contract.
enum class SampleSlotKind {
  kI32Scalar,
  kF16Scalar,
  kHistory,
  kBiasI32,
  kBiasF16,
};

struct SampleSlotSpec {
  const char *name;
  SampleSlotKind kind;
};

inline constexpr size_t kSampleSlotCount = 13;
inline constexpr SampleSlotSpec kSampleSlots[kSampleSlotCount] = {
  {"sample_do_sample", SampleSlotKind::kI32Scalar},
  {"sample_temperature", SampleSlotKind::kF16Scalar},
  {"sample_top_k", SampleSlotKind::kI32Scalar},
  {"sample_top_p", SampleSlotKind::kF16Scalar},
  {"sample_repetition_penalty", SampleSlotKind::kF16Scalar},
  {"sample_presence_penalty", SampleSlotKind::kF16Scalar},
  {"sample_frequency_penalty", SampleSlotKind::kF16Scalar},
  {"sample_generated_tokens", SampleSlotKind::kHistory},
  {"sample_valid_len", SampleSlotKind::kI32Scalar},
  {"sample_bias_tokens", SampleSlotKind::kBiasI32},
  {"sample_bias_values", SampleSlotKind::kBiasF16},
  {"sample_bias_len", SampleSlotKind::kI32Scalar},
  {"sample_random", SampleSlotKind::kF16Scalar},
};

inline constexpr size_t kSampleSlotDoSample = 0;
inline constexpr size_t kSampleSlotTemperature = 1;
inline constexpr size_t kSampleSlotTopK = 2;
inline constexpr size_t kSampleSlotTopP = 3;
inline constexpr size_t kSampleSlotRepetitionPenalty = 4;
inline constexpr size_t kSampleSlotPresencePenalty = 5;
inline constexpr size_t kSampleSlotFrequencyPenalty = 6;
inline constexpr size_t kSampleSlotGeneratedTokens = 7;
inline constexpr size_t kSampleSlotValidLen = 8;
inline constexpr size_t kSampleSlotBiasTokens = 9;
inline constexpr size_t kSampleSlotBiasValues = 10;
inline constexpr size_t kSampleSlotBiasLen = 11;
inline constexpr size_t kSampleSlotRandom = 12;

/// Fp16Bits stays on the port so the conversion is single-copy per backend.
class SampleTensorPort {
 public:
  virtual ~SampleTensorPort() = default;
  virtual uint16_t Fp16Bits(float value) const = 0;
  virtual bool WriteSlot(size_t slot, const void *data, size_t bytes) = 0;
};

/// Decoder-lifetime: the bias-table cache and one-shot warnings span generations.
class SampleGraphInputs {
 public:
  /// The core library cannot log; warnings cross the seam here, once per kind.
  using WarnFn = std::function<void(const char *)>;

  bool Write(const SamplingParams &sampling, SampleTensorPort &port, int64_t vocab_size, int64_t max_length,
             const WarnFn &warn = nullptr);

 private:
  bool WriteKnobs(const SamplingParams &sampling, SampleTensorPort &port, int32_t history_len, int32_t bias_len);
  bool WriteBiasTables(const SamplingParams &sampling, SampleTensorPort &port, int64_t vocab_size, int32_t *bias_len,
                       const WarnFn &warn);

  std::vector<int32_t> bias_tokens_cache_;
  std::vector<uint16_t> bias_values_f16_cache_;
  bool warned_bias_clip_ = false;
  bool warned_bias_id_ = false;
  bool warned_history_clip_ = false;
};

class SamplerNpu {
 public:
  explicit SamplerNpu(bool enabled);

  /// Result is borrowed for one Execute call (backend.h); nullptr when backend sampling is off.
  const SamplingParams *PrepareStep(Sampler &sampler);

  void RecordToken(int32_t token_id);

  /// Graph-sourced ids cross a trust boundary and are vocab-checked.
  bool PickToken(Sampler &sampler, const BackendOutput &output, int32_t vocab_size, int32_t *token_id) const;

 private:
  SamplingParams BuildParams(Sampler &sampler);

  bool enabled_ = false;
  SamplingParams storage_;  // handed out by PrepareStep for one Execute call
  std::vector<int32_t> generated_tokens_;
  std::vector<int32_t> bias_tokens_;
  std::vector<float> bias_values_;
};

}  // namespace mslite_llm

#endif  // MSLLM_SAMPLER_NPU_H
