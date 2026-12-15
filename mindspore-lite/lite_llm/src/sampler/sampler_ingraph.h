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
#ifndef LITE_LLM_SRC_SAMPLER_SAMPLER_INGRAPH_H
#define LITE_LLM_SRC_SAMPLER_SAMPLER_INGRAPH_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "graph/graph_node_base.h"
#include "manifest/port_spec.h"
#include "sampler/sampler.h"
#include "sampler/sampling_params.h"

namespace mslite_llm {

// ─── In-graph sampling contract (backend_sampling exports) ──────────────

inline constexpr int32_t kSampleBiasMax = 64;
inline constexpr int32_t kSampleHistoryMax = 256;
inline constexpr float kSampleRandomFp16Max = 0.99951171875f;  // 1 - 2^-11

// Order mirrors SAMPLE_KNOB_INPUTS (onnx_postprocess.py) and the MsSample
// OpDef — the role tags come from the port spec table, the one shared source.
enum class SampleSlotKind {
  kI32Scalar,
  kF16Scalar,
  kHistory,
  kBiasI32,
  kBiasF16,
};

/// Strong member identity of the in-graph sampler's fixed input signature.
/// The enumerators are the ordinals of ``kSampleFields``; ``kCount`` derives
/// the table length so the "13 together" rule is never hardcoded again.
enum class SampleSlot : uint8_t {
  kDoSample,
  kTemperature,
  kTopK,
  kTopP,
  kRepetitionPenalty,
  kPresencePenalty,
  kFrequencyPenalty,
  kGeneratedTokens,
  kValidLen,
  kBiasTokens,
  kBiasValues,
  kBiasLen,
  kRandom,
  kCount,
};

/// One member of the sampler's input signature: the manifest role name plus
/// the slot kind that drives dtype / shape validation and the write width.
struct SampleFieldDesc {
  const char *role;     // manifest role name ("sample_temperature", ...)
  SampleSlotKind kind;  // scalar / history / bias sizing
};

/// Single source of truth for the 13 sample_* members, indexed by SampleSlot.
inline constexpr SampleFieldDesc kSampleFields[] = {
  {kRoleSampleDoSample, SampleSlotKind::kI32Scalar},
  {kRoleSampleTemperature, SampleSlotKind::kF16Scalar},
  {kRoleSampleTopK, SampleSlotKind::kI32Scalar},
  {kRoleSampleTopP, SampleSlotKind::kF16Scalar},
  {kRoleSampleRepetitionPenalty, SampleSlotKind::kF16Scalar},
  {kRoleSamplePresencePenalty, SampleSlotKind::kF16Scalar},
  {kRoleSampleFrequencyPenalty, SampleSlotKind::kF16Scalar},
  {kRoleSampleGeneratedTokens, SampleSlotKind::kHistory},
  {kRoleSampleValidLen, SampleSlotKind::kI32Scalar},
  {kRoleSampleBiasTokens, SampleSlotKind::kBiasI32},
  {kRoleSampleBiasValues, SampleSlotKind::kBiasF16},
  {kRoleSampleBiasLen, SampleSlotKind::kI32Scalar},
  {kRoleSampleRandom, SampleSlotKind::kF16Scalar},
};

inline constexpr size_t kSampleSlotCount = static_cast<size_t>(SampleSlot::kCount);
static_assert(sizeof(kSampleFields) / sizeof(kSampleFields[0]) == kSampleSlotCount,
              "kSampleFields must have one entry per SampleSlot enumerator");

/// Fp16Bits stays on the port so the conversion is single-copy per backend.
class SampleTensorPort {
 public:
  virtual ~SampleTensorPort() = default;
  virtual uint16_t Fp16Bits(float value) const = 0;
  virtual bool WriteSlot(SampleSlot slot, const void *data, size_t bytes) = 0;
};

/// Per-launch writer of the sample_* inputs. One instance per gear: the
/// bias-table cache and the one-shot warnings assume the port keeps writing
/// the same device buffers, and every gear owns its own input tensors.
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
  void WarnBiasClip(int32_t requested, int32_t applied, const WarnFn &warn);
  void WarnBiasId(int32_t id, int64_t vocab_size, const WarnFn &warn);

  std::vector<int32_t> bias_tokens_cache_;
  std::vector<uint16_t> bias_values_f16_cache_;
  bool warned_bias_clip_ = false;
  bool warned_bias_id_ = false;
  bool warned_history_clip_ = false;
};

/// Host side of the fused in-graph sampler. Owns the sampling state of one
/// decoder: the step knobs handed to the pipeline and the generated-token
/// history the in-graph penalties read.
class InGraphSampler {
 public:
  explicit InGraphSampler(bool enabled);

  /// Knobs of the next step, borrowed for one RunPrompt / RunStep; nullptr
  /// when the graph samples on the host (backend sampling disabled).
  const SamplingParams *PrepareStep(Sampler &sampler);

  void RecordToken(int32_t token_id);

  /// Graph-sourced ids cross a trust boundary and are vocab-checked.
  bool PickToken(Sampler &sampler, const PipelineOutput &output, int32_t vocab_size, int32_t *token_id) const;

  void Reset();

 private:
  SamplingParams BuildParams(Sampler &sampler);

  bool enabled_ = false;
  SamplingParams storage_;  // handed out by PrepareStep for one launch
  std::vector<int32_t> generated_tokens_;
  std::vector<int32_t> bias_tokens_;
  std::vector<float> bias_values_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_SAMPLER_SAMPLER_INGRAPH_H
