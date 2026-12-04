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
// Sampling-chain unit tests (host-side, no backend/hardware required).
//
// Covers the chain that routes NPU logits to host sampling: the executor never
// picks a token; Pipeline::Sampler owns argmax / top-k / top-p / temperature /
// repetition-penalty / logit-bias semantics. These tests pin that semantics so
// the NPU host path and the CPU path behave identically.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <limits>

#include "sampler/sampler.h"
#include "sampler/sampler_npu.h"
#include "backend/common/backend.h"

namespace {

mslite_llm::Sampler MakeSampler(float temperature = 0.0f, int32_t top_k = 0, float top_p = 0.0f,
                                float repetition_penalty = 1.0f, int32_t seed = 0) {
  constexpr int32_t kDefaultMaxNewTokens = 32;
  MSLlmGenerateConfig cfg = {};
  cfg.max_new_tokens = kDefaultMaxNewTokens;
  cfg.temperature = temperature;
  cfg.top_k = top_k;
  cfg.top_p = top_p;
  cfg.repetition_penalty = repetition_penalty;
  cfg.seed = seed;
  cfg.override_sampler = 1;
  return mslite_llm::Sampler(cfg);
}

TEST(Sampler, GreedyArgmax) {
  auto sampler = MakeSampler(0.0f /* temperature */);
  std::vector<float> logits = {0.1f, 0.9f, 0.2f, 0.3f, 0.05f};
  EXPECT_EQ(sampler.Sample(logits), 1) << "greedy picks the argmax token";
}

TEST(Sampler, BorrowedLogitsViewGreedyArgmax) {
  auto sampler = MakeSampler(0.0f);
  const float logits[] = {0.1f, 0.9f, 0.2f};
  EXPECT_EQ(sampler.Sample(logits, 3), 1);
}

TEST(Sampler, GreedyTieBreak) {
  // All-equal logits must deterministically pick the first index (strict >).
  auto sampler = MakeSampler(0.0f);
  std::vector<float> logits(8, 0.5f);
  EXPECT_EQ(sampler.Sample(logits), 0) << "greedy tie-break picks index 0";
}

TEST(Sampler, GreedyArgmaxVectorBoundaries) {
  // Cover vector-lane, vector-group and scalar-tail winners while preserving
  // the first-index tie rule used by std::max_element.
  const float temperature = 0.0f;
  auto sampler = MakeSampler(temperature);
  std::vector<float> logits(17, -1.0f);
  logits[4] = 2.0f;
  logits[12] = 3.0f;
  logits[16] = 4.0f;
  EXPECT_EQ(sampler.Sample(logits), 16);

  auto tied_sampler = MakeSampler(temperature);
  logits[7] = 5.0f;
  logits[15] = 5.0f;
  EXPECT_EQ(tied_sampler.Sample(logits), 7);
}

TEST(Sampler, GreedyNonFiniteAndTailValues) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (size_t length : {4, 15, 16, 17, 31, 33}) {
    for (size_t winner = 1; winner < length; ++winner) {
      auto sampler = MakeSampler(0.0f);
      std::vector<float> logits(length, -infinity);
      logits[winner] = infinity;
      logits[length - 1] = infinity;
      EXPECT_EQ(sampler.Sample(logits), static_cast<int32_t>(winner));
      logits[0] = nan;
      EXPECT_EQ(sampler.Sample(logits), 0);
      logits[0] = -infinity;
      logits[winner] = nan;
      const int expected = winner == length - 1 ? 0 : static_cast<int>(length - 1);
      EXPECT_EQ(sampler.Sample(logits), expected);
    }
    auto sampler = MakeSampler(0.0f);
    std::vector<float> zeros(length, -0.0f);
    zeros[length - 1] = 0.0f;
    EXPECT_EQ(sampler.Sample(zeros), 0);
  }
}

TEST(Sampler, SignalingNanDoesNotEraseEarlierLaneMaximum) {
  auto sampler = MakeSampler(0.0f);
  std::vector<float> logits(33, -1.0f);
  logits[4] = 10.0f;
  const uint32_t signaling_nan = 0x7f800001U;
  std::memcpy(&logits[20], &signaling_nan, sizeof(signaling_nan));
  EXPECT_EQ(sampler.Sample(logits), 4);
}

TEST(Sampler, TemperatureDeterminism) {
  // Two samplers with the same seed must reproduce the same token sequence.
  auto s1 = MakeSampler(0.8f, 0, 0.0f, 1.0f, 42);
  auto s2 = MakeSampler(0.8f, 0, 0.0f, 1.0f, 42);
  std::vector<float> logits = {0.1f, 0.7f, 0.2f};
  for (int i = 0; i < 50; ++i) {
    EXPECT_EQ(s1.Sample(logits), s2.Sample(logits)) << "same seed reproduces the same sequence at step " << i;
  }
}

TEST(Sampler, TopKOnlyTopCandidates) {
  // top_k=2 over {0,0,10,9,-1000} may only ever yield tokens 2 or 3.
  auto sampler = MakeSampler(1.0f, 2, 0.0f, 1.0f, 7);
  std::vector<float> logits = {0.0f, 0.0f, 10.0f, 9.0f, -1000.0f};
  for (int i = 0; i < 200; ++i) {
    const int t = sampler.Sample(logits);
    EXPECT_TRUE(t == 2 || t == 3) << "top-k sampled outside the k candidates: " << t;
  }
}

TEST(Sampler, GreedyIgnoresTopKAndTopP) {
  // API contract (llm_types.h): temperature 0 = greedy; top_k/top_p are then
  // ignored. A sampler constructed with both knobs left on must equal pure
  // argmax on every input (DeriveStrategy puts greedy above every filter).
  auto greedy = MakeSampler(0.0f, 0, 0.0f, 1.0f);
  auto knobs = MakeSampler(0.0f, 5, 0.9f, 1.0f);
  const std::vector<std::vector<float>> cases = {
    {0.1f, 0.05f, 0.6f, 0.15f, 0.1f},
    {1.0f, 2.0f, 0.3f, 0.2f, 0.9f},
    {-5.0f, -1.0f, -3.0f, -2.0f, -4.0f},
  };
  for (const auto &logits : cases) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(knobs.Sample(logits), greedy.Sample(logits)) << "greedy with knobs left on diverged";
    }
  }
}

TEST(Sampler, TopPOneIsDisabledLikeZero) {
  // API contract (llm_types.h / LLM-API.md): top_p "0 或 1 = 禁用". A value of
  // 1.0 must not claim the TOP_P strategy — the in-graph path would then run
  // the nucleus kernel branch (full-vocab sort + renormalize) with no filtering
  // effect, while the CPU path skips the filter (top_p_ < 1.0f guard in Sample).
  EXPECT_EQ(MakeSampler(0.8f, 0, 1.0f).strategy(), MSLLM_SAMPLER_TEMPERATURE);
  EXPECT_EQ(MakeSampler(0.8f, 0, 0.0f).strategy(), MSLLM_SAMPLER_TEMPERATURE);
  EXPECT_EQ(MakeSampler(0.8f, 0, 0.9f).strategy(), MSLLM_SAMPLER_TOP_P);
}

TEST(Sampler, TopPExcludesTail) {
  // top_p=0.9 over {0,0,10,5,0.001,0.001,0.001}: softmax keeps only token 2
  // (its mass alone clears 0.9); the near-zero tail must never be sampled.
  auto sampler = MakeSampler(1.0f, 0, 0.9f, 1.0f, 3);
  std::vector<float> logits = {0.0f, 0.0f, 10.0f, 5.0f, 0.001f, 0.001f, 0.001f};
  for (int i = 0; i < 500; ++i) {
    EXPECT_LT(sampler.Sample(logits), 4) << "top-p sampled the probability tail";
  }
}

TEST(Sampler, RepetitionPenalty) {
  // First sample is the max (1.0 → token 1); the penalty then halves token 1's
  // score (1.0/2 = 0.5 < 0.9), so the second sample must pick token 2.
  auto sampler = MakeSampler(0.0f, 0, 0.0f, 2.0f);
  std::vector<float> logits = {0.1f, 1.0f, 0.9f};
  EXPECT_EQ(sampler.Sample(logits), 1) << "first sample picks the max";
  EXPECT_EQ(sampler.Sample(logits), 2) << "repetition penalty demotes the repeated token";
}

TEST(Sampler, LogitBias) {
  MSLlmGenerateConfig cfg = {};
  cfg.max_new_tokens = 32;
  cfg.temperature = 0.0f;
  cfg.override_sampler = 1;
  int32_t bias_token = 3;
  float bias_val = 5.0f;
  cfg.logit_bias_tokens = &bias_token;
  cfg.logit_bias_values = &bias_val;
  cfg.num_logit_biases = 1;
  mslite_llm::Sampler sampler(cfg);
  // argmax without bias = 1; +5 on token 3 flips the winner.
  std::vector<float> logits = {0.1f, 0.9f, 0.2f, 0.3f};
  EXPECT_EQ(sampler.Sample(logits), 3) << "logit bias promotes the biased token";
}

TEST(Sampler, BorrowedLogitsViewAppliesBias) {
  MSLlmGenerateConfig cfg = {};
  cfg.max_new_tokens = 32;
  cfg.temperature = 0.0f;
  cfg.override_sampler = 1;
  int32_t bias_token = 3;
  float bias_val = 5.0f;
  cfg.logit_bias_tokens = &bias_token;
  cfg.logit_bias_values = &bias_val;
  cfg.num_logit_biases = 1;
  mslite_llm::Sampler sampler(cfg);
  const float logits[] = {0.1f, 0.9f, 0.2f, 0.3f};
  EXPECT_EQ(sampler.Sample(logits, 4), 3);
}

TEST(Sampler, NextCanonical01MatchesStdlibCanonical) {
  // Oracle is the platform's real std::generate_canonical over an identically
  // seeded mt19937 — not a hand-rolled copy of the sampler's formula (that
  // would be self-confirming). If the sampler's op order ever diverges from
  // the stdlib, cross-path value alignment breaks and this must fail.
  auto sampler = MakeSampler(1.0f /* temperature */, 0, 0.0f, 1.0f, 7);

  std::mt19937 ref(7);
  const double expect1 = std::generate_canonical<double, std::numeric_limits<double>::digits>(ref);

  const double r1 = sampler.NextCanonical01();
  EXPECT_DOUBLE_EQ(r1, expect1);
  EXPECT_GE(r1, 0.0);
  EXPECT_LT(r1, 1.0);

  const double r2 = sampler.NextCanonical01();
  EXPECT_NE(r1, r2);  // sanity: the stream advances (fresh words each call)
}

TEST(Sampler, NextCanonical01ConsumesTwoWordsPerCall) {
  // Two calls must consume exactly 4 words: the identically seeded reference
  // engine, advanced by the same generate_canonical oracle twice, matches the
  // sampler's third call.
  auto sampler = MakeSampler(1.0f, 0, 0.0f, 1.0f, 11);

  (void)sampler.NextCanonical01();
  (void)sampler.NextCanonical01();

  std::mt19937 ref(11);
  for (int i = 0; i < 2; ++i) {
    (void)std::generate_canonical<double, std::numeric_limits<double>::digits>(ref);
  }
  const double expect3 = std::generate_canonical<double, std::numeric_limits<double>::digits>(ref);

  EXPECT_DOUBLE_EQ(sampler.NextCanonical01(), expect3);
}

// ─── Backend-sampling host logic (SamplerNpu / SampleGraphInputs) ────────────

// Round-to-nearest-even float→fp16 for the normal range (the values asserted
// here never reach subnormals or overflow; zero is special-cased).
uint16_t FloatToFp16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t biased_exp = (bits >> 23) & 0xffu;
  if (biased_exp == 0x00u) {
    return sign;  // zero (float subnormals are not used here)
  }
  if (biased_exp == 0xffu) {
    return static_cast<uint16_t>(sign | 0x7c00u | ((bits & 0x7fffffu) ? 0x0200u : 0u));
  }
  uint32_t mantissa = (bits & 0x007fffffu) | 0x00800000u;  // 24-bit with implicit one
  const uint32_t round = mantissa & 0x1fffu;
  mantissa >>= 13;
  if (round > 0x1000u || (round == 0x1000u && (mantissa & 1u) != 0u)) {
    ++mantissa;
  }
  int32_t half_exp = static_cast<int32_t>(biased_exp) - 127 + 15;
  if ((mantissa >> 11) != 0u) {  // rounding carried into the exponent
    mantissa >>= 1;
    ++half_exp;
  }
  if (half_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (half_exp <= 0) {
    if (half_exp < -10) {
      return sign;
    }
    return static_cast<uint16_t>(sign | (mantissa >> (1 - half_exp)));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(half_exp) << 10) | (mantissa & 0x03ffu));
}

class FakeSamplePort : public mslite_llm::SampleTensorPort {
 public:
  uint16_t Fp16Bits(float value) const override {
    converted.push_back(value);
    return FloatToFp16Bits(value);
  }
  bool WriteSlot(size_t slot, const void *data, size_t bytes) override {
    if (slot >= mslite_llm::kSampleSlotCount) {
      return false;
    }
    const auto *first = static_cast<const uint8_t *>(data);
    slots[slot].assign(first, first + bytes);
    ++counts[slot];
    return true;
  }
  int32_t SlotI32(size_t slot) const {
    int32_t value = 0;
    std::memcpy(&value, slots[slot].data(), sizeof(value));
    return value;
  }
  uint16_t SlotF16(size_t slot) const {
    uint16_t bits = 0;
    std::memcpy(&bits, slots[slot].data(), sizeof(bits));
    return bits;
  }

  mutable std::vector<float> converted;
  std::vector<std::vector<uint8_t>> slots{mslite_llm::kSampleSlotCount};
  std::vector<size_t> counts = std::vector<size_t>(mslite_llm::kSampleSlotCount, 0);
};

mslite_llm::SamplingParams MakeStepParams(const std::vector<int32_t> &history, const std::vector<int32_t> &bias_tokens,
                                          const std::vector<float> &bias_values, float repetition_penalty = 1.0f) {
  mslite_llm::SamplingParams sp;
  sp.present = true;
  sp.temperature = 1.0f;
  sp.repetition_penalty = repetition_penalty;
  sp.random = 0.5f;
  sp.generated_tokens = history.empty() ? nullptr : history.data();
  sp.valid_len = static_cast<int32_t>(history.size());
  sp.bias_tokens = bias_tokens.empty() ? nullptr : bias_tokens.data();
  sp.bias_values = bias_values.empty() ? nullptr : bias_values.data();
  sp.bias_len = static_cast<int32_t>(bias_tokens.size());
  return sp;
}

TEST(SamplerNpu, PrepareStepGatesUnselectedKnobs) {
  // The in-graph filter chooses by value (top_k > 0 first), so the snapshot
  // must zero the knob the host strategy did not select.
  auto top_p_sampler = MakeSampler(1.0f, 50, 0.9f, 1.0f, 7);
  top_p_sampler.SetStrategy(MSLLM_SAMPLER_TOP_P);
  mslite_llm::SamplerNpu npu(true);
  const auto *sp = npu.PrepareStep(top_p_sampler);
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(sp->top_k, 0);
  EXPECT_FLOAT_EQ(sp->top_p, 0.9f);

  auto top_k_sampler = MakeSampler(1.0f, 50, 0.9f, 1.0f, 7);
  top_k_sampler.SetStrategy(MSLLM_SAMPLER_TOP_K);
  sp = npu.PrepareStep(top_k_sampler);
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(sp->top_k, 50);
  EXPECT_EQ(sp->top_p, 0.0f);
}

TEST(SamplerNpu, PrepareStepDisabledReturnsNull) {
  auto sampler = MakeSampler(1.0f, 50, 0.9f, 1.0f, 7);
  mslite_llm::SamplerNpu npu(false);
  EXPECT_EQ(npu.PrepareStep(sampler), nullptr);
}

TEST(SamplerNpu, GreedyPrepareDoesNotConsumeRng) {
  auto prepared = MakeSampler(0.0f, 0, 0.0f, 1.0f, 3);
  auto twin = MakeSampler(0.0f, 0, 0.0f, 1.0f, 3);
  mslite_llm::SamplerNpu npu(true);
  const auto *sp = npu.PrepareStep(prepared);
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(sp->do_sample, 0);
  EXPECT_DOUBLE_EQ(prepared.NextCanonical01(), twin.NextCanonical01());
}

TEST(SamplerNpu, StochasticPrepareConsumesTwoRngWords) {
  auto sampler = MakeSampler(1.0f, 0, 0.0f, 1.0f, 11);
  mslite_llm::SamplerNpu npu(true);
  const auto *sp = npu.PrepareStep(sampler);
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(sp->do_sample, 1);
  EXPECT_LE(sp->random, mslite_llm::kSampleRandomFp16Max);

  std::mt19937 ref(11);
  (void)std::generate_canonical<double, std::numeric_limits<double>::digits>(ref);  // consumed by PrepareStep
  const double expect_next = std::generate_canonical<double, std::numeric_limits<double>::digits>(ref);
  EXPECT_DOUBLE_EQ(sampler.NextCanonical01(), expect_next);
}

TEST(SamplerNpu, RecordTokenFeedsInGraphHistory) {
  auto sampler = MakeSampler(1.0f, 0, 0.0f, 1.0f, 5);
  mslite_llm::SamplerNpu npu(true);
  npu.RecordToken(4);
  npu.RecordToken(9);
  npu.RecordToken(4);
  const auto *sp = npu.PrepareStep(sampler);
  ASSERT_NE(sp, nullptr);
  ASSERT_EQ(sp->valid_len, 3);
  EXPECT_EQ(sp->generated_tokens[0], 4);
  EXPECT_EQ(sp->generated_tokens[1], 9);
  EXPECT_EQ(sp->generated_tokens[2], 4);
}

TEST(SamplerNpu, PickTokenGraphPathAndVocabBoundary) {
  auto sampler = MakeSampler(1.0f, 0, 0.0f, 1.0f, 5);
  mslite_llm::SamplerNpu npu(true);
  mslite_llm::BackendOutput output;
  int32_t token = -1;

  output.next_token_id = 7;  // token id 0 is valid too; 7 probes the plain path
  EXPECT_TRUE(npu.PickToken(sampler, output, 10, &token));
  EXPECT_EQ(token, 7);

  output.next_token_id = 0;  // id 0 is a valid id, not "absent"
  EXPECT_TRUE(npu.PickToken(sampler, output, 10, &token));
  EXPECT_EQ(token, 0);

  output.next_token_id = 10;  // graph-sourced id outside the tokenizer vocab
  EXPECT_FALSE(npu.PickToken(sampler, output, 10, &token));
}

TEST(SamplerNpu, PickTokenHostFallback) {
  // Without an in-graph result (or with the backend path disabled) the host
  // sampler decides from the logits.
  auto sampler = MakeSampler(0.0f);  // greedy argmax
  mslite_llm::SamplerNpu npu(true);
  mslite_llm::BackendOutput output;
  int32_t token = -1;

  output.next_token_id = -1;
  output.logits = {0.1f, 0.2f, 0.9f};
  EXPECT_TRUE(npu.PickToken(sampler, output, 10, &token));
  EXPECT_EQ(token, 2);

  const float view[] = {0.5f, 0.8f, 0.1f};
  output.logits.clear();
  output.logits_view = view;
  output.logits_view_size = 3;
  EXPECT_TRUE(npu.PickToken(sampler, output, 10, &token));
  EXPECT_EQ(token, 1);

  mslite_llm::SamplerNpu disabled(false);  // graph result ignored when disabled
  output.next_token_id = 9;
  output.logits_view = nullptr;
  output.logits = {0.3f, 0.7f, 0.1f};
  EXPECT_TRUE(disabled.PickToken(sampler, output, 10, &token));
  EXPECT_EQ(token, 1);
}

TEST(SampleGraphInputs, WriteClampsRandomSlot) {
  FakeSamplePort port;
  mslite_llm::SampleGraphInputs inputs;
  std::vector<int32_t> no_history;
  std::vector<int32_t> no_bias;
  std::vector<float> no_values;
  auto sp = MakeStepParams(no_history, no_bias, no_values);
  sp.random = 0.99999f;
  ASSERT_TRUE(inputs.Write(sp, port, 100, 1024));
  // The slot-12 conversion is the last one performed by Write.
  ASSERT_FALSE(port.converted.empty());
  EXPECT_EQ(port.converted.back(), mslite_llm::kSampleRandomFp16Max);
  EXPECT_EQ(port.SlotF16(mslite_llm::kSampleSlotRandom), 0x3BFF);  // 1 - 2^-11 in fp16
  EXPECT_EQ(port.SlotF16(mslite_llm::kSampleSlotRandom), FloatToFp16Bits(mslite_llm::kSampleRandomFp16Max));
}

TEST(SampleGraphInputs, WriteClampsHistoryToGraphBuffer) {
  FakeSamplePort port;
  mslite_llm::SampleGraphInputs inputs;
  std::vector<int32_t> history(2000, 1);
  std::vector<int32_t> no_bias;
  std::vector<float> no_values;
  auto sp = MakeStepParams(history, no_bias, no_values);
  ASSERT_TRUE(inputs.Write(sp, port, 5000, 1024));
  EXPECT_EQ(port.SlotI32(mslite_llm::kSampleSlotValidLen), 1024);
  EXPECT_EQ(port.slots[mslite_llm::kSampleSlotGeneratedTokens].size(), 1024 * sizeof(int32_t));
}

TEST(SampleGraphInputs, WriteClampsBiasLenAndFiltersIds) {
  FakeSamplePort port;
  mslite_llm::SampleGraphInputs inputs;
  std::vector<int32_t> history;
  std::vector<int32_t> bias_tokens;
  std::vector<float> bias_values;
  for (int32_t i = 0; i < 100; ++i) {                            // beyond kSampleBiasMax: only 64 reach the graph
    bias_tokens.push_back(i == 10 ? -1 : (i == 20 ? 5000 : i));  // two out-of-vocab ids inside the first 64
    bias_values.push_back(0.5f);
  }
  auto sp = MakeStepParams(history, bias_tokens, bias_values);
  ASSERT_TRUE(inputs.Write(sp, port, 200, 1024));
  EXPECT_EQ(port.SlotI32(mslite_llm::kSampleSlotBiasLen), 62);  // 64 clamped, 2 dropped
  EXPECT_EQ(port.slots[mslite_llm::kSampleSlotBiasTokens].size(), 62 * sizeof(int32_t));
  EXPECT_EQ(port.slots[mslite_llm::kSampleSlotBiasValues].size(), 62 * sizeof(uint16_t));
}

TEST(SampleGraphInputs, BiasTableCacheSkipsUnchangedRewrite) {
  FakeSamplePort port;
  mslite_llm::SampleGraphInputs inputs;
  std::vector<int32_t> history;
  std::vector<int32_t> bias_tokens = {1, 2, 3};
  std::vector<float> bias_values = {0.25f, -0.5f, 0.75f};
  auto sp = MakeStepParams(history, bias_tokens, bias_values);
  ASSERT_TRUE(inputs.Write(sp, port, 100, 1024));
  EXPECT_EQ(port.counts[mslite_llm::kSampleSlotBiasTokens], 1);
  ASSERT_TRUE(inputs.Write(sp, port, 100, 1024));
  EXPECT_EQ(port.counts[mslite_llm::kSampleSlotBiasTokens], 1);
  EXPECT_EQ(port.counts[mslite_llm::kSampleSlotTemperature], 2);

  bias_values[1] = 0.5f;
  sp = MakeStepParams(history, bias_tokens, bias_values);
  ASSERT_TRUE(inputs.Write(sp, port, 100, 1024));
  EXPECT_EQ(port.counts[mslite_llm::kSampleSlotBiasTokens], 2);
}

TEST(SampleGraphInputs, DegradationWarningsFireOnce) {
  int bias_clip = 0;
  int bias_id = 0;
  int history_clip = 0;
  auto warn = [&](const char *message) {
    const std::string text(message);
    if (text.find("logit_bias has") != std::string::npos) {
      ++bias_clip;
    } else if (text.find("outside vocab") != std::string::npos) {
      ++bias_id;
    } else if (text.find("decode history reached") != std::string::npos) {
      ++history_clip;
    }
  };
  mslite_llm::SampleGraphInputs inputs;
  std::vector<int32_t> history(300, 1);
  std::vector<int32_t> bias_tokens(100, 2);
  bias_tokens[0] = 5000;
  std::vector<float> bias_values(100, 0.5f);
  auto sp = MakeStepParams(history, bias_tokens, bias_values, 1.5f /* penalty active */);
  FakeSamplePort port;
  ASSERT_TRUE(inputs.Write(sp, port, 200, 1024, warn));
  ASSERT_TRUE(inputs.Write(sp, port, 200, 1024, warn));
  EXPECT_EQ(bias_clip, 1);
  EXPECT_EQ(bias_id, 1);
  EXPECT_EQ(history_clip, 1);
}

}  // namespace
