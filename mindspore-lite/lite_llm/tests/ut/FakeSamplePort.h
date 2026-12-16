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
#ifndef MSLLM_TESTS_UT_FAKE_SAMPLE_PORT_H_
#define MSLLM_TESTS_UT_FAKE_SAMPLE_PORT_H_

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "include/securec.h"
#include "sampler/sampler_ingraph.h"

namespace mslite_llm {
namespace test {
// Round-to-nearest-even float→fp16 for the normal range (the values asserted
// here never reach subnormals or overflow; zero is special-cased).
inline uint16_t FloatToFp16Bits(float value) {
  uint32_t bits = 0;
  EXPECT_EQ(memcpy_s(&bits, sizeof(bits), &value, sizeof(value)), EOK);
  constexpr int kFractionShift = 13;
  constexpr int kHalfMantissaBits = 10;
  constexpr int kSignificandBits = kHalfMantissaBits + 1;
  constexpr int kMaxBiasedExponent = 31;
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
  mantissa >>= kFractionShift;
  if (round > 0x1000u || (round == 0x1000u && (mantissa & 1u) != 0u)) {
    ++mantissa;
  }
  int32_t half_exp = static_cast<int32_t>(biased_exp) - 127 + 15;
  if ((mantissa >> kSignificandBits) != 0u) {  // rounding carried into the exponent
    mantissa >>= 1;
    ++half_exp;
  }
  if (half_exp >= kMaxBiasedExponent) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (half_exp <= 0) {
    if (half_exp < -kHalfMantissaBits) {
      return sign;
    }
    return static_cast<uint16_t>(sign | (mantissa >> (1 - half_exp)));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(half_exp) << kHalfMantissaBits) | (mantissa & 0x03ffu));
}

class FakeSamplePort : public SampleTensorPort {
 public:
  uint16_t Fp16Bits(float value) const override {
    converted.push_back(value);
    return FloatToFp16Bits(value);
  }
  bool WriteSlot(SampleSlot slot, const void *data, size_t bytes) override {
    const size_t index = static_cast<size_t>(slot);
    if (index >= kSampleSlotCount) {
      return false;
    }
    const auto *first = static_cast<const uint8_t *>(data);
    slots[index].assign(first, first + bytes);
    ++counts[index];
    return true;
  }
  int32_t SlotI32(SampleSlot slot) const {
    int32_t value = 0;
    const auto &slot_bytes = slots[static_cast<size_t>(slot)];
    EXPECT_EQ(memcpy_s(&value, sizeof(value), slot_bytes.data(), slot_bytes.size()), EOK);
    EXPECT_EQ(slot_bytes.size(), sizeof(value));
    return value;
  }
  uint16_t SlotF16(SampleSlot slot) const {
    uint16_t bits = 0;
    const auto &slot_bytes = slots[static_cast<size_t>(slot)];
    EXPECT_EQ(memcpy_s(&bits, sizeof(bits), slot_bytes.data(), slot_bytes.size()), EOK);
    EXPECT_EQ(slot_bytes.size(), sizeof(bits));
    return bits;
  }

  mutable std::vector<float> converted;
  std::vector<std::vector<uint8_t>> slots{kSampleSlotCount};
  std::vector<size_t> counts = std::vector<size_t>(kSampleSlotCount, 0);
};

}  // namespace test
}  // namespace mslite_llm

#endif  // MSLLM_TESTS_UT_FAKE_SAMPLE_PORT_H_
