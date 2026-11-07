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
// Golden tests for the multimodal MRoPE helpers (mrope.h):
// - slot→section mapping of the interleaved layout (transformers
//   apply_interleaved_mrope: [T,H,W] repeating over 3*section[h|w] slots,
//   tail slots stay T)
// - single-image position table (HF get_rope_index semantics)
// - row composition as a gather from the canonical text-only tables.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "backend/nnrt/models/mrope.h"
#include "include/securec.h"

namespace {

// Host-side fp16 <-> fp32 bit conversions (the nnrt dequant helpers are
// compiled into the cross-compiled backend only).
constexpr unsigned kFp16MantissaBits = 10;
constexpr unsigned kFp32MantissaBits = 23;
constexpr unsigned kMantissaShift = kFp32MantissaBits - kFp16MantissaBits;
constexpr int32_t kFp32ExponentBias = 127;
constexpr int32_t kFp16ExponentBias = 15;
constexpr int32_t kFp16InfinityExponent = 31;

uint16_t Fp32ToFp16Bits(float value) {
  uint32_t bits;
  if (memcpy_s(&bits, sizeof(bits), &value, sizeof(value)) != EOK) {
    return 0;
  }
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exponent = static_cast<int32_t>((bits >> kFp32MantissaBits) & 0xFFu) - kFp32ExponentBias + kFp16ExponentBias;
  uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent <= 0) {
    return static_cast<uint16_t>(sign);  // flush to zero (values here are normal)
  }
  if (exponent >= kFp16InfinityExponent) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // inf
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << kFp16MantissaBits) |
                               (mantissa >> kMantissaShift));
}

float Fp16BitsToFp32(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = static_cast<uint32_t>((bits >> kFp16MantissaBits) & 0x1Fu);
  const uint32_t mantissa = bits & 0x3FFu;
  uint32_t out;
  if (exponent == 0) {
    out = sign;  // zero / subnormal (not used here)
  } else {
    out =
      sign | ((exponent + kFp32ExponentBias - kFp16ExponentBias) << kFp32MantissaBits) | (mantissa << kMantissaShift);
  }
  float value;
  if (memcpy_s(&value, sizeof(value), &out, sizeof(out)) != EOK) {
    return 0.0f;
  }
  return value;
}

using mslite::backend::nnrt::BuildMropePositions;
using mslite::backend::nnrt::ComposeMropeRows;
using mslite::backend::nnrt::MropePos;
using mslite::backend::nnrt::MropeSlotSection;
using mslite_llm::EmbedImageSpan;

TEST(MropeSlotSection, MapsSlotsBySectionLayout) {
  // Qwen3-VL default [24,20,20]: interleaved region [0,60) maps s%3 → T/H/W;
  // tail slots 60-63 stay T.
  const int32_t qwen3vl[3] = {24, 20, 20};
  for (int s = 0; s < 60; ++s) {
    EXPECT_EQ(MropeSlotSection(s, qwen3vl), s % 3) << "slot " << s;
  }
  for (int s = 60; s < 64; ++s) {
    EXPECT_EQ(MropeSlotSection(s, qwen3vl), 0) << "slot " << s;
  }
  // Equal small sections [4,4,4]: H at slice(1,12,3) = 1,4,7,10; W at
  // 2,5,8,11; slots from 12 are tail.
  const int32_t small[3] = {4, 4, 4};
  EXPECT_EQ(MropeSlotSection(1, small), 1);
  EXPECT_EQ(MropeSlotSection(2, small), 2);
  EXPECT_EQ(MropeSlotSection(10, small), 1);
  EXPECT_EQ(MropeSlotSection(11, small), 2);
  EXPECT_EQ(MropeSlotSection(12, small), 0);
  // Unequal sections [2,1,1] → H only slot 1, W only slot 2; slots 4/5 have
  // the right s%3 but sit past 3*section → T.
  const int32_t unequal[3] = {2, 1, 1};
  EXPECT_EQ(MropeSlotSection(1, unequal), 1);
  EXPECT_EQ(MropeSlotSection(2, unequal), 2);
  EXPECT_EQ(MropeSlotSection(4, unequal), 0);
  EXPECT_EQ(MropeSlotSection(5, unequal), 0);
}

TEST(BuildMropePositions, TextTokensAdvanceTogether) {
  const std::vector<EmbedImageSpan> no_images;
  auto positions = BuildMropePositions(5, no_images, 2, 2);
  ASSERT_EQ(positions.size(), 5u);
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(positions[i].t, static_cast<int32_t>(i));
    EXPECT_EQ(positions[i].h, positions[i].t);
    EXPECT_EQ(positions[i].w, positions[i].t);
  }
}

TEST(BuildMropePositions, SingleImageGrid2) {
  // 3 text tokens, 4 image tokens (grid 2), 2 trailing text tokens.
  // HF get_rope_index: text 0..2; image (r,c): t=3, h=3+r, w=3+c;
  // after the image the base advances by the grid side (→ 5).
  const std::vector<EmbedImageSpan> images = {{3, 4}};
  auto positions = BuildMropePositions(9, images, 2, 2);
  ASSERT_EQ(positions.size(), 9u);
  const MropePos expected[] = {
    {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {3, 3, 4},  // image row 0
    {3, 4, 3}, {3, 4, 4},                                   // image row 1
    {5, 5, 5}, {6, 6, 6},                                   // trailing text resumes at base+grid
  };
  for (size_t i = 0; i < 9; ++i) {
    EXPECT_EQ(positions[i].t, expected[i].t) << i;
    EXPECT_EQ(positions[i].h, expected[i].h) << i;
    EXPECT_EQ(positions[i].w, expected[i].w) << i;
  }
}

TEST(BuildMropePositions, TwoImagesAccumulateBases) {
  // HF get_rope_index with two images: each image's grid axes restart from
  // its own base, but the base accumulates across the whole sequence (text
  // between images advances it). grid 2 → 4 tokens per image, post-image
  // base advances by max(grid_h, grid_w) = 2.
  const std::vector<EmbedImageSpan> images = {{1, 4}, {6, 4}};
  auto positions = BuildMropePositions(11, images, 2, 2);
  ASSERT_EQ(positions.size(), 11u);
  const MropePos expected[] = {
    {0, 0, 0}, {1, 1, 1}, {1, 1, 2}, {1, 2, 1}, {1, 2, 2},  // image 1 at base 1
    {3, 3, 3},                                              // text resumes at 1+2=3
    {4, 4, 4}, {4, 4, 5}, {4, 5, 4}, {4, 5, 5},             // image 2 at base 4
    {6, 6, 6},                                              // trailing text at 4+2=6
  };
  for (size_t i = 0; i < 11; ++i) {
    EXPECT_EQ(positions[i].t, expected[i].t) << i;
    EXPECT_EQ(positions[i].h, expected[i].h) << i;
    EXPECT_EQ(positions[i].w, expected[i].w) << i;
  }
}

TEST(BuildMropePositions, RectangularGridGolden) {
  // HF get_rope_index golden (transformers 4.57.6, grid_thw [[1,4,8]]): 3 text
  // tokens, 8 image tokens on a merged 2×4 grid, 3 trailing text tokens.
  // Columns advance within a row (i%grid_w); the post-image base advances by
  // max(grid_h, grid_w) = 4 (→ 3+4 = 7).
  const std::vector<EmbedImageSpan> images = {{3, 8}};
  auto positions = BuildMropePositions(14, images, 2, 4);
  ASSERT_EQ(positions.size(), 14u);
  const MropePos expected[] = {
    {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {3, 3, 4}, {3, 3, 5}, {3, 3, 6},  // image row 0
    {3, 4, 3}, {3, 4, 4}, {3, 4, 5}, {3, 4, 6},                                   // image row 1
    {7, 7, 7}, {8, 8, 8}, {9, 9, 9},                                              // trailing text at 3+max(2,4)
  };
  for (size_t i = 0; i < 14; ++i) {
    EXPECT_EQ(positions[i].t, expected[i].t) << i;
    EXPECT_EQ(positions[i].h, expected[i].h) << i;
    EXPECT_EQ(positions[i].w, expected[i].w) << i;
  }
}

TEST(ComposeMropeRows, GathersSectionPositionsFromCanonicalTable) {
  // Synthetic canonical table: row p, slot s holds the fp16 bits of
  // (p * 64 + s) % 2048 — every value is exactly representable in fp16.
  const int width = 128;
  std::vector<uint16_t> cos_table(1024 * width);
  std::vector<uint16_t> sin_table(1024 * width);
  const auto cos_at = [](int p, int s) { return static_cast<float>((p * 64 + s) % 2048); };
  const auto sin_at = [](int p, int s) { return static_cast<float>((p * 64 + s + 1024) % 2048); };
  for (int p = 0; p < 1024; ++p) {
    for (int s = 0; s < width; ++s) {
      cos_table[static_cast<size_t>(p) * width + s] = Fp32ToFp16Bits(cos_at(p, s));
      sin_table[static_cast<size_t>(p) * width + s] = Fp32ToFp16Bits(sin_at(p, s));
    }
  }
  const int32_t section[3] = {24, 20, 20};
  const MropePos pos{7, 11, 13};
  uint16_t cos_row[128];
  uint16_t sin_row[128];
  ComposeMropeRows(pos, cos_table.data(), sin_table.data(), width, section, cos_row, sin_row);

  const int half = width / 2;
  for (int s = 0; s < half; ++s) {
    const int sec = MropeSlotSection(s, section);
    const int32_t p = sec == 0 ? pos.t : (sec == 1 ? pos.h : pos.w);
    EXPECT_EQ(cos_row[s], Fp32ToFp16Bits(cos_at(p, s))) << "slot " << s;
    EXPECT_EQ(sin_row[s], Fp32ToFp16Bits(sin_at(p, s))) << "slot " << s;
    // Second half repeats the first (cat(freqs, freqs)).
    EXPECT_EQ(cos_row[half + s], cos_row[s]);
    EXPECT_EQ(sin_row[half + s], sin_row[s]);
  }
}

}  // namespace
