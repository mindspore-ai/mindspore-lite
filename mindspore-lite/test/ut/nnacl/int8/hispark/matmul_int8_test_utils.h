/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_TEST_UT_NNACL_INT8_HISPARK_MATMUL_INT8_TEST_UTILS_H_
#define MINDSPORE_LITE_TEST_UT_NNACL_INT8_HISPARK_MATMUL_INT8_TEST_UTILS_H_

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include "nnacl_c/int8/conv1x1_int8.h"

namespace mindspore {
namespace hispark {
// Conv1x1Int8 calls MatmulInt8Opt inside the library. The ARM assembly symbol is hidden on ELF targets.
template <int Rows, int Cols, int Depth>
void CheckInt8MatmulTile(int8_t input, int8_t weight, int32_t output_zp, int8_t expected) {
  constexpr int kTile = 4;
  constexpr int kPackedDepth = 16;
  static_assert(Rows > 0 && Rows <= kTile && Cols > 0 && Cols <= kTile && Depth > 0 && Depth <= kPackedDepth,
                "Expected a single packed matmul tile.");
  // Both operands use four lanes of 16 bytes. Zero-pad the scalar case, including its unused lanes.
  std::array<int8_t, kTile * kPackedDepth> a{};
  std::array<int8_t, kTile * kPackedDepth> b{};
  std::array<int32_t, kTile> sums{};
  for (int r = 0; r < Rows; ++r) {
    std::fill_n(a.data() + r * kPackedDepth, Depth, input);
    sums[r] = input * Depth;
  }
  for (int c = 0; c < Cols; ++c) {
    std::fill_n(b.data() + c * kPackedDepth, Depth, weight);
  }

  QuantArg output_quant = {1.0f, output_zp};
  int32_t minimum = INT8_MIN;
  int32_t maximum = INT8_MAX;
  ConvParameter param{};
  param.output_channel_ = Cols;
  param.conv_quant_arg_.filter_arg_num_ = 1;
  param.conv_quant_arg_.output_quant_args_ = &output_quant;
  param.conv_quant_arg_.out_act_min_ = &minimum;
  param.conv_quant_arg_.out_act_max_ = &maximum;

  std::array<int32_t, kTile> bias{};
  std::array<int32_t, kTile> filter_zp{};
  // Per-layer requantization multiplies the corrected dot product by 2 (left shift 2, Q31 multiplier 0.5).
  std::array<int32_t, kTile> left = {2};
  std::array<int32_t, kTile> right{};
  std::array<int32_t, kTile> multiplier = {1 << 30};
  std::array<int8_t, Rows * Cols> dst{};
  Conv1x1Int8(a.data(), b.data(), dst.data(), sums.data(), bias.data(), Rows, Cols, kPackedDepth, left.data(),
              right.data(), multiplier.data(), &param, filter_zp.data());
  for (size_t i = 0; i < dst.size(); ++i) {
    EXPECT_EQ(dst[i], expected) << "output index " << i;
  }
}
}  // namespace hispark
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TEST_UT_NNACL_INT8_HISPARK_MATMUL_INT8_TEST_UTILS_H_
