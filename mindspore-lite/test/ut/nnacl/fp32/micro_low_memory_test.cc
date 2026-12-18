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
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <vector>
#include "nnacl_c/base/gather_base.h"
#include "nnacl_c/fp32/conv_common_fp32_low_memory.h"
#include "nnacl_c/fp32/instance_norm_fp32.h"

namespace mindspore::lite {
TEST(MicroLowMemoryTest, Conv1DWideInputKeepsLastTwoSamples) {
  constexpr int32_t width = 257;
  const int32_t input_shape[] = {1, 1, width, 1};
  const int32_t output_shape[] = {1, 1, width - 1, 1};
  std::vector<float> input(width, 0.0f);
  input[width - 2] = 3.0f;
  input[width - 1] = 5.0f;
  const float filter[] = {2, -1};
  Conv1DInferParameter32 param{};
  param.kernel_w_ = 2;
  param.stride_w_ = 1;
  param.dilation_w_ = 1;
  std::vector<float> output(width - 1, 99.0f);
  Conv1DFp32LowMemory32(input.data(), filter, nullptr, output.data(), input_shape, output_shape, param);
  std::vector<float> expected(width - 1, 0.0f);
  expected[width - 3] = -3.0f;
  expected[width - 2] = 1.0f;
  EXPECT_EQ(output, expected);
}

TEST(MicroLowMemoryTest, ConvReusesOneTileAcrossBatches) {
  ConvParameter param{};
  param.input_batch_ = param.output_batch_ = 2;
  param.input_w_ = param.output_w_ = 13;
  param.input_h_ = param.output_h_ = 1;
  param.input_channel_ = param.output_channel_ = 1;
  param.kernel_h_ = param.kernel_w_ = 1;
  param.stride_h_ = param.stride_w_ = 1;
  param.dilation_h_ = param.dilation_w_ = 1;
  const float weight[] = {2};
  const float bias[] = {-1};
  std::vector<float> input(26, 3.0f);
  std::fill(input.begin() + 13, input.end(), -2.0f);
  // Each batch ends in a single row after one full 12-row tile.
  std::array<float, 13> scratch{};
  scratch.back() = 77.0f;
  std::vector<float> output(27, 99.0f);
  ConvFp32LowMemory(input.data(), scratch.data(), weight, bias, output.data(), &param);
  EXPECT_EQ(scratch.back(), 77.0f);
  EXPECT_EQ(output.back(), 99.0f);
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_EQ(output[i], 2 * input[i] - 1);
  }
}

TEST(MicroLowMemoryTest, GatherPreservesOutputPadding) {
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int indices[] = {-1, 0, -1};
  const GatherInferParameter param{2, 2 * sizeof(float), 2, 3, 7 * sizeof(float)};
  std::vector<float> output(14, 99.0f);
  ASSERT_EQ(GatherLowMemory(input, output.data(), indices, &param), NNACL_OK);
  const std::vector<float> expected = {3, 4, 1, 2, 3, 4, 99, 7, 8, 5, 6, 7, 8, 99};
  EXPECT_EQ(output, expected);
}

TEST(MicroLowMemoryTest, GatherRejectsInvalidFirstIndex) {
  const float input[] = {1, 2};
  const GatherInferParameter param{1, sizeof(float), 2, 1, sizeof(float)};
  for (int index : {-3, 2}) {
    float output = 99.0f;
    EXPECT_NE(GatherLowMemory(input, &output, &index, &param), NNACL_OK);
    EXPECT_EQ(output, 99.0f);
  }
}

TEST(MicroLowMemoryTest, InstanceNormSeparatesBatchesAndConstantChannels) {
  const float input[] = {1, 4, 3, 4, 8, 6, 8, 4};
  const float gamma[] = {2, 4};
  const float beta[] = {1, -1};
  const std::vector<float> expected = {0, -1, 2, -1, 1, 1, 1, -3};
  std::vector<float> output(8, 99.0f);
  std::vector<float> wide_output(8, 99.0f);
  // Each nonconstant channel has variance 1. Epsilon 3 gives an exact denominator of 2.
  const InstanceNormInferParameter param{3.0f, 2, 2, 2};
  const InstanceNormInferParameter32 wide_param{3.0f, 2, 2, 2};
  ASSERT_EQ(InstanceNormLowMemory(input, output.data(), gamma, beta, param), NNACL_OK);
  ASSERT_EQ(InstanceNormLowMemory32(input, wide_output.data(), gamma, beta, wide_param), NNACL_OK);
  EXPECT_EQ(output, expected);
  EXPECT_EQ(wide_output, expected);
}
}  // namespace mindspore::lite
