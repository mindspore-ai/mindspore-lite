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
#include <cstdint>
#include <vector>
#include "nnacl_c/int8/lstm_int8_low_memory.h"

namespace mindspore::hispark {
namespace {
constexpr int kInput = 7;
constexpr int kHidden = 65;
constexpr int kGates = 4 * kHidden;
constexpr int kSteps = 3;

std::vector<int8_t> Int8Data(size_t count, int seed) {
  std::vector<int8_t> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = static_cast<int8_t>(static_cast<int>((i * seed) % 31) - 15);
  }
  return values;
}

struct LstmState {
  std::vector<int8_t> hidden = Int8Data(kHidden, 5);
  std::vector<float> cell = std::vector<float>(kHidden, 0.25f);
};

void RunLstm(const int8_t *input, int steps, int8_t *output, LstmState *state) {
  const LstmInferParameter param = {kInput, kHidden, steps, -3, 1, 0.0005f, 2, -4, 0.0001f, 0.01f, 2, 0.02f, -5};
  const auto wi = Int8Data(kGates * kInput, 7);
  const auto wh = Int8Data(kGates * kHidden, 11);
  const std::vector<float> input_bias(kGates, 0.125f);
  const std::vector<float> state_bias(kGates, -0.0625f);

  // Allocate exactly one step of workspace. The 260 gate values exceed a fixed 256-element buffer.
  std::vector<int32_t> input_acc(kGates);
  std::vector<int32_t> hidden_acc(kGates);
  std::vector<float> preactivation(kGates);
  std::vector<float> gates(kGates);
  std::vector<float> tanh_cell(kHidden);
  // The C API transports all five scratch addresses through float **, including the two int32 buffers.
  void *input_workspace = input_acc.data();
  void *hidden_workspace = hidden_acc.data();
  float *buffer[] = {static_cast<float *>(input_workspace), static_cast<float *>(hidden_workspace),
                     preactivation.data(), gates.data(), tanh_cell.data()};
  LstmLowMemorySingleBatchInt8(input, output, buffer, wi.data(), wh.data(), input_bias.data(), state_bias.data(),
                               state->hidden.data(), state->cell.data(), &param);
}

TEST(HiSparkLstmInt8LowMemoryTest, ReuseGatesAcrossSteps) {
  const auto input = Int8Data(kSteps * kInput, 13);
  LstmState full;
  LstmState single;
  std::vector<int8_t> output(kSteps * kHidden);
  std::vector<int8_t> expected(kSteps * kHidden);
  RunLstm(input.data(), kSteps, output.data(), &full);
  for (int t = 0; t < kSteps; ++t) {
    RunLstm(input.data() + t * kInput, 1, expected.data() + t * kHidden, &single);
  }
  ASSERT_FALSE(std::equal(expected.begin(), expected.begin() + kHidden, expected.begin() + kHidden));
  EXPECT_EQ(output, expected);
  EXPECT_EQ(full.hidden, single.hidden);
  EXPECT_EQ(full.cell, single.cell);
}
}  // namespace
}  // namespace mindspore::hispark
