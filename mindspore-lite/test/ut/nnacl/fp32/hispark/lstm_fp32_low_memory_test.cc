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
#include <cmath>
#include <cstring>
#include <vector>
#include "nnacl_c/fp32/lstm_fp32_low_memory.h"
#include "nnacl_c/lstm_parameter.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/errorcode.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkLstmLowMemoryFp32Test : public ::testing::Test {
 public:
  HiSparkLstmLowMemoryFp32Test() {}

 protected:
  static void SetupLstmParam(LstmParameter *param, int input_size, int hidden, int seq_len, int batch,
                             int output_step) {
    *param = {};
    param->input_size_ = input_size;
    param->hidden_size_ = hidden;
    param->seq_len_ = seq_len;
    param->batch_ = batch;
    param->output_step_ = output_step;
  }
};

TEST_F(HiSparkLstmLowMemoryFp32Test, SingleBatchTwoHiddenSeqTwo) {
  // hidden = 2, weights zeroed so gates come from input_bias (IOFC layout:
  // i {0,0}, o {0,0}, f {4,4}, g {1,1}); cell/hidden start at 0.
  constexpr int hidden = 2;
  constexpr int seq = 2;
  constexpr int input_size = 1;
  LstmParameter param;
  SetupLstmParam(&param, input_size, hidden, seq, 1, 0);

  std::vector<float> weight_i(4 * hidden * input_size, 0.0f);
  std::vector<float> weight_h(4 * hidden * hidden, 0.0f);
  std::vector<float> input_bias = {0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 4.0f, 1.0f, 1.0f};
  std::vector<float> state_bias(4 * hidden, 0.0f);
  std::vector<float> input = {1.0f, 1.0f};
  std::vector<float> output(seq * hidden, 0.0f);
  std::vector<float> hidden_state(hidden, 0.0f);
  std::vector<float> cell_state(hidden, 0.0f);
  float *buffer[9] = {nullptr};
  std::vector<float> buf0(seq * 4 * hidden, 0.0f);
  std::vector<float> buf1(4 * hidden, 0.0f);
  std::vector<float> buf2(2 * hidden, 0.0f);
  buffer[0] = buf0.data();
  buffer[1] = buf1.data();
  buffer[2] = buf2.data();

  LstmLowMemorySingleBatch(output.data(), input.data(), weight_i.data(), weight_h.data(), input_bias.data(),
                           state_bias.data(), hidden_state.data(), cell_state.data(), buffer, &param);

  // Reference: sigmoid(0)=0.5, sigmoid(4)~0.9820, tanh(1)~0.7616.
  const double sig0 = 1.0 / (1.0 + std::exp(-0.0));
  const double sig4 = 1.0 / (1.0 + std::exp(-4.0));
  const double tanh1 = std::tanh(1.0);
  double c = 0.0;
  double h = 0.0;
  for (int t = 0; t < seq; ++t) {
    c = sig4 * c + sig0 * tanh1;
    h = sig0 * std::tanh(c);
    for (int hh = 0; hh < hidden; ++hh) {
      ASSERT_NEAR(output[t * hidden + hh], h, 1e-4) << "seq " << t;
    }
  }
  ASSERT_NEAR(hidden_state[0], h, 1e-4);
  ASSERT_NEAR(hidden_state[1], h, 1e-4);
  ASSERT_NEAR(cell_state[0], c, 1e-4);
  ASSERT_NEAR(cell_state[1], c, 1e-4);
}

TEST_F(HiSparkLstmLowMemoryFp32Test, SingleBatchSeqOneInputSizeTwo) {
  constexpr int hidden = 1;
  constexpr int seq = 1;
  constexpr int input_size = 2;
  LstmParameter param;
  SetupLstmParam(&param, input_size, hidden, seq, 1, 0);

  std::vector<float> weight_i(4 * hidden * input_size, 0.0f);
  std::vector<float> weight_h(4 * hidden * hidden, 0.0f);
  std::vector<float> input_bias = {0.0f, 0.0f, 4.0f, 1.0f};
  std::vector<float> state_bias(4, 0.0f);
  std::vector<float> input = {3.0f, -1.0f};
  std::vector<float> output(hidden, 0.0f);
  std::vector<float> hidden_state(hidden, 0.0f);
  std::vector<float> cell_state(hidden, 0.0f);
  float *buffer[9] = {nullptr};
  std::vector<float> buf0(seq * input_size * 4 * hidden, 0.0f);
  std::vector<float> buf1(4 * hidden, 0.0f);
  std::vector<float> buf2(2 * hidden, 0.0f);
  buffer[0] = buf0.data();
  buffer[1] = buf1.data();
  buffer[2] = buf2.data();

  LstmLowMemorySingleBatch(output.data(), input.data(), weight_i.data(), weight_h.data(), input_bias.data(),
                           state_bias.data(), hidden_state.data(), cell_state.data(), buffer, &param);

  const double sig0 = 1.0 / (1.0 + std::exp(-0.0));
  const double sig4 = 1.0 / (1.0 + std::exp(-4.0));
  const double tanh1 = std::tanh(1.0);
  double c = sig4 * 0.0 + sig0 * tanh1;
  double h = sig0 * std::tanh(c);
  ASSERT_NEAR(output[0], h, 1e-4);
  ASSERT_NEAR(hidden_state[0], h, 1e-4);
  ASSERT_NEAR(cell_state[0], c, 1e-4);
}

TEST_F(HiSparkLstmLowMemoryFp32Test, BatchOfTwoVariedInputs) {
  // batch = 2, hidden = 1, seq = 2; W_i = {1,0,0,0} so gate i = input value.
  // inputs (seq x batch) = {1, -1} at both timesteps; f=4, g=1 from bias.
  constexpr int hidden = 1;
  constexpr int seq = 2;
  constexpr int batch = 2;
  constexpr int input_size = 1;
  LstmParameter param;
  SetupLstmParam(&param, input_size, hidden, seq, batch, batch * hidden);

  std::vector<float> weight_i = {1.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> weight_h(4 * hidden * hidden, 0.0f);
  std::vector<float> input_bias = {0.0f, 0.0f, 4.0f, 1.0f};
  std::vector<float> state_bias(4, 0.0f);
  std::vector<float> input = {1.0f, -1.0f, 1.0f, -1.0f};
  std::vector<float> output(seq * batch * hidden, 0.0f);
  std::vector<float> hidden_state(batch * hidden, 0.0f);
  std::vector<float> cell_state(batch * hidden, 0.0f);
  float *buffer[9] = {nullptr};
  std::vector<float> buf0(seq * batch * 4 * hidden, 0.0f);
  std::vector<float> buf1(batch * 4 * hidden, 0.0f);
  std::vector<float> buf2(2 * hidden, 0.0f);
  buffer[0] = buf0.data();
  buffer[1] = buf1.data();
  buffer[2] = buf2.data();

  LstmLowMemory(output.data(), input.data(), weight_i.data(), weight_h.data(), input_bias.data(), state_bias.data(),
                hidden_state.data(), cell_state.data(), buffer, &param);

  const double sig4 = 1.0 / (1.0 + std::exp(-4.0));
  const double tanh1 = std::tanh(1.0);
  const double sig0 = 1.0 / (1.0 + std::exp(-0.0));
  // b0: i = sigmoid(1); b1: i = sigmoid(-1).
  double c0 = 0.0, c1 = 0.0;
  double h0 = 0.0, h1 = 0.0;
  for (int t = 0; t < seq; ++t) {
    c0 = sig4 * c0 + (1.0 / (1.0 + std::exp(-1.0))) * tanh1;
    c1 = sig4 * c1 + (1.0 / (1.0 + std::exp(1.0))) * tanh1;
    h0 = sig0 * std::tanh(c0);
    h1 = sig0 * std::tanh(c1);
    ASSERT_NEAR(output[t * batch + 0], h0, 1e-4) << "t " << t << " batch 0";
    ASSERT_NEAR(output[t * batch + 1], h1, 1e-4) << "t " << t << " batch 1";
  }
  ASSERT_NEAR(hidden_state[0], h0, 1e-4);
  ASSERT_NEAR(hidden_state[1], h1, 1e-4);
  ASSERT_NEAR(cell_state[0], c0, 1e-4);
  ASSERT_NEAR(cell_state[1], c1, 1e-4);
}

TEST_F(HiSparkLstmLowMemoryFp32Test, BatchOfOneEqualsSingleBatchMath) {
  // batch = 1 must reproduce the single-batch semantics (same gate math).
  constexpr int hidden = 1;
  constexpr int seq = 3;
  constexpr int batch = 1;
  constexpr int input_size = 1;
  LstmParameter param;
  SetupLstmParam(&param, input_size, hidden, seq, batch, batch * hidden);

  std::vector<float> weight_i(4, 0.0f);
  std::vector<float> weight_h(4, 0.0f);
  std::vector<float> input_bias = {0.0f, 0.0f, 4.0f, 1.0f};
  std::vector<float> state_bias(4, 0.0f);
  std::vector<float> input = {0.5f, 0.5f, 0.5f};
  std::vector<float> output(seq, 0.0f);
  std::vector<float> hidden_state(batch, 0.0f);
  std::vector<float> cell_state(batch, 0.0f);
  float *buffer[9] = {nullptr};
  std::vector<float> buf0(seq * 4, 0.0f);
  std::vector<float> buf1(4, 0.0f);
  std::vector<float> buf2(2, 0.0f);
  buffer[0] = buf0.data();
  buffer[1] = buf1.data();
  buffer[2] = buf2.data();

  LstmLowMemory(output.data(), input.data(), weight_i.data(), weight_h.data(), input_bias.data(), state_bias.data(),
                hidden_state.data(), cell_state.data(), buffer, &param);

  const double sig0 = 1.0 / (1.0 + std::exp(0.0));
  const double sig4 = 1.0 / (1.0 + std::exp(-4.0));
  const double tanh1 = std::tanh(1.0);
  double c = 0.0;
  double h = 0.0;
  for (int t = 0; t < seq; ++t) {
    c = sig4 * c + sig0 * tanh1;
    h = sig0 * std::tanh(c);
    ASSERT_NEAR(output[t], h, 1e-4);
  }
  ASSERT_NEAR(hidden_state[0], h, 1e-4);
  ASSERT_NEAR(cell_state[0], c, 1e-4);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
