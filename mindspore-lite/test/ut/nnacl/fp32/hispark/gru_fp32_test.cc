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
#include <algorithm>
#include <vector>
#include "nnacl_c/fp32/gru_fp32.h"
#include "nnacl_c/fp32/lstm_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkGruFp32Test : public ::testing::Test {
 public:
  HiSparkGruFp32Test() {}
};

namespace {

float Sig(float x) { return 1.0f / (1.0f + expf(-x)); }
float Tnh(float x) { return tanhf(x); }

GruParameter MakeGruParam(int input_size, int hidden_size, int seq_len, int batch, bool bidirectional, bool reverse,
                          int output_step, int linear) {
  GruParameter p{};
  p.op_parameter_.thread_num_ = 1;
  p.input_size_ = input_size;
  p.hidden_size_ = hidden_size;
  p.seq_len_ = seq_len;
  p.batch_ = batch;
  p.output_step_ = output_step;
  p.bidirectional_ = bidirectional;
  p.reverse_ = reverse;
  p.input_row_align_ = batch;
  p.input_col_align_ = UP_ROUND(hidden_size, C16NUM);
  p.state_row_align_ = batch;
  p.state_col_align_ = batch == 1 ? hidden_size : p.input_col_align_;
  p.has_bias_ = true;
  p.has_initial_h_ = false;
  p.has_seq_lens_ = false;
  p.linear_before_reset_ = linear;
  return p;
}

struct GruWeights {
  const std::vector<float> &input;
  const std::vector<float> &state;
  const std::vector<float> &input_bias;
  const std::vector<float> &state_bias;
};

struct GruDirection {
  const float *input;
  const float *state;
  const float *input_bias;
  const float *state_bias;
};

// Evaluate one batch row using the original, unpacked matrices.
void RefGruStep(const GruParameter &p, const GruDirection &weights, const float *x, float *state, bool lowmem) {
  const int h = p.hidden_size_;
  const int in = p.input_size_;
  const bool linear = lowmem && p.linear_before_reset_ != 0;
  std::vector<float> gates(3 * h);
  for (int gate = 0; gate < 3; ++gate) {
    for (int j = 0; j < h; ++j) {
      const int index = gate * h + j;
      gates[index] = weights.input_bias[index];
      for (int k = 0; k < in; ++k) {
        const int offset = lowmem ? j * in + k : k * h + j;
        gates[index] += x[k] * weights.input[gate * h * in + offset];
      }
    }
  }
  for (int j = 0; j < 2 * h; ++j) {
    gates[j] += weights.state_bias[j];
    for (int k = 0; k < h; ++k) {
      gates[j] += state[k] * weights.state[j * h + k];
    }
    gates[j] = Sig(gates[j]);
  }
  for (int j = 0; j < h; ++j) {
    const int index = 2 * h + j;
    float candidate = weights.state_bias[index];
    for (int k = 0; k < h; ++k) {
      const float value = linear ? state[k] : state[k] * gates[h + k];
      candidate += value * weights.state[index * h + k];
    }
    gates[index] = Tnh(gates[index] + (linear ? gates[h + j] * candidate : candidate));
  }
  for (int j = 0; j < h; ++j) {
    state[j] = (1.0f - gates[j]) * gates[2 * h + j] + gates[j] * state[j];
  }
}

void RefGru(std::vector<float> &output, const std::vector<float> &input, const GruWeights &weights,
            std::vector<float> &hidden, const GruParameter &p, bool lowmem) {
  const int h = p.hidden_size_;
  const int dirs = p.bidirectional_ ? 2 : 1;
  const int bh = p.batch_ * h;
  for (int d = 0; d < dirs; ++d) {
    const bool backward = d == 1 || (lowmem && p.reverse_);
    const int bias_offset = d * (lowmem ? 6 : 3) * h;
    const GruDirection direction{weights.input.data() + d * 3 * p.input_size_ * h, weights.state.data() + d * 3 * h * h,
                                 weights.input_bias.data() + bias_offset, weights.state_bias.data() + bias_offset};
    float *state = hidden.data() + d * bh;
    for (int step = 0; step < p.seq_len_; ++step) {
      const int t = backward ? p.seq_len_ - 1 - step : step;
      for (int b = 0; b < p.batch_; ++b) {
        const float *x = input.data() + (t * p.batch_ + b) * p.input_size_;
        RefGruStep(p, direction, x, state + b * h, lowmem);
      }
      std::copy_n(state, bh, output.data() + (t * dirs + d) * bh);
    }
  }
}

struct GruOutput {
  float *output;
  float *hidden;
  float **workspace;
};

void RunPackedGru(const GruParameter &p, const std::vector<float> &input, const GruWeights &weights,
                  const GruOutput &out, int length) {
  const int h = p.hidden_size_;
  const int in = p.input_size_;
  const int gates = p.bidirectional_ ? 6 : 3;
  std::vector<float> transposed(weights.input.size());
  std::vector<float> input_weights(gates * p.input_col_align_ * in);
  std::vector<float> input_bias(gates * p.input_col_align_);
  std::vector<float> state_weights(gates * p.state_col_align_ * h);
  std::vector<float> state_bias(gates * p.state_col_align_);
  for (int g = 0; g < gates; ++g) {
    for (int j = 0; j < h; ++j) {
      for (int k = 0; k < in; ++k) {
        transposed[(g * h + j) * in + k] = weights.input[(g * in + k) * h + j];
      }
    }
    std::copy_n(weights.input_bias.data() + g * h, h, input_bias.data() + g * p.input_col_align_);
    std::copy_n(weights.state_bias.data() + g * h, h, state_bias.data() + g * p.state_col_align_);
  }
  PackLstmWeight(input_weights.data(), transposed.data(), gates, in, h, p.input_col_align_, nullptr);
  if (p.batch_ == 1) {
    state_weights = weights.state;
  } else {
    PackLstmWeight(state_weights.data(), weights.state.data(), gates, h, h, p.state_col_align_, nullptr);
  }
  Gru(out.output, input.data(), input_weights.data(), state_weights.data(), input_bias.data(), state_bias.data(),
      out.hidden, out.workspace, length, &p);
}

void CheckGru(const GruParameter &p, const std::vector<float> &input, const std::vector<float> &Wg,
              const std::vector<float> &Wr, const std::vector<float> &InB, const std::vector<float> &StB, bool lowmem) {
  int bh = p.batch_ * p.hidden_size_;
  int dirs = p.bidirectional_ ? 2 : 1;
  int out_size = p.seq_len_ * dirs * bh;
  std::vector<float> hidden_state(dirs * bh, 0.0f);
  std::vector<float> output(out_size, 0.0f);
  std::vector<float> buf_storage[4];
  float *buffer[4];
  for (int i = 0; i < 4; ++i) {
    buf_storage[i].assign(8192, 0.0f);
    buffer[i] = buf_storage[i].data();
  }
  if (lowmem) {
    GruLowMemory(output.data(), input.data(), Wg.data(), Wr.data(), InB.data(), StB.data(), hidden_state.data(), buffer,
                 p.seq_len_, &p);
  } else {
    RunPackedGru(p, input, {Wg, Wr, InB, StB}, {output.data(), hidden_state.data(), buffer}, p.seq_len_);
  }

  std::vector<float> out_ref(out_size, 0.0f);
  std::vector<float> hidden_ref(dirs * bh, 0.0f);
  RefGru(out_ref, input, {Wg, Wr, InB, StB}, hidden_ref, p, lowmem);
  for (int i = 0; i < out_size; ++i) {
    ASSERT_NEAR(output[i], out_ref[i], 1e-4f) << "output idx " << i;
  }
  for (int i = 0; i < dirs * bh; ++i) {
    ASSERT_NEAR(hidden_state[i], hidden_ref[i], 1e-4f) << "hidden idx " << i;
  }
}

std::vector<float> MakeRandData(int n) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) {
    v[i] = ((i % 7) - 3) * 0.1f;
    if (i % 2 == 0) {
      v[i] = -v[i];
    }
  }
  return v;
}
}  // namespace

// ===================== standard Gru =====================
TEST_F(HiSparkGruFp32Test, GruForwardBasic) {
  int h = 12;
  int in = 12;
  int seq = 3;
  int batch = 1;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, false, batch * h, 0);
  std::vector<float> input = MakeRandData(seq * batch * in);
  std::vector<float> Wg = MakeRandData(3 * in * h);
  std::vector<float> Wr = MakeRandData(3 * h * h);
  std::vector<float> InB = MakeRandData(3 * h);
  std::vector<float> StB = MakeRandData(3 * h);
  CheckGru(p, input, Wg, Wr, InB, StB, false);
}

TEST_F(HiSparkGruFp32Test, GruForwardBatch2) {
  int h = 12;
  int in = 4;
  int seq = 2;
  int batch = 2;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, false, batch * h, 0);
  std::vector<float> input = MakeRandData(seq * batch * in);
  std::vector<float> Wg = MakeRandData(3 * in * h);
  std::vector<float> Wr = MakeRandData(3 * h * h);
  std::vector<float> InB = MakeRandData(3 * h);
  std::vector<float> StB = MakeRandData(3 * h);
  CheckGru(p, input, Wg, Wr, InB, StB, false);
}

TEST_F(HiSparkGruFp32Test, GruCheckSeqLen) {
  int h = 12;
  int in = 4;
  int seq = 4;
  int batch = 1;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, false, batch * h, 0);
  std::vector<float> input = MakeRandData(seq * batch * in);
  std::vector<float> Wg = MakeRandData(3 * in * h);
  std::vector<float> Wr = MakeRandData(3 * h * h);
  std::vector<float> InB = MakeRandData(3 * h);
  std::vector<float> StB = MakeRandData(3 * h);
  int bh = batch * h;
  int out_size = seq * bh;
  std::vector<float> hidden_state(bh, 0.0f);
  std::vector<float> output(out_size, 0.0f);
  std::vector<float> buf_storage[4];
  float *buffer[4];
  for (int i = 0; i < 4; ++i) {
    buf_storage[i].assign(8192, 0.0f);
    buffer[i] = buf_storage[i].data();
  }
  RunPackedGru(p, input, {Wg, Wr, InB, StB}, {output.data(), hidden_state.data(), buffer}, 2);
  for (int t = 2; t < seq; ++t) {
    for (int i = 0; i < bh; ++i) {
      ASSERT_FLOAT_EQ(output[t * bh + i], 0.0f);
    }
  }
}

TEST_F(HiSparkGruFp32Test, GruBidirectional) {
  int h = 12;
  int in = 2;
  int seq = 2;
  int batch = 1;
  GruParameter p = MakeGruParam(in, h, seq, batch, true, false, 2 * batch * h, 0);
  std::vector<float> input = MakeRandData(seq * batch * in);
  std::vector<float> Wg = MakeRandData(6 * in * h);
  std::vector<float> Wr = MakeRandData(6 * h * h);
  std::vector<float> InB = MakeRandData(6 * h);
  std::vector<float> StB = MakeRandData(6 * h);
  CheckGru(p, input, Wg, Wr, InB, StB, false);
}

// ===================== GruLowMemory =====================
TEST_F(HiSparkGruFp32Test, GruLowMemoryBasic) {
  int h = 2;
  int in = 3;
  int seq = 2;
  int batch = 2;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, false, batch * h, 0);
  CheckGru(p, MakeRandData(seq * batch * in), MakeRandData(3 * in * h), MakeRandData(3 * h * h), MakeRandData(3 * h),
           MakeRandData(3 * h), true);
}

TEST_F(HiSparkGruFp32Test, GruLowMemoryLinearBeforeReset) {
  int h = 2;
  int in = 3;
  int seq = 2;
  int batch = 2;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, false, batch * h, 1);
  CheckGru(p, MakeRandData(seq * batch * in), MakeRandData(3 * in * h), MakeRandData(3 * h * h), MakeRandData(3 * h),
           MakeRandData(3 * h), true);
}

TEST_F(HiSparkGruFp32Test, GruLowMemoryReverse) {
  int h = 2;
  int in = 3;
  int seq = 3;
  int batch = 1;
  GruParameter p = MakeGruParam(in, h, seq, batch, false, true, batch * h, 0);
  CheckGru(p, MakeRandData(seq * batch * in), MakeRandData(3 * in * h), MakeRandData(3 * h * h), MakeRandData(3 * h),
           MakeRandData(3 * h), true);
}

TEST_F(HiSparkGruFp32Test, GruLowMemoryBidirectional) {
  int h = 2;
  int in = 3;
  int seq = 3;
  int batch = 2;
  GruParameter p = MakeGruParam(in, h, seq, batch, true, false, 2 * batch * h, 0);
  // GruLowMemory keeps a 3*h bias gap between directions, so bias needs 9*h
  CheckGru(p, MakeRandData(seq * batch * in), MakeRandData(6 * in * h), MakeRandData(6 * h * h), MakeRandData(9 * h),
           MakeRandData(9 * h), true);
}

TEST_F(HiSparkGruFp32Test, GruLowMemoryLinearAndReverse) {
  int h = 2;
  int in = 2;
  int seq = 3;
  int batch = 2;
  GruParameter p = MakeGruParam(in, h, seq, batch, true, true, 2 * batch * h, 1);
  CheckGru(p, MakeRandData(seq * batch * in), MakeRandData(6 * in * h), MakeRandData(6 * h * h), MakeRandData(9 * h),
           MakeRandData(9 * h), true);
}

TEST_F(HiSparkGruFp32Test, GruBidirectionalCheckSeqLen) {
  int h = 12;
  int in = 2;
  int seq = 4;
  int batch = 1;
  GruParameter p = MakeGruParam(in, h, seq, batch, true, false, 2 * batch * h, 0);
  std::vector<float> input = MakeRandData(seq * batch * in);
  std::vector<float> Wg = MakeRandData(6 * in * h);
  std::vector<float> Wr = MakeRandData(6 * h * h);
  std::vector<float> InB = MakeRandData(6 * h);
  std::vector<float> StB = MakeRandData(6 * h);
  int bh = batch * h;
  int out_step = 2 * bh;
  std::vector<float> hidden_state(2 * bh, 0.0f);
  std::vector<float> output(seq * out_step, 0.0f);
  std::vector<float> buf_storage[4];
  float *buffer[4];
  for (int i = 0; i < 4; ++i) {
    buf_storage[i].assign(8192, 0.0f);
    buffer[i] = buf_storage[i].data();
  }
  RunPackedGru(p, input, {Wg, Wr, InB, StB}, {output.data(), hidden_state.data(), buffer}, 2);
  for (int t = 2; t < seq; ++t) {
    for (int i = 0; i < out_step; ++i) {
      ASSERT_FLOAT_EQ(output[t * out_step + i], 0.0f);
    }
  }
}

TEST_F(HiSparkGruFp32Test, GruLowMemoryNullParam) {
  int h = 2;
  int in = 3;
  int seq = 2;
  int batch = 1;
  std::vector<float> output(seq * batch * h, 0.0f);
  std::vector<float> hidden_state(batch * h, 0.0f);
  float *buffer[4] = {nullptr, nullptr, nullptr, nullptr};
  GruLowMemory(output.data(), MakeRandData(seq * batch * in).data(), MakeRandData(3 * in * h).data(),
               MakeRandData(3 * h * h).data(), MakeRandData(3 * h).data(), MakeRandData(3 * h).data(),
               hidden_state.data(), buffer, seq, nullptr);
  SUCCEED();
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
