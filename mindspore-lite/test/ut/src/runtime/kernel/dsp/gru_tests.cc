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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/gru_parameter.h"

#ifdef SUPPORT_FT04
#include "src/litert/kernel/dsp/kernel/gru.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kSeqLen = 2;
constexpr int kBatch = 2;
constexpr int kInputSize = 2;
constexpr int kHidden = 2;
constexpr int kGateNum = 3;
constexpr int kBiasGateNum = 6;
constexpr float kTolFp32 = 1e-3f;
constexpr float kTolFp16 = 5e-2f;
constexpr int kNumDirectionsUni = 1;
constexpr int kNumDirectionsBi = 2;

GruParameter *CreateParam(bool bidirectional) {
  auto *param = static_cast<GruParameter *>(malloc(sizeof(GruParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(GruParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_GRU;
  param->bidirectional_ = bidirectional;
  return param;
}

float GruTanh(float src) {
  if (src > 5.0f) {
    return 1.0f;
  }
  if (src < -5.0f) {
    return -1.0f;
  }
  const float square = src * src;
  const float a = (((square + 378.0f) * square + 17325.0f) * square + 135135.0f) * src;
  const float b = ((28.0f * square + 3150.0f) * square + 62370.0f) * square + 135135.0f;
  return a / b;
}

void MatMul(const float *a, const float *b, float *c, int m, int n, int k, const float *bias) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int t = 0; t < k; ++t) {
        sum += a[i * k + t] * b[j * k + t];
      }
      c[i * n + j] = sum + (bias == nullptr ? 0.0f : bias[j]);
    }
  }
}

void StepUnit(float *output, float *update, float *reset, float *hidden_buffer, const float *state_weight,
              const float *state_bias, float *hidden, float *state_gate, int batch, int hidden_size) {
  const float *w_reset = state_weight;
  const float *w_update = state_weight + hidden_size * hidden_size;
  const float *w_hidden = state_weight + hidden_size * hidden_size * 2;
  float *s_reset = state_gate;
  float *s_update = state_gate + batch * hidden_size;
  float *s_hidden = state_gate + batch * hidden_size * 2;
  MatMul(hidden, w_reset, s_reset, batch, hidden_size, hidden_size, state_bias);
  MatMul(hidden, w_update, s_update, batch, hidden_size, hidden_size, state_bias + hidden_size);
  const int n = batch * hidden_size;
  for (int i = 0; i < n; ++i) {
    reset[i] += s_reset[i];
    update[i] += s_update[i];
    reset[i] = 1.0f / (1.0f + std::exp(-reset[i]));
    update[i] = 1.0f / (1.0f + std::exp(-update[i]));
  }
  MatMul(hidden, w_hidden, s_hidden, batch, hidden_size, hidden_size, state_bias + hidden_size * 2);
  for (int i = 0; i < n; ++i) {
    s_hidden[i] *= reset[i];
    hidden_buffer[i] += s_hidden[i];
    hidden_buffer[i] = GruTanh(hidden_buffer[i]);
    hidden[i] *= update[i];
    update[i] = 1.0f - update[i];
    hidden[i] += update[i] * hidden_buffer[i];
    output[i] = hidden[i];
  }
}

void Unidirectional(float *output, const float *input, const float *weight_g, const float *weight_r,
                    const float *input_bias, const float *state_bias, float *hidden, float *gate, float *state_gate,
                    int seq_len, int batch, int input_size, int hidden_size, int output_step, bool backward) {
  const int col_align = hidden_size;
  for (int i = 0; i < kGateNum; ++i) {
    const float *w = weight_g + input_size * col_align * i;
    const float *bias = input_bias + col_align * i;
    float *g = gate + seq_len * batch * hidden_size * i;
    MatMul(input, w, g, seq_len * batch, hidden_size, input_size, bias);
  }
  float *reset = gate;
  float *update = gate + seq_len * batch * hidden_size;
  float *hidden_buffer = gate + seq_len * batch * hidden_size * 2;
  for (int t = 0; t < seq_len; ++t) {
    const int real_t = backward ? seq_len - t - 1 : t;
    StepUnit(output + real_t * output_step, update + batch * hidden_size * real_t, reset + batch * hidden_size * real_t,
             hidden_buffer + batch * hidden_size * real_t, weight_r, state_bias, hidden, state_gate, batch,
             hidden_size);
  }
}

void ReferenceGru(const std::vector<float> &input, const std::vector<float> &wg, const std::vector<float> &wr,
                  const std::vector<float> &bias, const std::vector<float> &hidden_in, int hidden_size, bool bidir,
                  int check_seq_len, std::vector<float> *out, std::vector<float> *hidden_out) {
  const int num_dir = bidir ? kNumDirectionsBi : kNumDirectionsUni;
  const int output_step = kBatch * hidden_size * num_dir;
  *out = std::vector<float>(static_cast<size_t>(kSeqLen) * output_step, 0.0f);
  *hidden_out = hidden_in;
  std::vector<float> gate(static_cast<size_t>(kSeqLen) * kBatch * hidden_size * kGateNum);
  std::vector<float> state_gate(static_cast<size_t>(kBatch) * hidden_size * kGateNum);
  Unidirectional(out->data(), input.data(), wg.data(), wr.data(), bias.data(), bias.data() + hidden_size * kGateNum,
                 hidden_out->data(), gate.data(), state_gate.data(), kSeqLen, kBatch, kInputSize, hidden_size,
                 output_step, false);
  for (int t = check_seq_len; t < kSeqLen; ++t) {
    std::fill(out->begin() + t * output_step, out->begin() + (t + 1) * output_step, 0.0f);
  }
  if (bidir) {
    const int gate_off = hidden_size * kInputSize * kGateNum;
    const int recur_off = hidden_size * hidden_size * kGateNum;
    const int bias_off = hidden_size * kBiasGateNum;
    const int dir_off = kBatch * hidden_size;
    Unidirectional(out->data() + dir_off, input.data(), wg.data() + gate_off, wr.data() + recur_off,
                   bias.data() + bias_off, bias.data() + bias_off + hidden_size * kGateNum,
                   hidden_out->data() + dir_off, gate.data(), state_gate.data(), kSeqLen, kBatch, kInputSize,
                   hidden_size, output_step, true);
    for (int t = kSeqLen - 1; t >= check_seq_len; --t) {
      std::fill(out->begin() + t * output_step + dir_off,
                out->begin() + t * output_step + dir_off + kBatch * hidden_size, 0.0f);
    }
  }
}

template <typename Allocator>
void FillTensor(TypeId dtype, lite::Tensor *tensor, const std::vector<float> &values, const Allocator &allocator) {
  EXPECT_EQ(lite::RET_OK, tensor->MallocData(allocator));
  std::memset(tensor->MutableData(), 0, static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(dtype));
  for (size_t i = 0; i < values.size(); ++i) {
    if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[i] = Fp32ToFp16(values[i]);
    } else {
      reinterpret_cast<float *>(tensor->MutableData())[i] = values[i];
    }
  }
}

float ReadValue(TypeId dtype, const void *data, int index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

void FillRoundValues(std::vector<float> *values, int modulus, int center, float scale) {
  for (size_t i = 0; i < values->size(); ++i) {
    (*values)[i] = static_cast<float>(static_cast<int>(i % modulus) - center) * scale;
  }
}

void VerifyGru(TypeId dtype, const void *out, const void *hidden, const std::vector<float> &out_ref,
               const std::vector<float> &hidden_ref) {
  const float tol = dtype == kNumberTypeFloat16 ? kTolFp16 : kTolFp32;
  for (size_t i = 0; i < out_ref.size(); ++i) {
    EXPECT_LE(std::fabs(ReadValue(dtype, out, static_cast<int>(i)) - out_ref[i]), tol) << "out " << i;
  }
  for (size_t i = 0; i < hidden_ref.size(); ++i) {
    EXPECT_LE(std::fabs(ReadValue(dtype, hidden, static_cast<int>(i)) - hidden_ref[i]), tol) << "hidden " << i;
  }
}
}  // namespace

struct GruTensors {
  lite::Tensor *input{nullptr};
  lite::Tensor *wg{nullptr};
  lite::Tensor *wr{nullptr};
  lite::Tensor *bias{nullptr};
  lite::Tensor *hidden{nullptr};
  lite::Tensor *output{nullptr};
  lite::Tensor *hidden_out{nullptr};
  std::vector<lite::Tensor *> inputs;
};

class TestDSP_Gru : public DSPCommonTest {
 public:
  void CheckSeqLen(int count, int expected);

  GruTensors CreateTensors(TypeId dtype, bool bidir, bool use_seq_len, const std::vector<float> &in_ref,
                           const std::vector<float> &wg_ref, const std::vector<float> &wr_ref,
                           const std::vector<float> &bias_ref, const std::vector<float> &hidden_ref) {
    GruTensors t;
    const int num_dir = bidir ? kNumDirectionsBi : kNumDirectionsUni;
    t.input = new lite::Tensor(dtype, {kSeqLen, kBatch, kInputSize}, NHWC, lite::Category::CONST_TENSOR);
    t.wg = new lite::Tensor(dtype, {num_dir, kHidden * kGateNum, kInputSize}, NHWC, lite::Category::CONST_TENSOR);
    t.wr = new lite::Tensor(dtype, {num_dir, kHidden * kGateNum, kHidden}, NHWC, lite::Category::CONST_TENSOR);
    t.bias = new lite::Tensor(dtype, {num_dir, kHidden * kBiasGateNum}, NHWC, lite::Category::CONST_TENSOR);
    t.hidden = new lite::Tensor(dtype, {num_dir, kBatch, kHidden}, NHWC, lite::Category::CONST_TENSOR);
    t.output = new lite::Tensor(dtype, {num_dir, kSeqLen, kBatch, kHidden}, NHWC, lite::Category::CONST_TENSOR);
    t.hidden_out = new lite::Tensor(dtype, {num_dir, kBatch, kHidden}, NHWC, lite::Category::CONST_TENSOR);
    FillTensor(dtype, t.input, in_ref, allocator_);
    FillTensor(dtype, t.wg, wg_ref, allocator_);
    FillTensor(dtype, t.wr, wr_ref, allocator_);
    FillTensor(dtype, t.bias, bias_ref, allocator_);
    FillTensor(dtype, t.hidden, hidden_ref, allocator_);
    EXPECT_EQ(lite::RET_OK, t.output->MallocData(allocator_));
    EXPECT_EQ(lite::RET_OK, t.hidden_out->MallocData(allocator_));
    t.inputs = {t.input, t.wg, t.wr, t.bias, t.hidden};
    if (use_seq_len) {
      auto *seq_len = new lite::Tensor(kNumberTypeInt32, {1}, NHWC, lite::Category::CONST_TENSOR);
      EXPECT_EQ(lite::RET_OK, seq_len->MallocData(allocator_));
      reinterpret_cast<int32_t *>(seq_len->MutableData())[0] = kSeqLen - 1;
      t.inputs.push_back(seq_len);
    }
    return t;
  }

  void RunCase(TypeId dtype, bool bidir, bool use_seq_len) {
    InitDSPRuntime();
    const int num_dir = bidir ? kNumDirectionsBi : kNumDirectionsUni;
    std::vector<float> in_ref(static_cast<size_t>(kSeqLen) * kBatch * kInputSize);
    std::vector<float> wg_ref(static_cast<size_t>(num_dir) * kHidden * kGateNum * kInputSize);
    std::vector<float> wr_ref(static_cast<size_t>(num_dir) * kHidden * kGateNum * kHidden);
    std::vector<float> bias_ref(static_cast<size_t>(num_dir) * kHidden * kBiasGateNum);
    std::vector<float> hidden_ref(static_cast<size_t>(num_dir) * kBatch * kHidden);
    FillRoundValues(&in_ref, 5, 2, 0.1f);
    FillRoundValues(&wg_ref, 7, 3, 0.05f);
    FillRoundValues(&wr_ref, 7, 3, 0.05f);
    for (size_t i = 0; i < bias_ref.size(); ++i) bias_ref[i] = static_cast<float>(i % 13 - 6) * 0.01f;
    FillRoundValues(&hidden_ref, 5, 2, 0.1f);
    const GruTensors t = CreateTensors(dtype, bidir, use_seq_len, in_ref, wg_ref, wr_ref, bias_ref, hidden_ref);
    auto *param = CreateParam(bidir);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_GRU};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(t.inputs, {t.output, t.hidden_out}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<float> out_ref;
    std::vector<float> hidden_ref_out;
    ReferenceGru(in_ref, wg_ref, wr_ref, bias_ref, hidden_ref, kHidden, bidir, use_seq_len ? kSeqLen - 1 : kSeqLen,
                 &out_ref, &hidden_ref_out);
    VerifyGru(dtype, t.output->data(), t.hidden_out->data(), out_ref, hidden_ref_out);

    delete kernel;
    for (auto *tensor : t.inputs) delete tensor;
    delete t.output;
    delete t.hidden_out;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Gru, Gru_Fp32_Uni) { RunCase(kNumberTypeFloat32, false, false); }
TEST_F(TestDSP_Gru, Gru_Fp32_Bi) { RunCase(kNumberTypeFloat32, true, false); }
TEST_F(TestDSP_Gru, Gru_Fp16_Uni) { RunCase(kNumberTypeFloat16, false, false); }
TEST_F(TestDSP_Gru, Gru_Fp16_Bi) { RunCase(kNumberTypeFloat16, true, false); }

namespace {
Tensor *Issue43807MakeTensor(TypeId dtype, const std::vector<int> &shape) {
  return new Tensor(dtype, shape, NHWC, lite::Category::VAR);
}

template <class T>
T *Issue43807MakeParam(schema::PrimitiveType type) {
  auto *param = reinterpret_cast<T *>(calloc(1, sizeof(T)));
  if (param != nullptr) {
    param->op_parameter_.type_ = type;
  }
  return param;
}

}  // namespace

void TestDSP_Gru::CheckSeqLen(int count, int expected) {
  InitDSPRuntime();
  auto *x = Issue43807MakeTensor(kNumberTypeFloat32, {1, 2, 4});
  auto *wg = Issue43807MakeTensor(kNumberTypeFloat32, {1, 6, 4});
  auto *wr = Issue43807MakeTensor(kNumberTypeFloat32, {1, 6, 2});
  auto *bias = Issue43807MakeTensor(kNumberTypeFloat32, {1, 12});
  auto *seq = Issue43807MakeTensor(kNumberTypeInt32, {count});
  auto *initial_h = Issue43807MakeTensor(kNumberTypeFloat32, {1, 2, 2});
  auto *y = Issue43807MakeTensor(kNumberTypeFloat32, {1, 1, 2, 2});
  auto *yh = Issue43807MakeTensor(kNumberTypeFloat32, {1, 2, 2});
  auto *param = Issue43807MakeParam<GruParameter>(schema::PrimitiveType_GRU);
  ASSERT_NE(param, nullptr);
  auto *ctx = new lite::InnerContext;
  auto *kernel =
    new kernel::GruDSPKernel(reinterpret_cast<OpParameter *>(param), {x, wg, wr, bias, seq, initial_h}, {y, yh}, ctx);
  EXPECT_EQ(expected, kernel->CheckSpecs());
  delete kernel;
  delete x;
  delete wg;
  delete wr;
  delete bias;
  delete seq;
  delete initial_h;
  delete y;
  delete yh;
  delete ctx;
  UninitDSPRuntime();
}

TEST_F(TestDSP_Gru, ZJ7591_GruAcceptsOnnxOptionalInputOrder) { CheckSeqLen(kBatch, lite::RET_OK); }
TEST_F(TestDSP_Gru, ZJ7591_GruRejectsEmptySeqLen) { CheckSeqLen(0, lite::RET_ERROR); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
