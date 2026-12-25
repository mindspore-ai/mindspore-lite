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

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/infer/mfcc_infer.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The device configuration the kernel fixes: 16 kHz speech style, 512-sample STFT window (32 ms),
// 160-sample hop (10 ms), 40 mel channels.
constexpr int kInputLen = 1600;
constexpr int kSampleRate = 16000;
constexpr float kFMax = 8000.0f;
constexpr int kNMels = 40;
constexpr int kNFft = 512;
constexpr int kHopLength = 160;
constexpr int kNMfcc = 10;
constexpr int kFreqs = kNFft / 2 + 1;
// num_frames = (input_len - n_fft) / hop_length + 1 = (1600 - 512) / 160 + 1.
constexpr int kFrames = 7;
constexpr int kOutputElements = kFrames * kNMfcc;
// Tolerances taken from the armc MFCC test reference comparison.
constexpr float kFp32TolAbs = 0.02f;
constexpr float kFp32TolRel = 0.002f;
constexpr float kFp16TolAbs = 1.0f;
constexpr float kFp16TolRel = 0.005f;
constexpr float kLogEps = 1e-6f;
constexpr float kHalf = 0.5f;
constexpr double kMelBase = 10.0;
constexpr double kOne = 1.0;
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kPi = 3.14159265358979323846f;
// HTK mel formula constants: m = 2595 * log10(1 + f / 700), f = 700 * (10^(m / 2595) - 1).
constexpr double kMelScaleConst = 2595.0;
constexpr double kMelRefHz = 700.0;
constexpr int kFiltPts = kNMels + 2;
constexpr int kShortInputLen = 500;
constexpr int kBadFrameCount = kFrames + 1;
constexpr float kToneHz = 440.0f;
constexpr float kHalfRateDiv = 2.0f;
constexpr int kUnknownDim = -1;
constexpr int kBatchShape = 2;
constexpr int kStaleFillByte = 0x3c;

std::vector<float> Linspace(float start, float end, int n) {
  std::vector<float> out(static_cast<size_t>(n), start);
  if (n <= 1) {
    return out;
  }
  const float step = (end - start) / static_cast<float>(n - 1);
  for (int i = 0; i < n; ++i) {
    out[static_cast<size_t>(i)] = start + static_cast<float>(i) * step;
  }
  return out;
}

// Hann window with the same phase as the dsplib reference.
std::vector<float> HannWindow(int len) {
  std::vector<float> win(static_cast<size_t>(len), 0.0f);
  for (int i = 0; i < len; ++i) {
    win[static_cast<size_t>(i)] = kHalf - kHalf * cosf(kTwoPi * static_cast<float>(i) / static_cast<float>(len));
  }
  return win;
}

// Mel filterbank with HTK scale, Slaney normalisation and ortho DCT, matching the device defaults.
// All frequencies below are in Hz.
std::vector<float> MelFilterbank() {
  const auto all_freqs = Linspace(0.0f, static_cast<float>(kSampleRate) / kHalfRateDiv, kFreqs);
  const float m_min = static_cast<float>(kMelScaleConst * std::log10(1.0 + 0.0 / kMelRefHz));
  const float m_max = static_cast<float>(kMelScaleConst * std::log10(1.0 + kFMax / kMelRefHz));
  const auto m_pts = Linspace(m_min, m_max, kFiltPts);
  std::vector<float> f_pts(static_cast<size_t>(kFiltPts), 0.0f);
  for (int i = 0; i < kFiltPts; ++i) {
    f_pts[static_cast<size_t>(i)] =
      static_cast<float>(kMelRefHz * (std::pow(kMelBase, m_pts[static_cast<size_t>(i)] / kMelScaleConst) - kOne));
  }
  std::vector<float> fb(static_cast<size_t>(kFreqs * kNMels), 0.0f);
  for (int i = 0; i < kFreqs; ++i) {
    for (int j = 0; j < kNMels; ++j) {
      const float down = -(f_pts[static_cast<size_t>(j)] - all_freqs[static_cast<size_t>(i)]) /
                         (f_pts[static_cast<size_t>(j + 1)] - f_pts[static_cast<size_t>(j)]);
      const float up = (f_pts[static_cast<size_t>(j + 2)] - all_freqs[static_cast<size_t>(i)]) /
                       (f_pts[static_cast<size_t>(j + 2)] - f_pts[static_cast<size_t>(j + 1)]);
      fb[static_cast<size_t>(i * kNMels + j)] = std::max(0.0f, std::min(down, up));
    }
  }
  for (int j = 0; j < kNMels; ++j) {
    const float enorm = 2.0f / (f_pts[static_cast<size_t>(j + 2)] - f_pts[static_cast<size_t>(j)]);
    for (int i = 0; i < kFreqs; ++i) {
      fb[static_cast<size_t>(i * kNMels + j)] *= enorm;
    }
  }
  return fb;
}

std::vector<float> DctMatrix() {
  std::vector<float> dct(static_cast<size_t>(kNMels * kNMfcc), 0.0f);
  const float sqrt_2_n_mels = sqrtf(2.0f / static_cast<float>(kNMels));
  const float inv_sqrt_2 = 1.0f / sqrtf(2.0f);
  for (int i = 0; i < kNMels; ++i) {
    for (int j = 0; j < kNMfcc; ++j) {
      float temp = cosf(kPi / static_cast<float>(kNMels) * (static_cast<float>(i) + kHalf) * static_cast<float>(j));
      if (j == 0) {
        temp *= inv_sqrt_2;
      }
      dct[static_cast<size_t>(i * kNMfcc + j)] = temp * sqrt_2_n_mels;
    }
  }
  return dct;
}

// Reference for the fixed configuration: Hann window, power 2, Slaney mel bank, log mel, ortho DCT-II.
std::vector<float> MfccReference(const std::vector<float> &input) {
  const auto window = HannWindow(kNFft);
  std::vector<float> frames(static_cast<size_t>(kFrames * kNFft), 0.0f);
  for (int j = 0; j < kFrames; ++j) {
    for (int k = 0; k < kNFft; ++k) {
      frames[static_cast<size_t>(j * kNFft + k)] =
        input[static_cast<size_t>(j * kHopLength + k)] * window[static_cast<size_t>(k)];
    }
  }
  std::vector<float> spectrogram(static_cast<size_t>(kFreqs * kFrames), 0.0f);
  for (int i = 0; i < kFreqs; ++i) {
    for (int j = 0; j < kFrames; ++j) {
      float real = 0.0f;
      float imag = 0.0f;
      for (int k = 0; k < kNFft; ++k) {
        const float angle = kTwoPi * static_cast<float>(i) * static_cast<float>(k) / static_cast<float>(kNFft);
        const float value = frames[static_cast<size_t>(j * kNFft + k)];
        real += value * cosf(angle);
        imag -= value * sinf(angle);
      }
      spectrogram[static_cast<size_t>(i * kFrames + j)] = real * real + imag * imag;
    }
  }
  const auto fb = MelFilterbank();
  std::vector<float> mel(static_cast<size_t>(kFrames * kNMels), 0.0f);
  for (int i = 0; i < kFrames; ++i) {
    for (int j = 0; j < kNMels; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < kFreqs; ++k) {
        sum += spectrogram[static_cast<size_t>(k * kFrames + i)] * fb[static_cast<size_t>(k * kNMels + j)];
      }
      mel[static_cast<size_t>(i * kNMels + j)] = logf(sum + kLogEps);
    }
  }
  const auto dct = DctMatrix();
  std::vector<float> out(static_cast<size_t>(kOutputElements), 0.0f);
  for (int i = 0; i < kFrames; ++i) {
    for (int j = 0; j < kNMfcc; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < kNMels; ++k) {
        sum += mel[static_cast<size_t>(i * kNMels + k)] * dct[static_cast<size_t>(k * kNMfcc + j)];
      }
      out[static_cast<size_t>(i * kNMfcc + j)] = sum;
    }
  }
  return out;
}

std::vector<float> MakeWaveform() {
  std::vector<float> wave(static_cast<size_t>(kInputLen), 0.0f);
  for (int i = 0; i < kInputLen; ++i) {
    wave[static_cast<size_t>(i)] = sinf(kTwoPi * kToneHz * static_cast<float>(i) / static_cast<float>(kSampleRate));
  }
  return wave;
}
}  // namespace

class TestDSP_Mfcc : public DSPCommonTest {
 public:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    return tensor;
  }

  MfccParameter *CreateParam(int dct_coeff_num) {
    auto *param = reinterpret_cast<MfccParameter *>(malloc(sizeof(MfccParameter)));
    if (param == nullptr) {
      return nullptr;
    }
    std::memset(param, 0, sizeof(MfccParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Mfcc;
    param->dct_coeff_num_ = dct_coeff_num;
    return param;
  }

  void StoreValues(TypeId dtype, void *data, const std::vector<float> &values) const {
    if (dtype == kNumberTypeFloat16) {
      auto *out = reinterpret_cast<uint16_t *>(data);
      for (size_t i = 0; i < values.size(); ++i) {
        out[i] = Fp32ToFp16(values[i]);
      }
      return;
    }
    auto *out = reinterpret_cast<float *>(data);
    for (size_t i = 0; i < values.size(); ++i) {
      out[i] = values[i];
    }
  }

  float LoadValue(TypeId dtype, const void *data, size_t i) const {
    if (dtype == kNumberTypeFloat16) {
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[i]);
    }
    return reinterpret_cast<const float *>(data)[i];
  }

  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateParam(kNMfcc);
    ASSERT_NE(param, nullptr);
    auto *input = MakeTensor(dtype, {kInputLen});
    ASSERT_NE(input, nullptr);
    auto *output = MakeTensor(dtype, {kFrames, kNMfcc});
    ASSERT_NE(output, nullptr);
    // A non-zero sentinel, so an element the device never wrote cannot look like a valid zero result.
    std::memset(output->MutableData(), kStaleFillByte, output->Size());

    std::vector<float> wave = MakeWaveform();
    if (dtype == kNumberTypeFloat16) {
      for (auto &v : wave) {
        v = Fp16ToFp32(Fp32ToFp16(v));
      }
    }
    StoreValues(dtype, input->MutableData(), wave);
    const auto gold = MfccReference(wave);

    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Mfcc};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tol_abs = dtype == kNumberTypeFloat16 ? kFp16TolAbs : kFp32TolAbs;
    const float tol_rel = dtype == kNumberTypeFloat16 ? kFp16TolRel : kFp32TolRel;
    for (int i = 0; i < kOutputElements; ++i) {
      const float ref = gold[static_cast<size_t>(i)];
      const float actual = LoadValue(dtype, output->data(), static_cast<size_t>(i));
      const float tol = tol_abs + tol_rel * fabsf(ref);
      EXPECT_LE(fabsf(actual - ref), tol) << "MFCC element " << i << " got " << actual << " against " << ref;
    }
    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  struct RejectCase {
    TypeId input_dtype{kNumberTypeFloat32};
    TypeId output_dtype{kNumberTypeFloat32};
    std::vector<int> input_shape{kInputLen};
    std::vector<int> output_shape{kFrames, kNMfcc};
    int dct_coeff_num{kNMfcc};
  };

  // Rejected at creation: the kernel only serves a single 1D waveform whose settled frame axis matches the
  // frame count the fixed defaults produce.
  void ExpectCreateRejected(const RejectCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateParam(tc.dct_coeff_num);
    ASSERT_NE(param, nullptr);
    auto *input = MakeTensor(tc.input_dtype, tc.input_shape);
    ASSERT_NE(input, nullptr);
    auto *output = MakeTensor(tc.output_dtype, tc.output_shape);
    ASSERT_NE(output, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, tc.input_dtype, NHWC, schema::PrimitiveType_Mfcc};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  // Rejected at run time: the output shape is still unsettled (-1) when the kernel is created, so
  // CheckSpecs is skipped there and the check has to happen again before the device is touched.
  void ExpectRunRejected() {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateParam(kNMfcc);
    ASSERT_NE(param, nullptr);
    auto *input = MakeTensor(kNumberTypeFloat32, {kInputLen});
    ASSERT_NE(input, nullptr);
    auto *output = MakeTensor(kNumberTypeFloat32, {kFrames, kNMfcc});
    ASSERT_NE(output, nullptr);
    output->set_shape({kUnknownDim, kNMfcc});
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Mfcc};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Mfcc};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_EQ(creator, nullptr);
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Mfcc, Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_Mfcc, Fp16) { RunCase(kNumberTypeFloat16); }
// The frame axis is derived from the input length: 7 frames of 10 coefficients.
TEST_F(TestDSP_Mfcc, OutputShapeMismatchIsRejected) {
  RejectCase tc;
  tc.output_shape = {kBadFrameCount, kNMfcc};
  ExpectCreateRejected(tc);
}
TEST_F(TestDSP_Mfcc, OutputRankMismatchIsRejected) {
  RejectCase tc;
  tc.output_shape = {kOutputElements};
  ExpectCreateRejected(tc);
}
TEST_F(TestDSP_Mfcc, NonPositiveCoeffCountIsRejected) {
  RejectCase tc;
  tc.dct_coeff_num = 0;
  ExpectCreateRejected(tc);
}
TEST_F(TestDSP_Mfcc, OutputDtypeMismatchIsRejected) {
  RejectCase tc;
  tc.output_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}
TEST_F(TestDSP_Mfcc, InputTooShortIsRejected) {
  RejectCase tc;
  tc.input_shape = {kShortInputLen};
  tc.output_shape = {1, kNMfcc};
  ExpectCreateRejected(tc);
}
// The device consumes one 1D waveform; a batched or ranked input has no meaning here.
TEST_F(TestDSP_Mfcc, MultiDimInputIsRejected) {
  RejectCase tc;
  tc.input_shape = {kBatchShape, kInputLen};
  ExpectCreateRejected(tc);
}
// The coefficient axis is part of the settled output shape too, not only the frame axis.
TEST_F(TestDSP_Mfcc, OutputCoeffMismatchIsRejected) {
  RejectCase tc;
  tc.output_shape = {kFrames, kNMfcc + 1};
  ExpectCreateRejected(tc);
}
// A shape that is still unsettled at Prepare lets the graph settle it before creation.
TEST_F(TestDSP_Mfcc, UnsettledShapeSkipsPrepareCheck) {
  InitDSPRuntime();
  ASSERT_NE(allocator_, nullptr);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(ctx->Init(), lite::RET_OK);
  auto *param = CreateParam(kNMfcc);
  ASSERT_NE(param, nullptr);
  auto *input = MakeTensor(kNumberTypeFloat32, {kInputLen});
  ASSERT_NE(input, nullptr);
  auto *output = MakeTensor(kNumberTypeFloat32, {kFrames, kNMfcc});
  ASSERT_NE(output, nullptr);
  output->set_shape({kUnknownDim, kNMfcc});
  kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Mfcc};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({input}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(kernel->Prepare(), lite::RET_OK);
  delete kernel;
  delete input;
  delete output;
  delete ctx;
  UninitDSPRuntime();
}
TEST_F(TestDSP_Mfcc, UnsettledOutputShapeIsRejected) { ExpectRunRejected(); }
TEST_F(TestDSP_Mfcc, UnsupportedDtypeIsRejected) { ExpectNoKernel(kNumberTypeInt32); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
