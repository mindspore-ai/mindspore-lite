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
#include <cstdint>
#include <vector>
#include "nnacl_c/fp32/log_softmax_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkLogSoftmaxFp32Test : public ::testing::Test {
 public:
  HiSparkLogSoftmaxFp32Test() {}
};

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxLastAxisSingleBatch) {
  int batch = 1;
  int channel = 8;
  std::vector<float> src = {1.0f, 2.0f, 0.5f, -1.0f, 3.0f, 0.0f, -2.0f, 1.5f};
  std::vector<float> dst(channel, 0.0f);
  std::vector<float> exp_data(channel, 0.0f);
  LogSoftmaxLastAxis(src.data(), dst.data(), exp_data.data(), batch, channel);
  float max_val = src[0];
  for (int i = 1; i < channel; ++i) {
    max_val = max_val > src[i] ? max_val : src[i];
  }
  float sum = 0.0f;
  for (int i = 0; i < channel; ++i) {
    sum += std::exp(src[i] - max_val);
  }
  if (!(sum > 0.0f)) {
    FAIL() << "Invalid reference softmax denominator";
  }
  float log_sum = std::log(sum);
  for (int i = 0; i < channel; ++i) {
    float ref = src[i] - max_val - log_sum;
    ASSERT_NEAR(dst[i], ref, 1e-4f) << "idx " << i;
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxLastAxisMultiBatch) {
  int batch = 3;
  int channel = 4;
  std::vector<float> src = {0.5f, 1.5f, 2.5f, 3.5f, -1.0f, 0.0f, 1.0f, 2.0f, 5.0f, 4.0f, 3.0f, 2.0f};
  std::vector<float> dst(src.size(), 0.0f);
  std::vector<float> exp_data(src.size(), 0.0f);
  LogSoftmaxLastAxis(src.data(), dst.data(), exp_data.data(), batch, channel);
  for (int b = 0; b < batch; ++b) {
    float max_val = src[b * channel];
    for (int j = 1; j < channel; ++j) {
      max_val = max_val > src[b * channel + j] ? max_val : src[b * channel + j];
    }
    float sum = 0.0f;
    for (int j = 0; j < channel; ++j) {
      sum += std::exp(src[b * channel + j] - max_val);
    }
    if (!(sum > 0.0f)) {
      FAIL() << "Invalid reference softmax denominator";
    }
    float log_sum = std::log(sum);
    for (int j = 0; j < channel; ++j) {
      float ref = src[b * channel + j] - max_val - log_sum;
      ASSERT_NEAR(dst[b * channel + j], ref, 1e-4f) << "batch " << b << " idx " << j;
    }
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxLastAxisNonMultiple4) {
  int batch = 2;
  int channel = 5;
  std::vector<float> src = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, -1.0f, 0.0f, 1.0f, 0.5f, -0.5f};
  std::vector<float> dst(src.size(), 0.0f);
  std::vector<float> exp_data(src.size(), 0.0f);
  LogSoftmaxLastAxis(src.data(), dst.data(), exp_data.data(), batch, channel);
  for (int b = 0; b < batch; ++b) {
    float max_val = src[b * channel];
    for (int j = 1; j < channel; ++j) {
      max_val = max_val > src[b * channel + j] ? max_val : src[b * channel + j];
    }
    float sum = 0.0f;
    for (int j = 0; j < channel; ++j) {
      sum += std::exp(src[b * channel + j] - max_val);
    }
    if (!(sum > 0.0f)) {
      FAIL() << "Invalid reference softmax denominator";
    }
    float log_sum = std::log(sum);
    for (int j = 0; j < channel; ++j) {
      float ref = src[b * channel + j] - max_val - log_sum;
      ASSERT_NEAR(dst[b * channel + j], ref, 1e-4f) << "batch " << b << " idx " << j;
    }
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxSingleRow) {
  int32_t shape[2] = {1, 5};
  std::vector<float> input = {1.0f, 2.0f, 0.5f, -1.0f, 3.0f};
  std::vector<float> output(5, 0.0f);
  std::vector<float> sum_data(1, 0.0f);
  LogSoftmax(input.data(), output.data(), sum_data.data(), shape, 2, 1);
  float max_val = input[0];
  for (int i = 1; i < 5; ++i) {
    max_val = max_val > input[i] ? max_val : input[i];
  }
  float sum = 0.0f;
  for (int i = 0; i < 5; ++i) {
    sum += std::exp(input[i] - max_val);
  }
  float log_sum = std::log(sum);
  for (int i = 0; i < 5; ++i) {
    ASSERT_NEAR(output[i], input[i] - max_val - log_sum, 1e-4f) << "idx " << i;
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxAxisLast2D) {
  int32_t shape[2] = {2, 3};
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 0.0f, -1.0f, 1.5f};
  std::vector<float> output(6, 0.0f);
  std::vector<float> sum_data(2, 0.0f);
  LogSoftmax(input.data(), output.data(), sum_data.data(), shape, 2, 1);
  for (int b = 0; b < 2; ++b) {
    float max_val = input[b * 3];
    for (int j = 1; j < 3; ++j) {
      max_val = max_val > input[b * 3 + j] ? max_val : input[b * 3 + j];
    }
    float sum = 0.0f;
    for (int j = 0; j < 3; ++j) {
      sum += std::exp(input[b * 3 + j] - max_val);
    }
    float log_sum = std::log(sum);
    for (int j = 0; j < 3; ++j) {
      ASSERT_NEAR(output[b * 3 + j], input[b * 3 + j] - max_val - log_sum, 1e-4f) << "batch " << b << " idx " << j;
    }
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxAxisMiddle3D) {
  int32_t shape[3] = {2, 3, 4};
  std::vector<float> input = {0.0f, 1.0f, 2.0f, 0.5f, 1.5f, 2.5f, 0.25f, -1.0f, 3.0f, 0.0f, -0.5f, 1.0f,
                              0.0f, 1.0f, 2.0f, 0.5f, 1.5f, 2.5f, 0.25f, -1.0f, 3.0f, 0.0f, -0.5f, 1.0f};
  std::vector<float> output(input.size(), 0.0f);
  int outer = 2;
  int inner = 4;
  std::vector<float> sum_data(outer * inner, 0.0f);
  LogSoftmax(input.data(), output.data(), sum_data.data(), shape, 3, 1);
  int axis = 1;
  for (int i = 0; i < outer; ++i) {
    for (int k = 0; k < inner; ++k) {
      int base = i * shape[1] * inner + k;
      float max_val = input[base];
      for (int j = 1; j < shape[axis]; ++j) {
        max_val = max_val > input[base + j * inner] ? max_val : input[base + j * inner];
      }
      float sum = 0.0f;
      for (int j = 0; j < shape[axis]; ++j) {
        sum += std::exp(input[base + j * inner] - max_val);
      }
      if (!(sum > 0.0f)) {
        FAIL() << "Invalid reference softmax denominator";
      }
      float log_sum = std::log(sum);
      for (int j = 0; j < shape[axis]; ++j) {
        ASSERT_NEAR(output[base + j * inner], input[base + j * inner] - max_val - log_sum, 1e-4f)
          << "outer " << i << " inner " << k << " j " << j;
      }
    }
  }
}

TEST_F(HiSparkLogSoftmaxFp32Test, LogSoftmaxAxisFirst3D) {
  int32_t shape[3] = {3, 2, 2};
  std::vector<float> input = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 0.0f, 0.5f, -1.0f, -1.5f};
  std::vector<float> output(input.size(), 0.0f);
  std::vector<float> sum_data(1 * 4, 0.0f);
  LogSoftmax(input.data(), output.data(), sum_data.data(), shape, 3, 0);
  int axis = 0;
  int inner = 2 * 2;
  for (int k = 0; k < inner; ++k) {
    float max_val = input[k];
    for (int j = 1; j < shape[axis]; ++j) {
      max_val = max_val > input[j * inner + k] ? max_val : input[j * inner + k];
    }
    float sum = 0.0f;
    for (int j = 0; j < shape[axis]; ++j) {
      sum += std::exp(input[j * inner + k] - max_val);
    }
    if (!(sum > 0.0f)) {
      FAIL() << "Invalid reference softmax denominator";
    }
    float log_sum = std::log(sum);
    for (int j = 0; j < shape[axis]; ++j) {
      ASSERT_NEAR(output[j * inner + k], input[j * inner + k] - max_val - log_sum, 1e-4f)
        << "inner " << k << " j " << j;
    }
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
