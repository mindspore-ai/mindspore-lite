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
#include <cstdint>
#include <vector>
#include "nnacl_c/fp32/cumsum_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkCumsumFp32Test : public ::testing::Test {
 public:
  HiSparkCumsumFp32Test() {}
};

namespace {
void RefCumsum(const float *input, float *output, int out_dim, int axis_dim, int inner_dim, bool exclusive) {
  for (int i = 0; i < out_dim; ++i) {
    const float *in_layer = input + i * axis_dim * inner_dim;
    float *out_layer = output + i * axis_dim * inner_dim;
    for (int j = 0; j < axis_dim; ++j) {
      for (int k = 0; k < inner_dim; ++k) {
        float sum = 0.0f;
        for (int t = 0; t < j; ++t) {
          sum += in_layer[t * inner_dim + k];
        }
        out_layer[j * inner_dim + k] = exclusive ? sum : sum + in_layer[j * inner_dim + k];
      }
    }
  }
}

void RefCumsumReverse(const float *input, float *output, int out_dim, int axis_dim, int inner_dim, bool exclusive) {
  for (int i = 0; i < out_dim; ++i) {
    const float *in_layer = input + i * axis_dim * inner_dim;
    float *out_layer = output + i * axis_dim * inner_dim;
    for (int j = 0; j < axis_dim; ++j) {
      for (int k = 0; k < inner_dim; ++k) {
        float sum = 0.0f;
        for (int t = j + 1; t < axis_dim; ++t) {
          sum += in_layer[t * inner_dim + k];
        }
        out_layer[j * inner_dim + k] = exclusive ? sum : sum + in_layer[j * inner_dim + k];
      }
    }
  }
}

std::vector<float> MakeData(int n) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) {
    v[i] = static_cast<float>(i % 7 - 3) * 0.5f;
  }
  return v;
}
}  // namespace

TEST_F(HiSparkCumsumFp32Test, CumsumBasic) {
  int out_dim = 1, axis_dim = 5, inner_dim = 1;
  std::vector<float> input = MakeData(axis_dim);
  std::vector<float> output(axis_dim, 0.0f);
  Cumsum(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  std::vector<float> ref(axis_dim, 0.0f);
  RefCumsum(input.data(), ref.data(), out_dim, axis_dim, inner_dim, false);
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumExclusive) {
  int out_dim = 1, axis_dim = 5, inner_dim = 1;
  std::vector<float> input = MakeData(axis_dim);
  std::vector<float> output(axis_dim, 0.0f);
  Cumsum(input.data(), output.data(), out_dim, axis_dim, inner_dim, true);
  std::vector<float> ref(axis_dim, 0.0f);
  RefCumsum(input.data(), ref.data(), out_dim, axis_dim, inner_dim, true);
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumInnerDim) {
  int out_dim = 1, axis_dim = 3, inner_dim = 4;
  int n = axis_dim * inner_dim;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  Cumsum(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  std::vector<float> ref(n, 0.0f);
  RefCumsum(input.data(), ref.data(), out_dim, axis_dim, inner_dim, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumOutDim) {
  int out_dim = 2, axis_dim = 3, inner_dim = 2;
  int n = out_dim * axis_dim * inner_dim;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  Cumsum(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  std::vector<float> ref(n, 0.0f);
  RefCumsum(input.data(), ref.data(), out_dim, axis_dim, inner_dim, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumReverseBasic) {
  int out_dim = 1, axis_dim = 5, inner_dim = 1;
  std::vector<float> input = MakeData(axis_dim);
  std::vector<float> output(axis_dim, 0.0f);
  CumsumReverse(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  std::vector<float> ref(axis_dim, 0.0f);
  RefCumsumReverse(input.data(), ref.data(), out_dim, axis_dim, inner_dim, false);
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumReverseExclusive) {
  int out_dim = 1, axis_dim = 4, inner_dim = 2;
  int n = axis_dim * inner_dim;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  CumsumReverse(input.data(), output.data(), out_dim, axis_dim, inner_dim, true);
  std::vector<float> ref(n, 0.0f);
  RefCumsumReverse(input.data(), ref.data(), out_dim, axis_dim, inner_dim, true);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumWithRuntimeAxis) {
  std::vector<int> shape = {2, 3, 4};
  int n = 24;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  CumsumWithRuntimeAxis(input.data(), output.data(), shape.data(), 3, 1, false, false);
  std::vector<float> ref(n, 0.0f);
  RefCumsum(input.data(), ref.data(), 2, 3, 4, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumWithRuntimeAxisNegativeAxis) {
  std::vector<int> shape = {3, 2};
  int n = 6;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  CumsumWithRuntimeAxis(input.data(), output.data(), shape.data(), 2, -1, false, false);
  std::vector<float> ref(n, 0.0f);
  RefCumsum(input.data(), ref.data(), 3, 2, 1, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumWithRuntimeAxisReverse) {
  std::vector<int> shape = {2, 3};
  int n = 6;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  CumsumWithRuntimeAxis(input.data(), output.data(), shape.data(), 2, 1, true, true);
  std::vector<float> ref(n, 0.0f);
  RefCumsumReverse(input.data(), ref.data(), 2, 3, 1, true);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumWithRuntimeAxisBadAxis) {
  std::vector<int> shape = {2, 3};
  int n = 6;
  std::vector<float> input = MakeData(n);
  std::vector<float> output(n, 0.0f);
  CumsumWithRuntimeAxis(input.data(), output.data(), shape.data(), 2, 5, false, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], 0.0f);
  }
  CumsumWithRuntimeAxis(input.data(), output.data(), shape.data(), 2, -3, false, false);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], 0.0f);
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumIntBasic) {
  int out_dim = 1, axis_dim = 5, inner_dim = 1;
  std::vector<int32_t> input = {1, 2, 3, 4, 5};
  std::vector<int32_t> output(axis_dim, 0);
  CumsumInt(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  const int32_t expect[] = {1, 3, 6, 10, 15};
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumIntExclusive) {
  int out_dim = 1, axis_dim = 4, inner_dim = 2;
  std::vector<int32_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> output(8, 0);
  CumsumInt(input.data(), output.data(), out_dim, axis_dim, inner_dim, true);
  const int32_t expect[] = {0, 0, 1, 2, 4, 6, 9, 12};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumReverseInt) {
  int out_dim = 1, axis_dim = 5, inner_dim = 1;
  std::vector<int32_t> input = {1, 2, 3, 4, 5};
  std::vector<int32_t> output(axis_dim, 0);
  CumsumReverseInt(input.data(), output.data(), out_dim, axis_dim, inner_dim, false);
  const int32_t expect[] = {15, 14, 12, 9, 5};
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}

TEST_F(HiSparkCumsumFp32Test, CumsumReverseIntExclusive) {
  int out_dim = 1, axis_dim = 4, inner_dim = 1;
  std::vector<int32_t> input = {1, 2, 3, 4};
  std::vector<int32_t> output(axis_dim, 0);
  CumsumReverseInt(input.data(), output.data(), out_dim, axis_dim, inner_dim, true);
  const int32_t expect[] = {9, 7, 4, 0};
  for (int i = 0; i < axis_dim; ++i) {
    ASSERT_EQ(output[i], expect[i]) << "idx " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
