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
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/reverse_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReverseFp32Test : public ::testing::Test {
 public:
  HiSparkReverseFp32Test() {}
};

namespace {
void RefReverse(const std::vector<float> &input, std::vector<float> *output, const std::vector<int> &shape,
                const std::vector<int> &axis) {
  int elem_size = static_cast<int>(input.size());
  std::vector<int> strides(REVERSE_SHAPE_MAX_SIZE, 1);
  std::vector<int> in_count(REVERSE_SHAPE_MAX_SIZE, 1);
  int num_axis = static_cast<int>(axis.size());
  for (int i = 0; i < num_axis; i++) {
    int a = axis[i];
    strides[i] = 1;
    for (int j = a + 1; j < static_cast<int>(shape.size()); j++) {
      strides[i] *= shape[j];
    }
    in_count[i] = shape[a];
  }
  for (int i = 0; i < elem_size; i++) {
    int tmp = i;
    for (int j = 0; j < num_axis; j++) {
      int C = in_count[j];
      int out = tmp / (C * strides[j]);
      int in = tmp / strides[j] - out * C;
      int m = tmp % strides[j];
      tmp = out * C * strides[j] + strides[j] * (C - 1 - in) + m;
    }
    (*output)[tmp] = input[i];
  }
}
}  // namespace

TEST_F(HiSparkReverseFp32Test, ReverseByIdx) {
  int elem = 6;
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<int32_t> index = {5, 4, 3, 2, 1, 0};
  std::vector<float> output(elem, 0.0f);
  int ret = Reverse(input.data(), output.data(), elem, index.data());
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < elem; ++i) {
    ASSERT_FLOAT_EQ(output[i], input[elem - 1 - i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseFp32Test, ReverseByIdxIdentity) {
  int elem = 5;
  std::vector<float> input = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f};
  std::vector<int32_t> index = {0, 1, 2, 3, 4};
  std::vector<float> output(elem, 0.0f);
  Reverse(input.data(), output.data(), elem, index.data());
  for (int i = 0; i < elem; ++i) {
    ASSERT_FLOAT_EQ(output[i], input[i]);
  }
}

TEST_F(HiSparkReverseFp32Test, DoReverseLastAxis) {
  std::vector<int> shape = {2, 3};
  std::vector<int> axis = {1};
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> output(6, 0.0f);
  DoReverseFp32(input.data(), output.data(), 6, shape.data(), 2, axis.data(), 1);
  std::vector<float> ref(6, 0.0f);
  RefReverse(input, &ref, shape, axis);
  for (int i = 0; i < 6; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseFp32Test, DoReverseFirstAxis) {
  std::vector<int> shape = {2, 3};
  std::vector<int> axis = {0};
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> output(6, 0.0f);
  DoReverseFp32(input.data(), output.data(), 6, shape.data(), 2, axis.data(), 1);
  std::vector<float> ref(6, 0.0f);
  RefReverse(input, &ref, shape, axis);
  for (int i = 0; i < 6; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseFp32Test, DoReverse3DTwoAxis) {
  std::vector<int> shape = {2, 2, 3};
  std::vector<int> axis = {0, 2};
  int n = 12;
  std::vector<float> input(n);
  for (int i = 0; i < n; ++i) {
    input[i] = static_cast<float>(i);
  }
  std::vector<float> output(n, 0.0f);
  DoReverseFp32(input.data(), output.data(), n, shape.data(), 3, axis.data(), 2);
  std::vector<float> ref(n, 0.0f);
  RefReverse(input, &ref, shape, axis);
  for (int i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseFp32Test, DoReverse1D) {
  std::vector<int> shape = {5};
  std::vector<int> axis = {0};
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::vector<float> output(5, 0.0f);
  DoReverseFp32(input.data(), output.data(), 5, shape.data(), 1, axis.data(), 1);
  std::vector<float> ref(5, 0.0f);
  RefReverse(input, &ref, shape, axis);
  for (int i = 0; i < 5; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkReverseFp32Test, DoReverseSingleElement) {
  std::vector<int> shape = {1, 2};
  std::vector<int> axis = {0};
  std::vector<float> input = {8.0f, 9.0f};
  std::vector<float> output(2, 0.0f);
  DoReverseFp32(input.data(), output.data(), 2, shape.data(), 2, axis.data(), 1);
  std::vector<float> ref(2, 0.0f);
  RefReverse(input, &ref, shape, axis);
  for (int i = 0; i < 2; ++i) {
    ASSERT_FLOAT_EQ(output[i], ref[i]);
  }
}

TEST_F(HiSparkReverseFp32Test, ReverseByIdxPermutation) {
  int elem = 4;
  std::vector<float> input = {10.0f, 20.0f, 30.0f, 40.0f};
  // Destination indices for the source order [3, 1, 0, 2].
  std::vector<int32_t> index = {2, 1, 3, 0};
  std::vector<float> output(elem, 0.0f);
  Reverse(input.data(), output.data(), elem, index.data());
  ASSERT_FLOAT_EQ(output[0], 40.0f);
  ASSERT_FLOAT_EQ(output[1], 20.0f);
  ASSERT_FLOAT_EQ(output[2], 10.0f);
  ASSERT_FLOAT_EQ(output[3], 30.0f);

  index = {3, 1, 0, 2};
  Reverse(input.data(), output.data(), elem, index.data());
  const std::vector<float> expected = {30.0f, 20.0f, 40.0f, 10.0f};
  ASSERT_EQ(output, expected);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
