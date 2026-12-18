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
#include "nnacl_c/int8/reverse_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReverseInt8Test : public ::testing::Test {
 public:
  HiSparkReverseInt8Test() {}

 protected:
  // Reference: reverse along given axis by re-assembling output.
  static void RefReverse(const std::vector<int8_t> &input, std::vector<int8_t> *output, const std::vector<int> &shape,
                         const std::vector<int> &axis) {
    int elem_size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
      elem_size *= shape[i];
    }
    output->assign(elem_size, 0);
    std::vector<int> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
      strides[i] = strides[i + 1] * shape[i + 1];
    }
    // iterate over all linear indices
    for (int idx = 0; idx < elem_size; ++idx) {
      std::vector<int> coord(shape.size(), 0);
      int tmp = idx;
      for (size_t d = 0; d < shape.size(); ++d) {
        coord[d] = tmp / strides[d];
        tmp %= strides[d];
      }
      for (size_t a = 0; a < axis.size(); ++a) {
        coord[axis[a]] = shape[axis[a]] - 1 - coord[axis[a]];
      }
      int out_idx = 0;
      for (size_t d = 0; d < shape.size(); ++d) {
        out_idx += coord[d] * strides[d];
      }
      (*output)[out_idx] = input[idx];
    }
  }
};

TEST_F(HiSparkReverseInt8Test, ReverseSingleAxis) {
  // shape {2,3}, reverse axis 1
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {2, 3};
  std::vector<int> axis = {1};
  std::vector<int8_t> output(6, 0);
  DoReverseInt8(input.data(), output.data(), 6, shape.data(), shape.size(), axis.data(), axis.size());
  std::vector<int8_t> expect = {3, 2, 1, 6, 5, 4};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkReverseInt8Test, ReverseAllAxes) {
  // shape {2,3}, reverse axes {0,1} -> full reversal
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {2, 3};
  std::vector<int> axis = {0, 1};
  std::vector<int8_t> output(6, 0);
  DoReverseInt8(input.data(), output.data(), 6, shape.data(), shape.size(), axis.data(), axis.size());
  std::vector<int8_t> expect = {6, 5, 4, 3, 2, 1};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkReverseInt8Test, ReverseAxisZero) {
  // shape {3,2}, reverse axis 0
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {3, 2};
  std::vector<int> axis = {0};
  std::vector<int8_t> output(6, 0);
  DoReverseInt8(input.data(), output.data(), 6, shape.data(), shape.size(), axis.data(), axis.size());
  std::vector<int8_t> expect = {5, 6, 3, 4, 1, 2};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkReverseInt8Test, Reverse3D) {
  // shape {2,2,2}, reverse axis {1}
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> shape = {2, 2, 2};
  std::vector<int> axis = {1};
  std::vector<int8_t> output(8, 0);
  DoReverseInt8(input.data(), output.data(), 8, shape.data(), shape.size(), axis.data(), axis.size());
  std::vector<int8_t> expect = {3, 4, 1, 2, 7, 8, 5, 6};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkReverseInt8Test, ReverseMatchesReference) {
  std::vector<int8_t> input = {10, -5, 33, 127, -128, 0, 7, -9, 12, 55};
  std::vector<int> shape = {2, 5};
  std::vector<int> axis = {0};
  std::vector<int8_t> output(10, 0);
  DoReverseInt8(input.data(), output.data(), 10, shape.data(), shape.size(), axis.data(), axis.size());
  std::vector<int8_t> expect;
  RefReverse(input, &expect, shape, axis);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
