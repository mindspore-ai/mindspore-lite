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
#include "nnacl_c/int8/cumsum_int8.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkCumsumInt8Test : public ::testing::Test {
 public:
  HiSparkCumsumInt8Test() {}

 protected:
  // Reference requantize: output = clamp(sum, min, max) when multiplier is 2^30,
  // left_shift=1, right_shift=0 and out_zp=0 (approx identity).
  static int8_t RefRequantize(int32_t sum, const CumsumInt8QuantArg &arg) {
    int32_t v = sum + arg.output_zp_;
    v = v > arg.output_activation_max_ ? arg.output_activation_max_ : v;
    v = v < arg.output_activation_min_ ? arg.output_activation_min_ : v;
    return static_cast<int8_t>(v);
  }

  static CumsumInt8QuantArg MakeArg() {
    CumsumInt8QuantArg arg;
    arg.input_zp_ = 0;
    arg.output_zp_ = 0;
    arg.output_activation_min_ = -128;
    arg.output_activation_max_ = 127;
    arg.multiplier_ = 1073741824;  // 2^30
    arg.left_shift_ = 1;
    arg.right_shift_ = 0;
    return arg;
  }

  static void RefCumsum(const std::vector<int8_t> &input, std::vector<int8_t> *output, int outer_dim, int axis_dim,
                        int inner_dim, int exclusive, const CumsumInt8QuantArg &arg) {
    output->assign(input.size(), 0);
    for (int outer = 0; outer < outer_dim; ++outer) {
      const int outer_offset = outer * axis_dim * inner_dim;
      for (int inner = 0; inner < inner_dim; ++inner) {
        int32_t sum = 0;
        for (int axis = 0; axis < axis_dim; ++axis) {
          const int offset = outer_offset + axis * inner_dim + inner;
          if (exclusive) {
            (*output)[offset] = RefRequantize(sum, arg);
          }
          sum += input[offset] - arg.input_zp_;
          if (!exclusive) {
            (*output)[offset] = RefRequantize(sum, arg);
          }
        }
      }
    }
  }
};

TEST_F(HiSparkCumsumInt8Test, CumsumForward1D) {
  // shape flat [4] treated as outer=1 axis=4 inner=1
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8(input.data(), output.data(), 1, 4, 1, false, &arg);
  std::vector<int8_t> expect = {1, 3, 6, 10};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, CumsumForward2D) {
  // shape {2,3}: rows [1,2,3], [4,5,6], axis over columns
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int8_t> output(6, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8(input.data(), output.data(), 2, 3, 1, false, &arg);
  std::vector<int8_t> expect = {1, 3, 6, 4, 9, 15};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, CumsumExclusive) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8(input.data(), output.data(), 1, 4, 1, true, &arg);
  std::vector<int8_t> expect = {0, 1, 3, 6};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, CumsumReverse) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumReverseInt8(input.data(), output.data(), 1, 4, 1, false, &arg);
  // reversed accumulation from the last element
  std::vector<int8_t> expect = {10, 9, 7, 4};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, CumsumReverseExclusive) {
  std::vector<int8_t> input = {1, 2, 3, 4};
  std::vector<int8_t> output(4, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumReverseInt8(input.data(), output.data(), 1, 4, 1, true, &arg);
  // exclusive reverse: output[i] = sum of elements strictly after i (from right)
  std::vector<int8_t> expect = {9, 7, 4, 0};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, CumsumWithNegatedZp) {
  std::vector<int8_t> input = {0, 10, 20, 30};
  CumsumInt8QuantArg arg = MakeArg();
  arg.input_zp_ = 5;  // each term contributes (x - 5)
  std::vector<int8_t> output(4, 0);
  CumsumInt8(input.data(), output.data(), 1, 4, 1, false, &arg);
  std::vector<int8_t> expect = {-5, 0, 15, 40};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, RuntimeAxisForward) {
  // shape {2,3}, axis=0
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {2, 3};
  std::vector<int8_t> output(6, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8WithRuntimeAxis(input.data(), output.data(), shape.data(), 2, 0, false, false, &arg);
  std::vector<int8_t> expect = {1, 2, 3, 5, 7, 9};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, RuntimeAxisNegativeAxis) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {2, 3};
  std::vector<int8_t> output(6, 0);
  CumsumInt8QuantArg arg = MakeArg();
  // axis=-1 -> axis=1, forward, exclusive=false
  CumsumInt8WithRuntimeAxis(input.data(), output.data(), shape.data(), 2, -1, false, false, &arg);
  std::vector<int8_t> expect = {1, 3, 6, 4, 9, 15};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, RuntimeAxisInvalidShapeNoWrite) {
  std::vector<int8_t> input = {1, 2, 3};
  std::vector<int8_t> output(3, -99);
  CumsumInt8QuantArg arg = MakeArg();
  // null shape -> early return, output untouched
  CumsumInt8WithRuntimeAxis(input.data(), output.data(), nullptr, 1, 0, false, false, &arg);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -99) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, RuntimeAxisOutOfRangeNoWrite) {
  std::vector<int8_t> input = {1, 2, 3};
  std::vector<int> shape = {3};
  std::vector<int8_t> output(3, -99);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8WithRuntimeAxis(input.data(), output.data(), shape.data(), 1, 5, false, false, &arg);
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], -99) << "i = " << i;
  }
}

TEST_F(HiSparkCumsumInt8Test, RuntimeAxisReverse) {
  std::vector<int8_t> input = {1, 2, 3, 4, 5, 6};
  std::vector<int> shape = {2, 3};
  std::vector<int8_t> output(6, 0);
  CumsumInt8QuantArg arg = MakeArg();
  CumsumInt8WithRuntimeAxis(input.data(), output.data(), shape.data(), 2, 1, false, true, &arg);
  std::vector<int8_t> expect = {6, 5, 3, 15, 11, 6};
  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_EQ(output[i], expect[i]) << "i = " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
