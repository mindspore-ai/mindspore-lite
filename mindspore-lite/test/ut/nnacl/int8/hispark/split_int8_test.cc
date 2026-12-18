/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include <cmath>
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/split_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/split_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSplitInt8Test : public ::testing::Test {
 public:
  HiSparkSplitInt8Test() {}
};

TEST_F(HiSparkSplitInt8Test, SplitInt8_01) {
  std::vector<int8_t> input = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1, -9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> benchmark1 = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1};
  std::vector<int8_t> benchmark2 = {-9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[2] = {
      4,
      6,
    };
    int split_sizes[2] = {
      2,
      2,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 0, {6, 1}, {0}, 2, 1};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 2, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_02) {
  std::vector<int8_t> input = {10, -7, 7,  3, -7, -10, 10, -7, 5,  0, -7,  -3,
                               -7, -7, -4, 3, -6, -9,  4,  -3, -6, 9, -10, 0};
  std::vector<int8_t> benchmark1 = {10, -7, 10, -7, -7, -7, 4, -3};
  std::vector<int8_t> benchmark2 = {7, 3, -7, -10, 5, 0, -7, -3, -4, 3, -6, -9, -6, 9, -10, 0};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[2] = {
      4,
      6,
    };
    int split_sizes[2] = {
      2,
      4,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 1, {6, 1}, {0}, 2, 4};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 8, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_03) {
  std::vector<int8_t> input = {1,  -7, -10, -7, -6, 5,  -9, 4,  -2, 4,   -2, 2, -8, 2,  7, -4,
                               -6, 4,  4,   0,  -6, -6, 5,  7,  -4, 2,   0,  1, -2, -2, 7, 3,
                               1,  0,  6,   10, 5,  6,  -1, -8, -3, -10, 6,  1, 8,  -1, 8, -10};
  std::vector<int8_t> benchmark1 = {1, -7, -10, -7, -6, 5, -9, 4, -4, 2, 0, 1, -2, -2, 7, 3};
  std::vector<int8_t> benchmark2 = {-2, 4, -2, 2, -8, 2, 7, -4, 1, 0, 6, 10, 5, 6, -1, -8};
  std::vector<int8_t> benchmark3 = {-6, 4, 4, 0, -6, -6, 5, 7, -3, -10, 6, 1, 8, -1, 8, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  std::vector<int8_t> output3(benchmark3.size());
  {
    int8_t *output_ptrs[3] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    output_ptrs[2] = output3.data();
    const int input_dim[3] = {
      2,
      6,
      4,
    };
    int split_sizes[3] = {
      2,
      2,
      2,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 3, split_sizes, 1, {24, 4, 1}, {0}, 3, 2};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 6, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
  bool equality3 = compare_arrays(output3.data(), benchmark3.data(), output3.size(), 0.1, 0.99999);
  ASSERT_EQ(equality3, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_04) {
  std::vector<int8_t> input = {-5, -2, 10, 9,  8,   1,  6,  1,  -8, -2, -10, -8, 5, -8, -8, 8,
                               -2, 6,  -8, 1,  1,   10, -2, -2, 2,  -9, -9,  6,  6, 7,  -5, -10,
                               6,  2,  6,  -4, -10, 8,  -3, -1, 5,  6,  -7,  -6, 8, 4,  -5, -7};
  std::vector<int8_t> benchmark1 = {-5, -2, 8, 1, -8, -2, 5, -8, -2, 6, 1, 10, 2, -9, 6, 7, 6, 2, -10, 8, 5, 6, 8, 4};
  std::vector<int8_t> benchmark2 = {10, 9, 6,  1,   -10, -8, -8, 8,  -8, 1,  -2, -2,
                                    -9, 6, -5, -10, 6,   -4, -3, -1, -7, -6, -5, -7};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[3] = {
      2,
      6,
      4,
    };
    int split_sizes[2] = {
      2,
      2,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 2, {24, 4, 1}, {0}, 3, 12};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 24, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_05) {
  std::vector<int8_t> input = {-3, -4, -3, -2, -2,  9,  6,  6,   -3, -3, 3,  7,  8,  8,  1,  -9, 10,  -2, -1, 8,   -1,
                               -9, 6,  -1, -8, -10, -8, 4,  7,   -6, -7, 10, -5, -1, -4, 5,  -9, 9,   1,  0,  0,   1,
                               -1, 3,  -6, -7, -6,  2,  9,  -9,  10, 10, 1,  -8, -8, 6,  -1, 6,  -9,  -6, 6,  5,   -4,
                               -4, 8,  8,  8,  -2,  2,  2,  -10, -6, 10, 3,  -4, 10, 3,  7,  3,  -1,  -2, -9, -3,  6,
                               4,  7,  1,  -1, -8,  4,  -8, -3,  -2, -2, 1,  -2, -8, 9,  1,  10, -2,  -8, 7,  4,   4,
                               8,  -9, 7,  1,  2,   -8, 4,  7,   -7, -4, 10, -4, -1, 4,  -3, -4, -10, 0,  -4, -10, -3,
                               -3, 7,  -4, -4, 2,   8,  4,  -7,  0,  -7, 8,  5,  6,  9,  -5, -3, 8,   -2};
  std::vector<int8_t> benchmark1 = {-3, -4, -3, 8, 8, 1, -8, -10, -8, -9, 9, 1,  9,  -9,  10, 6, 5,  -4,
                                    10, 3,  -4, 4, 7, 1, -8, 9,   1,  1,  2, -8, -4, -10, 0,  4, -7, 0};
  std::vector<int8_t> benchmark2 = {-2, -2, 9,  6,  6,  -3, -9, 10,  -2, -1, 8,  -1, 4,  7,  -6, -7, 10, -5,
                                    0,  0,  1,  -1, 3,  -6, 10, 1,   -8, -8, 6,  -1, -4, 8,  8,  8,  -2, 2,
                                    10, 3,  7,  3,  -1, -2, -1, -8,  4,  -8, -3, -2, 10, -2, -8, 7,  4,  4,
                                    4,  7,  -7, -4, 10, -4, -4, -10, -3, -3, 7,  -4, -7, 8,  5,  6,  9,  -5};
  std::vector<int8_t> benchmark3 = {-3, 3,  7, -9, 6, -1, -1, -4, 5, -7, -6, 2,  6,  -9, -6, 2,  -10, -6,
                                    -9, -3, 6, -2, 1, -2, 8,  -9, 7, -1, 4,  -3, -4, 2,  8,  -3, 8,   -2};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  std::vector<int8_t> output3(benchmark3.size());
  {
    int8_t *output_ptrs[3] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    output_ptrs[2] = output3.data();
    const int input_dim[4] = {
      2,
      6,
      4,
      3,
    };
    int split_sizes[3] = {
      1,
      2,
      1,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 3, split_sizes, 2, {72, 12, 3, 1}, {0}, 4, 12};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 36, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
  bool equality3 = compare_arrays(output3.data(), benchmark3.data(), output3.size(), 0.1, 0.99999);
  ASSERT_EQ(equality3, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_06) {
  std::vector<int8_t> input = {
    -10, 9,  7,  -6, 6,  -10, -4, -4, -8,  6,  2,  -4, 4,  6,  -3,  -2,  5,  -8, 8,  8,   0,   -8, -8,  3, 0,  7, -4,
    5,   6,  -5, 2,  3,  8,   2,  -8, 8,   2,  -6, -3, -7, 8,  -10, -7,  -7, 1,  5,  5,   -10, -8, 7,   1, -4, 4, 9,
    3,   -9, 10, -8, -9, 0,   -7, 2,  -10, -6, 5,  8,  2,  4,  7,   -7,  4,  6,  -7, -10, -3,  -6, -10, 9, 9,  7, 6,
    -5,  -5, 1,  -1, -1, 8,   0,  6,  1,   2,  0,  -2, -5, -4, 6,   -10, 2,  -7, 7,  -4,  -8,  7,  -3,  2, -2, 7, -10};
  std::vector<int8_t> benchmark1 = {-10, -6, -4, 6,  4, -2, 8,  -8, 0, 5,  2,  2, 2, -7, -7,  5, -8, -4,
                                    3,   -8, -7, -6, 2, -7, -7, -6, 9, -5, -1, 0, 2, -5, -10, 7, 7,  -2};
  std::vector<int8_t> benchmark2 = {9,  6,  -4, 2, 6, 5, 8,   -8,  7, 6,  3,  -8, -6, 8,  -7, 5,  7,  4,
                                    -9, -9, 2,  5, 4, 4, -10, -10, 7, -5, -1, 6,  0,  -4, 2,  -4, -3, 7};
  std::vector<int8_t> benchmark3 = {7,  -10, -8,  -4, -3, -8, 0,  3, -4, -5, 8, 8, -3, -10, 1,  -10, 1, 9,
                                    10, 0,   -10, 8,  7,  6,  -3, 9, 6,  1,  8, 1, -2, 6,   -7, -8,  2, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  std::vector<int8_t> output3(benchmark3.size());
  {
    int8_t *output_ptrs[3] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    output_ptrs[2] = output3.data();
    const int input_dim[4] = {
      2,
      6,
      3,
      3,
    };
    int split_sizes[3] = {
      1,
      1,
      1,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 3, split_sizes, 3, {54, 9, 3, 1}, {0}, 4, 36};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 108, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 0.1, 0.99999);
  ASSERT_EQ(equality2, true);
  bool equality3 = compare_arrays(output3.data(), benchmark3.data(), output3.size(), 0.1, 0.99999);
  ASSERT_EQ(equality3, true);
}

TEST_F(HiSparkSplitInt8Test, SplitInt8_07) {
  std::vector<int8_t> input = {
    0,  3,  -2,  10, 8,   2,   -5,  -5, 7,  8,  -6, 2,  -10, 8,  -7, -4, -9,  -4, -6,  5,   5,  -2,  -7, -2,
    -1, -6, 2,   -6, -5,  -3,  3,   -9, 3,  -4, 1,  10, 3,   -5, 10, 0,  -8,  -7, -1,  6,   -8, -10, -2, -5,
    -5, -7, -8,  -3, 8,   -7,  -8,  -5, -3, 7,  4,  -6, -4,  -5, -3, -8, 0,   0,  2,   5,   0,  5,   7,  -7,
    1,  9,  -5,  5,  3,   -1,  -2,  -2, 1,  5,  1,  -3, 6,   -1, -4, 7,  -10, -8, 8,   -10, -1, -7,  -8, -3,
    4,  5,  6,   3,  -8,  -9,  0,   6,  1,  -7, -7, -5, -10, -9, 8,  -1, 0,   8,  6,   -1,  -7, -9,  2,  9,
    7,  7,  -10, 2,  -10, -10, -10, -8, 7,  2,  -3, 0,  9,   4,  5,  9,  -10, 0,  -10, -9,  5,  -2,  -2, 8};
  std::vector<int8_t> benchmark1 = {
    0,  3,  -2,  10, 8,   2,   -5,  -5, 7,  8,  -6, 2,  -10, 8,  -7, -4, -9,  -4, -6,  5,   5,  -2,  -7, -2,
    -1, -6, 2,   -6, -5,  -3,  3,   -9, 3,  -4, 1,  10, 3,   -5, 10, 0,  -8,  -7, -1,  6,   -8, -10, -2, -5,
    -5, -7, -8,  -3, 8,   -7,  -8,  -5, -3, 7,  4,  -6, -4,  -5, -3, -8, 0,   0,  2,   5,   0,  5,   7,  -7,
    1,  9,  -5,  5,  3,   -1,  -2,  -2, 1,  5,  1,  -3, 6,   -1, -4, 7,  -10, -8, 8,   -10, -1, -7,  -8, -3,
    4,  5,  6,   3,  -8,  -9,  0,   6,  1,  -7, -7, -5, -10, -9, 8,  -1, 0,   8,  6,   -1,  -7, -9,  2,  9,
    7,  7,  -10, 2,  -10, -10, -10, -8, 7,  2,  -3, 0,  9,   4,  5,  9,  -10, 0,  -10, -9,  5,  -2,  -2, 8};
  std::vector<int8_t> output1(benchmark1.size());
  {
    int8_t *output_ptrs[1] = {};
    output_ptrs[0] = output1.data();
    const int input_dim[4] = {
      2,
      6,
      4,
      3,
    };
    int split_sizes[1] = {
      2,
    };
    const SplitParameter split_param = {{"", 145, 1, 0}, 1, split_sizes, 0, {72, 12, 3, 1}, {0}, 4, 1};
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 1, &split_param), NNACL_OK);
  }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 0.1, 0.99999);
  ASSERT_EQ(equality1, true);
}
TEST_F(HiSparkSplitInt8Test, SplitInt8_test03) {
  std::vector<int8_t> input = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1, -9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> benchmark1 = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1};
  std::vector<int8_t> benchmark2 = {-9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[2] = {
      4,
      6,
    };
    int split_sizes[2] = {
      2,
      2,
    };
    SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 0, {6, 1}, {0}, 2, 1};
    split_param.quant_arg_.in_args_.scale_ = 1.0;
    split_param.quant_arg_.in_args_.zp_ = -1;
    for (int i = 0; i < split_param.num_split_; ++i) {
      split_param.quant_arg_.out_args_[i].scale_ = 2.0f;
      split_param.quant_arg_.out_args_[i].zp_ = 2;
    }
    split_param.quant_arg_.output_activation_max_ = 4;
    split_param.quant_arg_.output_activation_min_ = -3;
    // Offset 1 starts at the second output of this two-way split.
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 1, 1, &split_param), NNACL_OK);
    EXPECT_EQ(output1, std::vector<int8_t>(benchmark1.size(), 0));
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 1, &split_param), NNACL_OK);
  }
  for (size_t i = 0; i < input.size(); ++i) {
    const int value = static_cast<int>(std::round((input[i] - (-1)) / 2.0f)) + 2;
    const auto actual = i < output1.size() ? output1[i] : output2[i - output1.size()];
    EXPECT_EQ(actual, std::clamp(value, -3, 4));
  }
}
TEST_F(HiSparkSplitInt8Test, SplitInt8_test02) {
  std::vector<int8_t> input = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1, -9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> benchmark1 = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1};
  std::vector<int8_t> benchmark2 = {-9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[2] = {
      4,
      6,
    };
    int split_sizes[2] = {
      2,
      2,
    };
    SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 0, {6, 1}, {0}, 2, 1};
    split_param.quant_arg_.in_args_.scale_ = 1.0;
    split_param.quant_arg_.in_args_.zp_ = -100;
    for (int i = 0; i < split_param.num_split_; ++i) {
      split_param.quant_arg_.out_args_[i].scale_ = 1.0f;
      split_param.quant_arg_.out_args_[i].zp_ = 0;
    }
    split_param.quant_arg_.output_activation_max_ = 100;
    split_param.quant_arg_.output_activation_min_ = -128;
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 2, &split_param), NNACL_OK);
  }
  for (size_t i = 0; i < input.size(); ++i) {
    const int value = static_cast<int>(std::round((input[i] - (-100)) / 1.0f)) + 0;
    const auto actual = i < output1.size() ? output1[i] : output2[i - output1.size()];
    EXPECT_EQ(actual, std::clamp(value, -128, 100));
  }
}
TEST_F(HiSparkSplitInt8Test, SplitInt8_test) {
  std::vector<int8_t> input = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1, -9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> benchmark1 = {-6, -10, 7, 6, 9, 7, -8, 4, -10, -7, 8, 1};
  std::vector<int8_t> benchmark2 = {-9, 5, -8, 1, -8, -7, -6, -6, 6, 2, 5, -10};
  std::vector<int8_t> output1(benchmark1.size());
  std::vector<int8_t> output2(benchmark2.size());
  {
    int8_t *output_ptrs[2] = {};
    output_ptrs[0] = output1.data();
    output_ptrs[1] = output2.data();
    const int input_dim[2] = {
      4,
      6,
    };
    int split_sizes[2] = {
      2,
      2,
    };
    SplitParameter split_param = {{"", 145, 1, 0}, 2, split_sizes, 0, {6, 1}, {0}, 2, 1};
    split_param.quant_arg_.in_args_.scale_ = 1.0;
    split_param.quant_arg_.in_args_.zp_ = 1;
    for (int i = 0; i < split_param.num_split_; ++i) {
      split_param.quant_arg_.out_args_[i].scale_ = 1.0f;
      split_param.quant_arg_.out_args_[i].zp_ = 0;
    }
    split_param.quant_arg_.output_activation_max_ = 127;
    split_param.quant_arg_.output_activation_min_ = -128;
    ASSERT_EQ(Int8DoSplit(input.data(), output_ptrs, input_dim, 0, 2, &split_param), NNACL_OK);
  }
  for (size_t i = 0; i < input.size(); ++i) {
    const int value = static_cast<int>(std::round((input[i] - (1)) / 1.0f)) + 0;
    const auto actual = i < output1.size() ? output1[i] : output2[i - output1.size()];
    EXPECT_EQ(actual, std::clamp(value, -128, 127));
  }
}
TEST_F(HiSparkSplitInt8Test, SplitInt8_quant_01) {
  std::vector<float> input = {-5.0, 3.1550417, 3.3888218, 5.0};
  std::vector<float> benchmark1 = {-5.0, 3.1550417};
  std::vector<float> benchmark2 = {3.3888218, 5.0};
  std::vector<int8_t> input_int8(input.size());
  std::vector<int8_t> output1_int8(benchmark1.size());
  std::vector<int8_t> output2_int8(benchmark2.size());
  std::vector<float> output1(output1_int8.size());
  std::vector<float> output2(output2_int8.size());
  { DoQuantizeFp32ToInt8(input.data(), input_int8.data(), 0.03921568766236305237, 0, 4, -128, 127); }
  {
    int8_t *outputPtrs[2] = {};
    outputPtrs[0] = output1_int8.data();
    outputPtrs[1] = output2_int8.data();
    const int inputDim[1] = {4};
    int splitSizes[2] = {2, 2};
    const SplitParameter split_param = {{"", 145, 1, 0}, 2, splitSizes, 0, {1}, {0}, 1, 1};
    ASSERT_EQ(Int8DoSplit(input_int8.data(), outputPtrs, inputDim, 0, 2, &split_param), NNACL_OK);
  }
  { DoDequantizeInt8ToFp32(output1_int8.data(), output1.data(), 0.03920660912990570068, 0, 2); }
  { DoDequantizeInt8ToFp32(output2_int8.data(), output2.data(), 0.03920660912990570068, 0, 2); }
  bool equality1 = compare_arrays(output1.data(), benchmark1.data(), output1.size(), 1, 0.99);
  ASSERT_EQ(equality1, true);
  bool equality2 = compare_arrays(output2.data(), benchmark2.data(), output2.size(), 1, 0.99);
  ASSERT_EQ(equality2, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
