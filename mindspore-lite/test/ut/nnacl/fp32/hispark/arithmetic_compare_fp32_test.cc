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
#include "nnacl_c/fp32/arithmetic_compare_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArithmeticCompareFp32Test : public ::testing::Test {
 public:
  HiSparkArithmeticCompareFp32Test() {}
};

// equal: fp32
TEST_F(HiSparkArithmeticCompareFp32Test, ElementEqualFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 0, 0, 1};
  int ret = ElementEqualFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptEqualFp32FirstScalar) {
  const float input0[] = {1.0f};
  const float input1[] = {1.0f, 2.0f, 1.0f};
  const float input2[] = {1.0f, 2.0f, 1.0f};
  const float input3[] = {1.0f};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {1, 0, 1};
  int ret = ElementOptEqualFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
  ret = ElementOptEqualFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// equal: bool
TEST_F(HiSparkArithmeticCompareFp32Test, ElementEqualBool) {
  const bool input0[] = {true, false, true, false};
  const bool input1[] = {true, true, false, false};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 0, 0, 1};
  int ret = ElementEqualBool(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// equal: int32
TEST_F(HiSparkArithmeticCompareFp32Test, ElementEqualInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 0, 1, 0};
  int ret = ElementEqualInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptEqualInt32) {
  const int32_t input0[] = {1};
  const int32_t input1[] = {1, 2, 1};
  const int32_t input2[] = {1, 2, 1};
  const int32_t input3[] = {1};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {1, 0, 1};
  int ret = ElementOptEqualInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
  ret = ElementOptEqualInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// not equal: fp32
TEST_F(HiSparkArithmeticCompareFp32Test, ElementNotEqualFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 1, 1, 0};
  int ret = ElementNotEqualFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptNotEqualFp32) {
  const float input0[] = {1.0f};
  const float input1[] = {1.0f, 2.0f, 1.0f};
  const float input2[] = {1.0f, 2.0f, 1.0f};
  const float input3[] = {1.0f};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {0, 1, 0};
  int ret = ElementOptNotEqualFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
  ret = ElementOptNotEqualFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// not equal: bool
TEST_F(HiSparkArithmeticCompareFp32Test, ElementNotEqualBool) {
  const bool input0[] = {true, false, true, false};
  const bool input1[] = {true, true, false, false};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 1, 1, 0};
  int ret = ElementNotEqualBool(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// not equal: int32 / int64
TEST_F(HiSparkArithmeticCompareFp32Test, ElementNotEqualInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 1, 0, 1};
  int ret = ElementNotEqualInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptNotEqualInt32) {
  const int32_t input0[] = {1};
  const int32_t input1[] = {1, 2, 1};
  const int32_t input2[] = {1, 2, 1};
  const int32_t input3[] = {1};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {0, 1, 0};
  int ret = ElementOptNotEqualInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
  ret = ElementOptNotEqualInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementNotEqualInt64) {
  const int64_t input0[] = {5, 6, 7};
  const int64_t input1[] = {5, 7, 7};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {0, 1, 0};
  int ret = ElementNotEqualInt64(input0, input1, output, 3);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptNotEqualInt64) {
  const int64_t input0[] = {5};
  const int64_t input1[] = {5, 6, 5};
  const int64_t input2[] = {5, 6, 5};
  const int64_t input3[] = {5};
  uint8_t output[3] = {0};
  const uint8_t benchmark[] = {0, 1, 0};
  int ret = ElementOptNotEqualInt64(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
  ret = ElementOptNotEqualInt64(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

// less
TEST_F(HiSparkArithmeticCompareFp32Test, ElementLessFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 1, 0, 0};
  int ret = ElementLessFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptLessFp32) {
  const float input0[] = {0.5f};
  const float input1[] = {1.0f, 0.5f, 2.0f};
  const float input2[] = {1.0f, 0.5f, 0.3f};
  const float input3[] = {1.0f};
  uint8_t output[3] = {0};
  const uint8_t benchmark012[] = {1, 0, 1};
  const uint8_t benchmark210[] = {0, 1, 1};
  int ret = ElementOptLessFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark012[i]);
  }
  ret = ElementOptLessFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark210[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementLessInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 0, 0, 1};
  int ret = ElementLessInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptLessInt32) {
  const int32_t input0[] = {1};
  const int32_t input1[] = {2, 1, 3};
  const int32_t input2[] = {1, 0, 2};
  const int32_t input3[] = {1};
  uint8_t output[3] = {0};
  int ret = ElementOptLessInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark0[] = {1, 0, 1};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptLessInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark1[] = {0, 1, 0};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

// less equal
TEST_F(HiSparkArithmeticCompareFp32Test, ElementLessEqualFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 1, 0, 1};
  int ret = ElementLessEqualFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptLessEqualFp32) {
  const float input0[] = {0.5f};
  const float input1[] = {1.0f, 0.5f, 2.0f};
  const float input2[] = {1.0f, 0.5f, 0.3f};
  const float input3[] = {0.5f};
  uint8_t output[3] = {0};
  const uint8_t benchmark0[] = {1, 1, 1};
  const uint8_t benchmark1[] = {0, 1, 1};
  int ret = ElementOptLessEqualFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptLessEqualFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementLessEqualInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 0, 1, 1};
  int ret = ElementLessEqualInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptLessEqualInt32) {
  const int32_t input0[] = {1};
  const int32_t input1[] = {2, 1, 3};
  const int32_t input2[] = {2, 0, 2};
  const int32_t input3[] = {1};
  uint8_t output[3] = {0};
  int ret = ElementOptLessEqualInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark0[] = {1, 1, 1};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptLessEqualInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark1[] = {0, 1, 0};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

// greater
TEST_F(HiSparkArithmeticCompareFp32Test, ElementGreaterFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 0, 1, 0};
  int ret = ElementGreaterFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptGreaterFp32) {
  const float input0[] = {2.0f};
  const float input1[] = {1.0f, 2.0f, 3.0f};
  const float input2[] = {1.0f, 2.0f, 3.0f};
  const float input3[] = {1.0f};
  uint8_t output[3] = {0};
  const uint8_t benchmark0[] = {1, 0, 0};
  const uint8_t benchmark1[] = {0, 1, 1};
  int ret = ElementOptGreaterFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptGreaterFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementGreaterInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {0, 1, 0, 0};
  int ret = ElementGreaterInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptGreaterInt32) {
  const int32_t input0[] = {2};
  const int32_t input1[] = {1, 2, 3};
  const int32_t input2[] = {1, 2, 3};
  const int32_t input3[] = {1};
  uint8_t output[3] = {0};
  int ret = ElementOptGreaterInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark0[] = {1, 0, 0};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptGreaterInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark1[] = {0, 1, 1};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

// greater equal
TEST_F(HiSparkArithmeticCompareFp32Test, ElementGreaterEqualFp32) {
  const float input0[] = {1.5f, 0.0f, -2.0f, 3.0f};
  const float input1[] = {1.5f, 1.0f, -3.0f, 3.0f};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 0, 1, 1};
  int ret = ElementGreaterEqualFp32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptGreaterEqualFp32) {
  const float input0[] = {2.0f};
  const float input1[] = {1.0f, 2.0f, 3.0f};
  const float input2[] = {1.0f, 3.0f, 2.0f};
  const float input3[] = {2.0f};
  uint8_t output[3] = {0};
  const uint8_t benchmark0[] = {1, 1, 0};
  const uint8_t benchmark1[] = {0, 1, 1};
  int ret = ElementOptGreaterEqualFp32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptGreaterEqualFp32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementGreaterEqualInt32) {
  const int32_t input0[] = {1, 2, 3, 4};
  const int32_t input1[] = {1, 0, 3, 5};
  uint8_t output[4] = {0};
  const uint8_t benchmark[] = {1, 1, 1, 0};
  int ret = ElementGreaterEqualInt32(input0, input1, output, 4);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], benchmark[i]);
  }
}

TEST_F(HiSparkArithmeticCompareFp32Test, ElementOptGreaterEqualInt32) {
  const int32_t input0[] = {2};
  const int32_t input1[] = {1, 2, 3};
  const int32_t input2[] = {1, 3, 2};
  const int32_t input3[] = {2};
  uint8_t output[3] = {0};
  int ret = ElementOptGreaterEqualInt32(input0, input1, output, 3, true);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark0[] = {1, 1, 0};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark0[i]);
  }
  ret = ElementOptGreaterEqualInt32(input2, input3, output, 3, false);
  ASSERT_EQ(ret, NNACL_OK);
  const uint8_t benchmark1[] = {0, 1, 1};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], benchmark1[i]);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
