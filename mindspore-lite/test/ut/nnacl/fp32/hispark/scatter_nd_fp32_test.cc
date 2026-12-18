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
#include "nnacl_c/fp32/scatter_nd_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterNDFp32Test : public ::testing::Test {
 public:
  HiSparkScatterNDFp32Test() {}
};

TEST_F(HiSparkScatterNDFp32Test, ScatterNDBasic2D) {
  // index_depth = 1: each unit scatters a block of output_shape[1..] = 3 elements
  std::vector<int32_t> indices = {0, 2};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2, 3};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f, 4.0f, 5.0f, 6.0f};
  for (int i = 0; i < 9; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDAccumulateSameLocation) {
  std::vector<int32_t> indices = {1, 1};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2, 3};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {0.0f, 0.0f, 0.0f, 5.0f, 7.0f, 9.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 9; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDSingleDimOutput) {
  std::vector<int32_t> indices = {2, 0};
  std::vector<float> updates = {10.0f, 20.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> output_shape = {4};
  std::vector<int> indices_shape = {2, 1};
  std::vector<int> updates_shape = {2};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 1,
                               indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {20.0f, 0.0f, 10.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDUnitSizeLargerThanOne) {
  std::vector<int32_t> indices = {0, 0, 0, 1};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> output(8, 0.0f);
  std::vector<int> output_shape = {2, 2, 2};
  std::vector<int> indices_shape = {2, 2};
  std::vector<int> updates_shape = {2, 2};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 3,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDIndexOutOfBoundsHigh) {
  std::vector<int32_t> indices = {3};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1, 3};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDNegativeIndex) {
  std::vector<int32_t> indices = {-1};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1, 3};

  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDUpdatesRankMismatch) {
  std::vector<int32_t> indices = {0, 0};
  std::vector<float> updates = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1, 4};

  // updates_rank = 2 while expected rank is indices_rank - 1 + output_rank - index_depth = 1
  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDNullInputs) {
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1, 3};
  int ret = ScatterNDFp32Int32(nullptr, nullptr, nullptr, output_shape.data(), 2, indices_shape.data(), 2,
                               updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterNDFp32Test, ScatterNDIndexDepthTooLarge) {
  std::vector<int32_t> indices = {0, 0, 0};
  std::vector<float> updates = {1.0f};
  std::vector<float> output(9, 0.0f);
  std::vector<int> output_shape = {3, 3};
  std::vector<int> indices_shape = {1, 3};
  std::vector<int> updates_shape = {1, 1};

  // index_depth = 3 > output_rank = 2
  int ret = ScatterNDFp32Int32(indices.data(), updates.data(), output.data(), output_shape.data(), 2,
                               indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
