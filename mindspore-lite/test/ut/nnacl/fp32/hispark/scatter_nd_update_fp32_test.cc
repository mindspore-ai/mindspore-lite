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
#include "nnacl_c/fp32/scatter_nd_update_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterNDUpdateFp32Test : public ::testing::Test {
 public:
  HiSparkScatterNDUpdateFp32Test() {}
};

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateInt32Basic) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {1};
  std::vector<float> updates = {9.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 9.0f, 3.0f, 4.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateInt64Basic) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int64_t> indices = {2};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 8.0f, 4.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateNegativeIndexWraps) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {-1};
  std::vector<float> updates = {7.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 3.0f, 7.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateNegativeIndexMultiDim) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {-1, -1};
  std::vector<float> updates = {6.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {2, 2};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 2,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 3.0f, 6.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateMultiDimUnitSizeGreaterThanOne) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<int32_t> indices = {0, 1};
  std::vector<float> updates = {9.0f, 10.0f};
  std::vector<float> output(8, 0.0f);
  std::vector<int> data_shape = {2, 2, 2};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1, 2};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 3,
                                     indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 2.0f, 9.0f, 10.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateOutOfBoundsLow) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {-5};
  std::vector<float> updates = {9.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateOutOfBoundsHigh) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {4};
  std::vector<float> updates = {9.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateInPlaceOutput) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {5.0f};
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};

  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), data.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {5.0f, 2.0f, 3.0f, 4.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(data[i], expect[i]);
  }
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateNullInputs) {
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1};
  int ret = ScatterNDUpdateFp32Int32(nullptr, nullptr, nullptr, nullptr, data_shape.data(), 1, indices_shape.data(), 2,
                                     updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
  int ret64 = ScatterNDUpdateFp32Int64(nullptr, nullptr, nullptr, nullptr, data_shape.data(), 1, indices_shape.data(),
                                       2, updates_shape.data(), 1);
  ASSERT_EQ(ret64, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateRankMismatch) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {1};
  std::vector<float> updates = {9.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 1};
  std::vector<int> updates_shape = {1, 1};

  // updates_rank = 2 while expected rank is indices_rank - 1 + data_rank - index_depth = 1
  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 2);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterNDUpdateFp32Test, ScatterNDUpdateIndexDepthTooLarge) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {0, 0};
  std::vector<float> updates = {9.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1, 2};
  std::vector<int> updates_shape = {1};

  // index_depth = 2 > data_rank = 1
  int ret = ScatterNDUpdateFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(), 1,
                                     indices_shape.data(), 2, updates_shape.data(), 1);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
