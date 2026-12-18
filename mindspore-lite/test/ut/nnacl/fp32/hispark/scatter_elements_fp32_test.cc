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
#include "nnacl_c/fp32/scatter_elements_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkScatterElementsFp32Test : public ::testing::Test {
 public:
  HiSparkScatterElementsFp32Test() {}

 protected:
  static void CheckOutput(const std::vector<float> &output, const std::vector<float> &expect) {
    ASSERT_EQ(output.size(), expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
      ASSERT_EQ(output[i], expect[i]) << "idx " << i;
    }
  }
};

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32Basic1D) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {0, 3};
  std::vector<float> updates = {9.0f, 8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {2};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {9.0f, 2.0f, 3.0f, 8.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NegativeIndexAddsAxisSize) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {-1};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {1.0f, 2.0f, 3.0f, 8.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32MultiDimAxisOne) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<int32_t> indices = {2, 0};
  std::vector<float> updates = {9.0f, 8.0f};
  std::vector<float> output(6, 0.0f);
  std::vector<int> data_shape = {2, 3};
  std::vector<int> indices_shape = {2, 1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 1);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {1.0f, 2.0f, 9.0f, 8.0f, 5.0f, 6.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32DuplicatedIndexLastWins) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {1, 1};
  std::vector<float> updates = {6.0f, 7.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {2};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {1.0f, 7.0f, 3.0f, 4.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32InPlaceDataEqualsOutput) {
  std::vector<float> output = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {0, 2};
  std::vector<float> updates = {9.0f, 8.0f};
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {2};

  int ret = ScatterElementsFp32Int32(output.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {9.0f, 2.0f, 8.0f, 4.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32ZeroDimShape) {
  // shape {0}: data_size and indices_size become 0 so no element is scattered.
  // Real backing arrays are supplied so the null checks in the kernel pass.
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {0};
  std::vector<int> indices_shape = {0};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(output[0], 0.0f);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32IndexOutOfBoundsHigh) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {4};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32IndexOutOfBoundsLow) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> indices = {-5};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32InvalidRankZero) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 0, 0);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32InvalidRankTooLarge) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape(17, 1);
  std::vector<int> indices_shape(17, 1);

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 17, 0);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32InvalidAxisNegative) {
  std::vector<float> data = {1.0f, 2.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(2, 0.0f);
  std::vector<int> data_shape = {2};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, -1);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32InvalidAxisEqRank) {
  std::vector<float> data = {1.0f, 2.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(2, 0.0f);
  std::vector<int> data_shape = {2};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 1);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NegativeDataShape) {
  std::vector<float> data = {1.0f, 2.0f};
  std::vector<int32_t> indices = {0, 1};
  std::vector<float> updates = {8.0f, 9.0f};
  std::vector<float> output(2, 0.0f);
  std::vector<int> data_shape = {2, -1};
  std::vector<int> indices_shape = {2, 1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 0);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NegativeIndicesShape) {
  std::vector<float> data = {1.0f, 2.0f};
  std::vector<int32_t> indices = {0, 1};
  std::vector<float> updates = {8.0f, 9.0f};
  std::vector<float> output(2, 0.0f);
  std::vector<int> data_shape = {2, 1};
  std::vector<int> indices_shape = {2, -1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 0);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32IndicesShapeLargerThanData) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f};
  std::vector<int32_t> indices = {0, 1};
  std::vector<float> updates = {8.0f, 9.0f};
  std::vector<float> output(3, 0.0f);
  std::vector<int> data_shape = {1, 3};
  std::vector<int> indices_shape = {1, 4};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 2, 0);
  ASSERT_EQ(ret, NNACL_PARAM_INVALID);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NullData) {
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(nullptr, indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NullIndices) {
  std::vector<float> data = {1.0f};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), nullptr, updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NullUpdates) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), nullptr, output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NullOutput) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<int> data_shape = {1};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), nullptr, data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32NullDataShape) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), nullptr,
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt32ShapeMulOverflow) {
  std::vector<float> data = {1.0f};
  std::vector<int32_t> indices = {0};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(1, 0.0f);
  std::vector<int> data_shape = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
  std::vector<int> indices_shape = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};

  int ret = ScatterElementsFp32Int32(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 3, 0);
  ASSERT_EQ(ret, NNACL_ERRCODE_MUL_OVERFLOW);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt64Basic1D) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int64_t> indices = {0, 3};
  std::vector<float> updates = {9.0f, 8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {2};

  int ret = ScatterElementsFp32Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {9.0f, 2.0f, 3.0f, 8.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt64NegativeIndex) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int64_t> indices = {-2};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckOutput(output, {1.0f, 2.0f, 8.0f, 4.0f});
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt64OutOfBoundsHigh) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int64_t> indices = {4};
  std::vector<float> updates = {8.0f};
  std::vector<float> output(4, 0.0f);
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int64(data.data(), indices.data(), updates.data(), output.data(), data_shape.data(),
                                     indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkScatterElementsFp32Test, ScatterInt64NullPtr) {
  std::vector<int> data_shape = {4};
  std::vector<int> indices_shape = {1};

  int ret = ScatterElementsFp32Int64(nullptr, nullptr, nullptr, nullptr, data_shape.data(), indices_shape.data(), 1, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
