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
#include <vector>
#include <cstdint>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/one_hot_fp32.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkOneHotFp32Test : public ::testing::Test {
 public:
  HiSparkOneHotFp32Test() {}
};

namespace {
int RunOneHot(const int32_t *indices, float on, float off, float *output, int outer, int inner, int depth,
              bool support_neg_index, int tid, int threads) {
  OneHotStruct param = {};
  param.outer_size_ = outer;
  param.inner_size_ = inner;
  param.depth_ = depth;
  param.support_neg_index_ = support_neg_index;
  return OneHotToFp32(indices, on, off, output, &param, tid, threads);
}
void CheckOneHot(const std::vector<int32_t> &indices, float on_value, float off_value, int outer, int inner, int depth,
                 bool support_neg_index, int tid, int thread_num) {
  std::vector<float> output(static_cast<size_t>(outer) * depth * inner, off_value);
  int ret = RunOneHot(indices.data(), on_value, off_value, output.data(), outer, inner, depth, support_neg_index, tid,
                      thread_num);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = tid; i < outer; i += thread_num) {
    for (int k = 0; k < depth; ++k) {
      for (int j = 0; j < inner; ++j) {
        int index = indices[i * inner + j];
        if (support_neg_index && index < 0) {
          index += depth;
        }
        float expect = (index == k) ? on_value : off_value;
        ASSERT_FLOAT_EQ(output[(i * depth + k) * inner + j], expect) << "outer " << i << " k " << k << " j " << j;
      }
    }
  }
  // threads not covering outer index keep off_value default
  for (int i = 0; i < outer; ++i) {
    if (i % thread_num != tid) {
      for (int k = 0; k < depth; ++k) {
        for (int j = 0; j < inner; ++j) {
          ASSERT_FLOAT_EQ(output[(i * depth + k) * inner + j], off_value);
        }
      }
    }
  }
}
}  // namespace

TEST_F(HiSparkOneHotFp32Test, OneHotBasic) {
  int outer = 2, inner = 1, depth = 3;
  std::vector<int32_t> indices = {1, 2};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 0, 1);
}

TEST_F(HiSparkOneHotFp32Test, OneHotInnerSize) {
  int outer = 2, inner = 2, depth = 4;
  std::vector<int32_t> indices = {0, 3, 2, 1};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 0, 1);
}

TEST_F(HiSparkOneHotFp32Test, OneHotMultiThread) {
  int outer = 6, inner = 1, depth = 3;
  std::vector<int32_t> indices = {0, 1, 2, 2, 1, 0};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 0, 2);
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 1, 2);
}

TEST_F(HiSparkOneHotFp32Test, OneHotNegIndex) {
  int outer = 2, inner = 1, depth = 3;
  std::vector<int32_t> indices = {-1, -2};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, true, 0, 1);
}

TEST_F(HiSparkOneHotFp32Test, OneHotOnOffValue) {
  int outer = 1, inner = 2, depth = 2;
  std::vector<int32_t> indices = {1, 0};
  CheckOneHot(indices, 0.5f, -1.0f, outer, inner, depth, false, 0, 1);
}

TEST_F(HiSparkOneHotFp32Test, OneHotDepthOne) {
  int outer = 3, inner = 1, depth = 1;
  std::vector<int32_t> indices = {0, 0, 0};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 0, 1);
}

TEST_F(HiSparkOneHotFp32Test, OneHotNullIndices) {
  int outer = 2, inner = 1, depth = 2;
  std::vector<float> output(outer * depth * inner, 0.0f);
  ASSERT_EQ(RunOneHot(nullptr, 1.0f, 0.0f, output.data(), outer, inner, depth, false, 0, 1), NNACL_NULL_PTR);
  std::vector<int32_t> indices = {0, 1};
  ASSERT_EQ(RunOneHot(indices.data(), 1.0f, 0.0f, nullptr, outer, inner, depth, false, 0, 1), NNACL_NULL_PTR);
}

TEST_F(HiSparkOneHotFp32Test, OneHotZeroThreadNum) {
  std::vector<int32_t> indices = {0, 1};
  std::vector<float> output(4, 0.0f);
  ASSERT_EQ(RunOneHot(indices.data(), 1.0f, 0.0f, output.data(), 2, 1, 2, false, 0, 0), NNACL_PARAM_INVALID);
}

TEST_F(HiSparkOneHotFp32Test, OneHotThreadNumGreaterThanOuter) {
  int outer = 3, inner = 1, depth = 2;
  std::vector<int32_t> indices = {0, 1, 0};
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 0, 5);
  CheckOneHot(indices, 1.0f, 0.0f, outer, inner, depth, false, 3, 5);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
