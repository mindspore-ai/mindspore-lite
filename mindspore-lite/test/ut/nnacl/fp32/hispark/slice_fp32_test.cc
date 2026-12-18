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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>
#include "nnacl_c/base/slice_base.h"
#include "nnacl_c/errorcode.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkSliceFp32Test : public ::testing::Test {};

TEST_F(HiSparkSliceFp32Test, Slice_01) {
  std::vector<float> input_x = {0.000000,  1.000000,  2.000000,  3.000000,  4.000000,  5.000000,  6.000000,  7.000000,
                                8.000000,  9.000000,  10.000000, 11.000000, 12.000000, 13.000000, 14.000000, 15.000000,
                                16.000000, 17.000000, 18.000000, 19.000000, 20.000000, 21.000000, 22.000000, 23.000000,
                                24.000000, 25.000000, 26.000000, 27.000000, 28.000000, 29.000000, 30.000000, 31.000000,
                                32.000000, 33.000000, 34.000000, 35.000000, 36.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> benchmark = {
    7.000000,  8.000000,  9.000000,  12.000000, 13.000000, 14.000000,
    27.000000, 28.000000, 29.000000, 32.000000, 33.000000, 34.000000,
  };
  std::vector<float> output(benchmark.size());
  {
    const SliceStruct slice_struct = {
      {}, 4, {0, 0, 0, 0, 0, 0, 1, 2}, {1, 1, 1, 1, 1, 2, 2, 3}, {1, 1, 1, 1, 1, 2, 4, 5}, {1, 1, 1, 1, 1, 2, 3, 5}, 8};
    DoSliceNoParallel(input_x.data(), output.data(), &slice_struct, 4);
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}

TEST_F(HiSparkSliceFp32Test, Slice_02) {
  std::vector<float> input_x = {0.000000,  1.000000,  2.000000,  3.000000,  4.000000,  5.000000,  6.000000,  7.000000,
                                8.000000,  9.000000,  10.000000, 11.000000, 12.000000, 13.000000, 14.000000, 15.000000,
                                16.000000, 17.000000, 18.000000, 19.000000, 20.000000, 21.000000, 22.000000, 23.000000,
                                24.000000, 25.000000, 26.000000, 27.000000, 28.000000, 29.000000, 30.000000, 31.000000,
                                32.000000, 33.000000, 34.000000, 35.000000, 36.000000, 37.000000, 38.000000, 39.000000};
  std::vector<float> benchmark = {
    7.000000,  8.000000,  9.000000,  12.000000, 13.000000, 14.000000,
    27.000000, 28.000000, 29.000000, 32.000000, 33.000000, 34.000000,
  };
  std::vector<float> output(benchmark.size());
  {
    SliceStruct slice_struct = {
      {}, 4, {0, 0, 0, 0, 0, 0, 1, 2}, {1, 1, 1, 1, 1, 2, 2, 3}, {1, 1, 1, 1, 1, 2, 4, 5}, {1, 1, 1, 1, 1, 2, 3, 5}, 8};
    DoSlice(input_x.data(), output.data(), &slice_struct, 0, 1, sizeof(float));
  }
  ASSERT_TRUE(compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999));
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
