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
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>
#include "nnacl_c/base/cast_base.h"
#include "nnacl_c/fp32/add_fp32.h"
#include "nnacl_c/errorcode.h"
#include "ut/nnacl/hispark_compare.h"

namespace mindspore {
namespace hispark {
namespace {
class HiSparkCastBaseTest : public ::testing::Test {};
#ifdef ENABLE_FP16
using HalfStorage = float16_t;
#else
using HalfStorage = uint16_t;
#endif

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_int32) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int32_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> output(benchmark.size());
  Float32ToInt32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_bool) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<uint8_t> benchmark = {true, true, true, true, true, true, true, true, true, true, true, true,
                                    true, true, true, true, true, true, true, true, true, true, true, true};
  std::array<bool, 24> output{};
  Float32ToBool(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_uint8) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<uint8_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<uint8_t> output(benchmark.size());
  Float32ToUint8(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_int16) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int16_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int16_t> output(benchmark.size());
  Float32ToInt16(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_int64) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int64_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int64_t> output(benchmark.size());
  Float32ToInt64(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_bool_to_fp32) {
  std::array<bool, 24> input = {true, true, true, true, true, true, true, true, true, true, true, true,
                                true, true, true, true, true, true, true, true, true, true, true, false};
  std::vector<float> benchmark = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0};
  std::vector<float> output(benchmark.size());
  BoolToFloat32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_uint8_to_fp32) {
  std::vector<uint8_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<float> benchmark = {3.0, 9.0, 7.0, 5.0, 1.0, 1.0, 0.0, 8.0, 6.0, 7.0, 0.0, 9.0,
                                  8.0, 2.0, 1.0, 1.0, 3.0, 5.0, 4.0, 2.0, 6.0, 1.0, 2.0, 3.0};
  std::vector<float> output(benchmark.size());
  Uint8ToFloat32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int32_to_fp32) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<float> benchmark = {3.0, 9.0, 7.0, 5.0, 1.0, 1.0, 0.0, 8.0, 6.0, 7.0, 0.0, 9.0,
                                  8.0, 2.0, 1.0, 1.0, 3.0, 5.0, 4.0, 2.0, 6.0, 1.0, 2.0, 3.0};
  std::vector<float> output(benchmark.size());
  Int32ToFloat32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int64_to_fp32) {
  std::vector<int64_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<float> benchmark = {3.0, 9.0, 7.0, 5.0, 1.0, 1.0, 0.0, 8.0, 6.0, 7.0, 0.0, 9.0,
                                  8.0, 2.0, 1.0, 1.0, 3.0, 5.0, 4.0, 2.0, 6.0, 1.0, 2.0, 3.0};
  std::vector<float> output(benchmark.size());
  Int64ToFloat32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_bool_to_int32) {
  std::array<bool, 24> input = {true, true, true, true, true, true, true, true, true, true, true, true,
                                true, true, true, true, true, true, true, true, true, true, true, false};
  std::vector<int32_t> benchmark = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
  std::vector<int32_t> output(benchmark.size());
  BoolToInt32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int32_to_int64) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int64_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int64_t> output(benchmark.size());
  Int32ToInt64(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int64_to_int32) {
  std::vector<int64_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> output(benchmark.size());
  Int64ToInt32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_fp16) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  const std::vector<uint16_t> benchmark = {0x437e, 0x48c1, 0x4752, 0x45fd, 0x3e3e, 0x3e3d, 0x38a6, 0x4855,
                                           0x4603, 0x4715, 0x3296, 0x48d9, 0x482a, 0x403f, 0x3f46, 0x3f56,
                                           0x4216, 0x453f, 0x4452, 0x41d3, 0x461e, 0x3d94, 0x41d8, 0x4354};
  std::vector<HalfStorage> output(input.size());
  Float32ToFp16(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, &output[i], sizeof(bits));
    ASSERT_EQ(bits, benchmark[i]);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp16_to_fp32) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<HalfStorage> fp16_input(input.size());
  Float32ToFp16(input.data(), fp16_input.data(), input.size());
  std::vector<float> fp32_output(input.size());
  Fp16ToFloat32(fp16_input.data(), fp32_output.data(), input.size());
  for (int i = 0; i < static_cast<int>(input.size()); ++i) {
    ASSERT_LT(std::abs(fp32_output[i] - input[i]), 0.01);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int8_to_fp32) {
  std::vector<int8_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<float> benchmark = {3.0, 9.0, 7.0, 5.0, 1.0, 1.0, 0.0, 8.0, 6.0, 7.0, 0.0, 9.0,
                                  8.0, 2.0, 1.0, 1.0, 3.0, 5.0, 4.0, 2.0, 6.0, 1.0, 2.0, 3.0};
  std::vector<float> output(benchmark.size());
  Int8ToFloat32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_fp32_to_int8) {
  std::vector<float> input = {3.7454011, 9.507143,  7.3199396,  5.9865847, 1.5601864, 1.5599452, 0.5808361, 8.661761,
                              6.01115,   7.0807257, 0.20584494, 9.699099,  8.324427,  2.1233912, 1.8182497, 1.834045,
                              3.0424225, 5.2475643, 4.3194504,  2.9122913, 6.118529,  1.3949386, 2.9214466, 3.6636183};
  std::vector<int8_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int8_t> output(benchmark.size());
  Float32ToInt8(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int32_to_int8) {
  std::vector<int32_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int8_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int8_t> output(benchmark.size());
  Int32ToInt8(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_int8_to_int32) {
  std::vector<int8_t> input = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> benchmark = {3, 9, 7, 5, 1, 1, 0, 8, 6, 7, 0, 9, 8, 2, 1, 1, 3, 5, 4, 2, 6, 1, 2, 3};
  std::vector<int32_t> output(benchmark.size());
  Int8ToInt32(input.data(), output.data(), 24);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}

TEST_F(HiSparkCastBaseTest, Cast_Add) {
  std::vector<int32_t> input = {6, 3, 7, 4, 6, 9, 2, 6, 7, 4, 3, 7, 7, 2, 5, 4, 1, 7, 5, 1, 4, 0, 9, 5};
  std::vector<float> weight = {1.5};
  std::vector<float> benchmark = {7.5, 4.5, 8.5, 5.5, 7.5, 10.5, 3.5, 7.5, 8.5, 5.5, 4.5,  8.5,
                                  8.5, 3.5, 6.5, 5.5, 2.5, 8.5,  6.5, 2.5, 5.5, 1.5, 10.5, 6.5};
  std::vector<float> cast_output(input.size());
  std::vector<float> output(benchmark.size());
  Int32ToFloat32(input.data(), cast_output.data(), 24);

  ASSERT_EQ(ElementOptAdd(cast_output.data(), weight.data(), output.data(), 24, false), NNACL_OK);
  for (int i = 0; i < static_cast<int>(benchmark.size()); ++i) {
    ASSERT_LT(std::abs(output[i] - benchmark[i]), 1e-6);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
