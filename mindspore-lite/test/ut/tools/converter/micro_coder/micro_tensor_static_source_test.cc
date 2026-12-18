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
#include <string>
#include "common/common_test.h"
#include "coder/generator/component/const_blocks/mtensor.h"
#include "coder/generator/component/const_blocks/benchmark_common.h"
#include "coder/generator/component/const_blocks/calib_output.h"
#include "coder/opcoders/nnacl/fp32/micro_validation.h"

namespace mindspore::lite::micro {
TEST(MicroTensorStaticSourceTest, TransformInputChecksStaticBufferCapacity) {
  const std::string source = TENSOR_SOURCE_STATIC;
  const auto transform_pos = source.find("void *TransformInput");
  ASSERT_NE(transform_pos, std::string::npos);
  const auto guard_pos = source.find("sizeof(g_static_transform_buf)", transform_pos);
  ASSERT_NE(guard_pos, std::string::npos);
  const auto fp32_cast_pos = source.find("Fp32CastToFp16((float *)micro_tensor->data", transform_pos);
  ASSERT_NE(fp32_cast_pos, std::string::npos);
  const auto fp16_cast_pos = source.find("Fp16CastToFp32((float16_t *)micro_tensor->data", transform_pos);
  ASSERT_NE(fp16_cast_pos, std::string::npos);
  EXPECT_LT(guard_pos, fp32_cast_pos);
  EXPECT_LT(guard_pos, fp16_cast_pos);
  EXPECT_NE(source.find("num > capacity / sizeof(float16_t)", transform_pos), std::string::npos);
  EXPECT_NE(source.find("num > capacity / sizeof(float)", transform_pos), std::string::npos);
}

TEST(MicroTensorStaticSourceTest, TopKRuntimeGuardChecksExpectedK) {
  EXPECT_EQ(nnacl::TopKRuntimeGuardSnippet(3, "return;"), "  if (topk_param.k_ != 3) { return; }\n");
  EXPECT_EQ(nnacl::TopKRuntimeGuardSnippet(0, "return RET_ERROR;"),
            "  if (topk_param.k_ != 0) { return RET_ERROR; }\n");
}

TEST(MicroTensorStaticSourceTest, ReadCalibDataRejectsZeroDimensionBeforeDivision) {
  const std::string source = calib_source;
  const auto parse = source.find("const long dim = strtol(p, &end, 10)");
  ASSERT_NE(parse, std::string::npos);
  const auto guard = source.find("dim <= 0 ||", parse);
  const auto division = source.find("kInt32Max / dim", parse);
  ASSERT_NE(division, std::string::npos);
  EXPECT_LT(guard, division);
  EXPECT_EQ(source.find("kInt32Max / atoi(p)"), std::string::npos);
}

TEST(MicroTensorStaticSourceTest, BenchmarkTemplateRejectsInvalidLoops) {
  const std::string parser = benchmark_common::GetParseArgumentHelper();
  EXPECT_NE(parser.find("strtol(text, &end, 10)"), std::string::npos);
  EXPECT_NE(parser.find("errno != 0"), std::string::npos);
  const std::string warmup = benchmark_common::GetWarmupAndBenchmark();
  EXPECT_NE(warmup.find("ParseNonNegativeIntArg(argv[7]"), std::string::npos);
  EXPECT_NE(warmup.find("ParseNonNegativeIntArg(argv[3], &loop_count) || loop_count <= 0"), std::string::npos);
}

}  // namespace mindspore::lite::micro
