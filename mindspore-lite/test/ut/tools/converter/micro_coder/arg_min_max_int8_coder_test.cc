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
#include <cstdlib>
#include <cstring>
#include <vector>
#include "common/common_test.h"
#include "include/model.h"
#include "src/tensor.h"
#include "nnacl_c/arg_min_max_parameter.h"
#include "coder/config.h"
#include "coder/context.h"
#include "coder/allocator/allocator.h"
#include "coder/generator/component/component.h"
#include "coder/opcoders/nnacl/fp32/arg_min_max_fp32_coder.h"
#include "coder/opcoders/nnacl/int8/arg_min_max_int8_coder.h"

namespace mindspore {
class TestArgMinMaxInt8Coder : public mindspore::CommonTest {
 public:
  static void SetUpTestCase() { lite::micro::InitGlobalVariable(0); }
};

// ReSize writes one stride per input dimension into compute_.in_strides_, which has
// COMM_SHAPE_SIZE (4) elements. A rank-5 input must be rejected before ComputeStrides.
TEST_F(TestArgMinMaxInt8Coder, RankExceedingStrideCapacityIsRejected) {
  auto *allocator = lite::micro::MemoryAllocator::GetInstance();
  allocator->Free();
  const std::vector<int> input_shape = {2, 3, 4, 5, 6};
  const std::vector<int> output_shape = {3, 4, 5, 6};
  lite::Tensor in_tensor(kNumberTypeInt8, input_shape);
  lite::Tensor out_tensor(kNumberTypeInt8, output_shape);
  lite::LiteGraph::Node node;
  node.name_ = "Default/ArgMax-op0";

  lite::micro::nnacl::ArgMinMaxInt8Coder coder({&in_tensor}, {&out_tensor}, &node, 0, lite::micro::Target::kX86);
  auto *param = static_cast<ArgMinMaxParameter *>(malloc(sizeof(ArgMinMaxParameter)));
  ASSERT_NE(param, nullptr);
  (void)memset(param, 0, sizeof(ArgMinMaxParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_ArgMaxFusion;
  param->axis_ = 0;
  param->topk_ = 1;
  param->keep_dims_ = false;
  param->out_value_ = false;
  coder.set_parameter(reinterpret_cast<OpParameter *>(param));

  lite::micro::CoderContext context(0);
  EXPECT_NE(coder.Prepare(&context), lite::RET_OK);
  allocator->Free();
}

class TestArgMinMaxFP32CoderContract : public mindspore::CommonTest {
 public:
  static void SetUpTestCase() { lite::micro::InitGlobalVariable(0); }
};

static int PrepareArgMinMaxFP32(const std::vector<int> &shape, int axis) {
  std::vector<int> out_shape = shape;
  if (axis >= 0 && axis < static_cast<int>(shape.size()) && !shape.empty()) {
    out_shape.erase(out_shape.begin() + axis);
  }
  lite::Tensor input(kNumberTypeFloat32, shape);
  lite::Tensor output(kNumberTypeInt32, out_shape);
  lite::LiteGraph::Node node;
  node.name_ = "Default/ArgMax-op0";
  lite::micro::nnacl::ArgMinMaxFP32Coder coder({&input}, {&output}, &node, 0, lite::micro::Target::kX86);
  auto *param = static_cast<ArgMinMaxParameter *>(malloc(sizeof(ArgMinMaxParameter)));
  if (param == nullptr) {
    return lite::RET_ERROR;
  }
  (void)memset(param, 0, sizeof(ArgMinMaxParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_ArgMaxFusion;
  param->axis_ = axis;
  param->topk_ = 1;
  coder.set_parameter(reinterpret_cast<OpParameter *>(param));
  lite::micro::CoderContext context(0);
  return coder.Prepare(&context);
}

TEST_F(TestArgMinMaxFP32CoderContract, ValidRankAndAxisAccepted) {
  EXPECT_EQ(lite::RET_OK, PrepareArgMinMaxFP32({2, 3, 4, 5}, 1));
}

TEST_F(TestArgMinMaxFP32CoderContract, RankExceedingStrideCapacityRejected) {
  EXPECT_NE(lite::RET_OK, PrepareArgMinMaxFP32({2, 2, 2, 2, 2}, 1));
}

TEST_F(TestArgMinMaxFP32CoderContract, OutOfRangeAxisRejected) {
  EXPECT_NE(lite::RET_OK, PrepareArgMinMaxFP32({2, 3}, 2));
  EXPECT_NE(lite::RET_OK, PrepareArgMinMaxFP32({2, 3}, -3));
}

}  // namespace mindspore
