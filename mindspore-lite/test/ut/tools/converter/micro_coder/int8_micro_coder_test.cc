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
#include <cstdlib>
#include <iterator>
#include <string>
#include <vector>
#include "coder/allocator/allocator.h"
#include "coder/generator/component/component.h"
#include "coder/opcoders/nnacl/int8/conv2d_1x1_int8_coder.h"
#include "coder/opcoders/nnacl/int8/split_int8_coder.h"
#include "coder/opcoders/parallel.h"

namespace mindspore::lite::micro {
namespace {
void SetQuant(Tensor *tensor, double scale, int zero_point) {
  LiteQuantParam param{};
  param.scale = scale;
  param.zeroPoint = zero_point;
  tensor->set_quant_params({param});
}

class Int8MicroCoderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitGlobalVariable(0);
    InitThread(0);
    allocator_->Free();
    SetQuant(&input_, 0.5, -3);
    SetQuant(&left_, 0.25, 9);
    SetQuant(&right_, 0.125, -30);
  }

  void TearDown() override {
    allocator_->Free();
    FreeThread();
    FreeGlobalVariable();
  }

  MemoryAllocator *allocator_ = MemoryAllocator::GetInstance();
  Tensor input_{kNumberTypeInt8, {1, 2, 2, 4}};
  Tensor left_{kNumberTypeInt8, {1, 2, 2, 2}};
  Tensor right_{kNumberTypeInt8, {1, 2, 2, 2}};
  LiteGraph::Node node_{};
};

TEST_F(Int8MicroCoderTest, Conv1x1CollectsTargetDependencies) {
  Tensor filter(kNumberTypeInt8, {2, 1, 1, 4});
  int8_t data[8] = {};
  filter.set_data(data, false);
  SetQuant(&filter, 0.125, 0);
  for (auto target : {Target::kX86, Target::kARM32, Target::kARM64}) {
    SCOPED_TRACE(static_cast<int>(target));
    allocator_->Free();
    CoderContext context(0);
    nnacl::Conv2D1x1Int8Coder coder({&input_, &filter}, {&left_}, &node_, 0, target);
    auto *param = static_cast<ConvParameter *>(calloc(1, sizeof(ConvParameter)));
    ASSERT_NE(param, nullptr);
    param->kernel_h_ = param->kernel_w_ = 1;
    param->stride_h_ = param->stride_w_ = 1;
    coder.set_parameter(reinterpret_cast<OpParameter *>(param));
    ASSERT_EQ(allocator_->AssignWorkspaceTensor(&input_), RET_OK);
    ASSERT_EQ(allocator_->AssignWorkspaceTensor(&filter), RET_OK);
    ASSERT_EQ(allocator_->AssignWorkspaceTensor(&left_), RET_OK);
    ASSERT_EQ(coder.Prepare(&context), RET_OK);
    ASSERT_EQ(coder.DoCode(&context), RET_OK);
    EXPECT_EQ(context.h_files().count("wrapper/base/common_wrapper.h"), 1u);
    EXPECT_EQ(context.c_files().count("common_wrapper.c"), 1u);
    const auto assembly = context.asm_files();
    EXPECT_EQ(assembly.count("MatmulInt8Opt.S") != 0, target != Target::kX86);
    EXPECT_EQ(assembly.count("PreSum4x16Int8Pert.S") != 0, target != Target::kX86);
    EXPECT_EQ(assembly.count("MatmulDpInt8Opt.S") != 0, target == Target::kARM64);
    EXPECT_EQ(context.h_files().count("wrapper/base/optimize_handler_wrapper.h") != 0, target == Target::kARM64);
    if (target == Target::kARM64) {
      EXPECT_EQ(context.c_files().count("optimize_handler_wrapper.c"), 1u);
    }
  }
}

TEST_F(Int8MicroCoderTest, SplitEmitsDistinctOutputQuantization) {
  CoderContext context(0);
  nnacl::SplitInt8Coder coder({&input_}, {&left_, &right_}, &node_, 0, Target::kX86);
  int sizes[] = {2, 2};
  auto *param = static_cast<SplitParameter *>(calloc(1, sizeof(SplitParameter)));
  ASSERT_NE(param, nullptr);
  param->num_split_ = 2;
  param->split_sizes_ = sizes;
  param->split_dim_ = 3;
  coder.set_parameter(reinterpret_cast<OpParameter *>(param));
  ASSERT_EQ(allocator_->AssignWorkspaceTensor(&input_), RET_OK);
  ASSERT_EQ(allocator_->AssignWorkspaceTensor(&left_), RET_OK);
  ASSERT_EQ(allocator_->AssignWorkspaceTensor(&right_), RET_OK);
  ASSERT_EQ(coder.Prepare(&context), RET_OK);
  ASSERT_EQ(coder.DoCode(&context), RET_OK);
  const auto blocks = context.code_blocks();
  ASSERT_EQ(blocks.size(), 1u);
  EXPECT_NE(blocks[0].find("{{0.5, -3}, {{0.25, 9}, {0.125, -30}}, -128, 127}"), std::string::npos);
}

TEST_F(Int8MicroCoderTest, SplitRejectsMismatchedCountAndInvalidQuantization) {
  CoderContext context(0);
  nnacl::SplitInt8Coder coder({&input_}, {&left_, &right_}, &node_, 0, Target::kX86);
  int sizes[] = {2, 2};
  auto *param = static_cast<SplitParameter *>(calloc(1, sizeof(SplitParameter)));
  ASSERT_NE(param, nullptr);
  param->num_split_ = 1;
  param->split_sizes_ = sizes;
  param->split_dim_ = 3;
  coder.set_parameter(reinterpret_cast<OpParameter *>(param));
  EXPECT_NE(coder.Prepare(&context), RET_OK);
  param->num_split_ = 2;
  right_.set_quant_params({});
  EXPECT_NE(coder.Prepare(&context), RET_OK);
  SetQuant(&right_, 0, 0);
  EXPECT_NE(coder.Prepare(&context), RET_OK);
}

TEST_F(Int8MicroCoderTest, SplitRejectsMoreOutputsThanQuantSlots) {
  CoderContext context(0);
  auto *param = static_cast<SplitParameter *>(calloc(1, sizeof(SplitParameter)));
  ASSERT_NE(param, nullptr);
  const int count = static_cast<int>(std::size(param->quant_arg_.out_args_)) + 1;
  std::vector<int> sizes(count, 1);
  input_.set_shape({1, 2, 2, count});
  left_.set_shape({1, 2, 2, 1});
  nnacl::SplitInt8Coder coder({&input_}, std::vector<Tensor *>(count, &left_), &node_, 0, Target::kX86);
  param->num_split_ = count;
  param->split_sizes_ = sizes.data();
  param->split_dim_ = 3;
  coder.set_parameter(reinterpret_cast<OpParameter *>(param));
  EXPECT_NE(coder.Prepare(&context), RET_OK);
}
}  // namespace
}  // namespace mindspore::lite::micro
