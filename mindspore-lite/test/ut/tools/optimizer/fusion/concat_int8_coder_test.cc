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

#define USE_DEPRECATED_API
#include <gtest/gtest.h>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include "include/errorcode.h"
#include "src/tensor.h"
#include "tools/converter/micro/coder/allocator/allocator.h"
#include "tools/converter/micro/coder/context.h"
#include "tools/converter/micro/coder/generator/component/component.h"
#include "tools/converter/micro/coder/opcoders/nnacl/int8/concat_int8_coder.h"
#include "tools/converter/micro/coder/opcoders/parallel.h"

namespace mindspore::lite::micro {
class ConcatInt8CoderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitGlobalVariable(0);
    InitThread(0);
  }

  void TearDown() override {
    MemoryAllocator::GetInstance()->Free();
    FreeThread();
  }

  void CheckAxis(int axis, bool valid, bool parallel = false) {
    Tensor left(kNumberTypeInt8, {2, 3});
    Tensor right(kNumberTypeInt8, {2, 1});
    Tensor output(kNumberTypeInt8, {2, 4});
    LiteQuantParam quant{};
    quant.inited = true;
    quant.scale = 0.25;
    std::vector<Tensor *> inputs{&left, &right};
    std::vector<Tensor *> outputs{&output};
    std::vector<Tensor *> tensors{&left, &right, &output};
    for (auto *tensor : tensors) {
      tensor->AddQuantParam(quant);
    }
    std::vector<std::unique_ptr<OperatorCoder>> nodes;
    nodes.push_back(std::make_unique<nnacl::ConcatInt8Coder>(inputs, outputs, nullptr, 0, kX86));
    auto *param = static_cast<ConcatParameter *>(calloc(1, sizeof(ConcatParameter)));
    ASSERT_NE(param, nullptr);
    param->axis_ = axis;
    nodes.front()->set_parameter(reinterpret_cast<OpParameter *>(param));
    nodes.front()->set_thread_num(parallel ? kMaxThreadNumSupported : kDefaultThreadNum);
    ASSERT_EQ(MemoryAllocator::GetInstance()->Assign(inputs, outputs, nodes, tensors), RET_OK);
    CoderContext context(0);
    if (!valid) {
      EXPECT_NE(nodes.front()->Prepare(&context), RET_OK);
      return;
    }
    ASSERT_EQ(nodes.front()->Prepare(&context), RET_OK);
    ASSERT_EQ(nodes.front()->DoCode(&context), RET_OK);
    std::string code;
    for (const auto &block : context.code_blocks()) {
      code += block;
    }
    if (parallel) {
      EXPECT_NE(code.find("int8_t *input_data[]"), std::string::npos) << code;
      EXPECT_NE(code.find("ConcatInt8Args"), std::string::npos) << code;
      EXPECT_NE(code.find("ConcatInt8Run"), std::string::npos) << code;
      return;
    }
    EXPECT_NE(code.find("Int8ConcatLowMemory"), std::string::npos);
    EXPECT_NE(code.find("axis_size[2] = {3, 1,"), std::string::npos) << code;
  }
};

TEST_F(ConcatInt8CoderTest, ParallelUsesSerializedInputArray) { CheckAxis(-1, true, true); }

TEST_F(ConcatInt8CoderTest, NegativeAxisUsesEachInputWidth) { CheckAxis(-1, true); }

TEST_F(ConcatInt8CoderTest, PositiveAxisUsesEachInputWidth) { CheckAxis(1, true); }

TEST_F(ConcatInt8CoderTest, RejectsAxisBelowNegativeRank) { CheckAxis(-3, false); }

TEST_F(ConcatInt8CoderTest, RejectsAxisEqualToRank) { CheckAxis(2, false); }
}  // namespace mindspore::lite::micro
