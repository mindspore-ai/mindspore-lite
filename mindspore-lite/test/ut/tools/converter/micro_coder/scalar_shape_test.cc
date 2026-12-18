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
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "coder/generator/component/common_component.h"
#include "coder/generator/component/component.h"

namespace mindspore::lite::micro {
namespace {
TEST(MicroScalarShapeTest, FillInputsKeepRankZero) {
  InitGlobalVariable(0);
  auto ctx = std::make_unique<CoderContext>(0);
  Tensor value(kNumberTypeFloat32, {});
  Tensor quantized_value(kNumberTypeInt8, {});
  Tensor vector(kNumberTypeInt32, {1});
  Tensor result(kNumberTypeFloat32, {2, 3});
  ctx->set_graph_inputs({&value, &quantized_value, &vector});
  ctx->set_graph_outputs({&result, &value});
  auto *config = Configurator::GetInstance();
  auto target = config->target();
  auto mode = config->code_mode();
  auto allocation = config->allocate_memory_type();
  config->set_target(kX86);
  config->set_code_mode(CodeMode::Inference);
  for (auto type : {AllocateMemoryType::kDynamic, AllocateMemoryType::kStatic}) {
    config->set_allocate_memory_type(type);
    std::ostringstream code;
    std::ofstream stream;
    auto *old = static_cast<std::ostream &>(stream).rdbuf(code.rdbuf());
    CodeMSModelCreate(stream, ctx, *config);
    static_cast<std::ostream &>(stream).rdbuf(old);
    const auto text = code.str();
    if (type == AllocateMemoryType::kDynamic) {
      EXPECT_EQ(text.find("malloc(0 * sizeof(int64_t))"), std::string::npos);
      EXPECT_NE(text.find("input_tensors[0]->ndim = 0;"), std::string::npos);
      EXPECT_NE(text.find("input_tensors[1]->ndim = 0;"), std::string::npos);
      EXPECT_NE(text.find("input_tensors[2]->ndim = 1;"), std::string::npos);
      EXPECT_NE(text.find("output_tensors[0]->shape = malloc(2 * sizeof(int64_t))"), std::string::npos);
      EXPECT_NE(text.find("output_tensors[1]->ndim = 0;"), std::string::npos);
    } else {
      EXPECT_EQ(text.find("_shape[0];"), std::string::npos);
      EXPECT_NE(text.find("g_input_tensor0.ndim = 0;"), std::string::npos);
      EXPECT_NE(text.find("g_input_tensor1.ndim = 0;"), std::string::npos);
      EXPECT_NE(text.find("g_input_tensor2.ndim = 1;"), std::string::npos);
      EXPECT_NE(text.find("g_output0_shape[2];"), std::string::npos);
      EXPECT_NE(text.find("g_output_tensor1.ndim = 0;"), std::string::npos);
    }
  }
  config->set_allocate_memory_type(allocation);
  config->set_code_mode(mode);
  config->set_target(target);
  EXPECT_TRUE(value.shape().empty());
  EXPECT_TRUE(quantized_value.shape().empty());
  EXPECT_EQ(result.shape(), (std::vector<int>{2, 3}));
}
}  // namespace
}  // namespace mindspore::lite::micro
