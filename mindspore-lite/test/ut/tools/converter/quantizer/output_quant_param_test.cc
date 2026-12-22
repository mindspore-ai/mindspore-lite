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
#include <memory>
#include <vector>
#include "tools/converter/quantizer/quant_params.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "tools/lite_exporter/anf_exporter.h"

namespace mindspore::lite {
namespace {
class TestExporter : public AnfExporter {
 public:
  using AnfExporter::ConvertOutputQuantParams;
};

TEST(OutputQuantParamTest, SplitPreservesOutputIndexAndSkipsMissingParams) {
  auto graph = std::make_unique<schema::MetaGraphT>();
  auto node = std::make_unique<schema::CNodeT>();
  node->outputIndex = {1, 0, 2};
  node->quantType = schema::QuantType_QUANT_ALL;
  for (size_t i = 0; i < node->outputIndex.size(); ++i) {
    graph->allTensors.emplace_back(std::make_unique<schema::TensorT>());
  }
  auto primitive = std::make_shared<Primitive>("Split");
  schema::QuantParamT left;
  left.scale = 0.25;
  left.zeroPoint = 9;
  schema::QuantParamT right;
  right.scale = 0.125;
  right.zeroPoint = -30;
  std::vector<ValuePtr> params = {quant::ConvertQuantParamTToQuantizationParam({left}),
                                  quant::ConvertQuantParamTToQuantizationParam({right})};
  primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(params));

  TestExporter exporter;
  ASSERT_EQ(exporter.ConvertOutputQuantParams(graph, primitive, node), RET_OK);
  ASSERT_EQ(graph->allTensors[1]->quantParams.size(), 1u);
  ASSERT_EQ(graph->allTensors[0]->quantParams.size(), 1u);
  EXPECT_DOUBLE_EQ(graph->allTensors[1]->quantParams[0]->scale, left.scale);
  EXPECT_EQ(graph->allTensors[1]->quantParams[0]->zeroPoint, left.zeroPoint);
  EXPECT_DOUBLE_EQ(graph->allTensors[0]->quantParams[0]->scale, right.scale);
  EXPECT_EQ(graph->allTensors[0]->quantParams[0]->zeroPoint, right.zeroPoint);
  EXPECT_TRUE(graph->allTensors[2]->quantParams.empty());
}
}  // namespace
}  // namespace mindspore::lite
