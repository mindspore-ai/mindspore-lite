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
#include "coder/train/opcoders/qas_shape_train_node_coder.h"

namespace mindspore::lite::micro {
TEST(QasTransposeTest, ValidateShapeAndFloatGradientBuffers) {
  Tensor input(kNumberTypeInt8, {2, 3, 4});
  Tensor output(kNumberTypeInt8, {3, 4, 2});
  Tensor permutation(kNumberTypeInt32, {3});
  int32_t axes[] = {1, 2, 0};
  permutation.set_data(axes, false);
  TrainingGraph graph;
  graph.forward_tensors.resize(3);
  graph.forward_tensors[0].tensor = &input;
  graph.forward_tensors[1].tensor = &permutation;
  graph.forward_tensors[1].is_const = true;
  graph.forward_tensors[2].tensor = &output;
  ForwardNode forward;
  forward.inputs = {0, 1};
  forward.outputs = {2};
  TrainNode node;
  node.forward_node = &forward;
  node.input_grad_ids = {0};
  node.output_grad_ids = {1};
  node.output_tensor_ids = {0};

  constexpr size_t bytes = 24 * sizeof(float);
  auto prepare = [&graph, &node](size_t dy_bytes, size_t dx_bytes) {
    TrainingGraphMemoryPlan plan;
    plan.objects.resize(2);
    plan.grad_object_ids = {{0, 0}, {1, 1}};
    plan.objects[0].bytes = dy_bytes;
    plan.objects[1].bytes = dx_bytes;
    TrainingAddressResolver addresses(graph, plan, nullptr);
    MicroTrainParam param{};
    TrainNodeCodegenContext context{node, graph, plan, addresses, param};
    QasTransposeTrainNodeCoder coder;
    return coder.Prepare(context);
  };
  ASSERT_EQ(prepare(bytes, bytes), RET_OK);
  EXPECT_NE(prepare(bytes - sizeof(float), bytes), RET_OK);
  EXPECT_NE(prepare(bytes, bytes - sizeof(float)), RET_OK);

  output.set_shape({4, 3, 2});
  EXPECT_NE(prepare(bytes, bytes), RET_OK);
  output.set_shape({3, 4, 2});
  output.set_data_type(kNumberTypeInt32);
  EXPECT_NE(prepare(bytes, bytes), RET_OK);
  output.set_data_type(kNumberTypeInt8);
  input.set_shape({0, 3, 4});
  output.set_shape({3, 4, 0});
  EXPECT_NE(prepare(bytes, bytes), RET_OK);
}
}  // namespace mindspore::lite::micro
