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

#include "tools/converter/adapter/acl/mapper/reduce_fusion_mapper.h"
#include <memory>
#include <vector>
#include "common/common_test.h"
#include "include/errorcode.h"
#include "mindspore/core/include/ir/dtype/number.h"
#include "src/common/log_adapter.h"
#include "src/common/ops/primitive/reduce_fusion.h"
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore {
namespace {
CNodePtr BuildReduceFusionNode(const FuncGraphPtr &func_graph, ReduceMode mode, const ShapeVector &shape) {
  if (func_graph == nullptr) {
    return nullptr;
  }
  auto prim = std::make_unique<ops::ReduceFusion>();
  if (prim == nullptr) {
    return nullptr;
  }
  prim->set_mode(mode);
  prim->set_keep_dims(true);
  auto prim_c = prim->GetPrim();
  if (prim_c == nullptr) {
    return nullptr;
  }
  auto input = func_graph->add_parameter();
  if (input == nullptr) {
    return nullptr;
  }
  input->set_name("input_data");
  input->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, shape));
  auto cnode = func_graph->NewCNode({NewValueNode(prim_c), input});
  if (cnode == nullptr) {
    return nullptr;
  }
  cnode->set_fullname_with_scope("reduce_fusion_node");
  cnode->set_abstract(std::make_shared<abstract::AbstractTensor>(kFloat32, shape));
  return cnode;
}
}  // namespace

class ReduceFusionMapperTest : public mindspore::CommonTest {
 public:
  ReduceFusionMapperTest() = default;
};

TEST_F(ReduceFusionMapperTest, ReduceMaxWithoutAxesAttrFillsAllAxes) {
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto cnode = BuildReduceFusionNode(func_graph, ReduceMode::Reduce_Max, {2, 3, 4});
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), 2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameReduceFusion);
  ASSERT_NE(mapper, nullptr);
  ASSERT_EQ(mapper->Mapper(cnode), lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), 3);
  auto prim = GetCNodePrimitive(cnode);
  ASSERT_NE(prim, nullptr);
  ASSERT_EQ(prim->name(), "ReduceMax");
  auto axes_node = cnode->input(2)->cast<ValueNodePtr>();
  ASSERT_NE(axes_node, nullptr);
  auto axes = GetValue<std::vector<int64_t>>(axes_node->value());
  ASSERT_EQ(axes, (std::vector<int64_t>{0, 1, 2}));
}

TEST_F(ReduceFusionMapperTest, ReduceMinWithoutAxesAttrFillsAllAxes) {
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto cnode = BuildReduceFusionNode(func_graph, ReduceMode::Reduce_Min, {2, 3});
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), 2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameReduceFusion);
  ASSERT_NE(mapper, nullptr);
  ASSERT_EQ(mapper->Mapper(cnode), lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), 3);
  auto prim = GetCNodePrimitive(cnode);
  ASSERT_NE(prim, nullptr);
  ASSERT_EQ(prim->name(), "ReduceMin");
  auto axes_node = cnode->input(2)->cast<ValueNodePtr>();
  ASSERT_NE(axes_node, nullptr);
  auto axes = GetValue<std::vector<int64_t>>(axes_node->value());
  ASSERT_EQ(axes, (std::vector<int64_t>{0, 1}));
}

TEST_F(ReduceFusionMapperTest, ReduceSumSquareWithoutAxesAttrSetsAxisAttr) {
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto cnode = BuildReduceFusionNode(func_graph, ReduceMode::Reduce_Sum_Square, {2, 3, 4});
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), 2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameReduceFusion);
  ASSERT_NE(mapper, nullptr);
  ASSERT_EQ(mapper->Mapper(cnode), lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), 3);
  auto prim = GetCNodePrimitive(cnode);
  ASSERT_NE(prim, nullptr);
  auto axis_attr = prim->GetAttr("axis");
  ASSERT_NE(axis_attr, nullptr);
  auto axis = GetValue<std::vector<int64_t>>(axis_attr);
  ASSERT_EQ(axis, (std::vector<int64_t>{0, 1, 2}));
  auto axes_node = cnode->input(2)->cast<ValueNodePtr>();
  ASSERT_NE(axes_node, nullptr);
  auto axes = GetValue<std::vector<int64_t>>(axes_node->value());
  ASSERT_EQ(axes, (std::vector<int64_t>{0, 1, 2}));
}

TEST_F(ReduceFusionMapperTest, ReduceMaxWithScalarInputKeepsEmptyAxes) {
  auto func_graph = std::make_shared<FuncGraph>();
  ASSERT_NE(func_graph, nullptr);
  auto manager = MakeManager();
  ASSERT_NE(manager, nullptr);
  manager->AddFuncGraph(func_graph);
  func_graph->set_manager(manager);
  auto cnode = BuildReduceFusionNode(func_graph, ReduceMode::Reduce_Max, {});
  ASSERT_NE(cnode, nullptr);
  ASSERT_EQ(cnode->inputs().size(), 2);
  auto mapper = lite::PrimitiveMapperRegister::GetInstance().GetPrimitiveMapper(ops::kNameReduceFusion);
  ASSERT_NE(mapper, nullptr);
  ASSERT_EQ(mapper->Mapper(cnode), lite::RET_OK);
  ASSERT_EQ(cnode->inputs().size(), 3);
  auto prim = GetCNodePrimitive(cnode);
  ASSERT_NE(prim, nullptr);
  ASSERT_EQ(prim->name(), "ReduceMax");
  auto axes_node = cnode->input(2)->cast<ValueNodePtr>();
  ASSERT_NE(axes_node, nullptr);
  auto axes = GetValue<std::vector<int64_t>>(axes_node->value());
  ASSERT_TRUE(axes.empty());
}
}  // namespace mindspore
