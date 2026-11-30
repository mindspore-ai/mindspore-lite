/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "tools/optimizer/graph/split_one_pass.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "mindspore/core/include/ir/graph_utils.h"
#include "ops_utils/op_utils.h"
#include "src/common/utils.h"
#include "tools/common/tensor_util.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMinCnodeSize = 2;
constexpr size_t kMinNumOfNodes = 2;
}  // namespace
bool SplitOnePass::Run(const FuncGraphPtr &func_graph) {
  auto node_list = TopoSort(func_graph->get_return());
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }
  size_t cnode_count = 0;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    cnode_count += 1;
  }
  // this pass handle this: split with split num 1
  // after this pass, such split op will be removed.
  for (auto &node : node_list) {
    if (cnode_count == kMinNumOfNodes) {
      return true;
    }
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimSplit)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      return false;
    }
    bool can_delete = true;
    auto node_users = manager->node_users()[cnode];
    for (auto &node_user : node_users) {
      auto post_node = node_user.first;
      if (opt::CheckPrimitiveType(post_node, prim::kPrimTupleGetItem)) {
        can_delete = false;
        break;
      }
    }
    if (!can_delete) {
      continue;
    }
    auto primitive_c = ops::GetOperator<mindspore::ops::Split>(cnode->input(0));
    if (primitive_c == nullptr) {
      return false;
    }
    if (primitive_c->get_output_num() != 1) {
      continue;
    }
    if (cnode->size() < kMinCnodeSize) {
      return false;
    }
    func_graph->manager()->Replace(node, cnode->input(1));
    cnode_count -= 1;
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
