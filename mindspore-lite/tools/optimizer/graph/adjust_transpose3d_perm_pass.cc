/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "tools/optimizer/graph/adjust_transpose3d_perm_pass.h"
#include <vector>
#include <memory>
#include "mindspore/mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/optimizer/common/format_utils.h"
#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/core/include/ir/graph_utils.h"

namespace mindspore::opt {
constexpr size_t kTransposeInput = 1;
constexpr size_t kTransposeInputNum = 3;

bool AdjustTranspose3DPermPass::Run(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto manager = graph->manager();
  MS_ASSERT(manager != nullptr);
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimTranspose)) {
      continue;
    }

    auto transpose_cnode = node->cast<CNodePtr>();
    if (transpose_cnode == nullptr) {
      MS_LOG(ERROR) << "transpose_cnode is nullptr.";
      return false;
    }

    if (transpose_cnode->size() != kTransposeInputNum) {
      MS_LOG(ERROR) << "transpose node need have 2 inputs.";
      return false;
    }
    if (transpose_cnode->size() != kTransposeInputNum) {
      MS_LOG(ERROR) << "transpose node need have 2 inputs.";
      return false;
    }

    auto abstract = GetCNodeInputAbstract(transpose_cnode, 1);
    ShapeVector shape;
    if (FetchShapeFromAbstract(abstract, &shape) != lite::RET_OK) {
      MS_LOG(DEBUG) << "fetch no shape, skip";
      continue;
    }
    std::vector<int> perm;
    if (GetTransposePerm(transpose_cnode, &perm) != lite::RET_OK) {
      MS_LOG(ERROR) << "fetch transpose perm failed";
      return false;
    }

    if (shape.size() == DIMENSION_3D && perm.size() == DIMENSION_4D) {
      std::vector<int> perm_nc2nh = {0, 3, 1, 2};
      std::vector<int> perm_nh2nc = {0, 2, 3, 1};

      std::vector<int> new_perm = {};
      if (!((perm == perm_nc2nh) || (perm == perm_nh2nc))) {
        MS_LOG(ERROR) << "fetch transpose perm failed";
        continue;
      }
      new_perm = {0, 2, 1};

      auto perm_node = BuildIntVecParameterNode(graph, new_perm, transpose_cnode->input(2)->fullname_with_scope());
      manager->SetEdge(transpose_cnode, C2NUM, perm_node);
    }
  }
  return true;
}
}  // namespace mindspore::opt
