/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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
#include "tools/optimizer/graph/redundant_op_remove_pass.h"
#include <memory>
#include <vector>
#include <utility>
#include <algorithm>
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "include/errorcode.h"
#include "tools/lite_exporter/fetch_content.h"
#include "infer/make_tuple.h"
#include "infer/depend.h"
#include "src/common/ops/primitive/pad_fusion.h"
#include "ops_utils/op_utils.h"
#include "nnacl_c/op_base.h"
#include "tools/converter/ms_depend/utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_p.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_u.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_w.h"
#include "mindspore/core/include/ir/graph_utils.h"

namespace mindspore::opt {
namespace {
const size_t kIndexNum = 2;
int ReplaceUpdateStateWithMonad(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool remove_side_effect) {
  if (!remove_side_effect) {
    return lite::RET_NO_CHANGE;
  }
  // only solve UpdateState with at lease one Monad input
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  AnfNodePtr monad_input = nullptr;
  auto first_input = cnode->input(kInputIndexOne);
  if (CheckPrimitiveType(first_input, prim::kPrimTranspose)) {
    first_input = first_input->cast<CNodePtr>()->input(kInputIndexOne);
    MS_CHECK_TRUE_MSG(first_input != nullptr, RET_ERROR, "first_input is nullptr");
  }
  auto second_input = cnode->input(kInputIndexTwo);
  if (CheckPrimitiveType(second_input, prim::kPrimTranspose)) {
    second_input = second_input->cast<CNodePtr>()->input(kInputIndexOne);
    MS_CHECK_TRUE_MSG(second_input != nullptr, RET_ERROR, "second_input is nullptr");
  }
  if (utils::isa<ValueNode>(first_input)) {
    auto value_node = first_input->cast<ValueNodePtr>();
    MS_CHECK_TRUE_RET(value_node != nullptr, RET_ERROR);
    MS_CHECK_TRUE_RET(value_node->value() != nullptr, RET_ERROR);
    if (utils::isa<Monad>(value_node->value())) {
      monad_input = first_input;
    }
  }
  if (utils::isa<ValueNode>(second_input)) {
    auto value_node = second_input->cast<ValueNodePtr>();
    MS_CHECK_TRUE_RET(value_node != nullptr, RET_ERROR);
    MS_CHECK_TRUE_RET(value_node->value() != nullptr, RET_ERROR);
    if (utils::isa<Monad>(value_node->value())) {
      monad_input = second_input;
    }
  }
  MS_CHECK_TRUE_MSG(monad_input != nullptr, lite::RET_NO_CHANGE, "not find monad input");

  // find monad input node, using monad node replace UpdateState node
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_ERROR, "manager is nullptr");
  if (!manager->Replace(cnode, monad_input)) {
    MS_LOG(ERROR) << "replace node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

int ProcessInputIsMonad(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  auto first_input = cnode->input(1);
  MS_CHECK_TRUE_MSG(first_input != nullptr, RET_ERROR, "first_input is nullptr!");
  if (CheckPrimitiveType(first_input, prim::kPrimTranspose)) {
    MS_CHECK_TRUE_MSG(cnode->input(1)->cast<CNodePtr>() != nullptr, RET_ERROR, "cnode input is nullptr!");
    first_input = cnode->input(1)->cast<CNodePtr>()->input(1);
    MS_CHECK_TRUE_MSG(first_input != nullptr, RET_ERROR, "first_input is nullptr");
  }
  auto second_input = cnode->input(kInputIndexTwo);
  MS_CHECK_TRUE_MSG(second_input != nullptr, RET_ERROR, "second_input is nullptr!");
  if (CheckPrimitiveType(second_input, prim::kPrimTranspose)) {
    MS_CHECK_TRUE_MSG(cnode->input(kInputIndexTwo)->cast<CNodePtr>() != nullptr, RET_ERROR, "cnode input is nullptr!");
    second_input = cnode->input(kInputIndexTwo)->cast<CNodePtr>()->input(1);
    MS_CHECK_TRUE_MSG(second_input != nullptr, RET_ERROR, "second_input is nullptr");
  }
  AnfNodePtr must_monad = nullptr;
  AnfNodePtr not_must_monad = nullptr;
  if (utils::isa<ValueNode>(first_input)) {
    auto value_node = first_input->cast<ValueNodePtr>();
    MS_CHECK_TRUE_RET(value_node->value() != nullptr, RET_ERROR);
    if (utils::isa<Monad>(value_node->value())) {
      must_monad = first_input;
      not_must_monad = second_input;
    }
  }
  if (utils::isa<ValueNode>(second_input)) {
    auto value_node = second_input->cast<ValueNodePtr>();
    MS_CHECK_TRUE_RET(value_node->value() != nullptr, RET_ERROR);
    if (utils::isa<Monad>(value_node->value())) {
      must_monad = second_input;
      not_must_monad = first_input;
    }
  }
  if (must_monad == nullptr) {
    return lite::RET_NO_CHANGE;
  }
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_ERROR, "manager is nullptr");
  if (!utils::isa<CNode>(not_must_monad) || CheckIsAllInputsParam(not_must_monad)) {
    if (!manager->Replace(cnode, must_monad)) {
      MS_LOG(ERROR) << "replace node failed.";
      return lite::RET_ERROR;
    }
  } else {
    if (!manager->Replace(cnode, not_must_monad)) {
      MS_LOG(ERROR) << "replace node failed.";
      return lite::RET_ERROR;
    }
  }
  return lite::RET_OK;
}

int ProcessDependencyWithTwoNodes(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool pre_node_is_first) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  AnfNodePtr pre_node = cnode->input(1);
  AnfNodePtr post_node = cnode->input(kInputIndexTwo);
  MS_CHECK_TRUE_MSG(pre_node != nullptr, RET_ERROR, "pre_node is nullptr!");
  MS_CHECK_TRUE_MSG(post_node != nullptr, RET_ERROR, "post_node is nullptr!");
  if (!pre_node_is_first) {
    pre_node = cnode->input(kInputIndexTwo);
    post_node = cnode->input(1);
  }
  if (CheckPrimitiveType(pre_node, prim::kPrimTranspose)) {
    auto pre_node_cnode = pre_node->cast<CNodePtr>();
    MS_CHECK_TRUE_MSG(pre_node_cnode != nullptr, RET_ERROR, "pre_node is not cnode!");
    pre_node = pre_node_cnode->input(kInputIndexOne);
    MS_CHECK_TRUE_MSG(pre_node != nullptr, RET_ERROR, "pre_node is nullptr");
  }
  if (CheckPrimitiveType(post_node, prim::kPrimTranspose)) {
    auto post_node_cnode = post_node->cast<CNodePtr>();
    MS_CHECK_TRUE_MSG(post_node_cnode != nullptr, RET_ERROR, "post_node is not cnode!");
    post_node = post_node_cnode->input(kInputIndexOne);
    MS_CHECK_TRUE_MSG(post_node != nullptr, RET_ERROR, "post_node is nullptr");
  }
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_ERROR, "manager is nullptr");
  auto node_users = manager->node_users()[pre_node];
  auto iter =
    std::find_if(node_users.begin(), node_users.end(),
                 [&post_node](const std::pair<AnfNodePtr, int> &post_pair) { return post_pair.first == post_node; });
  if (iter == node_users.end()) {
    return lite::RET_NO_CHANGE;
  }
  auto tr = manager->Transact();
  tr.SetEdge(post_node, iter->second, NewValueNode(std::make_shared<UMonad>()));
  tr.Commit();
  auto depend_prim = std::make_shared<ops::Depend>();
  MS_CHECK_TRUE_MSG(depend_prim != nullptr, lite::RET_ERROR, "New Depend ops Failed");
  auto depend_prim_c = depend_prim->GetPrim();
  MS_CHECK_TRUE_MSG(depend_prim_c != nullptr, lite::RET_ERROR, "GetPrim Failed");
  auto depend_node = func_graph->NewCNode(depend_prim_c, {post_node, pre_node});
  MS_CHECK_TRUE_MSG(depend_node != nullptr, lite::RET_ERROR, "NewCNode Failed");
  depend_node->set_fullname_with_scope(cnode->fullname_with_scope());
  if (!manager->Replace(cnode, depend_node)) {
    MS_LOG(ERROR) << "replace node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

int ProcessInputHaveDependency(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (ProcessDependencyWithTwoNodes(func_graph, cnode, true) == lite::RET_OK) {
    return lite::RET_OK;
  }
  if (ProcessDependencyWithTwoNodes(func_graph, cnode, false) == lite::RET_OK) {
    return lite::RET_OK;
  }
  auto make_tuple_node = std::make_shared<ops::MakeTuple>();
  MS_CHECK_TRUE_MSG(make_tuple_node != nullptr, lite::RET_ERROR, "make tuple node Failed");
  auto make_tuple_prim_c = make_tuple_node->GetPrim();
  MS_CHECK_TRUE_MSG(make_tuple_prim_c != nullptr, lite::RET_ERROR, "make tuple prim c Failed");
  auto make_tuple_prim = NewValueNode(make_tuple_prim_c);
  MS_CHECK_TRUE_MSG(make_tuple_prim != nullptr, lite::RET_ERROR, "NewCNode Failed");
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_ERROR, "manager is nullptr");
  if (CheckPrimitiveType(cnode->input(0), prim::kPrimTranspose)) {
    if (!manager->Replace(cnode->input(0)->cast<CNodePtr>()->input(0), make_tuple_prim)) {
      MS_LOG(ERROR) << "replace node failed.";
      return lite::RET_ERROR;
    }
    return RET_OK;
  }
  if (!manager->Replace(cnode->input(0), make_tuple_prim)) {
    MS_LOG(ERROR) << "replace node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}
}  // namespace

int RemoveRedundantOpPass::ReplaceOp(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager) {
  MS_CHECK_TRUE_MSG(anf_node != nullptr, RET_ERROR, "anf_node is nullptr");
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "manager is nullptr");
  if (!utils::isa<CNodePtr>(anf_node)) {
    MS_LOG(DEBUG) << "anf node is node a cnode.";
    return lite::RET_NO_CHANGE;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (CheckPrimitiveType(anf_node, kPrimIdentity)) {
    if (cnode->size() != kInputSizeTwo) {
      MS_LOG(DEBUG) << "The node inputs size is bigger than 1";
      remove_cnode_.insert(anf_node);
      return lite::RET_NO_CHANGE;
    }
  }
  if (CheckPrimitiveType(anf_node, prim::kPrimDepend)) {
    if (cnode->size() != kInputSizeTwo) {
      MS_LOG(DEBUG) << "The node inputs size is bigger than 1";
      remove_cnode_.insert(anf_node);
      return lite::RET_NO_CHANGE;
    }
  }
  if (CheckPrimitiveType(anf_node, prim::kPrimTranspose)) {
    if (cnode->size() != kInputSizeThree) {
      MS_LOG(DEBUG) << "The node inputs size is bigger than 2";
      remove_cnode_.insert(anf_node);
      return lite::RET_NO_CHANGE;
    }
  }

  bool replace_succ = manager->Replace(anf_node, cnode->input(1));
  if (!replace_succ) {
    MS_LOG(ERROR) << "replace redundant op failed.";
    return lite::RET_ERROR;
  }
  return RET_OK;
}

int RemoveRedundantOpPass::ReplaceUpdateStateOp(const FuncGraphPtr &func_graph, const AnfNodePtr &anf_node) {
  if (!utils::isa<CNodePtr>(anf_node)) {
    MS_LOG(DEBUG) << "anf node is node a cnode.";
    return lite::RET_NO_CHANGE;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (ReplaceUpdateStateWithMonad(func_graph, cnode, remove_side_effect_) == lite::RET_OK) {
    return lite::RET_OK;
  }

  if (ProcessInputIsMonad(func_graph, cnode) == lite::RET_OK) {
    return lite::RET_OK;
  }
  // both of two inputs are not monad, but have dependency.
  return ProcessInputHaveDependency(func_graph, cnode);
}

int RemoveRedundantOpPass::ReplaceTupleGetItem(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager) {
  if (!utils::isa<CNodePtr>(anf_node)) {
    MS_LOG(DEBUG) << "anf node is node a cnode.";
    return lite::RET_NO_CHANGE;
  }
  if (!CheckPrimitiveType(anf_node, prim::kPrimTupleGetItem)) {
    return lite::RET_NO_CHANGE;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (cnode->size() != kInputSizeThree) {
    MS_LOG(ERROR) << "TupleGetItem should have 3 inputs, got " << cnode->size();
    return RET_ERROR;
  }
  if (!CheckPrimitiveType(cnode->input(1), kPrimIdentity)) {
    return lite::RET_NO_CHANGE;
  }
  auto get_item_input_cnode = cnode->input(1)->cast<CNodePtr>();
  auto index_vnode = cnode->input(kInputIndexTwo);
  if (!utils::isa<ValueNode>(index_vnode)) {
    MS_LOG(ERROR) << "TupleGetItem's input 2 is not valuenode";
    return lite::RET_ERROR;
  }
  MS_CHECK_TRUE_MSG(!CastToInt(index_vnode->cast<ValueNodePtr>()->value()).empty(), RET_ERROR, "value is empty");
  int index = CastToInt(index_vnode->cast<ValueNodePtr>()->value()).front();
  int input_cnode_inputs_size = static_cast<int>(get_item_input_cnode->size());
  if ((index + 1) >= input_cnode_inputs_size) {
    MS_LOG(ERROR) << "value node index is out of range.";
    return lite::RET_ERROR;
  }
  bool replace_succ = manager->Replace(anf_node, get_item_input_cnode->input(index + 1));
  if (!replace_succ) {
    MS_LOG(ERROR) << "replace identity failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

int RemoveRedundantOpPass::RemoveDropoutOp(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager) {
  MS_CHECK_TRUE_MSG(anf_node != nullptr, RET_ERROR, "anf_node is nullptr!");
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "manager is nullptr!");
  if (!utils::isa<CNodePtr>(anf_node)) {
    MS_LOG(DEBUG) << "anf node is node a cnode.";
    return lite::RET_NO_CHANGE;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (cnode->size() > kInputSizeTwo) {
    MS_LOG(ERROR) << "dropout input invalid.";
    return lite::RET_ERROR;
  }
  if (!utils::isa<abstract::AbstractTuplePtr>(anf_node->abstract())) {
    MS_LOG(DEBUG) << "dropout output size is one.";
    if (!manager->Replace(anf_node, cnode->input(1))) {
      MS_LOG(ERROR) << "replace node failed.";
      return lite::RET_ERROR;
    }
  } else {
    auto node_users = manager->node_users()[anf_node];
    for (auto &node_user : node_users) {
      auto node = node_user.first;
      if (!CheckPrimitiveType(node, prim::kPrimTupleGetItem)) {
        MS_LOG(ERROR) << "dropout out node is invalid.";
        return lite::RET_ERROR;
      }
      MS_CHECK_TRUE_MSG(node->cast<CNodePtr>() != nullptr, RET_ERROR, "node is not cnode!");
      MS_CHECK_TRUE_MSG(node->cast<CNodePtr>()->size() >= kInputSizeThree, RET_ERROR, "size of cnode should >= 3!");
      auto get_index_node = node->cast<CNodePtr>()->input(kInputIndexTwo)->cast<ValueNodePtr>();
      if (get_index_node == nullptr) {
        MS_LOG(ERROR) << "tuple get item node is invalid.";
        return lite::RET_ERROR;
      }
      auto get_index = CastToInt(get_index_node->value()).front();
      if (get_index > 0 && !manager->node_users()[node].empty()) {
        MS_LOG(DEBUG) << "dropout's second output is useful.";
        continue;
      }
      if (!manager->Replace(node, cnode->input(1))) {
        MS_LOG(ERROR) << "replace node failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return lite::RET_OK;
}

int RemoveRedundantOpPass::GetConstDataFromInputNode(const CNodePtr &cnode, lite::DataInfo *data_info) {
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  MS_CHECK_TRUE_MSG(data_info != nullptr, RET_ERROR, "data_info is nullptr!");
  auto padding_node = cnode->input(kInputIndexTwo);
  MS_CHECK_TRUE_MSG(padding_node != nullptr, RET_ERROR, "padding_node is nullptr!");
  if (utils::isa<Parameter>(padding_node)) {
    auto status = lite::FetchDataFromParameterNode(cnode, kIndexNum, converter::kFmkTypeMs, data_info, true);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "fetch data from parameter node failed.";
      return lite::RET_ERROR;
    }
  } else if (utils::isa<ValueNode>(padding_node)) {
    auto status = lite::FetchDataFromValueNode(cnode, kIndexNum, converter::kFmkTypeMs, false, data_info, true);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "fetch data from value node failed.";
      return lite::RET_ERROR;
    }
  }
  return lite::RET_OK;
}

int RemoveRedundantOpPass::RemoveInvalidPadOp(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager) {
  if (!utils::isa<CNodePtr>(anf_node)) {
    MS_LOG(DEBUG) << "anf node is node a cnode.";
    return lite::RET_NO_CHANGE;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  auto primitive = GetValueNode<mindspore::PrimitivePtr>(cnode->input(0));
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
    return lite::RET_NO_CHANGE;
  }
  auto is_invalid = true;
  if (cnode->size() > kInputSizeTwo) {
    lite::DataInfo data_info;
    if (GetConstDataFromInputNode(cnode, &data_info) != RET_OK) {
      MS_LOG(ERROR) << "Get pad data failed.";
      return lite::RET_ERROR;
    }
    is_invalid = IsPadDataAllZero(data_info);
  } else {
    auto prim_status = IsPadPrimAllZero(primitive);
    if (prim_status == lite::RET_ERROR) {
      return lite::RET_ERROR;
    }
    is_invalid = (prim_status == lite::RET_NO_CHANGE);
  }
  if (is_invalid) {
    return ReplaceOp(anf_node, manager);
  }
  return lite::RET_OK;
}

bool RemoveRedundantOpPass::IsPadDataAllZero(const lite::DataInfo &data_info) {
  if (data_info.data_.empty()) {
    return false;
  }
  auto pad_data = reinterpret_cast<const int *>(data_info.data_.data());
  size_t num = data_info.data_.size() / sizeof(int);
  for (size_t i = 0; i < num; ++i) {
    if (pad_data[i] != 0) {
      return false;
    }
  }
  return true;
}

int RemoveRedundantOpPass::IsPadPrimAllZero(const mindspore::PrimitivePtr &primitive) {
  auto pad_prim = api::MakeShared<mindspore::ops::PadFusion>(primitive);
  MS_CHECK_TRUE_RET(pad_prim != nullptr, lite::RET_ERROR);
  MS_CHECK_TRUE_RET(pad_prim->GetAttr(ops::kPaddings) != nullptr, lite::RET_ERROR);
  auto pad_data = pad_prim->get_paddings();
  for (size_t i = 0; i < pad_data.size(); i++) {
    for (size_t j = 0; j < pad_data[i].size(); j++) {
      if (pad_data[i][j] != 0) {
        return lite::RET_OK;
      }
    }
  }
  return lite::RET_NO_CHANGE;
}

int RemoveRedundantOpPass::RemoveInvalidTransposeOp(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager) {
  auto cnode = anf_node->cast<CNodePtr>();
  MS_CHECK_TRUE_MSG(cnode != nullptr, RET_ERROR, "cnode is nullptr!");
  if (cnode->size() != kInputSizeThree) {
    MS_LOG(DEBUG) << "The node inputs size is bigger than 2";
    return lite::RET_NO_CHANGE;
  }
  auto index_node = cnode->inputs()[kInputIndexTwo]->cast<ParameterPtr>();
  if (index_node == nullptr || !index_node->has_default()) {
    return RET_OK;
  }
  auto tensor_info = std::dynamic_pointer_cast<tensor::Tensor>(index_node->default_param());
  MS_CHECK_TRUE_MSG(tensor_info != nullptr, RET_ERROR, "tensor_info is nullptr!");
  if (tensor_info->Size() != 0) {
    return RET_OK;
  }
  return ReplaceOp(anf_node, manager);
}

int RemoveRedundantOpPass::FlattenMakeTuple(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "manager is nullptr!");
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (!cnode) {
      continue;
    }
    if (opt::CheckPrimitiveType(cnode, prim::kPrimMakeTuple)) {
      std::vector<AnfNodePtr> new_inputs;
      auto inputs = cnode->inputs();
      new_inputs.push_back(inputs[0]);
      bool has_make_tuple = false;
      if (lite::GetFlattenInputsIfMakeTuple(cnode, &new_inputs, &has_make_tuple) != RET_OK) {
        MS_LOG(WARNING) << "Failed to get flatten inputs of cnode, node " << cnode->fullname_with_scope();
        continue;
      }
      if (has_make_tuple) {
        auto new_cnode = func_graph->NewCNode(new_inputs);
        MS_CHECK_TRUE_MSG(new_cnode != nullptr, RET_ERROR, "Failed to create New node.");
        new_cnode->set_abstract(cnode->abstract());
        new_cnode->set_fullname_with_scope(cnode->fullname_with_scope() + "_flatten");
        if (!manager->Replace(cnode, new_cnode)) {
          MS_LOG(ERROR) << "replace node failed.";
          return lite::RET_ERROR;
        }
      }
    } else if (opt::CheckPrimitiveType(cnode, prim::kPrimTupleGetItem)) {
      auto real_node = opt::GetTupleGetItemRealInput(cnode);
      if (!real_node) {
        MS_LOG(WARNING) << "Failed to get tuple real input, node " << cnode->fullname_with_scope();
        continue;
      }
      auto real_node_as_cnode = real_node->cast<CNodePtr>();
      if (real_node_as_cnode && CheckPrimitiveType(real_node, prim::kPrimMakeTuple)) {
        auto idx = opt::GetTupleGetItemOutIndex(cnode);
        if (!manager->Replace(cnode, real_node_as_cnode->input(idx))) {
          MS_LOG(ERROR) << "replace node failed.";
          return lite::RET_ERROR;
        }
      }
    }
  }
  return RET_OK;
}

int RemoveRedundantOpPass::RemoveUmonad(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "func_graph is nullptr!");
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "manager is nullptr!");
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (!cnode) {
      continue;
    }
    if (!opt::CheckPrimitiveType(cnode, prim::kPrimDepend)) {
      continue;
    }
    if (cnode->size() < lite::kDependInputSize) {
      MS_LOG(ERROR) << "Depend input size " << cnode->size() << " cannot less than " << lite::kDependInputSize;
      continue;
    }
    auto depend_src = cnode->input(kIndex1);
    auto depend_dst = cnode->input(kIndex2);
    auto depend_dst_as_cnode = depend_dst->cast<CNodePtr>();
    if (depend_dst_as_cnode && opt::CheckPrimitiveType(depend_dst_as_cnode, prim::kPrimUpdateState)) {
      if (!manager->Replace(cnode, depend_src)) {
        MS_LOG(ERROR) << "replace node failed.";
        return lite::RET_ERROR;
      }
    }
  }
  return RET_OK;
}

int RemoveRedundantOpPass::RemoveRedundantOp(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                             const AnfNodePtr &node) {
  int status = RET_OK;
  if (CheckPrimitiveType(node, kPrimIdentity)) {
    status = ReplaceOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimLoad)) {
    status = ReplaceOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimTensorMove)) {
    status = ReplaceOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimUpdateState) && !keep_update_state_) {
    status = ReplaceUpdateStateOp(func_graph, node);
  }
  if (CheckPrimitiveType(node, prim::kPrimTupleGetItem)) {
    status = ReplaceTupleGetItem(node, manager);
  }
  if (!is_train_model_ && CheckPrimitiveType(node, prim::kPrimDropout)) {
    status = RemoveDropoutOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimPadFusion)) {
    status = RemoveInvalidPadOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimTranspose)) {
    status = RemoveInvalidTransposeOp(node, manager);
  }
  if (CheckPrimitiveType(node, prim::kPrimIf) || CheckPrimitiveType(node, prim::kPrimWhile)) {
    auto sub_func_graph = GetValueNode<FuncGraphPtr>(node->cast<CNodePtr>()->input(1));
    if (sub_func_graph == nullptr) {
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
      return lite::RET_NULL_PTR;
    }
    (void)Run(sub_func_graph);
    sub_func_graph = GetValueNode<FuncGraphPtr>(node->cast<CNodePtr>()->input(2));
    if (sub_func_graph == nullptr) {
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
      return lite::RET_NULL_PTR;
    }
    (void)Run(sub_func_graph);
  }
  return status;
}

bool RemoveRedundantOpPass::Run(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, false, "func_graph is nullptr!");
  auto manager = Manage(func_graph, true);
  MS_CHECK_TRUE_MSG(manager != nullptr, false, "manager is nullptr!");
  if (!is_train_model_) {
    auto ret = RemoveUmonad(func_graph, manager);
    if (ret != lite::RET_OK) {
      MS_LOG(ERROR) << "remove umonad.";
      return false;
    }
  }

  auto node_list = TopoSort(func_graph->get_return());
  int status = RET_OK;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    status = RemoveRedundantOp(func_graph, manager, node);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "remove identity pass is failed.";
      return false;
    }
  }
  for (auto &node : remove_cnode_) {
    func_graph->DropNode(node);
  }
  FlattenMakeTuple(func_graph, manager);
  remove_cnode_.clear();
  return true;
}
}  // namespace mindspore::opt
