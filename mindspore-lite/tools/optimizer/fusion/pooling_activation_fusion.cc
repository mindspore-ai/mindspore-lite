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
#include "tools/optimizer/fusion/pooling_activation_fusion.h"

#include <memory>

#include "mindspore/ops/op_def/lite_ops.h"
#include "nnacl_c/op_base.h"
#include "src/common/ops/primitive/activation.h"
#include "ops_utils/op_utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quantizer/quant_params.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"

namespace mindspore::opt {
namespace {
bool IsPoolNode(const BaseRef &n) {
  if (utils::isa<AnfNodePtr>(n)) {
    auto anf_node = utils::cast<AnfNodePtr>(n);
    return CheckPrimitiveType(anf_node, prim::kPrimAvgPoolFusion) ||
           CheckPrimitiveType(anf_node, prim::kPrimMaxPoolFusion);
  }
  return false;
}

mindspore::ActivationType CheckActivationNode(const mindspore::AnfNodePtr &node) {
  auto act_node = node->cast<CNodePtr>();
  if (act_node == nullptr || IsMarkedTrainOp(act_node) || act_node->size() != kInputSizeTwo ||
      !CheckPrimitiveType(act_node, prim::kPrimActivation)) {
    return mindspore::NO_ACTIVATION;
  }
  auto act_prim_c = GetCNodePrimitive(act_node->input(0));
  if (act_prim_c == nullptr) {
    MS_LOG(ERROR) << "activation prim is nullptr.";
    return mindspore::NO_ACTIVATION;
  }
  auto act_type_attr = act_prim_c->GetAttr(ops::kActivationType);
  if (act_type_attr != nullptr) {
    auto act_type = static_cast<mindspore::ActivationType>(GetValue<int64_t>(act_type_attr));
    if (act_type == mindspore::RELU || act_type == mindspore::RELU6) {
      return act_type;
    }
  }
  return mindspore::NO_ACTIVATION;
}

bool IsValidFusionInput(const AnfNodePtr &node, const mindspore::FuncGraphPtr &func_graph) {
  if (node == nullptr || !node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  return cnode != nullptr && !IsMultiOutputTensors(func_graph, node) && !IsMarkedTrainOp(cnode);
}

AnfNodePtr GetValidPoolNode(const std::string &pattern_name, const CNodePtr &act_node,
                            const mindspore::FuncGraphPtr &func_graph) {
  if (act_node == nullptr || func_graph == nullptr) {
    MS_LOG(ERROR) << "act_node or func_graph is nullptr.";
    return nullptr;
  }
  if (pattern_name == "PoolActivation") {
    auto pool_node = act_node->input(1);
    return IsValidFusionInput(pool_node, func_graph) ? pool_node : nullptr;
  } else if (pattern_name == "PoolTransposeActivation") {
    auto transpose_node = act_node->input(1);
    auto transpose_cnode = transpose_node == nullptr ? nullptr : transpose_node->cast<CNodePtr>();
    if (transpose_cnode == nullptr || !IsValidFusionInput(transpose_cnode, func_graph) ||
        !CheckPrimitiveType(transpose_cnode, prim::kPrimTranspose)) {
      return nullptr;
    }
    auto pool_node = transpose_cnode->input(1);
    return IsValidFusionInput(pool_node, func_graph) ? pool_node : nullptr;
  } else {
    MS_LOG(INFO) << "Unknown pattern name: " << pattern_name << ", skip fusion";
    return nullptr;
  }
}
}  // namespace
VectorRef PoolingActivationFusion::DefineFirstPattern() const {
  auto is_pool = std::make_shared<CondVar>(IsPoolNode);
  MS_CHECK_TRUE_RET(is_pool != nullptr, {});
  auto is_activation = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimActivation>);
  MS_CHECK_TRUE_RET(is_activation != nullptr, {});
  return VectorRef({is_activation, is_pool});
}

VectorRef PoolingActivationFusion::DefineSecondPattern() const {
  auto is_pool = std::make_shared<CondVar>(IsPoolNode);
  MS_CHECK_TRUE_RET(is_pool != nullptr, {});
  auto is_transpose = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimTranspose>);
  MS_CHECK_TRUE_RET(is_transpose != nullptr, {});
  auto is_var = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(is_var != nullptr, {});
  auto transpose_with_pool = VectorRef({is_transpose, is_pool, is_var});
  auto is_activation = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimActivation>);
  MS_CHECK_TRUE_RET(is_activation != nullptr, {});
  return VectorRef({is_activation, transpose_with_pool});
}

std::unordered_map<std::string, VectorRef> PoolingActivationFusion::DefinePatterns() const {
  std::unordered_map<std::string, VectorRef> patterns;
  patterns["PoolActivation"] = DefineFirstPattern();
  patterns["PoolTransposeActivation"] = DefineSecondPattern();
  return patterns;
}

AnfNodePtr PoolingActivationFusion::Process(const std::string &pattern_name, const mindspore::FuncGraphPtr &func_graph,
                                            const mindspore::AnfNodePtr &node, const mindspore::EquivPtr &) const {
  if (func_graph == nullptr || node == nullptr) {
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return nullptr;
  }
  auto act_type = CheckActivationNode(node);
  if (act_type == mindspore::NO_ACTIVATION) {
    return nullptr;
  }
  auto act_node = node->cast<CNodePtr>();
  auto pool_node = GetValidPoolNode(pattern_name, act_node, func_graph);
  MS_CHECK_TRUE_RET(pool_node != nullptr, nullptr);

  auto pool_cnode = pool_node->cast<CNodePtr>();
  if (!CheckPrimitiveType(pool_cnode, prim::kPrimAvgPoolFusion) &&
      !CheckPrimitiveType(pool_cnode, prim::kPrimMaxPoolFusion)) {
    MS_LOG(ERROR) << "pool activation pass match only AveragePool or MaxPool";
    return nullptr;
  }
  auto pool_prim = GetValueNode<PrimitivePtr>(pool_cnode->input(0));
  MS_CHECK_TRUE_MSG(pool_prim != nullptr, nullptr, "pool prim is nullptr.");
  auto pool_act_type = mindspore::NO_ACTIVATION;
  if (pool_prim->GetAttr(ops::kActivationType) != nullptr) {
    pool_act_type = static_cast<mindspore::ActivationType>(GetValue<int64_t>(pool_prim->GetAttr(ops::kActivationType)));
  }
  if (pool_act_type != mindspore::NO_ACTIVATION) {
    MS_LOG(DEBUG) << "Pool node already has activation type " << pool_act_type << ", skip fusion";
    return nullptr;
  }

  pool_prim->AddAttr(ops::kActivationType, MakeValue<int64_t>(act_type));
  return (pattern_name == "PoolActivation") ? pool_node : act_node->input(1);
}
}  // namespace mindspore::opt
