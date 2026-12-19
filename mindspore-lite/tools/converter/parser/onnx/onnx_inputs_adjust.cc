/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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
#include "tools/converter/parser/onnx/onnx_inputs_adjust.h"
#include <vector>
#include <string>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <climits>
#include <memory>
#include <set>
#include <map>
#include "mindspore/ops/op_def/random_ops.h"
#include "infer/eltwise.h"
#include "src/common/ops/primitive/add_fusion.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "infer/resize.h"
#include "infer/random_normal.h"
#include "infer/roi_align.h"
#include "infer/multinomial.h"
#include "infer/affine_grid.h"
#include "infer/clip.h"
#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "tools/common/tensor_util.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/common/node_util.h"
#include "tools/lite_exporter/fetch_content.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_o.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_u.h"
#include "mindspore/core/include/ir/graph_utils.h"
#include "mindspore/ops/infer/gru.h"

namespace mindspore::lite {
namespace {
struct HandleCNodeContext {
  const AnfNodePtr &node;
  const CNodePtr &cnode;
  const FuncGraphPtr &func_graph;
  const converter::ConverterParameters &flag;
  bool &keep_origin_dtype;
  bool &need_update_manager;
  int &status;
};
const std::vector<int> kNH2NCPerm = {0, 3, 1, 2};
constexpr int K_BUFFER_SIZE_ONE = 1;
constexpr int kDataInfoMinLen = 2;
constexpr int kPrimInputNum = 1;
constexpr int kBinaryDataInputNum = 2;
constexpr int kFirstChainedInput = 2;
constexpr int kSingleDataInputNum = 1;
constexpr int32_t K_INT8_MIN = -128;
constexpr int32_t K_INT8_MAX = 127;
const PrimitivePtr kPrimGRU = std::make_shared<Primitive>(ops::kNameGRU);

struct InputConfig {
  AnfNodePtr min_float;
  AnfNodePtr max_float;
  AnfNodePtr min_int8;
  AnfNodePtr max_int8;
};

STATUS AddAttrToInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode, int input_num,
                      const std::string &attr_name) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(!cnode->inputs().empty(), lite::RET_ERROR);
  if (!opt::CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
  MS_CHECK_TRUE_MSG(primitive_c != nullptr, RET_NULL_PTR, "Create primitive_c return nullptr");
  MS_LOG(INFO) << "supplement " << attr_name << " attr to input";
  auto value_ptr = primitive_c->GetAttr(attr_name);
  auto inputs = cnode->inputs();
  if (static_cast<int>(inputs.size()) > input_num) {
    if (value_ptr != nullptr) {
      primitive_c->EraseAttr(attr_name);
    }
    MS_LOG(DEBUG) << "input num has been meet, which is " << inputs.size();
    return lite::RET_OK;
  } else if (static_cast<int>(inputs.size()) < input_num) {
    MS_LOG(ERROR) << "input num is invalid.";
    return lite::RET_ERROR;
  }
  if (value_ptr != nullptr) {
    auto value_data = GetValue<std::vector<int32_t>>(value_ptr);
    auto param_node =
      opt::BuildIntVecParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_" + attr_name);
    inputs.push_back(param_node);
    auto manager = func_graph->manager();
    MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "funcgraph has no manager");
    auto tr = manager->Transact();
    tr.AddEdge(cnode, param_node);
    tr.Commit();
    primitive_c->EraseAttr(attr_name);
  } else {
    MS_LOG(ERROR) << "there is no attr :" << attr_name;
    return lite::RET_ERROR;
  }

  return lite::RET_OK;
}

STATUS ReplaceTypeParameterNode(const FuncGraphPtr &func_graph, const ParameterPtr &param_node, TypeId input,
                                TypeId output, bool keep_origin_dtype) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(param_node != nullptr, RET_NULL_PTR);
  if (param_node->abstract() == nullptr) {
    MS_LOG(ERROR) << "parameter node abstract is invalid.";
    return lite::RET_NULL_PTR;
  }
  auto abstract_tensor = param_node->abstract()->cast<abstract::AbstractTensorPtr>();
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "param node has no abstract tensor.";
    return lite::RET_NULL_PTR;
  }
  if (abstract_tensor->element() == nullptr || abstract_tensor->element()->GetTypeTrack() == nullptr) {
    MS_LOG(ERROR) << "get typePtr failed.";
    return lite::RET_NULL_PTR;
  }
  if (abstract_tensor->element()->GetTypeTrack()->type_id() != input) {
    MS_LOG(DEBUG) << "The actual type is not the input type, don't need to convert.";
    return lite::RET_OK;
  }
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "funcgraph has no manager");
  if (param_node->has_default()) {
    auto default_value = param_node->default_param();
    MS_CHECK_TRUE_RET(default_value != nullptr, RET_NULL_PTR);
    auto tensor_info = default_value->cast<tensor::TensorPtr>();
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "default data is not tensor::Tensor.";
      return lite::RET_NULL_PTR;
    }
    auto param_node_new =
      opt::BuildParameterNode(func_graph, tensor_info, param_node->fullname_with_scope(), keep_origin_dtype);
    if (param_node_new == nullptr) {
      MS_LOG(ERROR) << "BuildParameterNode failed.";
      return lite::RET_NULL_PTR;
    }
    if (!manager->Replace(param_node, param_node_new)) {
      MS_LOG(ERROR) << "Replace param node failed.";
      return lite::RET_ERROR;
    }
    func_graph->DropNode(param_node);
  } else {
    // set graph input
    if (abstract_tensor->element()->GetTypeTrack()->type_id() == input) {
      abstract_tensor->element()->set_type(TypeIdToType(output));
    }
  }
  return lite::RET_OK;
}

bool ValidParameterNode(const ParameterPtr &param_node) {
  MS_CHECK_TRUE_RET(param_node != nullptr, false);
  if (!param_node->has_default()) {
    return true;
  }
  auto tensor_info = std::dynamic_pointer_cast<tensor::Tensor>(param_node->default_param());
  MS_CHECK_TRUE_RET(tensor_info != nullptr, false);
  return tensor_info->Size() != 0;
}

STATUS SplitNarySum(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (prim == nullptr) {
    return lite::RET_OK;
  }
  auto mode_attr = prim->GetAttr("mode");
  if (mode_attr != nullptr && GetValue<int64_t>(mode_attr) != static_cast<int64_t>(mindspore::EltwiseMode::SUM)) {
    return lite::RET_OK;
  }
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, RET_NULL_PTR);
  // input[0]=primitive, input[1..N]=data; 2 data inputs are natively supported
  if (cnode->inputs().size() == kPrimInputNum + 1) {
    // ONNX Sum accepts 1+ data inputs; a single one is an identity (Sum(X) == X).
    // Eltwise's infer shape and kernels require >=2 inputs, so pad with a scalar zero
    // and keep the node: removing it would leave a graph whose output is the input
    // parameter itself, which specify_graph_output_format (and the micro codegen for an
    // op-less graph) cannot handle. The extra X+0 add is trivial and numerically exact.
    float zero = 0.0f;
    auto tensor_info = CreateTensorInfo(&zero, sizeof(float), {1}, kNumberTypeFloat32);
    MS_CHECK_TRUE_RET(tensor_info != nullptr, RET_ERROR);
    auto zero_param = opt::BuildParameterNode(func_graph, tensor_info, cnode->fullname_with_scope() + "_zero");
    MS_CHECK_TRUE_RET(zero_param != nullptr, RET_ERROR);
    auto new_inputs = cnode->inputs();
    new_inputs.push_back(zero_param);
    cnode->set_inputs(new_inputs);
    opt::UpdateManager(func_graph);
    return lite::RET_OK;
  }
  if (cnode->inputs().size() <= kPrimInputNum + kBinaryDataInputNum) {
    return lite::RET_OK;
  }

  // Chain binary AddFusion: Add(Add(in1,in2), in3)...
  auto inputs = cnode->inputs();
  AnfNodePtr acc = inputs[kPrimInputNum];
  for (size_t i = kFirstChainedInput; i < inputs.size(); ++i) {
    auto add_prim = std::make_shared<ops::AddFusion>();
    MS_CHECK_TRUE_RET(add_prim != nullptr, RET_ERROR);
    auto add_prim_c = add_prim->GetPrim();
    MS_CHECK_TRUE_RET(add_prim_c != nullptr, RET_ERROR);
    auto value_node = NewValueNode(add_prim_c);
    MS_CHECK_TRUE_RET(value_node != nullptr, RET_ERROR);
    auto new_add = func_graph->NewCNode({value_node, acc, inputs[i]});
    if (new_add == nullptr) {
      MS_LOG(ERROR) << "Create add node failed.";
      return RET_ERROR;
    }
    new_add->set_fullname_with_scope(cnode->fullname_with_scope() + "_Add" + std::to_string(i));
    new_add->set_abstract(cnode->abstract());
    acc = new_add;
  }
  if (!manager->Replace(cnode, acc)) {
    MS_LOG(ERROR) << "Replace nary sum node failed.";
    return RET_ERROR;
  }
  opt::UpdateManager(func_graph);
  return lite::RET_OK;
}

STATUS AdjustNaryMaxMin(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  auto inputs = cnode->inputs();
  // input[0]=primitive, input[1..N]=data; 2 data inputs are natively supported by the
  // binary Maximum/Minimum kernels.
  if (inputs.size() > kPrimInputNum + kBinaryDataInputNum) {
    // Binary kernels read inputs[0..1] only, so data inputs beyond the 2nd are silently
    // dropped unless the node is chained here: Max(Max(in1,in2), in3)...
    auto manager = func_graph->manager();
    MS_CHECK_TRUE_RET(manager != nullptr, RET_NULL_PTR);
    bool is_min = opt::CheckPrimitiveType(cnode, prim::kPrimMinimum);
    AnfNodePtr acc = inputs[kPrimInputNum];
    for (size_t i = kFirstChainedInput; i < inputs.size(); ++i) {
      PrimitivePtr binary_prim_c;
      if (is_min) {
        auto min_prim = std::make_shared<ops::Minimum>();
        MS_CHECK_TRUE_RET(min_prim != nullptr, RET_ERROR);
        binary_prim_c = min_prim->GetPrim();
      } else {
        auto max_prim = std::make_shared<ops::Maximum>();
        MS_CHECK_TRUE_RET(max_prim != nullptr, RET_ERROR);
        binary_prim_c = max_prim->GetPrim();
      }
      MS_CHECK_TRUE_RET(binary_prim_c != nullptr, RET_ERROR);
      auto value_node = NewValueNode(binary_prim_c);
      MS_CHECK_TRUE_RET(value_node != nullptr, RET_ERROR);
      auto new_node = func_graph->NewCNode({value_node, acc, inputs[i]});
      if (new_node == nullptr) {
        MS_LOG(ERROR) << "Create max/min node failed.";
        return RET_ERROR;
      }
      new_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_Split" + std::to_string(i));
      new_node->set_abstract(cnode->abstract());
      acc = new_node;
    }
    if (!manager->Replace(cnode, acc)) {
      MS_LOG(ERROR) << "Replace nary max/min node failed.";
      return RET_ERROR;
    }
    opt::UpdateManager(func_graph);
  } else if (inputs.size() == kPrimInputNum + kSingleDataInputNum) {
    // ONNX Max/Min accept 1+ data inputs, while ArithmeticInferShape and the binary
    // kernels require >=2. Feed the single input twice: Max(X, X) == X.
    auto new_inputs = inputs;
    new_inputs.push_back(inputs[1]);
    cnode->set_inputs(new_inputs);
    opt::UpdateManager(func_graph);
  }
  return lite::RET_OK;
}

STATUS ResolveConstantOfShape(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (cnode->inputs().size() < kPrimInputNum + kSingleDataInputNum) return lite::RET_OK;
  // Check if shape input is a Parameter (from initializer)
  auto shape_input = cnode->input(1);
  auto param_node = shape_input->cast<ParameterPtr>();
  if (param_node == nullptr) return lite::RET_OK;
  auto shape_tensor = param_node->default_param();
  if (shape_tensor == nullptr) return lite::RET_OK;
  auto tensor_info = shape_tensor->cast<tensor::TensorPtr>();
  if (tensor_info == nullptr) return lite::RET_OK;
  // Read shape data and compute element count
  auto shape_data = static_cast<const int64_t *>(tensor_info->data_c());
  auto shape_size = tensor_info->DataSize() / sizeof(int64_t);
  if (shape_data == nullptr || shape_size <= 0) return lite::RET_OK;
  int64_t elem_count = 1;
  for (size_t i = 0; i < static_cast<size_t>(shape_size); ++i) {
    elem_count *= shape_data[i];
  }
  if (elem_count < 0 || elem_count > static_cast<int64_t>(INT_MAX)) {
    MS_LOG(ERROR) << "ConstantOfShape invalid element count: " << elem_count;
    return lite::RET_ERROR;
  }
  // Store element count as an attribute on the node for the populate/coder to use
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (prim != nullptr) {
    prim->set_attr("element_size", MakeValue<int64_t>(elem_count));
  }
  return lite::RET_OK;
}

STATUS ReplaceConstant(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool keep_origin_dtype) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (cnode->inputs().empty() || cnode->input(0) == nullptr) {
    MS_LOG(ERROR) << "constant cnode has no primitive.";
    return lite::RET_ERROR;
  }
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  if (value_node == nullptr) {
    MS_LOG(ERROR) << "constant input0 is not valuenode.";
    return lite::RET_ERROR;
  }
  auto value_ptr = value_node->value();
  if (value_ptr == nullptr) {
    MS_LOG(ERROR) << "value node has no value.";
    return lite::RET_ERROR;
  }
  auto primitive_c = value_ptr->cast<PrimitiveCPtr>();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "value is not primitive_c.";
    return lite::RET_ERROR;
  }
  auto tensor_info = primitive_c->GetAttr("const_data");
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "constant cnode has no data.";
    return lite::RET_ERROR;
  }
  auto tensor_info_ptr = tensor_info->cast<tensor::TensorPtr>();
  if (tensor_info_ptr == nullptr) {
    MS_LOG(ERROR) << "valueptr is not tensor::Tensorptr.";
    return lite::RET_ERROR;
  }
  auto param_node =
    opt::BuildParameterNode(func_graph, tensor_info_ptr, cnode->fullname_with_scope(), keep_origin_dtype);
  if (param_node == nullptr) {
    MS_LOG(ERROR) << "convert constant to param node failed!";
    return lite::RET_ERROR;
  }
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, RET_NULL_PTR);
  if (!manager->Replace(cnode, param_node)) {
    MS_LOG(ERROR) << "Replace param node failed.";
    return RET_ERROR;
  }
  return lite::RET_OK;
}

STATUS ReplaceTransposeWithGraphInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (cnode->size() != opt::kInputSizeThree) {
    MS_LOG(ERROR) << "onnx transpose input size should be 2, now is " << (cnode->size() - 1);
    return lite::RET_ERROR;
  }
  auto anf_node = cnode->input(1);
  MS_CHECK_TRUE_MSG(anf_node != nullptr, lite::RET_ERROR, "cnode's input is a nullptr.");
  auto param_node = anf_node->cast<ParameterPtr>();
  if (param_node == nullptr || param_node->has_default()) {
    MS_LOG(DEBUG) << "input is not graph input";
    return lite::RET_OK;
  }
  MS_CHECK_TRUE_RET(param_node->abstract() != nullptr, RET_NULL_PTR);
  if (param_node->abstract()->GetShapeTrack() == nullptr) {
    MS_LOG(ERROR) << "shape is nullptr.";
    return lite::RET_ERROR;
  }
  auto shape_ptr = param_node->abstract()->GetShapeTrack()->cast<abstract::ShapePtr>();
  if (shape_ptr == nullptr) {
    MS_LOG(ERROR) << "shape is nullptr.";
    return lite::RET_ERROR;
  }
  auto shape_vector = shape_ptr->shape();
  if (shape_vector.size() != opt::kInputSizeFour) {
    MS_LOG(DEBUG) << "only adjust 4 dims graph input.";
    return lite::RET_OK;
  }
  auto perm_anf = cnode->input(opt::kInputIndexTwo);
  MS_CHECK_TRUE_RET(perm_anf != nullptr, RET_NULL_PTR);
  auto perm_param = perm_anf->cast<ParameterPtr>();
  if (perm_param == nullptr || !perm_param->has_default() ||
      !utils::isa<tensor::TensorPtr>(perm_param->default_param())) {
    MS_LOG(DEBUG) << "transpose second input is not parameter node.";
    return lite::RET_OK;
  }
  auto perm_value = perm_param->default_param()->cast<tensor::TensorPtr>();
  MS_CHECK_TRUE_RET(perm_value != nullptr, RET_NULL_PTR);
  if (perm_value->shape().empty()) {
    MS_LOG(ERROR) << "transpose second input is invalid.";
    return lite::RET_ERROR;
  }
  std::vector<int> perm(perm_value->shape()[0]);
  if (memcpy_s(perm.data(), perm_value->shape()[0] * sizeof(int), perm_value->data_c(), perm_value->Size()) != EOK) {
    MS_LOG(ERROR) << "memcpy data failed.";
    return lite::RET_ERROR;
  }
  std::vector<int> transpose_perm;
  std::transform(perm.begin(), perm.end(), std::back_inserter(transpose_perm),
                 [](const int &val) { return val < 0 ? val + 4 : val; });
  if (transpose_perm == kNH2NCPerm) {
    auto channel = shape_vector[opt::kInputIndexThree];
    shape_vector.pop_back();
    shape_vector.insert(shape_vector.begin() + 1, channel);
    param_node->abstract()->set_shape(std::make_shared<abstract::Shape>(shape_vector));
    auto manager = func_graph->manager();
    MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "funcgraph has no manager");
    if (!manager->Replace(cnode, param_node)) {
      MS_LOG(ERROR) << "Replace param node failed.";
      return RET_ERROR;
    }
  }
  return lite::RET_OK;
}

ParameterPtr BuildAxesParamNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool keep_origin_dtype,
                                int32_t size) {
  if (keep_origin_dtype) {
    std::vector<int64_t> axes;
    for (int i = 0; i < size; ++i) {
      axes.push_back(i);
    }
    return opt::BuildInt64VecParameterNode(func_graph, axes, cnode->fullname_with_scope() + "_axises");
  }
  std::vector<int> axes;
  for (int i = 0; i < size; ++i) {
    axes.push_back(i);
  }
  return opt::BuildIntVecParameterNode(func_graph, axes, cnode->fullname_with_scope() + "_axises");
}

ParameterPtr BuildStepsParamNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool keep_origin_dtype,
                                 int32_t size) {
  if (keep_origin_dtype) {
    std::vector<int64_t> steps;
    for (int i = 0; i < size; ++i) {
      steps.push_back(1);
    }
    return opt::BuildInt64VecParameterNode(func_graph, steps, cnode->fullname_with_scope() + "_steps");
  }
  std::vector<int> steps;
  for (int i = 0; i < size; ++i) {
    steps.push_back(1);
  }
  return opt::BuildIntVecParameterNode(func_graph, steps, cnode->fullname_with_scope() + "_steps");
}

STATUS FullFillParam(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool keep_origin_dtype, int32_t size) {
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, RET_ERROR, "funcgraph has no manager");
  switch (cnode->size()) {
    case opt::kInputSizeFour: {
      auto new_param_node = BuildAxesParamNode(func_graph, cnode, keep_origin_dtype, size);
      if (new_param_node == nullptr) {
        MS_LOG(ERROR) << "new a parameter node failed!";
        return lite::RET_ERROR;
      }
      manager->AddEdge(cnode, new_param_node);
      // fall through
    }
    case opt::kInputSizeFive: {
      auto new_param_node = BuildStepsParamNode(func_graph, cnode, keep_origin_dtype, size);
      if (new_param_node == nullptr) {
        MS_LOG(ERROR) << "new a parameter node failed!";
        return lite::RET_ERROR;
      }
      manager->AddEdge(cnode, new_param_node);
      break;
    }
    default:
      MS_LOG(DEBUG) << "no need to adjust.";
      return lite::RET_OK;
  }
  return lite::RET_OK;
}

STATUS AdjustLayerNorm(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (!opt::CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid!";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->size() != opt::kInputSizeThree) {
    MS_LOG(DEBUG) << "LayerNorm node " << cnode->fullname_with_scope() << " input size is " << cnode->size()
                  << ", no need to adjust.";
    return lite::RET_OK;
  }
  auto gamma_node = cnode->input(opt::kInputIndexTwo);
  MS_CHECK_TRUE_RET(gamma_node != nullptr, RET_NULL_PTR);
  auto gamma_abstract = gamma_node->abstract();
  MS_CHECK_TRUE_RET(gamma_abstract != nullptr, lite::RET_ERROR);
  auto gamma_abstract_tensor = gamma_abstract->cast<abstract::AbstractTensorPtr>();
  MS_CHECK_TRUE_RET(gamma_abstract_tensor != nullptr, lite::RET_ERROR);
  auto gamma_shape_ptr = gamma_abstract_tensor->shape();
  MS_CHECK_TRUE_RET(gamma_shape_ptr != nullptr, lite::RET_ERROR);
  std::vector<int64_t> bias_shape = gamma_shape_ptr->shape();
  if (bias_shape.empty()) {
    MS_LOG(ERROR) << "LayerNorm node " << cnode->fullname_with_scope() << " gamma shape is empty.";
    return lite::RET_ERROR;
  }
  for (size_t i = 0; i < bias_shape.size(); ++i) {
    if (bias_shape[i] < 0) {
      MS_LOG(ERROR) << "LayerNorm node " << cnode->fullname_with_scope() << " gamma shape has dynamic dim ("
                    << bias_shape[i] << ") at index " << i;
      return RET_ERROR;
    }
  }
  const TypeId bias_dtype = kNumberTypeFloat32;
  size_t bias_data_size = 1;
  for (auto dim : bias_shape) {
    MS_CHECK_INT_MUL_NOT_OVERFLOW(static_cast<int>(bias_data_size), static_cast<int>(dim), lite::RET_ERROR);
    bias_data_size *= static_cast<size_t>(dim);
  }
  bias_data_size *= abstract::TypeIdSize(bias_dtype);
  CHECK_LESS_RETURN(bias_data_size, K_BUFFER_SIZE_ONE);
  auto bias_data = static_cast<float *>(malloc(bias_data_size));
  MS_CHECK_TRUE_RET(bias_data != nullptr, lite::RET_ERROR);
  if (memset_s(bias_data, bias_data_size, 0, bias_data_size) != EOK) {
    MS_LOG(ERROR) << "Memset bias data failed for LayerNorm node " << cnode->fullname_with_scope();
    free(bias_data);
    return lite::RET_ERROR;
  }
  auto bias_tensor = std::make_shared<tensor::Tensor>(bias_dtype, bias_shape, true, static_cast<void *>(bias_data));
  free(bias_data);
  MS_CHECK_TRUE_RET(bias_tensor != nullptr, lite::RET_ERROR);
  auto bias_param_node = opt::BuildParameterNode(func_graph, bias_tensor, cnode->fullname_with_scope() + "_bias");
  MS_CHECK_TRUE_RET(bias_param_node != nullptr, lite::RET_ERROR);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, lite::RET_ERROR);
  manager->AddEdge(cnode, bias_param_node);
  return lite::RET_OK;
}

STATUS AdjustStridedSlice(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool keep_origin_dtype) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (!opt::CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid!";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->size() == opt::kInputSizeTwo) {
    if (AddAttrToInput(func_graph, cnode, opt::kInputIndexTwo, "starts") != lite::RET_OK ||
        AddAttrToInput(func_graph, cnode, opt::kInputIndexThree, "ends") != lite::RET_OK ||
        AddAttrToInput(func_graph, cnode, opt::kInputIndexFour, "axes") != lite::RET_OK ||
        AddAttrToInput(func_graph, cnode, opt::kInputIndexFive, "steps") != lite::RET_OK) {
      MS_LOG(ERROR) << "attr to input failed!";
      return lite::RET_ERROR;
    }
  } else if (cnode->size() <= opt::kInputSizeThree) {
    MS_LOG(ERROR) << "onnx slice's input size need to be >2, now is " << (cnode->size() - 1);
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  int size = 1;
  for (size_t i = 2; i < cnode->size(); ++i) {
    auto param_anf = cnode->input(opt::kInputIndexTwo);
    MS_CHECK_TRUE_RET(param_anf != nullptr, RET_NULL_PTR);
    const auto &param_node = param_anf->cast<ParameterPtr>();
    if (param_node == nullptr || !param_node->has_default()) {
      continue;
    }
    const auto &default_data = param_node->default_param()->cast<tensor::TensorPtr>();
    if (default_data == nullptr) {
      MS_LOG(ERROR) << "this input is not a tensor::Tensor!";
      return lite::RET_ERROR;
    }
    auto shape = default_data->shape();
    for (size_t j = 0; j < shape.size(); j++) {
      MS_CHECK_GE(shape.at(j), 0, RET_ERROR);
      MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(size, static_cast<int>(shape.at(j))), RET_ERROR, "Int mul overflow.");
      size = size * static_cast<int>(shape.at(j));
    }
    break;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
  bool axes_empty = (primitive_c != nullptr && primitive_c->GetAttr("axes_empty") != nullptr &&
                     GetValue<bool>(primitive_c->GetAttr("axes_empty")));
  if (axes_empty && cnode->size() == opt::kInputSizeFive) {
    std::vector<int> default_axes;
    for (int i = 0; i < size; i++) {
      default_axes.push_back(i);
    }
    auto axes_node =
      opt::BuildIntVecParameterNode(func_graph, default_axes, cnode->fullname_with_scope() + "_default_axes");
    if (axes_node != nullptr) {
      auto node_inputs = cnode->inputs();
      node_inputs.insert(node_inputs.begin() + opt::kInputIndexFour, axes_node);
      cnode->set_inputs(node_inputs);
      primitive_c->EraseAttr("axes_empty");
    }
  }
  auto ret = FullFillParam(func_graph, cnode, keep_origin_dtype, size);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "FullFillParam failed! Ret:" << ret << "!";
    return ret;
  }
  return lite::RET_OK;
}

int32_t ToInt32Bound(float value, int32_t fallback_bound) {
  constexpr float kInt32Lowest = -2147483648.0f;
  constexpr float kInt32Upper = 2147483648.0f;
  if (value >= kInt32Lowest && value < kInt32Upper) {
    return static_cast<int32_t>(value);
  }
  return fallback_bound;
}

std::pair<std::pair<AnfNodePtr, AnfNodePtr>, std::pair<AnfNodePtr, AnfNodePtr>> BuildClipParameterNodes(
  const FuncGraphPtr &func_graph, const std::string &name, float min_value, float max_value) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "FuncGraph is null";
    return std::make_pair(std::make_pair(nullptr, nullptr), std::make_pair(nullptr, nullptr));
  }

  if (name.empty()) {
    MS_LOG(ERROR) << "Name is empty";
    return std::make_pair(std::make_pair(nullptr, nullptr), std::make_pair(nullptr, nullptr));
  }
  auto min_node = mindspore::opt::BuildFloatValueParameterNode(func_graph, min_value, name + "_min", false);
  auto max_node = mindspore::opt::BuildFloatValueParameterNode(func_graph, max_value, name + "_max", false);
  auto min_int8_node =
    mindspore::opt::BuildIntValueParameterNode(func_graph, ToInt32Bound(min_value, K_INT8_MIN), name + "_min", false);
  auto max_int8_node =
    mindspore::opt::BuildIntValueParameterNode(func_graph, ToInt32Bound(max_value, K_INT8_MAX), name + "_max", false);
  return std::make_pair(std::make_pair(min_node, max_node), std::make_pair(min_int8_node, max_int8_node));
}

TypeId GetInputType(const CNodePtr &cnode) {
  TypeId input_type = kNumberTypeFloat32;
  auto abstract_node = cnode->input(SECOND_INPUT)->abstract();
  if (abstract_node != nullptr) {
    auto abstract_tensor = abstract_node->cast<abstract::AbstractTensorPtr>();
    if (abstract_tensor != nullptr && abstract_tensor->element() != nullptr) {
      input_type = abstract_tensor->element()->GetTypeTrack()->type_id();
    }
  }
  return input_type;
}

std::vector<AnfNodePtr> BuildNewInputs(const CNodePtr &cnode, TypeId input_type, const InputConfig &input_config,
                                       const PrimitiveCPtr &primitive_c) {
  std::vector<AnfNodePtr> new_inputs;
  new_inputs.push_back(cnode->inputs()[FIRST_INPUT]);
  new_inputs.push_back(cnode->inputs()[SECOND_INPUT]);
  bool maxEmpty = false;
  bool minEmpty = false;

  if (cnode->size() == opt::kInputSizeThree) {
    maxEmpty = (primitive_c != nullptr && primitive_c->GetAttr("min_empty") != nullptr);
    minEmpty = (primitive_c != nullptr && primitive_c->GetAttr("max_empty") != nullptr);
    if (minEmpty) {
      new_inputs.push_back(cnode->inputs()[THIRD_INPUT]);
      new_inputs.push_back(input_type == kNumberTypeFloat32 ? input_config.max_float : input_config.max_int8);
    }
    if (maxEmpty) {
      new_inputs.push_back(input_type == kNumberTypeFloat32 ? input_config.min_float : input_config.min_int8);
      new_inputs.push_back(cnode->inputs()[THIRD_INPUT]);
    }
  } else if (cnode->size() == opt::kInputSizeTwo) {
    new_inputs.push_back(input_type == kNumberTypeFloat32 ? input_config.min_float : input_config.min_int8);
    new_inputs.push_back(input_type == kNumberTypeFloat32 ? input_config.max_float : input_config.max_int8);
  }

  return new_inputs;
}

STATUS AdjustClip(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  CHECK_NULL_RETURN(cnode->input(0));
  if (!opt::CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid!";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->size() == opt::kInputSizeFour) {
    return lite::RET_OK;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
  MS_CHECK_TRUE_RET(primitive_c != nullptr, RET_NULL_PTR);
  auto min_value = -FLT_MAX;
  auto max_value = FLT_MAX;
  if (cnode->size() == opt::kInputSizeTwo) {
    if (primitive_c->GetAttr("min") != nullptr) {
      min_value = GetValue<float>(primitive_c->GetAttr("min"));
    }
    if (primitive_c->GetAttr("max") != nullptr) {
      max_value = GetValue<float>(primitive_c->GetAttr("max"));
    }
  }
  auto param_nodes = BuildClipParameterNodes(func_graph, cnode->fullname_with_scope(), min_value, max_value);
  MS_CHECK_TRUE_RET(param_nodes.first.first != nullptr && param_nodes.first.second != nullptr &&
                      param_nodes.second.first != nullptr && param_nodes.second.second != nullptr,
                    RET_ERROR);
  InputConfig inputConfig;
  inputConfig.min_float = param_nodes.first.first;
  inputConfig.max_float = param_nodes.first.second;
  inputConfig.min_int8 = param_nodes.second.first;
  inputConfig.max_int8 = param_nodes.second.second;

  TypeId input_type = GetInputType(cnode);

  std::vector<AnfNodePtr> new_inputs = BuildNewInputs(cnode, input_type, inputConfig, primitive_c);
  if (new_inputs.empty()) {
    MS_LOG(ERROR) << "new_inputs is nullptr!";
    return lite::RET_ERROR;
  }
  cnode->set_inputs(new_inputs);
  opt::UpdateManager(func_graph);
  return lite::RET_OK;
}

STATUS AdjustReduce(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  if (!opt::CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid!";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  auto input_node = cnode->input(opt::kInputIndexOne);
  MS_CHECK_TRUE_RET(input_node != nullptr, RET_NULL_PTR);
  auto input_abstract = input_node->abstract();
  MS_CHECK_TRUE_RET(input_abstract != nullptr, lite::RET_ERROR);
  auto input_abstract_tensor = input_abstract->cast<abstract::AbstractTensorPtr>();
  MS_CHECK_TRUE_RET(input_abstract_tensor != nullptr, lite::RET_ERROR);
  auto input_shape_ptr = input_abstract_tensor->shape();
  MS_CHECK_TRUE_RET(input_shape_ptr != nullptr, lite::RET_ERROR);
  std::vector<int64_t> input_shape = input_shape_ptr->shape();
  if (input_shape.empty()) {
    MS_LOG(DEBUG) << "Reduce node " << cnode->fullname_with_scope() << " input shape is dynamic, no need to adjust.";
    return lite::RET_OK;
  }
  size_t input_rank = input_shape.size();

  // The ONNX Reduce parser stores "axes" as a primitive attribute; ReduceFusion consumes it as a
  // second input tensor. When the attribute is present, materialize it into the input; when it is
  // absent (axes omitted = reduce all), build the full axis list from the input rank.
  if (cnode->size() == opt::kInputSizeTwo) {
    auto attr_ret = AddAttrToInput(func_graph, cnode, opt::kInputIndexTwo, "axes");
    if (attr_ret != lite::RET_OK) {
      std::vector<int32_t> axes_shape;
      for (size_t i = 0; i < input_rank; ++i) {
        axes_shape.push_back(static_cast<int32_t>(i));
      }
      auto manager = func_graph->manager();
      MS_CHECK_TRUE_RET(manager != nullptr, lite::RET_NULL_PTR);
      auto axes_node = opt::BuildIntVecParameterNode(func_graph, axes_shape, cnode->fullname_with_scope() + "_axes");
      MS_CHECK_TRUE_RET(axes_node != nullptr, lite::RET_NULL_PTR);
      auto tr = manager->Transact();
      tr.AddEdge(cnode, axes_node);
      tr.Commit();
    }
  }

  if (cnode->size() != opt::kInputSizeThree) {
    MS_LOG(ERROR) << "Reduce node " << cnode->fullname_with_scope() << " input size is " << cnode->size()
                  << ", Reduce Node Error.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }

  auto axes_anf = cnode->input(opt::kInputIndexTwo);
  auto axes_param = axes_anf->cast<ParameterPtr>();
  if (axes_param == nullptr || !axes_param->has_default() ||
      !utils::isa<tensor::TensorPtr>(axes_param->default_param())) {
    MS_LOG(DEBUG) << "Reduce second input is not parameter node.";
    return lite::RET_OK;
  }
  auto axes_value = axes_param->default_param()->cast<tensor::TensorPtr>();
  MS_CHECK_TRUE_RET(axes_value != nullptr, RET_NULL_PTR);
  if (axes_value->shape().empty()) {
    MS_LOG(ERROR) << "reduce second input is invalid.";
    return lite::RET_ERROR;
  }
  bool is_empty_axes = axes_value->Size() == 0;
  // if axes is empty, Reduce need to reduce all
  if (is_empty_axes) {
    std::vector<int32_t> axes_shape = {};
    for (size_t i = 0; i < input_rank; ++i) {
      axes_shape.push_back(static_cast<int32_t>(i));
    }
    auto manager = func_graph->manager();
    MS_CHECK_TRUE_RET(manager != nullptr, lite::RET_NULL_PTR);
    auto axes_node =
      opt::BuildIntVecParameterNode(func_graph, axes_shape, cnode->input(opt::kInputIndexTwo)->fullname_with_scope());
    MS_CHECK_TRUE_RET(axes_node != nullptr, lite::RET_NULL_PTR);
    manager->SetEdge(cnode, opt::kInputIndexTwo, axes_node);
  }
  return lite::RET_OK;
}

STATUS AdjustResize(bool *need_update_manager, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(!cnode->inputs().empty(), lite::RET_ERROR);
  auto node = cnode->input(0);
  MS_CHECK_TRUE_RET(node != nullptr, RET_NULL_PTR);
  auto resize_prim = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(node);
  if (resize_prim == nullptr) {
    MS_LOG(ERROR) << "cnode is invalid!";
    return lite::RET_ERROR;
  }
  if (cnode->size() == opt::kInputSizeFour) {
    auto new_input = cnode->inputs();
    new_input.erase(new_input.begin() + opt::kInputIndexTwo);
    cnode->set_inputs(new_input);
    *need_update_manager = true;
  } else if (cnode->size() > opt::kInputSizeFour) {
    std::vector<AnfNodePtr> new_resize_inputs;
    new_resize_inputs.push_back(cnode->inputs()[0]);
    new_resize_inputs.push_back(cnode->inputs()[1]);

    // remove roi and checkout the scale or size as the third input.
    int shape_index = opt::kInputIndexFour;
    auto scale_node = cnode->inputs()[opt::kInputIndexThree];
    auto size_node = cnode->inputs()[opt::kInputIndexFour];
    MS_CHECK_TRUE_RET(scale_node != nullptr, RET_NULL_PTR);
    MS_CHECK_TRUE_RET(size_node != nullptr, RET_NULL_PTR);
    if (scale_node->isa<CNode>() && size_node->isa<CNode>()) {
      MS_LOG(ERROR) << "One of scale and size should be specified!";
      return lite::RET_ERROR;
    } else if ((scale_node->isa<CNode>() && size_node->isa<Parameter>()) ||
               (scale_node->isa<Parameter>() && size_node->isa<CNode>())) {
      auto param_node =
        scale_node->isa<Parameter>() ? scale_node->cast<ParameterPtr>() : size_node->cast<ParameterPtr>();
      MS_CHECK_TRUE_RET(param_node != nullptr, RET_NULL_PTR);
      if (ValidParameterNode(param_node)) {
        MS_LOG(ERROR) << "One of scale and size should be specified!";
        return lite::RET_ERROR;
      }
      shape_index = scale_node->isa<CNode>() ? opt::kInputIndexThree : opt::kInputIndexFour;
    } else if (scale_node->isa<Parameter>() && size_node->isa<Parameter>()) {
      auto scale_param = scale_node->cast<ParameterPtr>();
      auto size_param = size_node->cast<ParameterPtr>();
      MS_CHECK_TRUE_RET(scale_param != nullptr, RET_NULL_PTR);
      MS_CHECK_TRUE_RET(size_param != nullptr, RET_NULL_PTR);
      bool is_scale_valid = ValidParameterNode(scale_param);
      bool is_size_valid = ValidParameterNode(size_param);
      if (!(is_scale_valid || is_size_valid)) {
        MS_LOG(ERROR) << "One of scale and size should be specified!";
        return lite::RET_ERROR;
      }
      shape_index = is_scale_valid ? opt::kInputIndexThree : opt::kInputIndexFour;
    }
    new_resize_inputs.push_back(cnode->inputs()[shape_index]);
    cnode->set_inputs(new_resize_inputs);
    *need_update_manager = true;
  }
  return lite::RET_OK;
}

STATUS AdjustUnsqueeze(bool *need_update_manager, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(!cnode->inputs().empty(), lite::RET_ERROR);
  if (cnode->size() == opt::kInputSizeThree) {
    auto new_input = cnode->inputs();
    new_input.erase(new_input.begin() + opt::kInputIndexTwo);
    cnode->set_inputs(new_input);
    *need_update_manager = true;
  }
  return lite::RET_OK;
}

STATUS AdjustRandomNormal(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, RET_NULL_PTR);
  if (cnode->size() != 1) {
    return RET_OK;
  }
  auto random_normal_node = ops::GetOperator<ops::RandomNormal>(cnode->input(0));
  MS_CHECK_TRUE_RET(random_normal_node != nullptr, RET_ERROR);
  auto prim = random_normal_node->GetPrim();
  MS_CHECK_TRUE_RET(prim != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(prim->GetAttr(ops::kDataType) != nullptr, RET_ERROR);
  TypeId data_type = static_cast<TypeId>(GetValue<int>(prim->GetAttr(ops::kDataType)));
  MS_CHECK_TRUE_RET(prim->GetAttr(ops::kShape) != nullptr, RET_ERROR);
  std::vector<int64_t> shape = GetValue<std::vector<int64_t>>(prim->GetAttr(ops::kShape));
  size_t data_size = abstract::TypeIdSize(data_type);
  for (auto dim : shape) {
    MS_CHECK_INT_MUL_NOT_OVERFLOW(static_cast<int>(data_size), static_cast<int>(dim), RET_ERROR);
    data_size *= static_cast<size_t>(dim);
  }
  MS_CHECK_TRUE_RET(data_size != 0, RET_ERROR);
  auto data = malloc(data_size);
  if (data == nullptr) {
    MS_LOG(ERROR) << "malloc data failed.";
    return RET_ERROR;
  }
  if (memset_s(data, data_size, 0, data_size) != EOK) {
    MS_LOG(ERROR) << "malloc data failed.";
    return RET_ERROR;
  }
  auto tensor_info = CreateTensorInfo(data, data_size, shape, data_type);
  free(data);
  MS_CHECK_TRUE_RET(tensor_info != nullptr, RET_ERROR);
  auto parameter = opt::BuildParameterNode(func_graph, tensor_info, cnode->fullname_with_scope());
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "BuildParameterNode failed.";
    return RET_ERROR;
  }
  cnode->set_input(1, parameter);
  return RET_OK;
}

STATUS AdjustGatherD(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, RET_NULL_PTR);
  auto gather_d_node = ops::GetOperator<ops::GatherD>(cnode->input(0));
  MS_CHECK_TRUE_RET(gather_d_node != nullptr, RET_ERROR);
  auto prim = gather_d_node->GetPrim();
  MS_CHECK_TRUE_RET(prim != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(prim->GetAttr(ops::kDims) != nullptr, RET_ERROR);
  int32_t dim_val = GetValue<int32_t>(prim->GetAttr(ops::kDims));
  auto dim_parameter_ptr =
    mindspore::opt::BuildIntValueParameterNode(func_graph, dim_val, cnode->fullname_with_scope() + "_dim");
  MS_CHECK_TRUE_RET(dim_parameter_ptr != nullptr, RET_ERROR);
  auto attr_index = cnode->input(THIRD_INPUT);
  MS_CHECK_TRUE_RET(attr_index != nullptr, RET_NULL_PTR);
  std::vector<AnfNodePtr> new_inputs;
  new_inputs.push_back(cnode->inputs()[FIRST_INPUT]);
  new_inputs.push_back(cnode->inputs()[SECOND_INPUT]);
  new_inputs.push_back(static_cast<AnfNodePtr>(dim_parameter_ptr));
  new_inputs.push_back(attr_index);
  cnode->set_inputs(new_inputs);
  return RET_OK;
}

STATUS AdjustROIAlign(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, RET_NULL_PTR);
  if (cnode->size() != kInputNum4) {
    MS_LOG(INFO) << "RoiAlign input size is not 3, does not need to adjust.";
    return RET_OK;
  }
  auto rois = cnode->inputs()[THIRD_INPUT];
  auto batch_indices = cnode->inputs()[FOURTH_INPUT];
  auto abstract = batch_indices->abstract();
  auto cast_node =
    opt::GenCastNode(func_graph, batch_indices, cnode->fullname_with_scope() + "_Cast", kNumberTypeFloat32, abstract);
  if (cast_node == nullptr) {
    MS_LOG(ERROR) << "Create cast node failed.";
    return RET_ERROR;
  }
  std::vector<int> shape = {-1, 1};
  auto new_reshape_node = opt::GenReshapeNode(func_graph, cast_node, shape, cnode->fullname_with_scope() + "_Reshape");
  if (new_reshape_node == nullptr) {
    MS_LOG(ERROR) << "Create reshape node failed.";
    return RET_ERROR;
  }
  auto concat_prim = std::make_shared<ops::Concat>();
  MS_CHECK_TRUE_MSG(concat_prim != nullptr, RET_ERROR, "Create concat prim failed");
  auto concat_prim_c = concat_prim->GetPrim();
  MS_CHECK_TRUE_MSG(concat_prim_c != nullptr, RET_ERROR, "Create concat primc failed");
  concat_prim->set_axis(1);
  ValueNodePtr value_node = NewValueNode(concat_prim_c);
  MS_CHECK_TRUE_MSG(value_node != nullptr, RET_ERROR, "Create value node failed");
  std::vector<AnfNodePtr> op_inputs = {value_node, new_reshape_node, rois};
  auto new_concat_node = func_graph->NewCNode(op_inputs);
  if (new_concat_node == nullptr) {
    MS_LOG(ERROR) << "Create concat node failed.";
    return RET_ERROR;
  }
  new_concat_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_Concat");

  std::vector<AnfNodePtr> new_inputs;
  new_inputs.push_back(cnode->inputs()[FIRST_INPUT]);
  new_inputs.push_back(cnode->inputs()[SECOND_INPUT]);
  new_inputs.push_back(new_concat_node);
  cnode->set_inputs(new_inputs);
  opt::UpdateManager(func_graph);
  return RET_OK;
}

STATUS AdjustMultinomial(const FuncGraphPtr &func_graph, const CNodePtr &cnode, bool *need_update_manager) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, RET_NULL_PTR);
  auto multinomial_node = ops::GetOperator<ops::Multinomial>(cnode->input(0));
  MS_CHECK_TRUE_RET(multinomial_node != nullptr, RET_ERROR);

  auto prim = multinomial_node->GetPrim();
  MS_CHECK_TRUE_RET(prim != nullptr, RET_ERROR);

  MS_CHECK_TRUE_RET(prim->GetAttr("sample_size") != nullptr, RET_ERROR);
  int64_t sample_size = GetValue<int64_t>(prim->GetAttr("sample_size"));
  auto num_samples_val = static_cast<int32_t>(sample_size);

  auto sample_parameter_ptr =
    mindspore::opt::BuildIntValueParameterNode(func_graph, num_samples_val, "num_samples", true);
  MS_CHECK_TRUE_RET(sample_parameter_ptr != nullptr, RET_ERROR);

  std::vector<AnfNodePtr> new_inputs;
  new_inputs.push_back(cnode->inputs()[FIRST_INPUT]);
  new_inputs.push_back(cnode->inputs()[SECOND_INPUT]);
  new_inputs.push_back(static_cast<AnfNodePtr>(sample_parameter_ptr));
  cnode->set_inputs(new_inputs);
  *need_update_manager = true;
  opt::UpdateManager(func_graph);
  return RET_OK;
}

ParameterPtr BuildZeroParameterNode(const FuncGraphPtr &func_graph, const std::vector<int64_t> &shape, TypeId data_type,
                                    const std::string &name) {
  std::vector<int64_t> safe_shape = shape;
  std::replace_if(safe_shape.begin(), safe_shape.end(), [](int64_t dim) { return dim <= 0; }, 1);
  size_t data_size = abstract::TypeIdSize(data_type);
  for (auto dim : safe_shape) {
    MS_CHECK_INT_MUL_NOT_OVERFLOW(static_cast<int>(data_size), static_cast<int>(dim), nullptr);
    data_size *= static_cast<size_t>(dim);
  }
  auto data = calloc(data_size, 1);
  MS_CHECK_TRUE_RET(data != nullptr, nullptr);
  auto tensor_info = CreateTensorInfo(data, data_size, safe_shape, data_type);
  free(data);
  MS_CHECK_TRUE_RET(tensor_info != nullptr, nullptr);
  auto param_node = opt::BuildParameterNode(func_graph, tensor_info, name);
  return param_node;
}

struct GruWeightInfo {
  int num_directions = 0;
  int hidden_size = 0;
};

STATUS ParseGruWeightInfo(const AnfNodePtr &weight_anf, GruWeightInfo *info) {
  MS_CHECK_TRUE_RET(weight_anf != nullptr, RET_ERROR);
  auto weight_param = weight_anf->cast<ParameterPtr>();
  if (weight_param == nullptr || !weight_param->has_default()) {
    MS_LOG(ERROR) << "GRU weight W must be a constant parameter";
    return RET_ERROR;
  }
  auto weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(weight_param->default_param());
  MS_CHECK_TRUE_RET(weight_tensor != nullptr, RET_ERROR);
  auto w_shape = weight_tensor->shape();
  if (w_shape.size() != C3NUM) {
    MS_LOG(ERROR) << "GRU weight W shape must be 3D, got " << w_shape.size();
    return RET_ERROR;
  }
  info->num_directions = static_cast<int>(w_shape[0]);
  info->hidden_size = static_cast<int>(w_shape[1]) / C3NUM;
  return RET_OK;
}

int ParseGruBatchSize(const AnfNodePtr &x_anf) {
  if (x_anf == nullptr || x_anf->abstract() == nullptr) {
    return 1;
  }
  auto shape_track = x_anf->abstract()->GetShapeTrack();
  if (shape_track == nullptr) {
    return 1;
  }
  auto shape_ptr = shape_track->cast<abstract::ShapePtr>();
  if (shape_ptr == nullptr || shape_ptr->shape().size() < C2NUM) {
    return 1;
  }
  auto bs_dim = shape_ptr->shape()[1];
  return (bs_dim > 0) ? static_cast<int>(bs_dim) : 1;
}

std::map<int, AnfNodePtr> BuildGruOnnxPosMap(const std::vector<AnfNodePtr> &inputs, const PrimitiveCPtr &primitive_c) {
  std::set<int> empty_set;
  auto empty_attr = primitive_c->GetAttr("empty_input_indices");
  if (empty_attr != nullptr) {
    auto empty_vec = GetValue<std::vector<int>>(empty_attr);
    empty_set = std::set<int>(empty_vec.begin(), empty_vec.end());
  }

  std::map<int, AnfNodePtr> onnx_pos_to_node;
  int non_empty_idx = 1;  // start at 1 because inputs[0] is value_node
  int onnx_total = static_cast<int>(inputs.size() - 1 + empty_set.size());
  for (int pos = 0; pos < onnx_total && non_empty_idx < static_cast<int>(inputs.size()); pos++) {
    if (empty_set.count(pos) > 0) {
      continue;
    }
    onnx_pos_to_node[pos] = inputs[non_empty_idx];
    non_empty_idx++;
  }
  return onnx_pos_to_node;
}

AnfNodePtr BuildGruOptionalInput(const FuncGraphPtr &func_graph, bool has_input, const AnfNodePtr &existing_input,
                                 const std::vector<int64_t> &default_shape, TypeId data_type, const std::string &name) {
  if (has_input) {
    return existing_input;
  }
  return BuildZeroParameterNode(func_graph, default_shape, data_type, name);
}

struct GruOptionalInputs {
  AnfNodePtr bias_input;
  AnfNodePtr seq_lens_input;
  AnfNodePtr initial_h_input;
  bool has_bias = false;
  bool has_seq_lens = false;
  bool has_initial_h = false;
};

STATUS BuildGruDefaultInputs(const FuncGraphPtr &func_graph, const CNodePtr &cnode, int num_directions, int batch_size,
                             int hidden_size, const std::map<int, AnfNodePtr> &onnx_pos_to_node,
                             GruOptionalInputs *opt_inputs) {
  constexpr int kOnnxBiasIndex = 3;
  constexpr int kOnnxSeqLensIndex = 4;
  constexpr int kOnnxInitialHIndex = 5;
  auto scope = cnode->fullname_with_scope();

  opt_inputs->has_bias = (onnx_pos_to_node.count(kOnnxBiasIndex) > 0);
  opt_inputs->has_seq_lens = (onnx_pos_to_node.count(kOnnxSeqLensIndex) > 0);
  opt_inputs->has_initial_h = (onnx_pos_to_node.count(kOnnxInitialHIndex) > 0);

  opt_inputs->bias_input =
    BuildGruOptionalInput(func_graph, opt_inputs->has_bias,
                          onnx_pos_to_node.count(kOnnxBiasIndex) > 0 ? onnx_pos_to_node.at(kOnnxBiasIndex) : nullptr,
                          {num_directions, 6 * hidden_size}, kNumberTypeFloat32, scope + "_bias");
  MS_CHECK_TRUE_RET(opt_inputs->bias_input != nullptr, RET_ERROR);

  opt_inputs->seq_lens_input = BuildGruOptionalInput(
    func_graph, opt_inputs->has_seq_lens, opt_inputs->has_seq_lens ? onnx_pos_to_node.at(kOnnxSeqLensIndex) : nullptr,
    {batch_size}, kNumberTypeInt32, scope + "_seq_lens");
  MS_CHECK_TRUE_RET(opt_inputs->seq_lens_input != nullptr, RET_ERROR);

  opt_inputs->initial_h_input =
    BuildGruOptionalInput(func_graph, opt_inputs->has_initial_h,
                          opt_inputs->has_initial_h ? onnx_pos_to_node.at(kOnnxInitialHIndex) : nullptr,
                          {num_directions, batch_size, hidden_size}, kNumberTypeFloat32, scope + "_initial_h");
  MS_CHECK_TRUE_RET(opt_inputs->initial_h_input != nullptr, RET_ERROR);

  return RET_OK;
}

STATUS AdjustGru(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_NULL_PTR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_NULL_PTR);
  // ONNX GRU inputs: [X, W, R, B(opt), seq_lens(opt), initial_h(opt)]
  // We ensure the CNode always has 7 inputs (value_node + 6 data inputs) in ONNX order.
  constexpr size_t kGruFullInputSize = 7;  // 1 value_node + 6 data inputs
  constexpr size_t kGruMinDataInputs = 3;  // X, W, R are required

  if (cnode->size() >= kGruFullInputSize) {
    return RET_OK;
  }
  auto inputs = cnode->inputs();
  if (inputs.size() < kGruMinDataInputs + 1) {
    MS_LOG(ERROR) << "GRU node must have at least 3 data inputs, but got " << (inputs.size() - 1);
    return RET_ERROR;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(cnode->input(0));
  MS_CHECK_TRUE_MSG(primitive_c != nullptr, RET_NULL_PTR, "Create primitive_c return nullptr");

  GruWeightInfo weight_info;
  auto ret = ParseGruWeightInfo(inputs[THIRD_INPUT], &weight_info);
  if (ret != RET_OK) {
    return ret;
  }
  int batch_size = ParseGruBatchSize(inputs[SECOND_INPUT]);

  auto onnx_pos_to_node = BuildGruOnnxPosMap(inputs, primitive_c);
  primitive_c->EraseAttr("empty_input_indices");

  GruOptionalInputs opt_inputs;
  ret = BuildGruDefaultInputs(func_graph, cnode, weight_info.num_directions, batch_size, weight_info.hidden_size,
                              onnx_pos_to_node, &opt_inputs);
  if (ret != RET_OK) {
    return ret;
  }

  // Build new inputs in ONNX order: [value_node, X, W, R, B, seq_lens, initial_h]
  std::vector<AnfNodePtr> new_inputs;
  new_inputs.push_back(inputs[0]);                // value_node
  new_inputs.push_back(onnx_pos_to_node[0]);      // X
  new_inputs.push_back(onnx_pos_to_node[1]);      // W
  new_inputs.push_back(onnx_pos_to_node[C2NUM]);  // R
  new_inputs.push_back(opt_inputs.bias_input);
  new_inputs.push_back(opt_inputs.seq_lens_input);
  new_inputs.push_back(opt_inputs.initial_h_input);

  (void)primitive_c->AddAttr("has_bias", MakeValue(opt_inputs.has_bias));
  (void)primitive_c->AddAttr("has_seq_lens", MakeValue(opt_inputs.has_seq_lens));
  (void)primitive_c->AddAttr("has_initial_h", MakeValue(opt_inputs.has_initial_h));
  cnode->set_inputs(new_inputs);
  return RET_OK;
}

STATUS AdjustOneHot(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr && cnode != nullptr, RET_NULL_PTR);
  auto onehot_node = ops::GetOperator<ops::OneHot>(cnode->input(0));
  MS_CHECK_TRUE_RET(onehot_node != nullptr, RET_ERROR);

  auto prim = onehot_node->GetPrim();
  MS_CHECK_TRUE_RET(prim != nullptr, RET_ERROR);

  auto value_input = cnode->inputs()[kInputNum3];
  MS_CHECK_TRUE_RET(value_input != nullptr, RET_ERROR);

  DataInfo data_info;
  if (cnode->size() > kInputNum3 &&
      FetchDataFromParameterNode(cnode, kInputNum3, converter::kFmkTypeMs, &data_info, true) == lite::RET_OK) {
    if (data_info.data_type_ != static_cast<int>(kNumberTypeFloat32) &&
        data_info.data_type_ != static_cast<int>(kNumberTypeInt32)) {
      MS_LOG(ERROR) << "data_type not correct";
      return RET_ERROR;
    }
    if (data_info.data_.data() == nullptr) {
      MS_LOG(ERROR) << "data is nullptr. " << cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (data_info.data_.size() < kDataInfoMinLen) {
      MS_LOG(ERROR) << "data_info.data_ size is less than 2!";
      return RET_ERROR;
    }
    float data1 = 0;
    float data2 = 0;
    if (data_info.data_type_ == static_cast<int>(kNumberTypeFloat32)) {
      data1 = reinterpret_cast<float *>(data_info.data_.data())[FIRST_INPUT];
      data2 = reinterpret_cast<float *>(data_info.data_.data())[SECOND_INPUT];
    } else if (data_info.data_type_ == static_cast<int>(kNumberTypeInt32)) {
      auto int_data1 = reinterpret_cast<int32_t *>(data_info.data_.data())[FIRST_INPUT];
      auto int_data2 = reinterpret_cast<int32_t *>(data_info.data_.data())[SECOND_INPUT];
      data1 = static_cast<float>(int_data1);
      data2 = static_cast<float>(int_data2);
    }

    auto off_value_parameter = mindspore::opt::BuildFloatValueParameterNode(
      func_graph, data1, cnode->fullname_with_scope() + "_off_value", true);
    MS_CHECK_TRUE_RET(off_value_parameter != nullptr, RET_ERROR);

    auto on_value_parameter =
      mindspore::opt::BuildFloatValueParameterNode(func_graph, data2, cnode->fullname_with_scope() + "_on_value", true);
    MS_CHECK_TRUE_RET(on_value_parameter != nullptr, RET_ERROR);

    std::vector<AnfNodePtr> new_inputs;
    new_inputs.push_back(cnode->inputs()[FIRST_INPUT]);
    new_inputs.push_back(cnode->inputs()[SECOND_INPUT]);
    new_inputs.push_back(cnode->inputs()[THIRD_INPUT]);
    new_inputs.push_back(static_cast<AnfNodePtr>(on_value_parameter));
    new_inputs.push_back(static_cast<AnfNodePtr>(off_value_parameter));
    cnode->set_inputs(new_inputs);
    opt::UpdateManager(func_graph);
  }
  return RET_OK;
}
using NodeHandler = std::function<int()>;
}  // namespace

void HandleCNode(HandleCNodeContext &ctx) {
  // Transpose 有额外条件（NHWC 格式检查），单独处理
  if (opt::CheckPrimitiveType(ctx.node, prim::kPrimTranspose) && ctx.flag.save_type != kMindIR) {
    auto input_format = ctx.func_graph->get_attr(kInputFormat);
    if (input_format != nullptr && GetValue<int>(input_format) == static_cast<int>(mindspore::NHWC)) {
      ctx.status = ReplaceTransposeWithGraphInput(ctx.func_graph, ctx.cnode);
      return;
    }
  }

  // 调度表：将原始类型映射到对应的处理函数，由 lambda 统一各函数参数的差异
  struct DispatchEntry {
    PrimitivePtr prim;
    NodeHandler handler;
  };
  const DispatchEntry dispatch_table[] = {
    {prim::kPrimConstant, [&]() { return ReplaceConstant(ctx.func_graph, ctx.cnode, ctx.keep_origin_dtype); }},
    {prim::kPrimStridedSlice, [&]() { return AdjustStridedSlice(ctx.func_graph, ctx.cnode, ctx.keep_origin_dtype); }},
    {prim::kPrimResize, [&]() { return AdjustResize(&ctx.need_update_manager, ctx.cnode); }},
    {prim::kPrimRandomNormal, [&]() { return AdjustRandomNormal(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimGatherD, [&]() { return AdjustGatherD(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimUnsqueeze, [&]() { return AdjustUnsqueeze(&ctx.need_update_manager, ctx.cnode); }},
    {prim::kPrimROIAlign, [&]() { return AdjustROIAlign(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimMultinomial, [&]() { return AdjustMultinomial(ctx.func_graph, ctx.cnode, &ctx.need_update_manager); }},
    {prim::kPrimOneHot, [&]() { return AdjustOneHot(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimLayerNormFusion, [&]() { return AdjustLayerNorm(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimClip, [&]() { return AdjustClip(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimReduceFusion, [&]() { return AdjustReduce(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimEltwise, [&]() { return SplitNarySum(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimMaximum, [&]() { return AdjustNaryMaxMin(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimMinimum, [&]() { return AdjustNaryMaxMin(ctx.func_graph, ctx.cnode); }},
    {prim::kPrimConstantOfShape, [&]() { return ResolveConstantOfShape(ctx.func_graph, ctx.cnode); }},
    {kPrimGRU, [&]() { return AdjustGru(ctx.func_graph, ctx.cnode); }},
  };

  for (const auto &entry : dispatch_table) {
    if (opt::CheckPrimitiveType(ctx.node, entry.prim)) {
      ctx.status = entry.handler();
      return;
    }
  }
}

bool OnnxInputAdjust::Adjust(const FuncGraphPtr &func_graph, const converter::ConverterParameters &flag) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  auto manager = Manage(func_graph, true);
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_NULL_PTR, "manager is nullptr!");
  auto node_list = TopoSort(func_graph->get_return());
  bool need_update_manager = false;
  bool keep_origin_dtype = false;
  auto env_var = std::getenv("KEEP_ORIGIN_DTYPE");
  if (env_var != nullptr) {
    std::string env_var_value(env_var);
    keep_origin_dtype = env_var_value == "1";
  }
  int status = RET_OK;
  for (auto &node : node_list) {
    if (utils::isa<ParameterPtr>(node)) {
      auto param_node = node->cast<ParameterPtr>();
      // Skip int64→int32 for ConstantOfShape shape input (must stay int64 per ONNX spec)
      bool is_cos_shape_input = false;
      auto node_users = manager->node_users()[param_node];
      for (auto &user : node_users) {
        auto user_cnode = user.first->cast<CNodePtr>();
        if (user_cnode != nullptr && opt::CheckPrimitiveType(user_cnode, prim::kPrimConstantOfShape)) {
          is_cos_shape_input = true;
          break;
        }
      }
      if (!keep_origin_dtype && !is_cos_shape_input) {
        status = ReplaceTypeParameterNode(func_graph, param_node, kNumberTypeInt64, kNumberTypeInt32, false);
        MS_CHECK_TRUE_MSG(status == lite::RET_OK, status, "replace fp64 param node failed!");
      }
      status =
        ReplaceTypeParameterNode(func_graph, param_node, kNumberTypeFloat64, kNumberTypeFloat32, keep_origin_dtype);
      MS_CHECK_TRUE_MSG(status == lite::RET_OK, status, "replace fp64 param node failed!");
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      MS_LOG(DEBUG) << "node is not cnode.";
      continue;
    }
    HandleCNodeContext ctx{node, cnode, func_graph, flag, keep_origin_dtype, need_update_manager, status};
    HandleCNode(ctx);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "adjust input pass is failed.";
      return false;
    }
  }
  if (need_update_manager) {
    mindspore::opt::UpdateManager(func_graph);
  }
  return true;
}
}  // namespace mindspore::lite
