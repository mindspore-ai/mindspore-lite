/**
 * Copyright 2019-2026 Huawei Technologies Co., Ltd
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

#include "tools/converter/quantizer/full_quant_quantizer.h"
#include <dirent.h>
#include <memory>
#include <unordered_map>
#include <string>
#include <vector>
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "infer/tuple_get_item.h"
#include "src/tensor.h"
#include "tools/converter/quantizer/insert_quant_node_manager.h"
#include "tools/converter/quantizer/layer_decision_reporter.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "tools/converter/quantizer/quant_whitelist.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/log_adapter.h"
#include "tools/common/tensor_util.h"
#include "src/common/utils.h"
#include "tools/common/node_util.h"
#include "nnacl_c/op_base.h"
#include "src/common/log_util.h"
#include "tools/converter/quantizer/bias_correction_strategy.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_b.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_e.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_f.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_n.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_o.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_q.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_u.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"

using std::string;
using std::vector;

namespace mindspore::lite::quant {
FullQuantQuantizer::~FullQuantQuantizer() {}

std::vector<schema::QuantParamT> FullQuantQuantizer::GetQuantParam(
  TypeId type_id, const std::unique_ptr<DataDistribution> &info) const {
  std::vector<schema::QuantParamT> quant_params;
  schema::QuantParamT quant_param;
  if (type_id == kNumberTypeFloat32 && info != nullptr) {
    quant_param.scale = info->GetScale();
    quant_param.zeroPoint = info->GetZeroPoint();
    quant_param.max = info->GetEncodeMax();
    quant_param.min = info->GetEncodeMin();
    quant_param.numBits = init_param_.bit_num_;
    quant_param.narrowRange = true;
    quant_param.inited = true;
    quant_param.roundType = 1;
    quant_param.multiplier = 1;
    quant_params.push_back(quant_param);
  }
  return quant_params;
}

int FullQuantQuantizer::QuantWeight(const CNodePtr &cnode, const PrimitivePtr &primitive, const AnfNodePtr &weight,
                                    int input_index, const tensor::TensorPtr &tensor_info, bool per_channel) {
  int preferred_dim = GetPreferredDim(cnode, input_index - 1, ConvertShapeVectorToInt32(tensor_info->shape()));
  auto weight_quant_type = per_channel ? WeightQuantType::FIXED_BIT_PER_CHANNEL : WeightQuantType::FIXED_BIT_PER_LAYER;
  auto weight_q_min = per_channel ? init_param_.weight_channel_q_min_ : init_param_.weight_layer_q_min_;
  auto weight_q_max = per_channel ? init_param_.weight_channel_q_max_ : init_param_.weight_layer_q_max_;
  auto symmetric = per_channel ? init_param_.weight_channel_symmetric_ : init_param_.weight_layer_symmetric_;
  return fixed_bit_quant_.QuantFilter(weight, tensor_info, primitive, quant::QUANT_ALL, weight_q_max, weight_q_min,
                                      init_param_.bit_num_, weight_quant_type, kNumberTypeInt8, preferred_dim,
                                      symmetric);
}

int FullQuantQuantizer::DoParameterWeightQuant(const CNodePtr &cnode, const ParameterPtr &weight,
                                               const PrimitivePtr &primitive, int input_index, bool per_channel) {
  CHECK_NULL_RETURN(cnode);
  CHECK_NULL_RETURN(weight);
  CHECK_NULL_RETURN(primitive);
  auto tensor_info = weight->default_param()->cast<tensor::TensorPtr>();
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << weight->fullname_with_scope() << " can't get value";
    return RET_NULL_PTR;
  }
  return QuantWeight(cnode, primitive, weight, input_index, tensor_info, per_channel);
}

int FullQuantQuantizer::DoValueNodeWeightQuant(const CNodePtr &cnode, const ValueNodePtr &weight,
                                               const PrimitivePtr &primitive, int input_index, bool per_channel) {
  CHECK_NULL_RETURN(weight);
  CHECK_NULL_RETURN(primitive);
  auto tensor_info = weight->value()->cast<tensor::TensorPtr>();
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << weight->fullname_with_scope() << " can't get value";
    return RET_NULL_PTR;
  }
  return QuantWeight(cnode, primitive, weight, input_index, tensor_info, per_channel);
}

int FullQuantQuantizer::IsSupportWeightQuant(const AnfNodePtr &input_node) {
  TypeId type_id = kTypeUnknown;
  if (opt::GetDataTypeFromAnfNode(input_node, &type_id) != RET_OK) {
    MS_LOG(ERROR) << "Get data type failed.";
    return RET_ERROR;
  }
  // support for share weight.
  if (type_id == kNumberTypeInt8) {
    auto iter = weight_quant_params_bak_.find(input_node->fullname_with_scope());
    if (iter == weight_quant_params_bak_.end()) {
      return RET_ERROR;
    } else {
      return RET_NO_CHANGE;
    }
  }
  // Only data the data type is fp32 can be quant.
  if (type_id != kNumberTypeFloat32) {
    return RET_NO_CHANGE;
  }
  return RET_OK;
}

int FullQuantQuantizer::DoParameterNodeQuant(const CNodePtr &cnode, const ParameterPtr &input_node,
                                             size_t input_index) {
  // Preserve whitelisted operator inputs in fp32 during full quantization.
  if (ShouldPreserveFp32Input(cnode, input_index)) {
    MS_LOG(INFO) << cnode->fullname_with_scope() << " keep input " << input_index - kPrimOffset << " in fp32.";
    return RET_NO_CHANGE;
  }
  auto ret = IsSupportWeightQuant(input_node);
  if (ret != RET_OK) {
    return ret;
  }
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  auto op_name = cnode->fullname_with_scope();
  if (input_index == THIRD_INPUT + kPrimOffset && CheckNodeInSet(cnode, kHasBiasOperator)) {
    auto weight_parameter = cnode->input(SECOND_INPUT + kPrimOffset)->cast<ParameterPtr>();
    auto active_quant_params = quant::GetInputNodeQuantParam(cnode, FIRST_INPUT + kPrimOffset);
    ret = fixed_bit_quant_.QuantBias(weight_parameter, input_node, active_quant_params);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << op_name << " Do bias quant failed.";
      return ret;
    }
  } else if (param_->fullQuantParam.per_channel && CheckNodeInSet(cnode, per_channel_ops_)) {
    ret = DoParameterWeightQuant(cnode, input_node, primitive, input_index, true);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << op_name << " Do bias quant failed.";
      return ret;
    }
  } else {
    ret = DoParameterWeightQuant(cnode, input_node, primitive, input_index, false);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << op_name << " Do bias quant failed.";
      return ret;
    }
  }
  // support shared weight
  auto tensor_info = input_node->default_param()->cast<tensor::TensorPtr>();
  if (tensor_info->quant_params().empty()) {
    return RET_NO_CHANGE;
  }
  auto quant_params = quant::ConvertQuantizationParamToQuantParamT(tensor_info->quant_params().front());
  weight_quant_params_bak_[input_node->fullname_with_scope()] = quant_params;
  return RET_OK;
}

int FullQuantQuantizer::DoValueNodeQuant(const CNodePtr &cnode, const ValueNodePtr &input_node, size_t input_index) {
  // Check if fp32 input needs to be preserved.
  if (ShouldPreserveFp32Input(cnode, input_index)) {
    MS_LOG(INFO) << cnode->fullname_with_scope() << " keep input " << input_index - kPrimOffset << " in fp32.";
    return RET_NO_CHANGE;
  }
  auto ret = IsSupportWeightQuant(input_node);
  if (ret != RET_OK) {
    return ret;
  }
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  auto op_name = cnode->fullname_with_scope();
  ret = DoValueNodeWeightQuant(cnode, input_node, primitive, input_index, false);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << op_name << " Do value node weight quant failed.";
    return ret;
  }
  return RET_OK;
}

std::vector<schema::QuantParamT> GetQuantParamAttr(const PrimitivePtr &primitive) {
  std::vector<schema::QuantParamT> quant_params;
  auto graph_input_quant_param_val = primitive->GetAttr(quant::kGraphInputQuantParam);
  if (graph_input_quant_param_val == nullptr) {
    MS_LOG(ERROR) << "Get graph input quant param failed";
    return quant_params;
  }
  auto graph_input_quant_param = std::dynamic_pointer_cast<mindspore::QuantizationParam>(graph_input_quant_param_val);
  if (graph_input_quant_param == nullptr) {
    MS_LOG(ERROR) << "Convert to QuantizationParam failed";
    return quant_params;
  }
  quant_params = quant::ConvertQuantizationParamToQuantParamT(graph_input_quant_param);
  return quant_params;
}

int FullQuantQuantizer::QuantNodeGraphInput(const PrimitivePtr &primitive, const AnfNodePtr &input_node,
                                            const std::unique_ptr<DataDistribution> &info) {
  TypeId type_id = kTypeUnknown;
  if (opt::GetDataTypeFromAnfNode(input_node, &type_id) != RET_OK) {
    MS_LOG(ERROR) << "Get data type failed.";
    return RET_ERROR;
  }
  if (type_id == kNumberTypeFloat32 && info != nullptr) {
    schema::QuantParamT quant_param;
    quant_param.scale = info->GetScale();
    quant_param.zeroPoint = info->GetZeroPoint();
    quant_param.max = info->GetEncodeMax();
    quant_param.min = info->GetEncodeMin();
    quant_param.numBits = static_cast<int32_t>(init_param_.bit_num_);
    quant_param.narrowRange = true;
    quant_param.inited = true;
    quant_param.roundType = 1;
    quant_param.multiplier = 1;
    if (primitive->HasAttr(quant::kGraphInputQuantParam)) {
      auto quant_params = GetQuantParamAttr(primitive);
      if (quant_params.empty()) {
        return RET_ERROR;
      }
      auto old_quant_param = quant_params.front();
      auto new_info = std::make_unique<DataDistribution>(*info);
      auto ret = new_info->MergeOldDataForQuant(old_quant_param.min, old_quant_param.max);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Failed to merge old data.";
        return RET_ERROR;
      }
      quant_param.scale = new_info->GetScale();
      quant_param.zeroPoint = new_info->GetZeroPoint();
      quant_param.max = new_info->GetEncodeMax();
      quant_param.min = new_info->GetEncodeMin();
    }
    auto quantization_param = quant::ConvertQuantParamTToQuantizationParam({quant_param});
    primitive->AddAttr(quant::kGraphInputQuantParam, quantization_param);
  }
  return RET_OK;
}

int FullQuantQuantizer::QuantNodeCNode(const CNodePtr &cnode, const AnfNodePtr &input_node,
                                       const std::unique_ptr<DataDistribution> &info, size_t input_index) {
  auto input_cnode = input_node->cast<mindspore::CNodePtr>();
  MS_CHECK_TRUE_MSG(input_cnode != nullptr, RET_NULL_PTR, "input_cnode is nullptr.");
  auto input_cnode_primitive = GetValueNode<PrimitivePtr>(input_cnode->input(0));
  CHECK_NULL_RETURN(input_cnode_primitive);
  if (input_cnode_primitive->HasAttr(quant::kQuantParam)) {
    MS_LOG(INFO) << input_node->fullname_with_scope() << " quant param already exist.";
    return RET_NO_CHANGE;
  }
  auto input_abstract = opt::GetCNodeInputAbstract(cnode, input_index);
  if (input_abstract == nullptr) {
    MS_LOG(WARNING) << input_node->fullname_with_scope() << " input abstract is invalid.";
    return RET_NO_CHANGE;
  }
  TypeId input_type_id = kTypeUnknown;
  if (GetDataTypeFromAbstract(input_abstract, &input_type_id) != RET_OK) {
    MS_LOG(WARNING) << input_node->fullname_with_scope() << " input data type is invalid.";
    return RET_NO_CHANGE;
  }
  if (input_type_id != kNumberTypeFloat32) {
    MS_LOG(INFO) << input_node->fullname_with_scope() << " is not float32, skip activation quantization.";
    return RET_NO_CHANGE;
  }
  auto quant_params = GetQuantParam(input_type_id, info);
  if (quant_params.empty()) {
    MS_LOG(INFO) << input_node->fullname_with_scope() << " quant param not exist.";
    return RET_NO_CHANGE;
  }
  auto quantization_ptr = quant::ConvertQuantParamTToQuantizationParam(quant_params);
  if (quantization_ptr != nullptr) {
    std::vector<ValuePtr> quantization_list = {quantization_ptr};
    input_cnode_primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(quantization_list));
  }
  return RET_OK;
}

int FullQuantQuantizer::QuantValueNode(const CNodePtr &cnode, const AnfNodePtr &input_node, size_t i) {
  if (init_param_.weight_data_type_ == kTypeUnknown) {
    MS_LOG(INFO) << "weight parameters do not need to be quantified.";
    return RET_NO_CHANGE;
  }
  auto value_node = input_node->cast<ValueNodePtr>();
  auto ret = DoValueNodeQuant(cnode, value_node, i);
  if (ret == RET_NO_CHANGE) {
    return RET_NO_CHANGE;
  } else if (ret != RET_OK) {
    MS_LOG(ERROR) << input_node->fullname_with_scope() << " Do value node quant failed.";
    return ret;
  }
  // support shared weight
  auto tensor_info = value_node->value()->cast<tensor::TensorPtr>();
  if (tensor_info->quant_params().empty()) {
    return RET_NO_CHANGE;
  }
  auto quant_params = quant::ConvertQuantizationParamToQuantParamT(tensor_info->quant_params().front());
  weight_quant_params_bak_[input_node->fullname_with_scope()] = quant_params;
  return RET_OK;
}

int FullQuantQuantizer::QuantNodeSimpleOp(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  auto inputs_diverg_info = calibrator_->GetInputDivergInfo();
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  auto op_name = cnode->fullname_with_scope();
  MS_ASSERT(cnode->size() - 1 <= (*inputs_diverg_info)[op_name].size());
  int ret;
  for (size_t i = 1; i < cnode->size(); i++) {
    auto input_node = cnode->input(i);
    CHECK_NULL_RETURN(input_node);
    bool is_graph_input = IsGraphInput(input_node);
    if (is_graph_input) {
      // do input quant
      auto &info = (*inputs_diverg_info)[op_name][i - 1];
      if (info == nullptr) {
        MS_LOG(INFO) << input_node->fullname_with_scope() << " quant info not exist.";
        continue;
      }
      if (QuantNodeGraphInput(primitive, input_node, info) != RET_OK) {
        MS_LOG(ERROR) << input_node->fullname_with_scope() << " Do graph input node quant failed.";
        return RET_ERROR;
      }
    } else if (input_node->isa<mindspore::CNode>()) {
      auto &info = (*inputs_diverg_info)[op_name][i - 1];
      ret = QuantNodeCNode(cnode, input_node, info, i);
      if (ret != RET_NO_CHANGE && ret != RET_OK) {
        MS_LOG(ERROR) << input_node->fullname_with_scope() << " Do cnode quant failed.";
        return RET_ERROR;
      }
    } else if (input_node->isa<mindspore::Parameter>()) {
      if (init_param_.weight_data_type_ == kTypeUnknown) {
        MS_LOG(INFO) << "weight parameters do not need to be quantified.";
        continue;
      }
      auto parameter_node = input_node->cast<ParameterPtr>();
      ret = DoParameterNodeQuant(cnode, parameter_node, i);
      if (ret == RET_NO_CHANGE) {
        continue;
      } else if (ret != RET_OK) {
        MS_LOG(ERROR) << input_node->fullname_with_scope() << " Do parameter node quant failed.";
        return ret;
      }
    } else if (input_node->isa<mindspore::ValueNode>()) {
      ret = QuantValueNode(cnode, input_node, i);
      if (ret == RET_NO_CHANGE) {
        continue;
      } else if (ret != RET_OK) {
        MS_LOG(ERROR) << input_node->fullname_with_scope() << " Do Value node quant failed.";
        return ret;
      }
    } else {
      MS_LOG(ERROR) << input_node->fullname_with_scope() << ":" << input_node->type_name() << " is not support type";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int FullQuantQuantizer::QuantTupleGetItemNode(const CNodePtr &cnode, const PrimitivePtr &primitive) {
  constexpr int tuple_get_item_input_size = 3;
  MS_CHECK_TRUE_MSG(cnode->size() == tuple_get_item_input_size, RET_ERROR, "cnode->size() != 3");
  auto index_node = cnode->input(THIRD_INPUT);
  auto index_value_node = index_node->cast<mindspore::ValueNodePtr>();
  if (index_value_node == nullptr) {
    MS_LOG(WARNING) << "index value node is null";
    return RET_OK;
  }
  auto index_int_value = opt::CastToInt(index_value_node->value());
  if (index_int_value.empty()) {
    MS_LOG(WARNING) << "index_value_node->value() is null";
    return RET_OK;
  }
  size_t index = static_cast<size_t>(index_int_value.front());
  auto input_node_quant_params = quant::GetInputNodeQuantParam(cnode, FIRST_INPUT + kPrimOffset, index);
  std::vector<ValuePtr> quantization_list;
  auto quantization_ptr = quant::ConvertQuantParamTToQuantizationParam(input_node_quant_params);
  if (quantization_ptr != nullptr) {
    quantization_list.push_back(quantization_ptr);
    primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(quantization_list));
    primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_ALL)));
  } else {
    MS_LOG(WARNING) << cnode->fullname_with_scope() << "this TupleGetItem node's input_node_quant_params is empty.";
  }
  return RET_OK;
}

namespace {
// Ops imported already quantized (e.g. int8 tflite with QUANTIZE/DEQUANTIZE boundary ops)
// keep their existing quant_type mark; only unmarked ops are downgraded to QUANT_NONE.
void MarkQuantTypeNoneIfAbsent(const PrimitivePtr &primitive) {
  if (primitive->GetAttr(quant::kQuantType) == nullptr) {
    primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_NONE)));
  }
}
}  // namespace

int FullQuantQuantizer::QuantNode(const FuncGraphPtr &func_graph) {
  auto inputs_diverg_info = calibrator_->GetInputDivergInfo();
  auto outputs_diverg_info = calibrator_->GetOutputDivergInfo();

  auto cnodes = func_graph->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    if (opt::CheckPrimitiveType(cnode, prim::kPrimQuantDTypeCast)) {
      continue;
    }
    auto op_name = cnode->fullname_with_scope();
    MS_LOG(INFO) << "Quant node op name: " << op_name;
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr";
      return RET_ERROR;
    }
    if (inputs_diverg_info->find(op_name) == inputs_diverg_info->end()) {
      MS_LOG(INFO) << op_name << " can not do quant";
      MarkQuantTypeNoneIfAbsent(primitive);
      continue;
    }

    auto op_type = primitive->name();
    if (op_type == mindspore::ops::kNameTupleGetItem) {
      if (primitive->HasAttr(quant::kQuantParam)) {
        primitive->EraseAttr(quant::kQuantParam);
      }
      primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_NONE)));
      constexpr int tuple_get_item_input_size = 3;
      MS_CHECK_TRUE_MSG(cnode->size() == tuple_get_item_input_size, RET_ERROR, "cnode->size() != 3");
      auto input_cnode = GetDataProducer(cnode->input(FIRST_INPUT + kPrimOffset));
      if (input_cnode == nullptr) {
        MS_LOG(WARNING) << cnode->fullname_with_scope() << " input is not a CNode.";
        continue;
      }
      quant::QuantType input_quant_type = quant::QUANT_NONE;
      if (GetQuantTypeNew(input_cnode, &input_quant_type) != RET_OK) {
        MS_LOG(ERROR) << "Get input quant type failed, cnode name: " << cnode->fullname_with_scope();
        return RET_ERROR;
      }
      if (input_quant_type != quant::QUANT_ALL) {
        MS_LOG(INFO) << cnode->fullname_with_scope() << " input node is not quantized.";
        continue;
      }
      auto index_node = cnode->input(THIRD_INPUT);
      auto index_value_node = index_node->cast<mindspore::ValueNodePtr>();
      if (index_value_node == nullptr) {
        MS_LOG(WARNING) << "index value node is null";
        continue;
      }
      auto index_int_value = opt::CastToInt(index_value_node->value());
      if (index_int_value.empty()) {
        MS_LOG(WARNING) << "index_value_node->value() is null";
        continue;
      }
      size_t index = static_cast<size_t>(index_int_value.front());
      auto input_node_quant_params = GetOutputQuantParams(cnode->input(FIRST_INPUT + kPrimOffset), index);
      std::vector<ValuePtr> quantization_list;
      auto quantization_ptr = quant::ConvertQuantParamTToQuantizationParam(input_node_quant_params);
      if (quantization_ptr != nullptr) {
        quantization_list.push_back(quantization_ptr);
        primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(quantization_list));
        primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_ALL)));
      } else {
        MS_LOG(INFO) << cnode->fullname_with_scope() << " TupleGetItem output " << index
                     << " does not need quantization.";
      }
      continue;
    } else {  // do simple op quant
      auto status = QuantNodeSimpleOp(cnode);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "simple op quant failed.";
        return status;
      }
    }
    // do output quant, there may multi-output
    if (outputs_diverg_info == nullptr) {
      MS_LOG(ERROR) << "outputs_diverg_info is nullptr";
      return RET_ERROR;
    }
    if (outputs_diverg_info->find(op_name) == outputs_diverg_info->end()) {
      continue;
    }
    auto &infos = (*outputs_diverg_info)[op_name];
    if (infos.empty()) {
      MS_LOG(ERROR) << "infos is empty.";
      return RET_ERROR;
    }
    std::vector<ValuePtr> quantization_list;
    for (size_t index = 0; index < infos.size(); index++) {
      auto &info = infos.at(index);
      std::vector<schema::QuantParamT> quant_params;
      size_t quant_param_input_index = 0;
      if (GetInputIndexForOutputQuantParam(cnode, index, &quant_param_input_index)) {
        quant_params = GetOutputQuantParams(cnode->input(quant_param_input_index), 0);
        if (quant_params.empty()) {
          quant_params = quant::GetInputNodeQuantParam(cnode, quant_param_input_index);
        }
      } else {
        TypeId output_type_id = kTypeUnknown;
        if (GetOutputDataType(cnode, index, &output_type_id) != RET_OK) {
          MS_LOG(ERROR) << "Get output data type failed, cnode name: " << cnode->fullname_with_scope()
                        << ", output index: " << index;
          return RET_ERROR;
        }
        quant_params = GetQuantParam(output_type_id, info);
      }
      auto quantization_ptr = quant::ConvertQuantParamTToQuantizationParam(quant_params);
      if (quantization_ptr == nullptr) {
        // Preserve the output position so TupleGetItem can distinguish an unquantized output from a missing output.
        quantization_ptr = std::make_shared<mindspore::QuantizationParam>(quant::kLinearQuant);
      }
      quantization_list.push_back(quantization_ptr);
    }
    primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(quantization_list));
    primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_ALL)));
    SetConstantOfShapeInt8Output(primitive);
  }
  return RET_OK;
}

void FullQuantQuantizer::SetConstantOfShapeInt8Output(const PrimitivePtr &primitive) {
  // ConstantOfShape's output dtype is driven by its fill value (float32), not by its int64
  // shape input. Flip the primitive's data_type so populate/infer-shape emit an int8 output
  // tensor (the downstream dequant cast then sees an int8 source, matching Max/ReduceProd).
  if (primitive->name() == "ConstantOfShape") {
    primitive->AddAttr("data_type", MakeValue(static_cast<int64_t>(kNumberTypeInt8)));
  }
}

int FullQuantQuantizer::UpdateDivergeInterval() {
  auto ret = this->calibrator_->UpdateDivergInterval();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Update input diverge interval failed.";
    return ret;
  }
  return RET_OK;
}

int FullQuantQuantizer::QuantWithKL() {
  MS_LOG(INFO) << "start to update divergence's interval";
  auto status = UpdateDivergeInterval();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Update diverge interval failed.";
    return status;
  }
  MS_LOG(INFO) << "start to collect data's distribution";
  status = DoInference(KL_BIN);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Collect data frequency failed.";
    return status;
  }
  MS_LOG(INFO) << "compute the best threshold";
  status = this->calibrator_->ComputeThreshold();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "compute threshold failed.";
    return status;
  }
  return RET_OK;
}

void FullQuantQuantizer::InitCpuConfig() {
  init_param_.activation_quant_data_type_ = kNumberTypeInt8;
  init_param_.activation_target_data_type_ = kNumberTypeInt8;
  init_param_.weight_data_type_ = kNumberTypeInt8;
  init_param_.activation_symmetric_ = false;
  init_param_.weight_channel_symmetric_ = true;
  init_param_.weight_layer_symmetric_ = false;
  support_int8_ops_ = {
    // Compute
    prim::kPrimConv2DFusion,
    prim::kPrimFullConnection,
    prim::kPrimMatMulFusion,
    // Memory
    prim::kPrimReshape,
    prim::kPrimTranspose,
    prim::kPrimShape,
    prim::kPrimUnsqueeze,
    prim::kPrimBroadcastTo,
  };
  if (param_->fullQuantParam.enable_all_ops) {
    (void)support_int8_ops_.emplace(prim::kPrimMaxPoolFusion);
    (void)support_int8_ops_.emplace(prim::kPrimActivation);
    (void)support_int8_ops_.emplace(prim::kPrimSoftmax);
    (void)support_int8_ops_.emplace(prim::kPrimMulFusion);
    (void)support_int8_ops_.emplace(prim::kPrimAddFusion);
    (void)support_int8_ops_.emplace(prim::kPrimSubFusion);
    (void)support_int8_ops_.emplace(prim::kPrimGatherD);
    (void)support_int8_ops_.emplace(prim::kPrimGather);
    (void)support_int8_ops_.emplace(prim::kPrimConcat);
    (void)support_int8_ops_.emplace(prim::kPrimSplit);
    (void)support_int8_ops_.emplace(prim::kPrimFloor);
    (void)support_int8_ops_.emplace(prim::kPrimCeil);
    (void)support_int8_ops_.emplace(prim::kPrimRound);
    (void)support_int8_ops_.emplace(prim::kPrimAbs);
    (void)support_int8_ops_.emplace(prim::kPrimNeg);
    (void)support_int8_ops_.emplace(prim::kPrimSin);
    (void)support_int8_ops_.emplace(prim::kPrimCos);
    (void)support_int8_ops_.emplace(prim::kPrimExpFusion);
    (void)support_int8_ops_.emplace(prim::kPrimLog);
    (void)support_int8_ops_.emplace(prim::kPrimSqrt);
    (void)support_int8_ops_.emplace(prim::kPrimRsqrt);
    (void)support_int8_ops_.emplace(prim::kPrimSquare);
    (void)support_int8_ops_.emplace(prim::kPrimL2NormalizeFusion);
    (void)support_int8_ops_.emplace(prim::kPrimLayerNormFusion);
    (void)support_int8_ops_.emplace(prim::kPrimFusedBatchNorm);
    (void)support_int8_ops_.emplace(prim::kPrimStridedSlice);
    (void)support_int8_ops_.emplace(prim::kPrimSliceFusion);
    (void)support_int8_ops_.emplace(prim::kPrimReduceFusion);
    (void)support_int8_ops_.emplace(prim::kPrimDepthToSpace);
    (void)support_int8_ops_.emplace(prim::kPrimSpaceToDepth);
    (void)support_int8_ops_.emplace(prim::kPrimTileFusion);
    (void)support_int8_ops_.emplace(prim::kPrimDivFusion);
    (void)support_int8_ops_.emplace(prim::kPrimResize);
    (void)support_int8_ops_.emplace(prim::kPrimCumSum);
    (void)support_int8_ops_.emplace(prim::kPrimPReLUFusion);
    (void)support_int8_ops_.emplace(prim::kPrimPowFusion);
    (void)support_int8_ops_.emplace(prim::kPrimPadFusion);
    (void)support_int8_ops_.emplace(prim::kPrimLstm);
    (void)support_int8_ops_.emplace(prim::kPrimReverseV2);
    (void)support_int8_ops_.emplace(prim::kPrimTupleGetItem);
    (void)support_int8_ops_.emplace(prim::kPrimFill);
    (void)support_int8_ops_.emplace(prim::kPrimFlatten);
    (void)support_int8_ops_.emplace(prim::kPrimWhere);
    (void)support_int8_ops_.emplace(prim::kPrimReverseSequence);
    (void)support_int8_ops_.emplace(prim::kPrimReduceFusion);
    (void)support_int8_ops_.emplace(prim::kPrimErf);
    (void)support_int8_ops_.emplace(prim::kPrimTopKFusion);
  }
  skip_check_dtype_ops_ = {prim::kPrimTupleGetItem, prim::kPrimShape};
  per_channel_ops_ = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion, prim::kPrimMatMulFusion,
                      prim::kPrimFullConnection};
  support_activation_ = {
    RELU, RELU6, HSWISH, SWISH, SIGMOID, TANH, HARD_TANH, LEAKY_RELU,
    // LEAKY_RELU must be symmetric.
  };
  if (param_->fullQuantParam.enable_all_ops) {
    (void)support_activation_.emplace(ELU);
    (void)support_activation_.emplace(HSIGMOID);
    (void)support_activation_.emplace(static_cast<mindspore::ActivationType>(schema::ActivationType_CELU));
  }
}

void FullQuantQuantizer::InitKirinConfig() {
  // `kTypeUnknown` represents the original data type
  init_param_.activation_quant_data_type_ = kNumberTypeUInt8;
  init_param_.activation_target_data_type_ = kTypeUnknown;
  init_param_.weight_data_type_ = kNumberTypeInt8;
  init_param_.activation_symmetric_ = false;
  init_param_.weight_channel_symmetric_ = true;
  init_param_.weight_layer_symmetric_ = false;
  support_int8_ops_ = {prim::kPrimConv2DFusion, prim::kPrimFullConnection};
  param_->fullQuantParam.bias_correction = false;
  per_channel_ops_ = {prim::kPrimConv2DFusion};
}

void FullQuantQuantizer::InitNvGpuConfig() {
  // `kTypeUnknown` represents the original data type
  init_param_.activation_target_data_type_ = kTypeUnknown;
  init_param_.activation_symmetric_ = true;
  init_param_.weight_data_type_ = kTypeUnknown;
  init_param_.weight_channel_symmetric_ = true;
  init_param_.weight_layer_symmetric_ = false;
  support_int8_ops_ = {prim::kPrimConv2DFusion, prim::kPrimMatMul, prim::kPrimActivation,
                       prim::kPrimConv2dTransposeFusion};
  per_channel_ops_ = {};
  param_->fullQuantParam.bias_correction = false;
}

void FullQuantQuantizer::InitDSPConfig() {
  init_param_.activation_quant_data_type_ = kNumberTypeInt8;
  init_param_.activation_target_data_type_ = kNumberTypeInt8;
  init_param_.weight_data_type_ = kNumberTypeInt8;
  init_param_.activation_symmetric_ = false;
  init_param_.weight_channel_symmetric_ = true;
  init_param_.weight_layer_symmetric_ = false;
  support_int8_ops_ = {};
  skip_check_dtype_ops_ = {prim::kPrimTupleGetItem, prim::kPrimShape};
  per_channel_ops_ = {prim::kPrimConv2DFusion, prim::kPrimConv2dTransposeFusion};
  support_activation_ = {RELU, RELU6, SIGMOID, TANH};
}

void FullQuantQuantizer::InitAscendConfig() {
  // `kTypeUnknown` represents the original data type
  init_param_.activation_quant_data_type_ = kNumberTypeInt8;
  init_param_.activation_target_data_type_ = kNumberTypeInt8;  // It will update to Int32 in acl pass
  init_param_.weight_data_type_ = kNumberTypeInt8;
  init_param_.activation_symmetric_ = false;
  init_param_.weight_channel_symmetric_ = true;
  init_param_.weight_layer_symmetric_ = true;
  support_int8_ops_ = {prim::kPrimConv2DFusion, prim::kPrimMatMulFusion};
  per_channel_ops_ = {prim::kPrimConv2DFusion, prim::kPrimMatMulFusion};
}

void FullQuantQuantizer::InitQMinMax() {
  MS_ASSERT(init_param_.activation_quant_data_type_ == kNumberTypeInt8 ||
            init_param_.activation_quant_data_type_ == kNumberTypeUInt8);
  if (init_param_.activation_quant_data_type_ == kNumberTypeInt8) {
    init_param_.activation_q_min_ = QuantMin(this->init_param_.bit_num_, false,
                                             init_param_.activation_symmetric_);  // -128
    init_param_.activation_q_max_ = QuantMax(this->init_param_.bit_num_, false);  // 127
  } else if (init_param_.activation_quant_data_type_ == kNumberTypeUInt8) {
    init_param_.activation_q_min_ = QuantMin(this->init_param_.bit_num_, true, false);  // 0
    init_param_.activation_q_max_ = QuantMax(this->init_param_.bit_num_, true);         // 255
  }
  MS_ASSERT(init_param_.weight_data_type_ == kNumberTypeInt8 || init_param_.weight_data_type_ == kNumberTypeUInt8);
  if (init_param_.weight_data_type_ == kNumberTypeInt8) {
    init_param_.weight_channel_q_min_ = QuantMin(this->init_param_.bit_num_, false,
                                                 init_param_.weight_channel_symmetric_);  // -127
    init_param_.weight_channel_q_max_ = QuantMax(this->init_param_.bit_num_, false);      // 127
  } else if (init_param_.activation_quant_data_type_ == kNumberTypeUInt8) {
    init_param_.weight_channel_q_min_ = QuantMin(this->init_param_.bit_num_, true, false);  // 0
    init_param_.weight_channel_q_max_ = QuantMax(this->init_param_.bit_num_, true);         // 255
  }
  if (init_param_.weight_data_type_ == kNumberTypeInt8) {
    init_param_.weight_layer_q_min_ = QuantMin(this->init_param_.bit_num_, false,
                                               init_param_.weight_layer_symmetric_);  // -128
    init_param_.weight_layer_q_max_ = QuantMax(this->init_param_.bit_num_, false);    // 127
  } else if (init_param_.activation_quant_data_type_ == kNumberTypeUInt8) {
    init_param_.weight_layer_q_min_ = QuantMin(this->init_param_.bit_num_, true, false);  // 0
    init_param_.weight_layer_q_max_ = QuantMax(this->init_param_.bit_num_, true);         // 255
  }
}

namespace {
// Unconsumed per-layer entries must be visible even without the decision report configured:
// log-only here — the report accounts for them with status rows, strict mode fails the run.
void LogUnconsumedPerLayerEntries(const std::shared_ptr<ConverterPara> &param) {
  const auto consumed = quant::LayerDecisionRecorder::GetInstance().ConsumedEntries();
  const std::vector<std::pair<std::string, const std::set<std::string> &>> lists = {
    {"quant_node", param->commonQuantParam.quant_node},
    {"quant_op_type", param->commonQuantParam.quant_op_type},
    {"skip_quant_node", param->commonQuantParam.skip_quant_node},
    {"skip_quant_op_type", param->commonQuantParam.skip_quant_op_type}};
  for (const auto &list : lists) {
    for (const auto &entry : list.second) {
      if (consumed.find(list.first + "=" + entry) == consumed.end()) {
        MS_LOG(WARNING) << "per-layer quant config entry not effective: " << list.first << "=" << entry;
      }
    }
  }
}
}  // namespace

int FullQuantQuantizer::MarkQuantNode(const FuncGraphPtr &func_graph) {
  auto cnodes = func_graph->GetOrderedCnodes();
  for (auto &cnode : cnodes) {
    const auto node_name = cnode->fullname_with_scope();
    LayerDecisionInfo info;
    auto match = quant_strategy_->MatchPerLayerList(cnode);
    // A layer may hit several entries at once (name domain and type domain); ALL of them are
    // consumed (no false CONFIG_UNMATCHED status row) and ALL are listed in MatchedConfig,
    // while matched_config keeps the joined hits's priority order.
    std::set<std::string> matched_entries;
    if (!param_->commonQuantParam.skip_quant_node.empty() || !param_->commonQuantParam.skip_quant_op_type.empty() ||
        !param_->commonQuantParam.quant_node.empty() || !param_->commonQuantParam.quant_op_type.empty()) {
      matched_entries = quant_strategy_->CollectMatchedEntries(cnode);
      LayerDecisionRecorder::GetInstance().RecordConsumed(matched_entries);
    }
    std::string matched_config_all;
    for (const auto &entry : matched_entries) {
      if (!matched_config_all.empty()) {
        matched_config_all += ";";
      }
      matched_config_all += entry;
    }
    if (match.hit == ListHitType::kSkipNode || match.hit == ListHitType::kSkipOpType) {
      info.quantized = false;
      info.reason = match.hit == ListHitType::kSkipNode ? QuantReportReason::kSkipNode : QuantReportReason::kSkipOpType;
      info.matched_config = matched_config_all;
      LayerDecisionRecorder::GetInstance().Record(node_name, info);
      MS_LOG(INFO) << node_name << " is skip quant, matched " << info.matched_config << ".";
      continue;
    }
    if (match.hit != ListHitType::kNone) {
      info.matched_config = matched_config_all;
    }
    // Whitelist is a candidate condition: a hit still has to pass the quantizer's own checks.
    if (quant_strategy_->WhiteListActive() && match.hit == ListHitType::kNone) {
      info.quantized = false;
      info.reason = QuantReportReason::kWhitelistNotMatched;
      LayerDecisionRecorder::GetInstance().Record(node_name, info);
      continue;
    }
    //  Mark quantifiable nodes
    std::string reason;
    auto is_support_op = quant_strategy_->CanOpFullQuantizedWithReason(
      func_graph->manager(), cnode, support_int8_ops_, skip_check_dtype_ops_, support_activation_, &reason);
    if (!is_support_op) {
      info.quantized = false;
      info.reason = reason.empty() ? QuantReportReason::kOpNotInSupportSet : reason;
      LayerDecisionRecorder::GetInstance().Record(node_name, info);
      if (match.hit != ListHitType::kNone) {
        MS_LOG(WARNING) << node_name << " hits whitelist " << info.matched_config
                        << " but is not quantizable, reason: " << info.reason;
      }
      continue;
    }
    info.quantized = true;
    // Every layer row carries a reason: the default full-quant path reports QUANT_ALL instead of
    // leaving Reason empty.
    if (info.reason.empty()) {
      info.reason = QuantReportReason::kQuantAll;
    }
    auto ret = calibrator_->AddQuantizedOp(cnode);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << node_name << " add quantized op failed.";
      return ret;
    }
    // Recorded only after AddQuantizedOp succeeds: a failed op must not surface as a quantized
    // layer in the report.
    LayerDecisionRecorder::GetInstance().Record(node_name, info);
    MS_LOG(INFO) << node_name << " mark quant.";
  }
  LogUnconsumedPerLayerEntries(param_);
  return RET_OK;
}

int FullQuantQuantizer::InitDeviceConfig(const FuncGraphPtr &func_graph) {
  switch (param_->fullQuantParam.target_device) {
    case CPU:
      InitCpuConfig();
      break;
    case KIRIN:
      InitKirinConfig();
      break;
    case NVGPU:
      InitNvGpuConfig();
      break;
    case DSP:
      InitDSPConfig();
      break;
    case ASCEND:
      InitAscendConfig();
      break;
    default:
      MS_LOG(ERROR) << " Unsupported device " << param_->fullQuantParam.target_device;
      return RET_ERROR;
  }
  InitQMinMax();
  calibrator_ =
    std::make_shared<Calibrator>(this->init_param_.bit_num_, init_param_.activation_q_max_,
                                 init_param_.activation_q_min_, this->param_->fullQuantParam.activation_quant_method,
                                 this->param_->dataPreProcessParam, init_param_.activation_symmetric_);
  MSLITE_CHECK_PTR(calibrator_);
  if (param_->fullQuantParam.target_device == ASCEND) {
    quant_strategy_ = std::make_unique<QuantStrategy>(
      param_->commonQuantParam.min_quant_weight_size, param_->commonQuantParam.min_quant_weight_channel,
      param_->commonQuantParam.skip_quant_node, param_->fullQuantParam.target_device);
  } else {
    quant_strategy_ = std::make_unique<QuantStrategy>(0, 0, param_->commonQuantParam.skip_quant_node);
  }
  CHECK_NULL_RETURN(quant_strategy_);
  quant_strategy_->SetPerLayerConfig(param_->commonQuantParam.quant_node, param_->commonQuantParam.quant_op_type,
                                     param_->commonQuantParam.skip_quant_op_type);
  auto ret = MarkQuantNode(func_graph);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Mark quant node failed.";
    return ret;
  }
  return RET_OK;
}

int FullQuantQuantizer::DoInference(CollectType collect_type) {
  // get input tensor
  vector<mindspore::MSTensor> inputs = fp32_ms_model_->GetInputs();
  if (inputs.size() != calibrator_->GetInputNum()) {
    MS_LOG(ERROR) << "model's input tensor count: " << inputs.size() << " != "
                  << " calibrator count:" << calibrator_->GetInputNum();
    return RET_ERROR;
  }

  for (size_t calib_index = 0; calib_index < calibrator_->GetBatchNum(); calib_index++) {
    MS_LOG(INFO) << "Do inference round: " << calib_index;
    // set multi-input data
    for (auto tensor : inputs) {
      int status = calibrator_->GenerateInputData(tensor.Name(), calib_index, &tensor);
      MS_CHECK_TRUE_MSG(status == RET_OK, RET_ERROR, "generate input data from images failed!");
    }
    MSKernelCallBack beforeCallBack = [this, &collect_type](const std::vector<mindspore::MSTensor> &beforeInputs,
                                                            const std::vector<mindspore::MSTensor> &beforeOutputs,
                                                            const MSCallBackParam &callParam) -> bool {
      auto diverg_info_map = calibrator_->GetInputDivergInfo();
      // restore node name
      auto node_names = SplitStringToVector(callParam.node_name, "_fusion");
      MS_CHECK_TRUE_MSG(!node_names.empty(), false, "node_names is empty.");
      if (node_names.empty()) {
        MS_LOG(WARNING) << "node_names is empty, callParam.node_name: " << callParam.node_name;
        return true;
      }
      auto ret = calibrator_->CollectDataDistribution(node_names.at(0), beforeInputs, diverg_info_map, collect_type);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "CollectDataDistribution failed.";
        return false;
      }
      return true;
    };
    // func
    MSKernelCallBack afterCallBack = [this, &collect_type](const std::vector<mindspore::MSTensor> &afterInputs,
                                                           const std::vector<mindspore::MSTensor> &afterOutputs,
                                                           const MSCallBackParam &callParam) -> bool {
      auto diverg_info_map = calibrator_->GetOutputDivergInfo();
      auto node_names = SplitStringToVector(callParam.node_name, "_fusion");
      if (node_names.empty()) {
        MS_LOG(WARNING) << "node_names is empty, callParam.node_name: " << callParam.node_name;
        return true;
      }
      auto ret = calibrator_->CollectDataDistribution(node_names.at(0), afterOutputs, diverg_info_map, collect_type);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "CollectDataDistribution failed.";
        return false;
      }
      return true;
    };
    auto outputs = fp32_ms_model_->GetOutputs();
    auto status = fp32_ms_model_->Predict(inputs, &outputs, beforeCallBack, afterCallBack);
    if (status != mindspore::kSuccess) {
      MS_LOG(ERROR) << "run model failed!";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int FullQuantQuantizer::DoQuantize(FuncGraphPtr func_graph) {
  MS_ASSERT(func_graph != nullptr);
  MS_LOG(INFO) << "start to parse config file";
  if (param_->dataPreProcessParam.calibrate_path.empty()) {
    MS_LOG(ERROR) << "calibrate path must pass. The format is input_name_1:input_1_dir,input_name_2:input_2_dir.";
    return RET_INPUT_PARAM_INVALID;
  }

  auto status = InitDeviceConfig(func_graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "do pre process failed!";
    return status;
  }

  // anf -- fb
  MS_LOG(INFO) << "start create session";
  fp32_ms_model_ = std::make_shared<mindspore::Model>();
  if (fp32_ms_model_ == nullptr) {
    MS_LOG(ERROR) << "New model failed.";
    return RET_ERROR;
  }
  size_t size = 0;
  auto ret = BuildModelByFuncGraph(fp32_ms_model_, func_graph, param_, &size);
  if (ret != mindspore::kSuccess) {
    MS_LOG(ERROR) << "Build model failed.";
    return RET_ERROR;
  }
  MS_LOG(INFO) << "start to update divergence's max value";
  status = DoInference(MIN_MAX);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Do inference failed.";
    return status;
  }

  if (param_->fullQuantParam.activation_quant_method == KL) {
    status = QuantWithKL();
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Quant with KL failed.";
      return status;
    }
  }

  MS_LOG(INFO) << "start to generate quant param and quantize tensor's data";
  status = QuantNode(func_graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Quant node failed.";
    return status;
  }

  if (init_param_.activation_target_data_type_ == kNumberTypeInt8 ||
      init_param_.activation_target_data_type_ == kNumberTypeUInt8) {  // ASCEND bias correction also need it.
    // add quant_cast
    for (auto &cnode : func_graph->GetOrderedCnodes()) {
      quant::QuantType curr_quant_type;
      if (GetQuantTypeNew(cnode, &curr_quant_type) != RET_OK) {
        MS_LOG(ERROR) << "Get quant type failed, cnode name: " << cnode->fullname_with_scope();
        return RET_ERROR;
      }
      quant::InsertQuantNodeManager insert_node_manager;
      status = insert_node_manager.InsertCastNodeForFullQuant(func_graph, cnode, kNumberTypeFloat32, curr_quant_type);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "InsertForwardCastNode failed, cnode name: " << cnode->fullname_with_scope();
        ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
        return status;
      }
    }
  }

  if (this->param_->fullQuantParam.bias_correction) {
    MS_LOG(INFO) << "do bias correction";
    BiasCorrectionContext bc_context{param_,
                                     calibrator_,
                                     quant_strategy_,
                                     fp32_ms_model_,
                                     init_param_.activation_q_min_,
                                     init_param_.activation_q_max_,
                                     LayerDecisionRecorder::GetInstance().SkippedNodeNames()};
    BiasCorrectionStrategy strategy(bc_context);
    status = strategy.DoBiasCorrection(func_graph);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Do bias correction failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant
