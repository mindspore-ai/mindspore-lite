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

#include "tools/converter/parser/onnx/onnx_qlinear_matmul_adjust.h"
#include <cmath>
#include <memory>
#include <vector>
#include "nnacl_c/op_base.h"
#include "tools/converter/ops/ops_def.h"
#include "tools/converter/parser/onnx/onnx_qlinear_matmul_parser.h"
#include "tools/converter/quantizer/quant_param_holder.h"
#include "tools/common/tensor_util.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore::lite {
namespace {
constexpr size_t kQLinearMatMulInputSize = 9;
constexpr size_t kQLinearAIndex = 1;
constexpr size_t kQLinearAScaleIndex = 2;
constexpr size_t kQLinearAZeroPointIndex = 3;
constexpr size_t kQLinearBIndex = 4;
constexpr size_t kQLinearBScaleIndex = 5;
constexpr size_t kQLinearBZeroPointIndex = 6;
constexpr size_t kQLinearYScaleIndex = 7;
constexpr size_t kQLinearYZeroPointIndex = 8;

tensor::TensorPtr GetConstTensor(const AnfNodePtr &node) {
  if (node == nullptr || !node->isa<Parameter>()) {
    return nullptr;
  }
  auto parameter = node->cast<ParameterPtr>();
  if (parameter == nullptr || !parameter->has_default()) {
    return nullptr;
  }
  return parameter->default_param()->cast<tensor::TensorPtr>();
}

bool GetQLinearMatMulQuantParams(const CNodePtr &cnode, size_t scale_index, size_t zero_point_index, bool per_channel,
                                 std::vector<schema::QuantParamT> *quant_params) {
  MS_CHECK_TRUE_RET(cnode != nullptr && quant_params != nullptr, false);
  auto scale_tensor = GetConstTensor(cnode->input(scale_index));
  auto zero_point_tensor = GetConstTensor(cnode->input(zero_point_index));
  if (scale_tensor == nullptr || zero_point_tensor == nullptr || scale_tensor->data_c() == nullptr ||
      zero_point_tensor->data_c() == nullptr) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires constant QLinearMatMul scale and zero point.";
    return false;
  }
  if (scale_tensor->data_type() != kNumberTypeFloat32 || zero_point_tensor->data_type() != kNumberTypeInt8) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " only supports float32 scale and int8 zero point.";
    return false;
  }
  auto quant_count = scale_tensor->ElementsNum();
  if (quant_count <= 0 || zero_point_tensor->ElementsNum() != quant_count || (!per_channel && quant_count != 1)) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " has invalid QLinearMatMul quantization parameter shapes.";
    return false;
  }

  auto scales = static_cast<const float *>(scale_tensor->data_c());
  auto zero_points = static_cast<const int8_t *>(zero_point_tensor->data_c());
  quant_params->reserve(static_cast<size_t>(quant_count));
  for (int64_t i = 0; i < quant_count; ++i) {
    if (!std::isfinite(scales[i]) || scales[i] <= 0.0f) {
      MS_LOG(ERROR) << cnode->fullname_with_scope() << " QLinearMatMul scale must be finite and positive.";
      return false;
    }
    schema::QuantParamT quant_param;
    quant_param.scale = scales[i];
    quant_param.zeroPoint = static_cast<int>(zero_points[i]);
    quant_param.numBits = C8NUM;
    quant_param.inited = true;
    if (scale_index == kQLinearYScaleIndex) {
      quant_param.roundType = Rounding_ToNearestEven;
    }
    quant_params->emplace_back(quant_param);
  }
  return true;
}

bool LowerQLinearMatMul(const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(cnode != nullptr, false);
  if (cnode->size() != kQLinearMatMulInputSize) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " requires exactly 8 QLinearMatMul inputs.";
    return false;
  }

  std::vector<schema::QuantParamT> a_quant_params;
  std::vector<schema::QuantParamT> b_quant_params;
  std::vector<schema::QuantParamT> y_quant_params;
  if (!GetQLinearMatMulQuantParams(cnode, kQLinearAScaleIndex, kQLinearAZeroPointIndex, false, &a_quant_params) ||
      !GetQLinearMatMulQuantParams(cnode, kQLinearBScaleIndex, kQLinearBZeroPointIndex, true, &b_quant_params) ||
      !GetQLinearMatMulQuantParams(cnode, kQLinearYScaleIndex, kQLinearYZeroPointIndex, false, &y_quant_params)) {
    return false;
  }

  TypeId a_type = kTypeUnknown;
  TypeId b_type = kTypeUnknown;
  if (opt::GetDataTypeFromAnfNode(cnode->input(kQLinearAIndex), &a_type) != RET_OK ||
      opt::GetDataTypeFromAnfNode(cnode->input(kQLinearBIndex), &b_type) != RET_OK) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " failed to get QLinearMatMul input tensor data types.";
    return false;
  }
  if (a_type != kNumberTypeInt8 || b_type != kNumberTypeInt8) {
    MS_LOG(ERROR) << cnode->fullname_with_scope() << " only supports int8 QLinearMatMul lowering to MatMulFusion.";
    return false;
  }

  if (b_quant_params.size() > 1) {
    auto b_shape = opt::GetAnfNodeOutputShape(cnode->input(kQLinearBIndex), 0);
    if (b_shape.empty() || b_shape.back() <= 0 || static_cast<size_t>(b_shape.back()) != b_quant_params.size()) {
      MS_LOG(ERROR) << cnode->fullname_with_scope()
                    << " requires per-channel B quantization parameters to "
                       "match the last B dimension.";
      return false;
    }
  }

  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_CHECK_TRUE_RET(primitive != nullptr, false);
  auto quant_param_holder = std::make_shared<QuantParamHolder>(2, 1);
  MS_CHECK_TRUE_RET(quant_param_holder != nullptr, false);
  quant_param_holder->set_input_quant_param(0, a_quant_params);
  quant_param_holder->set_input_quant_param(1, b_quant_params);
  quant_param_holder->set_output_quant_param(0, y_quant_params);
  quant_param_holder->set_quant_type(quant::QUANT_ALL);
  primitive->AddAttr("quant_params", quant_param_holder);
  primitive->EraseAttr(kOnnxQLinearMatMul);

  auto output_shape = opt::GetAnfNodeOutputShape(cnode, 0);
  auto output_abstract = CreateTensorAbstract(output_shape, kNumberTypeInt8);
  MS_CHECK_TRUE_RET(output_abstract != nullptr, false);
  cnode->set_abstract(output_abstract);
  cnode->set_inputs({cnode->input(0), cnode->input(kQLinearAIndex), cnode->input(kQLinearBIndex)});
  return true;
}
}  // namespace

bool OnnxQLinearMatMulAdjust::HasOp(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  for (const auto &cnode : func_graph->GetOrderedCnodes()) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive != nullptr && primitive->GetAttr(kOnnxQLinearMatMul) != nullptr) {
      return true;
    }
  }
  return false;
}

bool OnnxQLinearMatMulAdjust::Adjust(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  bool changed = false;
  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr || primitive->GetAttr(kOnnxQLinearMatMul) == nullptr) {
      continue;
    }
    if (!LowerQLinearMatMul(cnode)) {
      return false;
    }
    changed = true;
  }
  if (changed) {
    opt::UpdateManager(func_graph);
  }
  return true;
}
}  // namespace mindspore::lite
