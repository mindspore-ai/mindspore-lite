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
#include "tools/converter/micro/coder/train/opcoders/qas_div_train_node_coder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/arithmetic_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kDivInputCount = 2;
constexpr size_t kDivOutputCount = 1;
constexpr size_t kSingleGradientCount = 1;

struct QasDivShapeInfo {
  const Tensor *input0{nullptr};
  const Tensor *input1{nullptr};
  const Tensor *output{nullptr};
  std::vector<int32_t> input0_shape;
  std::vector<int32_t> input1_shape;
  std::vector<int32_t> output_shape;
  int rank{0};
};

void NormalizeShape(const std::vector<int> &shape, size_t rank, std::vector<int32_t> *normalized) {
  normalized->assign(rank, 1);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    normalized->at(offset + i) = static_cast<int32_t>(shape[i]);
  }
}

int ValidateDivShape(const ForwardTensor *input0, const ForwardTensor *input1, const ForwardTensor *output,
                     const std::string &name, QasDivShapeInfo *shape_info) {
  const auto &raw_input0_shape = input0->tensor->shape();
  const auto &raw_input1_shape = input1->tensor->shape();
  const auto &raw_output_shape = output->tensor->shape();
  const size_t rank = std::max<size_t>(1, std::max(raw_input0_shape.size(), raw_input1_shape.size()));
  if (!(raw_output_shape.size() <= rank && rank <= ARITHMETIC_SUPPORT_DIMS_NUM)) {
    MS_LOG(ERROR) << "QAS Div has an unsupported rank: " << name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(shape_info != nullptr, RET_NULL_PTR, "QAS Div shape info is nullptr.");
  NormalizeShape(raw_input0_shape, rank, &shape_info->input0_shape);
  NormalizeShape(raw_input1_shape, rank, &shape_info->input1_shape);
  NormalizeShape(raw_output_shape, rank, &shape_info->output_shape);
  for (size_t axis = 0; axis < rank; ++axis) {
    const int32_t dim0 = shape_info->input0_shape[axis];
    const int32_t dim1 = shape_info->input1_shape[axis];
    const int32_t out_dim = shape_info->output_shape[axis];
    if (!(dim0 > 0 && dim1 > 0 && out_dim > 0 && (dim0 == 1 || dim0 == out_dim) && (dim1 == 1 || dim1 == out_dim) &&
          (dim0 > dim1 ? dim0 : dim1) == out_dim)) {
      MS_LOG(ERROR) << "QAS Div shapes are not broadcast-compatible: " << name;
      return RET_NOT_SUPPORT;
    }
  }
  shape_info->rank = static_cast<int>(rank);
  return RET_OK;
}

int ValidateDivQuant(const ForwardTensor *input0, const ForwardTensor *input1, const ForwardTensor *output,
                     const std::string &name) {
  const auto &input0_quant = input0->tensor->quant_params();
  const auto &input1_quant = input1->tensor->quant_params();
  const auto &output_quant = output->tensor->quant_params();
  if (!(input0_quant.size() == 1 && input1_quant.size() == 1 && output_quant.size() == 1)) {
    MS_LOG(ERROR) << "QAS Div requires per-tensor quantization: " << name;
    return RET_NOT_SUPPORT;
  }
  for (const auto *quant : {&input0_quant.front(), &input1_quant.front(), &output_quant.front()}) {
    if (!(std::isfinite(quant->scale) && quant->scale > 0.0 && quant->zeroPoint >= INT8_MIN &&
          quant->zeroPoint <= INT8_MAX)) {
      MS_LOG(ERROR) << "QAS Div quantization parameters are invalid: " << name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ValidateQasDiv(const ForwardNode &forward, const TrainingGraph &graph, const std::string &name,
                   QasDivShapeInfo *shape_info) {
  if (!(forward.inputs.size() == kDivInputCount && forward.outputs.size() == kDivOutputCount)) {
    MS_LOG(ERROR) << "QAS Div requires two inputs and one output: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *input0 = ForwardTensorOf(graph, forward.inputs[0]);
  const auto *input1 = ForwardTensorOf(graph, forward.inputs[1]);
  const auto *output = ForwardTensorOf(graph, forward.outputs[0]);
  MS_CHECK_TRUE_MSG(input0 != nullptr && input1 != nullptr && output != nullptr && input0->tensor != nullptr &&
                      input1->tensor != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS Div tensor is nullptr: " << name);
  if (!(input0->tensor->data_type() == kNumberTypeInt8 && input1->tensor->data_type() == kNumberTypeInt8 &&
        output->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Div requires INT8 tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter = reinterpret_cast<const ArithmeticParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Div parameter is nullptr: " << name);
  if (!(parameter->activation_type_ == ActType_No)) {
    MS_LOG(ERROR) << "QAS Div does not support fused activation: " << name;
    return RET_NOT_SUPPORT;
  }

  MS_CHECK_RET_CODE(ValidateDivQuant(input0, input1, output, name), "Invalid quantized Div inputs.");
  shape_info->input0 = input0->tensor;
  shape_info->input1 = input1->tensor;
  shape_info->output = output->tensor;
  return ValidateDivShape(input0, input1, output, name, shape_info);
}

int CheckGradientBytes(const TrainNodeCodegenContext &context, GradTensorId grad_id, size_t expected_bytes,
                       const std::string &name) {
  if (grad_id == kInvalidGradTensorId) {
    return RET_OK;
  }
  const auto *gradient = context.memory_plan.GetGradObject(grad_id);
  if (!(gradient != nullptr && gradient->bytes == expected_bytes)) {
    MS_LOG(ERROR) << "QAS Div gradient size mismatch: " << name;
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int QasDivTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->op_coder != nullptr, RET_NULL_PTR,
                    "QAS Div forward node or coder is nullptr.");
  if (!(context.node.input_grad_ids.size() == kSingleGradientCount)) {
    MS_LOG(ERROR) << "QAS Div requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  QasDivShapeInfo shape_info;
  MS_CHECK_RET_CODE(ValidateQasDiv(*forward, context.graph, context.node.name, &shape_info),
                    "validate QAS Div failed.");
  const auto dx0_id = OutputGradForTensor(context.node, forward->inputs[0]);
  const auto dx1_id = OutputGradForTensor(context.node, forward->inputs[1]);
  MS_CHECK_TRUE_MSG(dx0_id != kInvalidGradTensorId || dx1_id != kInvalidGradTensorId, RET_ERROR,
                    "QAS Div has no output gradient.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  MS_CHECK_TRUE_MSG(dy != nullptr && dy->bytes == static_cast<size_t>(shape_info.output->ElementsNum()) * sizeof(float),
                    RET_ERROR, "QAS Div dy size mismatch.");
  MS_CHECK_RET_CODE(
    CheckGradientBytes(context, dx0_id, static_cast<size_t>(shape_info.input0->ElementsNum()) * sizeof(float),
                       context.node.name),
    "check QAS Div dx0 failed.");
  MS_CHECK_RET_CODE(
    CheckGradientBytes(context, dx1_id, static_cast<size_t>(shape_info.input1->ElementsNum()) * sizeof(float),
                       context.node.name),
    "check QAS Div dx1 failed.");
  return RET_OK;
}

int QasDivTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  QasDivShapeInfo shape_info;
  MS_CHECK_RET_CODE(ValidateQasDiv(forward, context.graph, context.node.name, &shape_info), "validate QAS Div failed.");
  const auto input0_id = forward.inputs[0];
  const auto input1_id = forward.inputs[1];
  const auto dx0_id = OutputGradForTensor(context.node, input0_id);
  const auto dx1_id = OutputGradForTensor(context.node, input1_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto input0_addr = context.addresses.ForwardAddr(input0_id);
  const auto input1_addr = context.addresses.ForwardAddr(input1_id);
  const auto dx0_addr = OptionalGradAddr(context.addresses, dx0_id);
  const auto dx1_addr = OptionalGradAddr(context.addresses, dx1_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !input0_addr.empty() && !input1_addr.empty() &&
                      (dx0_id == kInvalidGradTensorId || !dx0_addr.empty()) &&
                      (dx1_id == kInvalidGradTensorId || !dx1_addr.empty()),
                    RET_ERROR, "QAS Div generated address is empty.");

  Collect(coder_context, {"nnacl_c/int8_grad/div_grad_int8.h"}, {"div_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = "_" + std::to_string(context.node.id);
  const auto input0_shape_name = "qas_div_input0_shape" + suffix;
  const auto input1_shape_name = "qas_div_input1_shape" + suffix;
  const auto output_shape_name = "qas_div_output_shape" + suffix;
  code.CodeArray(input0_shape_name, shape_info.input0_shape.data(), shape_info.rank);
  code.CodeArray(input1_shape_name, shape_info.input1_shape.data(), shape_info.rank);
  code.CodeArray(output_shape_name, shape_info.output_shape.data(), shape_info.rank);
  const auto input0_quant_params = shape_info.input0->quant_params();
  const auto input1_quant_params = shape_info.input1->quant_params();
  const auto output_quant_params = shape_info.output->quant_params();
  const auto &input0_quant = input0_quant_params.front();
  const auto &input1_quant = input1_quant_params.front();
  const auto &output_quant = output_quant_params.front();
  code.CodeFunctionWithCheck(
    "DivGradInt8", dy_addr, input0_addr, input1_addr, dx0_addr, dx1_addr, input0_shape_name, input1_shape_name,
    output_shape_name, shape_info.rank, FloatLiteral(static_cast<float>(input0_quant.scale)),
    FloatLiteral(static_cast<float>(input1_quant.scale)), FloatLiteral(static_cast<float>(output_quant.scale)),
    input0_quant.zeroPoint, input1_quant.zeroPoint);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
