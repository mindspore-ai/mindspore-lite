/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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
#include "tools/converter/micro/coder/train/opcoders/div_train_node_coder.h"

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
constexpr size_t kBinaryInputCount = 2;
constexpr size_t kBinaryOutputCount = 2;

struct DivGradShapeInfo {
  std::vector<int32_t> input0_shape;
  std::vector<int32_t> input1_shape;
  std::vector<int32_t> output_shape;
  int rank{0};
};

void NormalizeShape(const std::vector<int> &shape, size_t rank, std::vector<int32_t> *normalized) {
  normalized->assign(rank, 1);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    normalized->at(offset + i) = static_cast<int32_t>(shape.at(i));
  }
}

int BuildDivGradShapes(const ForwardTensor &input0, const ForwardTensor &input1, const ForwardTensor &output,
                       const std::string &node_name, DivGradShapeInfo *shape_info) {
  if (!(input0.tensor != nullptr && input1.tensor != nullptr && output.tensor != nullptr)) {
    MS_LOG(ERROR) << "FP32 Div backward forward tensor is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  if (!(shape_info != nullptr)) {
    MS_LOG(ERROR) << "FP32 Div backward shape output is nullptr: " << node_name;
    return RET_NULL_PTR;
  }

  const auto &raw_input0_shape = input0.tensor->shape();
  const auto &raw_input1_shape = input1.tensor->shape();
  const auto &raw_output_shape = output.tensor->shape();
  const size_t normalized_rank = raw_output_shape.empty() ? 1 : raw_output_shape.size();
  if (!(raw_input0_shape.size() <= normalized_rank && raw_input1_shape.size() <= normalized_rank &&
        normalized_rank <= ARITHMETIC_SUPPORT_DIMS_NUM)) {
    MS_LOG(ERROR) << "FP32 Div backward has an unsupported rank: " << node_name;
    return RET_NOT_SUPPORT;
  }

  NormalizeShape(raw_input0_shape, normalized_rank, &shape_info->input0_shape);
  NormalizeShape(raw_input1_shape, normalized_rank, &shape_info->input1_shape);
  NormalizeShape(raw_output_shape, normalized_rank, &shape_info->output_shape);
  for (size_t axis = 0; axis < normalized_rank; ++axis) {
    const int32_t input0_dim = shape_info->input0_shape.at(axis);
    const int32_t input1_dim = shape_info->input1_shape.at(axis);
    const int32_t output_dim = shape_info->output_shape.at(axis);
    const int32_t broadcast_dim = input0_dim > input1_dim ? input0_dim : input1_dim;
    if (!(input0_dim > 0 && input1_dim > 0 && output_dim > 0 && (input0_dim == 1 || input0_dim == output_dim) &&
          (input1_dim == 1 || input1_dim == output_dim) && broadcast_dim == output_dim)) {
      MS_LOG(ERROR) << "FP32 Div backward shapes are not broadcast-compatible: " << node_name;
      return RET_NOT_SUPPORT;
    }
  }
  shape_info->rank = static_cast<int>(normalized_rank);
  return RET_OK;
}
}  // namespace

int DivTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kBinaryInputCount &&
        forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 Div backward requires two inputs and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == kBinaryOutputCount &&
        context.node.output_tensor_ids.size() == kBinaryOutputCount)) {
    MS_LOG(ERROR) << "FP32 Div backward requires one dy and two dx gradients: " << context.node.name;
    return RET_ERROR;
  }

  const auto *input0 = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *input1 = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input0, context.node.name), "check Div input0 failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(input1, context.node.name), "check Div input1 failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Div output failed.");

  const auto *parameter = reinterpret_cast<const ArithmeticParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "Div parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(parameter->activation_type_ == ActType_No)) {
    MS_LOG(ERROR) << "FP32 Div backward does not support fused activation: " << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx0 = context.memory_plan.GetGradObject(context.node.output_grad_ids.at(0));
  const auto *dx1 = context.memory_plan.GetGradObject(context.node.output_grad_ids.at(1));
  if (!(dy != nullptr && dx0 != nullptr && dx1 != nullptr && dy->bytes == output->tensor->Size() &&
        dx0->bytes == input0->tensor->Size() && dx1->bytes == input1->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 Div gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }

  DivGradShapeInfo shape_info;
  return BuildDivGradShapes(*input0, *input1, *output, context.node.name, &shape_info);
}

int DivTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input0_id = forward.inputs.at(0);
  const auto input1_id = forward.inputs.at(1);
  const auto *input0 = ForwardTensorOf(context.graph, input0_id);
  const auto *input1 = ForwardTensorOf(context.graph, input1_id);
  const auto *output = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input0 != nullptr && input1 != nullptr && output != nullptr, RET_NULL_PTR,
                    "Div codegen input is nullptr.");

  DivGradShapeInfo shape_info;
  MS_CHECK_RET_CODE(BuildDivGradShapes(*input0, *input1, *output, context.node.name, &shape_info),
                    "build Div gradient shapes failed.");

  const auto input0_addr = context.addresses.ForwardAddr(input0_id);
  const auto input1_addr = context.addresses.ForwardAddr(input1_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx0_id = OutputGradForTensor(context.node, input0_id);
  MS_CHECK_TRUE_MSG(dx0_id != kInvalidGradTensorId, RET_ERROR, "Div backward has no dX0 output.");
  const auto dx0_addr = context.addresses.GradAddr(dx0_id);
  const auto dx1_id = OutputGradForTensor(context.node, input1_id);
  MS_CHECK_TRUE_MSG(dx1_id != kInvalidGradTensorId, RET_ERROR, "Div backward has no dX1 output.");
  const auto dx1_addr = context.addresses.GradAddr(dx1_id);
  MS_CHECK_TRUE_MSG(
    !input0_addr.empty() && !input1_addr.empty() && !dy_addr.empty() && !dx0_addr.empty() && !dx1_addr.empty(),
    RET_ERROR, "Div backward has an empty generated address.");

  Collect(coder_context, {"nnacl_c/fp32_grad/div_grad_fp32.h"}, {"div_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  const std::string suffix = "_" + std::to_string(context.node.id);
  const std::string input0_shape_name = "div_grad_input0_shape" + suffix;
  const std::string input1_shape_name = "div_grad_input1_shape" + suffix;
  const std::string output_shape_name = "div_grad_output_shape" + suffix;
  code.CodeArray(input0_shape_name, shape_info.input0_shape.data(), shape_info.rank);
  code.CodeArray(input1_shape_name, shape_info.input1_shape.data(), shape_info.rank);
  code.CodeArray(output_shape_name, shape_info.output_shape.data(), shape_info.rank);
  code.CodeFunctionWithCheck("DivGradFp32", dy_addr, input0_addr, input1_addr, dx0_addr, dx1_addr, input0_shape_name,
                             input1_shape_name, output_shape_name, shape_info.rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
