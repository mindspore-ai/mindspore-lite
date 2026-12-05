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

#include "tools/converter/micro/coder/train/opcoders/qas_add_train_node_coder.h"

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
constexpr size_t kSingleOutputCount = 1;

int CheckQasInt8Tensor(const ForwardTensor *tensor, const std::string &owner) {
  if (!(tensor != nullptr && tensor->tensor != nullptr)) {
    MS_LOG(ERROR) << owner << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  if (!(tensor->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << owner << " requires an INT8 quantized tensor: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor->tensor->ElementsNum() > 0)) {
    MS_LOG(ERROR) << owner << " requires a static non-empty tensor: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor->tensor->quant_params().size() == 1)) {
    MS_LOG(ERROR) << owner << " requires per-tensor quantization parameters: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor->tensor->quant_params().front().scale > 0.0)) {
    MS_LOG(ERROR) << owner << " requires a positive quantization scale: " << tensor->name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int QasAddTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && forward->op_coder != nullptr, RET_NULL_PTR,
                    "QAS Add forward node or coder is nullptr.");
  if (!(forward->inputs.size() == kBinaryInputCount && forward->outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Add backward requires exactly two inputs and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "QAS Add backward requires one dy gradient: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input0 = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *input1 = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(input0, "QAS Add input0"), "check QAS Add input0 failed.");
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(input1, "QAS Add input1"), "check QAS Add input1 failed.");
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(output, "QAS Add output"), "check QAS Add output failed.");
  if (!(input0->tensor->shape() == input1->tensor->shape() && input0->tensor->shape() == output->tensor->shape())) {
    MS_LOG(ERROR) << "QAS Add backward does not support broadcast: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter = reinterpret_cast<const ArithmeticParameter *>(forward->op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Add parameter is nullptr.");
  if (!(parameter->activation_type_ == ActType_No)) {
    MS_LOG(ERROR) << "QAS Add backward does not support fused activation: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  for (size_t input_index = 0; input_index < kBinaryInputCount; ++input_index) {
    const auto tensor_id = forward->inputs.at(input_index);
    const auto grad_id = OutputGradForTensor(context.node, tensor_id);
    if (grad_id == kInvalidGradTensorId) {
      continue;  // Frozen or unused input: a missing dx is legal.
    }
    const auto *grad_object = context.memory_plan.GetGradObject(grad_id);
    const auto &forward_tensor = context.graph.forward_tensors.at(tensor_id);
    if (!(grad_object != nullptr &&
          grad_object->bytes == static_cast<size_t>(forward_tensor.tensor->ElementsNum()) * sizeof(float))) {
      MS_LOG(ERROR) << "QAS Add gradient bytes do not match the forward tensor: " << context.node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int QasAddTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input0 = context.graph.forward_tensors.at(forward.inputs.at(0)).tensor;
  const auto *input1 = context.graph.forward_tensors.at(forward.inputs.at(1)).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const float in0_scale = static_cast<float>(input0->quant_params().front().scale);
  const float in1_scale = static_cast<float>(input1->quant_params().front().scale);
  const float out_scale = static_cast<float>(output->quant_params().front().scale);
  MS_CHECK_TRUE_MSG(in0_scale > 0.0f && in1_scale > 0.0f && out_scale > 0.0f, RET_ERROR,
                    "QAS Add scale must be positive.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx0_addr = OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(0)));
  const auto dx1_addr = OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(1)));
  MS_CHECK_TRUE_MSG(!dy_addr.empty(), RET_ERROR, "QAS Add backward has an empty dy address.");
  const int elements = output->ElementsNum();
  Collect(coder_context, {"nnacl_c/int8_grad/add_grad_int8.h"}, {"add_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("AddGradInt8", dy_addr, dx0_addr, dx1_addr, elements, FloatLiteral(in0_scale / out_scale),
                    FloatLiteral(in1_scale / out_scale));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
