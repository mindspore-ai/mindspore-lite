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

#include "tools/converter/micro/coder/train/opcoders/broadcast_to_train_node_coder.h"
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kMaxForwardInputCount = 2;
constexpr size_t kForwardOutputCount = 1;
constexpr size_t kGradientCount = 1;

int64_t CheckedElementCount(const std::vector<int> &shape) {
  int64_t count = 1;
  for (int dimension : shape) {
    if (dimension <= 0) {
      return -1;
    }
    if (dimension > std::numeric_limits<int64_t>::max() / count) {
      return -1;
    }
    count *= dimension;
  }
  return count;
}
}  // namespace

static int ValidateBroadcastShapes(const std::vector<int> &input_shape, const std::vector<int> &output_shape,
                                   bool qas) {
  if ((qas && input_shape.empty()) || output_shape.empty() || output_shape.size() > MAX_SHAPE_SIZE ||
      output_shape.size() < input_shape.size()) {
    return RET_NOT_SUPPORT;
  }
  for (size_t i = 1; i <= input_shape.size(); ++i) {
    int in = input_shape[input_shape.size() - i];
    int out = output_shape[output_shape.size() - i];
    if (in <= 0 || out <= 0 || (in != 1 && in != out)) {
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}
int BroadcastToTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.node.primitive_type == static_cast<int>(schema::PrimitiveType_BroadcastTo), RET_ERROR,
                    "FP32 BroadcastTo backward coder received a mismatched primitive: " + context.node.name);
  const std::string owner = "FP32 BroadcastTo backward " + context.node.name;
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && !forward->inputs.empty() && forward->inputs.size() <= kMaxForwardInputCount &&
                      forward->outputs.size() == kForwardOutputCount,
                    RET_ERROR, owner + " requires a data input, optional structural shape input, and one output.");
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.size() == kGradientCount &&
                      context.node.output_grad_ids.size() == kGradientCount &&
                      context.node.output_tensor_ids.size() == kGradientCount &&
                      context.node.output_tensor_ids.front() == forward->inputs.front(),
                    RET_ERROR, owner + " requires one position-matched dy and dx.");

  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, owner), "check BroadcastTo input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, owner), "check BroadcastTo output failed.");
  const std::vector<int> input_shape = input->tensor->shape();
  const std::vector<int> output_shape = output->tensor->shape();
  MS_CHECK_RET_CODE(ValidateBroadcastShapes(input_shape, output_shape, false), "Invalid BroadcastTo shapes.");
  const int64_t input_elements = CheckedElementCount(input_shape);
  const int64_t output_elements = CheckedElementCount(output_shape);
  const int64_t max_float_elements = std::numeric_limits<int64_t>::max() / sizeof(float);
  MS_CHECK_TRUE_MSG(input_elements > 0 && output_elements > 0 && input_elements <= max_float_elements &&
                      output_elements <= max_float_elements,
                    RET_NOT_SUPPORT, owner + " element count is invalid or overflows FP32 byte count.");
  MS_CHECK_TRUE_MSG(static_cast<size_t>(input_elements) * sizeof(float) == input->tensor->Size() &&
                      static_cast<size_t>(output_elements) * sizeof(float) == output->tensor->Size(),
                    RET_NOT_SUPPORT, owner + " shape does not match forward tensor size.");

  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() &&
                      dx->bytes == input->tensor->Size() && dy->bytes > 0 && dx->bytes > 0,
                    RET_NOT_SUPPORT, owner + " gradient sizes do not match forward tensors.");
  return RET_OK;
}

int QasBroadcastToTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr && !forward->inputs.empty() && forward->inputs.size() <= kMaxForwardInputCount &&
                      forward->outputs.size() == kForwardOutputCount,
                    RET_ERROR,
                    "QAS BroadcastTo backward requires a data input, optional structural shape input, and one output.");
  MS_CHECK_TRUE_MSG(context.node.input_grad_ids.size() == kGradientCount &&
                      context.node.output_grad_ids.size() == kGradientCount &&
                      context.node.output_tensor_ids.size() == kGradientCount &&
                      context.node.output_tensor_ids.front() == forward->inputs.front(),
                    RET_ERROR, "QAS BroadcastTo backward requires one position-matched dy and dx.");
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && input->tensor != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS BroadcastTo backward forward tensor is nullptr.");
  MS_CHECK_TRUE_MSG(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeInt8,
                    RET_NOT_SUPPORT, "QAS BroadcastTo backward requires INT8 forward input and output.");
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !output->tensor->quant_params().empty(), RET_NOT_SUPPORT,
                    "QAS BroadcastTo backward requires input/output quantization parameters.");
  const auto input_quant = input->tensor->quant_params().front();
  const auto output_quant = output->tensor->quant_params().front();
  MS_CHECK_TRUE_MSG(input_quant.scale == output_quant.scale && input_quant.zeroPoint == output_quant.zeroPoint,
                    RET_NOT_SUPPORT,
                    "QAS BroadcastTo backward requires identical input/output quantization parameters.");
  const auto input_shape = input->tensor->shape();
  const auto output_shape = output->tensor->shape();
  MS_CHECK_RET_CODE(ValidateBroadcastShapes(input_shape, output_shape, true), "Invalid QAS BroadcastTo shapes.");
  const int64_t input_elements = CheckedElementCount(input_shape);
  const int64_t output_elements = CheckedElementCount(output_shape);
  MS_CHECK_TRUE_MSG(input_elements > 0 && output_elements > 0 && input_elements == input->tensor->ElementsNum() &&
                      output_elements == output->tensor->ElementsNum(),
                    RET_NOT_SUPPORT, "QAS BroadcastTo backward shape element count is invalid.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  const auto expected_dy_bytes = static_cast<size_t>(output_elements) * sizeof(float);
  const auto expected_dx_bytes = static_cast<size_t>(input_elements) * sizeof(float);
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == expected_dy_bytes && dx->bytes == expected_dx_bytes,
                    RET_NOT_SUPPORT,
                    "QAS BroadcastTo backward gradient buffers must be FP32 and match forward element counts.");
  return RET_OK;
}

int QasBroadcastToTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = ForwardTensorOf(context.graph, forward.inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR,
                    "QAS BroadcastTo backward forward tensor is nullptr: " + context.node.name);
  const auto input_shape = input->tensor->shape();
  const auto output_shape = output->tensor->shape();
  const int input_rank = static_cast<int>(input_shape.size());
  const int output_rank = static_cast<int>(output_shape.size());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(
    !dy_addr.empty() && !dx_addr.empty() && dy_addr != dx_addr, RET_NOT_SUPPORT,
    "QAS BroadcastTo backward requires non-empty, non-aliasing generated addresses: " + context.node.name);
  Collect(coder_context, {"nnacl_c/fp32_grad/broadcast_to_grad_fp32.h"}, {"broadcast_to_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto input_shape_name = "qas_broadcast_to_input_shape_" + suffix;
  const auto output_shape_name = "qas_broadcast_to_output_shape_" + suffix;
  if (input_rank > 0) {
    code.CodeArray(input_shape_name, input_shape.data(), input_rank);
  }
  code.CodeArray(output_shape_name, output_shape.data(), output_rank);
  code.CodeFunction("BroadcastToGradFp32", dy_addr, dx_addr, input_rank > 0 ? input_shape_name : "NULL",
                    output_shape_name, input_rank, output_rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}

int BroadcastToTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = ForwardTensorOf(context.graph, forward.inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR,
                    "FP32 BroadcastTo backward forward tensor is nullptr: " + context.node.name);
  std::vector<int> input_shape = input->tensor->shape();
  std::vector<int> output_shape = output->tensor->shape();
  const int input_rank = static_cast<int>(input_shape.size());
  const int output_rank = static_cast<int>(output_shape.size());
  const auto dy_id = context.node.input_grad_ids.front();
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.front());
  MS_CHECK_TRUE_MSG(dx_id == context.node.output_grad_ids.front(), RET_ERROR,
                    "FP32 BroadcastTo backward output gradient is not position-matched: " + context.node.name);
  const auto dy_addr = context.addresses.GradAddr(dy_id);
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(
    !dy_addr.empty() && !dx_addr.empty() && dy_addr != dx_addr, RET_NOT_SUPPORT,
    "FP32 BroadcastTo backward requires non-empty, non-aliasing generated addresses: " + context.node.name);

  Collect(coder_context, {"nnacl_c/fp32_grad/broadcast_to_grad_fp32.h"}, {"broadcast_to_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  if (input_rank > 0) {
    code.CodeArray("broadcast_to_grad_input_shape", input_shape.data(), input_rank);
  }
  code.CodeArray("broadcast_to_grad_output_shape", output_shape.data(), output_rank);
  code.CodeFunction("BroadcastToGradFp32", dy_addr, dx_addr, input_rank > 0 ? "broadcast_to_grad_input_shape" : "NULL",
                    "broadcast_to_grad_output_shape", input_rank, output_rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
