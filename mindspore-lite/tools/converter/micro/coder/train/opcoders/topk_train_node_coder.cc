/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tools/converter/micro/coder/train/opcoders/topk_train_node_coder.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "include/errorcode.h"
#include "nnacl_c/fp32/topk_fp32.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kTopKInputCount = 2;
constexpr size_t kTopKOutputCount = 2;

struct TopKGradShape {
  int outer_size{0};
  int axis_size{0};
  int inner_size{0};
  int k{0};
};

struct TopKForwardTensors {
  const ForwardTensor &input;
  const ForwardTensor &k;
  const ForwardTensor &values;
  const ForwardTensor &indices;
};

int ValidateTopKBackward(const TopKForwardTensors &tensors, const TopkParameter &parameter,
                         const std::string &node_name, TopKGradShape *grad_shape) {
  if (!(tensors.input.tensor != nullptr && tensors.k.tensor != nullptr && tensors.values.tensor != nullptr &&
        tensors.indices.tensor != nullptr && grad_shape != nullptr)) {
    MS_LOG(ERROR) << "FP32 TopK backward forward tensor is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  const auto &input_shape = tensors.input.tensor->shape();
  const auto &values_shape = tensors.values.tensor->shape();
  if (!(!input_shape.empty() && input_shape.size() == values_shape.size() &&
        values_shape == tensors.indices.tensor->shape())) {
    MS_LOG(ERROR) << "FP32 TopK backward requires equal non-empty output ranks: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensors.k.is_const && tensors.k.tensor->data_type() == kNumberTypeInt32 &&
        tensors.k.tensor->data() != nullptr && tensors.k.tensor->ElementsNum() == 1)) {
    MS_LOG(ERROR) << "FP32 TopK backward requires a constant int32 scalar k: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensors.indices.tensor->data_type() == kNumberTypeInt32)) {
    MS_LOG(ERROR) << "FP32 TopK backward requires int32 indices: " << node_name;
    return RET_NOT_SUPPORT;
  }

  int axis = parameter.axis_;
  if (axis < 0) {
    axis += static_cast<int>(input_shape.size());
  }
  if (!(axis >= 0 && axis < static_cast<int>(input_shape.size()))) {
    MS_LOG(ERROR) << "FP32 TopK backward axis is out of range: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const int k = static_cast<const int32_t *>(tensors.k.tensor->data())[0];
  if (!(k > 0 && input_shape.at(static_cast<size_t>(axis)) >= k && values_shape.at(static_cast<size_t>(axis)) == k)) {
    MS_LOG(ERROR) << "FP32 TopK backward has an invalid k or output shape: " << node_name;
    return RET_NOT_SUPPORT;
  }

  int outer_size = 1;
  int inner_size = 1;
  for (size_t dim = 0; dim < input_shape.size(); ++dim) {
    if (!(input_shape.at(dim) > 0 && values_shape.at(dim) > 0)) {
      MS_LOG(ERROR) << "FP32 TopK backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    const int expected = dim == static_cast<size_t>(axis) ? k : input_shape.at(dim);
    if (!(values_shape.at(dim) == expected)) {
      MS_LOG(ERROR) << "FP32 TopK backward output shape does not match input and k: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (dim < static_cast<size_t>(axis)) {
      if (!(outer_size <= std::numeric_limits<int>::max() / input_shape.at(dim))) {
        MS_LOG(ERROR) << "FP32 TopK backward flattened outer shape exceeds int range: " << node_name;
        return RET_NOT_SUPPORT;
      }
      outer_size *= input_shape.at(dim);
    } else if (dim > static_cast<size_t>(axis)) {
      if (!(inner_size <= std::numeric_limits<int>::max() / input_shape.at(dim))) {
        MS_LOG(ERROR) << "FP32 TopK backward flattened inner shape exceeds int range: " << node_name;
        return RET_NOT_SUPPORT;
      }
      inner_size *= input_shape.at(dim);
    }
  }
  grad_shape->outer_size = outer_size;
  grad_shape->axis_size = input_shape.at(static_cast<size_t>(axis));
  grad_shape->inner_size = inner_size;
  grad_shape->k = k;
  return RET_OK;
}
}  // namespace

int TopKTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() == kTopKInputCount &&
        forward->outputs.size() == kTopKOutputCount)) {
    MS_LOG(ERROR) << "FP32 TopK backward requires x, k, values, and indices: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_tensor_ids.size() == 1 &&
        context.node.input_tensor_ids.front() == forward->outputs.front() && context.node.input_grad_ids.size() == 1 &&
        context.node.output_tensor_ids.size() == 1 &&
        context.node.output_tensor_ids.front() == forward->inputs.front() &&
        context.node.output_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "FP32 TopK backward requires one position-matched dy and dx: " << context.node.name;
    return RET_ERROR;
  }
  if (!(std::find(context.node.required_forward_tensor_ids.begin(), context.node.required_forward_tensor_ids.end(),
                  forward->outputs.at(1)) != context.node.required_forward_tensor_ids.end())) {
    MS_LOG(ERROR) << "FP32 TopK backward indices are not retained: " << context.node.name;
    return RET_ERROR;
  }

  const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *k_tensor = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *values = ForwardTensorOf(context.graph, forward->outputs.at(0));
  const auto *indices = ForwardTensorOf(context.graph, forward->outputs.at(1));
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check TopK input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(values, context.node.name), "check TopK values failed.");
  MS_CHECK_TRUE_MSG(k_tensor != nullptr && indices != nullptr, RET_NULL_PTR, "TopK forward tensor is nullptr.");
  const auto *parameter = reinterpret_cast<const TopkParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "TopK parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const TopKForwardTensors tensors{*input, *k_tensor, *values, *indices};
  TopKGradShape grad_shape;
  MS_CHECK_RET_CODE(ValidateTopKBackward(tensors, *parameter, context.node.name, &grad_shape),
                    "validate TopK backward failed.");

  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == values->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 TopK gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}

int TopKTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input = ForwardTensorOf(context.graph, forward.inputs.at(0));
  const auto *k_tensor = ForwardTensorOf(context.graph, forward.inputs.at(1));
  const auto *values = ForwardTensorOf(context.graph, forward.outputs.at(0));
  const auto *indices = ForwardTensorOf(context.graph, forward.outputs.at(1));
  MS_CHECK_TRUE_MSG(input != nullptr && k_tensor != nullptr && values != nullptr && indices != nullptr, RET_NULL_PTR,
                    "TopK codegen tensor is nullptr.");
  const auto *parameter = reinterpret_cast<const TopkParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "TopK codegen parameter is nullptr.");
  const TopKForwardTensors tensors{*input, *k_tensor, *values, *indices};
  TopKGradShape grad_shape;
  MS_CHECK_RET_CODE(ValidateTopKBackward(tensors, *parameter, context.node.name, &grad_shape),
                    "validate TopK backward codegen failed.");

  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.at(0));
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto indices_addr = context.addresses.ForwardAddr(forward.outputs.at(1));
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId && !dy_addr.empty() && !indices_addr.empty() && !dx_addr.empty(),
                    RET_ERROR, "TopK backward has an empty generated address.");

  Collect(coder_context, {"nnacl_c/fp32_grad/topk_grad_fp32.h"}, {"topk_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunctionWithCheck("TopKGradFp32", dy_addr, indices_addr, dx_addr, grad_shape.outer_size,
                             grad_shape.axis_size, grad_shape.inner_size, grad_shape.k);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
