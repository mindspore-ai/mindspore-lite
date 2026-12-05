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

#include "tools/converter/micro/coder/train/opcoders/gather_train_node_coder.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "include/errorcode.h"
#include "nnacl_c/gather_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kGatherMinimumInputCount = 2;
constexpr size_t kGatherAxisInputCount = 3;
constexpr size_t kGatherDataInputIndex = 0;
constexpr size_t kGatherIndicesInputIndex = 1;
constexpr size_t kGatherAxisInputIndex = 2;
constexpr size_t kGatherOutputCount = 1;

struct GatherGradShape {
  int outer_size{0};
  int axis_size{0};
  int indices_num{0};
  int inner_size{0};
};

struct GatherForwardTensors {
  const ForwardTensor *data{nullptr};
  const ForwardTensor *indices{nullptr};
  const ForwardTensor *output{nullptr};
};

int ReadGatherAxis(const ForwardNode &forward, const ForwardTensor *axis_tensor, const std::string &owner, int *axis) {
  MS_CHECK_TRUE_MSG(axis != nullptr, RET_NULL_PTR, owner << " axis output is nullptr.");
  if (axis_tensor != nullptr) {
    if (!(axis_tensor->is_const && axis_tensor->tensor != nullptr &&
          axis_tensor->tensor->data_type() == kNumberTypeInt32 && axis_tensor->tensor->data() != nullptr &&
          axis_tensor->tensor->ElementsNum() == 1)) {
      MS_LOG(ERROR) << owner << " requires a constant int32 scalar axis input.";
      return RET_NOT_SUPPORT;
    }
    *axis = static_cast<const int32_t *>(axis_tensor->tensor->data())[0];
  } else {
    MS_CHECK_TRUE_MSG(forward.op_coder != nullptr, RET_NULL_PTR, owner << " forward coder is nullptr.");
    const auto *parameter = reinterpret_cast<const GatherParameter *>(forward.op_coder->get_parameter());
    if (!(parameter != nullptr)) {
      MS_LOG(ERROR) << owner << " Gather parameter is nullptr.";
      return RET_NULL_PTR;
    }
    *axis = parameter->axis_;
  }
  return RET_OK;
}

int ValidateGatherBackward(const GatherForwardTensors &tensors, const ForwardNode &forward,
                           const ForwardTensor *axis_tensor, TrainMode train_mode, const std::string &owner,
                           GatherGradShape *grad_shape) {
  if (!(tensors.data != nullptr && tensors.data->tensor != nullptr && tensors.indices != nullptr &&
        tensors.indices->tensor != nullptr && tensors.output != nullptr && tensors.output->tensor != nullptr &&
        grad_shape != nullptr)) {
    MS_LOG(ERROR) << owner << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  const auto data_type = tensors.data->tensor->data_type();
  if (train_mode == TrainMode::kFp32) {
    if (!(data_type == kNumberTypeFloat32)) {
      MS_LOG(ERROR) << owner << " requires an FP32 data tensor, got dtype " << data_type << ".";
      return RET_NOT_SUPPORT;
    }
  } else if (train_mode == TrainMode::kQasInt8) {
    if (!(data_type == kNumberTypeInt8)) {
      MS_LOG(ERROR) << owner << " requires an INT8 data tensor in QAS training, got dtype " << data_type << ".";
      return RET_NOT_SUPPORT;
    }
  } else {
    if (!(false)) {
      MS_LOG(ERROR) << owner << " unsupported train mode for Gather backward.";
      return RET_NOT_SUPPORT;
    }
  }
  if (!(tensors.data->tensor->ElementsNum() > 0 && tensors.output->tensor->ElementsNum() > 0)) {
    MS_LOG(ERROR) << owner << " requires static non-empty data and output tensors.";
    return RET_NOT_SUPPORT;
  }
  if (!(tensors.indices->tensor->data_type() == kNumberTypeInt32)) {
    MS_LOG(ERROR) << owner << " requires int32 indices.";
    return RET_NOT_SUPPORT;
  }
  const int indices_num = tensors.indices->tensor->ElementsNum();
  if (!(indices_num > 0)) {
    MS_LOG(ERROR) << owner << " requires non-empty indices.";
    return RET_NOT_SUPPORT;
  }
  if (train_mode == TrainMode::kQasInt8) {
    // The int8 forward gather rescales by input_scale/output_scale; the FP32
    // gradient scatter has no scale factor, so unequal quant params would be
    // silently wrong. Reject the combination at conversion time.
    const auto &in_quant = tensors.data->tensor->quant_params();
    const auto &out_quant = tensors.output->tensor->quant_params();
    if (!(!in_quant.empty() && !out_quant.empty() && in_quant.front().scale == out_quant.front().scale &&
          in_quant.front().zeroPoint == out_quant.front().zeroPoint)) {
      MS_LOG(ERROR) << owner << " requires equal gather input/output quant params in QAS training.";
      return RET_NOT_SUPPORT;
    }
  }

  const auto &data_shape = tensors.data->tensor->shape();
  if (!(!data_shape.empty())) {
    MS_LOG(ERROR) << owner << " requires a static data rank.";
    return RET_NOT_SUPPORT;
  }
  int axis = 0;
  MS_CHECK_RET_CODE(ReadGatherAxis(forward, axis_tensor, owner, &axis), owner << " read axis failed.");
  if (axis < 0) {
    axis += static_cast<int>(data_shape.size());
  }
  if (!(axis >= 0 && axis < static_cast<int>(data_shape.size()))) {
    MS_LOG(ERROR) << owner << " axis is out of range after negative-axis normalization.";
    return RET_NOT_SUPPORT;
  }

  const auto &indices_shape = tensors.indices->tensor->shape();
  const auto &output_shape = tensors.output->tensor->shape();
  if (!(output_shape.size() == data_shape.size() - 1 + indices_shape.size())) {
    MS_LOG(ERROR) << owner << " output rank does not match data/indices ranks.";
    return RET_NOT_SUPPORT;
  }
  for (size_t dim = 0; dim < data_shape.size(); ++dim) {
    if (dim == static_cast<size_t>(axis)) {
      continue;
    }
    const size_t output_dim = dim < static_cast<size_t>(axis) ? dim : dim - 1 + indices_shape.size();
    if (!(output_shape.at(output_dim) == data_shape.at(dim))) {
      MS_LOG(ERROR) << owner << " output shape does not match data shape outside the gather axis.";
      return RET_NOT_SUPPORT;
    }
  }
  for (size_t dim = 0; dim < indices_shape.size(); ++dim) {
    if (!(output_shape.at(static_cast<size_t>(axis) + dim) == indices_shape.at(dim))) {
      MS_LOG(ERROR) << owner << " output shape does not match indices shape on the gather axis.";
      return RET_NOT_SUPPORT;
    }
  }

  int outer_size = 1;
  int inner_size = 1;
  for (size_t dim = 0; dim < data_shape.size(); ++dim) {
    if (!(data_shape.at(dim) > 0)) {
      MS_LOG(ERROR) << owner << " requires positive static data dimensions.";
      return RET_NOT_SUPPORT;
    }
    if (dim < static_cast<size_t>(axis)) {
      if (!(outer_size <= std::numeric_limits<int>::max() / data_shape.at(dim))) {
        MS_LOG(ERROR) << owner << " flattened outer shape exceeds int range.";
        return RET_NOT_SUPPORT;
      }
      outer_size *= data_shape.at(dim);
    } else if (dim > static_cast<size_t>(axis)) {
      if (!(inner_size <= std::numeric_limits<int>::max() / data_shape.at(dim))) {
        MS_LOG(ERROR) << owner << " flattened inner shape exceeds int range.";
        return RET_NOT_SUPPORT;
      }
      inner_size *= data_shape.at(dim);
    }
  }
  grad_shape->outer_size = outer_size;
  grad_shape->axis_size = data_shape.at(static_cast<size_t>(axis));
  grad_shape->indices_num = indices_num;
  grad_shape->inner_size = inner_size;
  return RET_OK;
}
}  // namespace

int GatherTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto primitive_type = static_cast<schema::PrimitiveType>(context.node.primitive_type);
  const std::string owner =
    "FP32 " + std::string(schema::EnumNamePrimitiveType(primitive_type)) + " backward " + context.node.name;
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() >= kGatherMinimumInputCount &&
        forward->inputs.size() <= kGatherAxisInputCount && forward->outputs.size() == kGatherOutputCount)) {
    MS_LOG(ERROR) << owner << " requires data, indices, optional const axis, and one output.";
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1 &&
        context.node.output_tensor_ids.size() == 1 &&
        context.node.output_tensor_ids.front() == forward->inputs.at(kGatherDataInputIndex))) {
    MS_LOG(ERROR) << owner << " requires one position-matched dy and dx.";
    return RET_ERROR;
  }
  if (!(std::find(context.node.required_forward_tensor_ids.begin(), context.node.required_forward_tensor_ids.end(),
                  forward->inputs.at(kGatherIndicesInputIndex)) != context.node.required_forward_tensor_ids.end())) {
    MS_LOG(ERROR) << owner << " gather indices are not retained.";
    return RET_ERROR;
  }

  GatherForwardTensors tensors;
  tensors.data = ForwardTensorOf(context.graph, forward->inputs.at(kGatherDataInputIndex));
  tensors.indices = ForwardTensorOf(context.graph, forward->inputs.at(kGatherIndicesInputIndex));
  tensors.output = ForwardTensorOf(context.graph, forward->outputs.front());
  const auto *axis_tensor = forward->inputs.size() == kGatherAxisInputCount
                              ? ForwardTensorOf(context.graph, forward->inputs.at(kGatherAxisInputIndex))
                              : nullptr;
  GatherGradShape grad_shape;
  MS_CHECK_RET_CODE(
    ValidateGatherBackward(tensors, *forward, axis_tensor, context.train_param.train_mode, owner, &grad_shape),
    owner << " validate failed.");

  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  const size_t dy_bytes = static_cast<size_t>(tensors.output->tensor->ElementsNum()) * sizeof(float);
  const size_t dx_bytes = static_cast<size_t>(tensors.data->tensor->ElementsNum()) * sizeof(float);
  if (!(dy != nullptr && dx != nullptr && dy->bytes == dy_bytes && dx->bytes == dx_bytes && dy->bytes > 0)) {
    MS_LOG(ERROR) << owner << " gradient sizes do not match forward tensor element counts.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  GatherForwardTensors tensors;
  tensors.data = ForwardTensorOf(context.graph, forward.inputs.at(kGatherDataInputIndex));
  tensors.indices = ForwardTensorOf(context.graph, forward.inputs.at(kGatherIndicesInputIndex));
  tensors.output = ForwardTensorOf(context.graph, forward.outputs.front());
  const auto *axis_tensor =
    forward.inputs.size() == kGatherAxisInputCount ? ForwardTensorOf(context.graph, forward.inputs.at(2)) : nullptr;
  GatherGradShape grad_shape;
  MS_CHECK_RET_CODE(ValidateGatherBackward(tensors, forward, axis_tensor, context.train_param.train_mode,
                                           context.node.name, &grad_shape),
                    "validate Gather backward codegen failed.");

  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.at(kGatherDataInputIndex));
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto indices_addr = context.addresses.ForwardAddr(forward.inputs.at(kGatherIndicesInputIndex));
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId && !dy_addr.empty() && !indices_addr.empty() && !dx_addr.empty(),
                    RET_ERROR, "Gather backward has an empty generated address: " + context.node.name);

  Collect(coder_context, {"nnacl_c/fp32_grad/gather_grad_fp32.h"}, {"gather_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunctionWithCheck("GatherGradFp32", dy_addr, indices_addr, dx_addr, grad_shape.outer_size,
                             grad_shape.axis_size, grad_shape.indices_num, grad_shape.inner_size);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
