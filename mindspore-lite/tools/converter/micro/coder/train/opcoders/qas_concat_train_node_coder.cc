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

#include "tools/converter/micro/coder/train/opcoders/qas_concat_train_node_coder.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/concat_parameter.h"
#include "nnacl_c/op_base.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kSingleOutputCount = 1;
constexpr size_t kGradientFloatBytes = sizeof(float);

struct ConcatGradInfo {
  int axis{0};
  size_t outer_size{1};
  size_t inner_size{1};
  std::vector<size_t> axis_sizes;
  std::vector<float> scales;  // per-input sx_i / sy in fp32 division order
};

int MultiplyDimension(size_t value, int64_t dimension, size_t *result, const std::string &node_name) {
  MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "QAS Concat dimension result is nullptr.");
  if (!(dimension > 0 && !SIZE_MUL_OVERFLOW(value, static_cast<size_t>(dimension)))) {
    MS_LOG(ERROR) << "QAS Concat backward requires positive static shapes without overflow: " << node_name;
    return RET_NOT_SUPPORT;
  }
  *result = value * static_cast<size_t>(dimension);
  return RET_OK;
}

int SetConcatGradScales(const std::vector<const Tensor *> &inputs, const Tensor &output, const std::string &node_name,
                        ConcatGradInfo *info) {
  const auto &output_quant = output.quant_params();
  MS_CHECK_TRUE_MSG(!output_quant.empty() && output_quant.front().scale > 0, RET_ERROR,
                    "QAS Concat output quantization parameters are invalid: " << node_name);
  const auto output_scale = static_cast<float>(output_quant.front().scale);
  info->scales.assign(inputs.size(), 1.0f);
  for (size_t index = 0; index < inputs.size(); ++index) {
    const auto &input_quant = inputs.at(index)->quant_params();
    MS_CHECK_TRUE_MSG(!input_quant.empty() && input_quant.front().scale > 0, RET_ERROR,
                      "QAS Concat input quantization parameters are invalid: " << node_name);
    // Same fp32 division order as the forward multiplier (in_scale / out_scale).
    info->scales[index] = static_cast<float>(input_quant.front().scale) / output_scale;
    if (!(!SIZE_MUL_OVERFLOW(info->axis_sizes[index], info->inner_size))) {
      MS_LOG(ERROR) << "QAS Concat backward axis block size overflows: " << node_name;
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

int SetAxisSizes(const std::vector<const Tensor *> &inputs, int axis, int64_t output_dim, ConcatGradInfo *info) {
  int64_t remaining = output_dim;
  for (size_t index = 0; index < inputs.size(); ++index) {
    const int input_dim = inputs.at(index)->shape().at(axis);
    MS_CHECK_TRUE_MSG(input_dim > 0, RET_NOT_SUPPORT, "QAS Concat requires positive input dimensions.");
    MS_CHECK_TRUE_MSG(input_dim <= remaining, RET_ERROR, "QAS Concat inputs exceed the output axis size.");
    remaining -= input_dim;
    info->axis_sizes[index] = static_cast<size_t>(input_dim);
  }
  MS_CHECK_TRUE_MSG(remaining == 0, RET_ERROR, "QAS Concat inputs do not fill the output axis.");
  return RET_OK;
}

int BuildConcatGradInfo(const std::vector<const Tensor *> &inputs, const Tensor &output,
                        const ConcatParameter &parameter, const std::string &node_name, ConcatGradInfo *info) {
  MS_CHECK_TRUE_MSG(info != nullptr && !inputs.empty(), RET_NULL_PTR, "QAS Concat gradient info or inputs invalid.");
  const auto &output_shape = output.shape();
  if (output_shape.empty()) {
    MS_LOG(ERROR) << "QAS Concat backward requires non-empty output shape: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const int rank = static_cast<int>(output_shape.size());
  if (!std::all_of(inputs.begin(), inputs.end(), [rank](const auto *input) {
        return input != nullptr && input->shape().size() == static_cast<size_t>(rank);
      })) {
    MS_LOG(ERROR) << "QAS Concat backward input rank mismatch: " << node_name;
    return RET_NOT_SUPPORT;
  }
  int axis = parameter.axis_;
  if (axis < 0) {
    axis += rank;
  }
  if (!(axis >= 0 && axis < rank)) {
    MS_LOG(ERROR) << "QAS Concat backward axis is out of range: " << node_name << ", axis=" << parameter.axis_
                  << ", rank=" << rank;
    return RET_NOT_SUPPORT;
  }
  info->axis = axis;
  info->outer_size = 1;
  info->inner_size = 1;
  info->axis_sizes.assign(inputs.size(), 0);
  for (int dimension = 0; dimension < rank; ++dimension) {
    const int64_t output_dim = output_shape.at(dimension);
    if (output_dim <= 0) {
      MS_LOG(ERROR) << "QAS Concat backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (dimension == axis) {
      MS_CHECK_RET_CODE(SetAxisSizes(inputs, axis, output_dim, info), "Invalid QAS Concat axis sizes.");
      continue;
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
      const int64_t input_dim = inputs.at(index)->shape().at(dimension);
      if (!(input_dim > 0 && input_dim == output_dim)) {
        MS_LOG(ERROR) << "QAS Concat backward non-axis dimensions do not match: " << node_name
                      << ", dimension=" << dimension;
        return RET_ERROR;
      }
    }
    if (dimension < axis) {
      MS_CHECK_RET_CODE(MultiplyDimension(info->outer_size, output_dim, &info->outer_size, node_name),
                        "calculate QAS Concat outer size failed.");
    } else {
      MS_CHECK_RET_CODE(MultiplyDimension(info->inner_size, output_dim, &info->inner_size, node_name),
                        "calculate QAS Concat inner size failed.");
    }
  }
  return SetConcatGradScales(inputs, output, node_name, info);
}
}  // namespace

int QasConcatTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && !forward->inputs.empty() &&
        forward->outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Concat backward requires at least one input and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Concat backward requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  std::vector<const Tensor *> input_tensors;
  input_tensors.reserve(forward->inputs.size());
  for (size_t index = 0; index < forward->inputs.size(); ++index) {
    const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(index));
    MS_CHECK_TRUE_MSG(input != nullptr && input->tensor != nullptr, RET_NULL_PTR,
                      "QAS Concat input tensor is nullptr: " + context.node.name);
    if (!(input->tensor->data_type() == kNumberTypeInt8)) {
      MS_LOG(ERROR) << "QAS Concat requires INT8 data tensors: " << context.node.name << ", input_index=" << index;
      return RET_NOT_SUPPORT;
    }
    input_tensors.push_back(input->tensor);
  }
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(output != nullptr && output->tensor != nullptr, RET_NULL_PTR,
                    "QAS Concat output tensor is nullptr: " + context.node.name);
  if (!(output->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Concat requires INT8 data tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  for (size_t index = 0; index < input_tensors.size(); ++index) {
    const auto dx_id = OutputGradForTensor(context.node, forward->inputs.at(index));
    if (dx_id == kInvalidGradTensorId) {
      continue;  // upstream does not need this input gradient; legal absence
    }
    const auto *dx = context.memory_plan.GetGradObject(dx_id);
    if (!(dx != nullptr &&
          dx->bytes == static_cast<size_t>(input_tensors.at(index)->ElementsNum()) * kGradientFloatBytes)) {
      MS_LOG(ERROR) << "QAS Concat gradient sizes do not match forward tensors: " << context.node.name
                    << ", input_index=" << index;
      return RET_ERROR;
    }
  }
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  if (!(dy != nullptr && dy->bytes == static_cast<size_t>(output->tensor->ElementsNum()) * kGradientFloatBytes)) {
    MS_LOG(ERROR) << "QAS Concat gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  const auto *parameter = reinterpret_cast<const ConcatParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "QAS Concat parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  ConcatGradInfo info;
  return BuildConcatGradInfo(input_tensors, *output->tensor, *parameter, context.node.name, &info);
}

int QasConcatTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  std::vector<const Tensor *> input_tensors;
  input_tensors.reserve(forward.inputs.size());
  for (const auto &tensor_id : forward.inputs) {
    const auto *item = ForwardTensorOf(context.graph, tensor_id);
    MS_CHECK_TRUE_MSG(item != nullptr, RET_NULL_PTR, "Missing QAS Concat input.");
    input_tensors.push_back(item->tensor);
  }
  const auto *result = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(result != nullptr, RET_NULL_PTR, "Missing QAS Concat output.");
  const auto *output = result->tensor;
  const auto *parameter = reinterpret_cast<const ConcatParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(!input_tensors.empty() && output != nullptr && parameter != nullptr, RET_NULL_PTR,
                    "QAS Concat codegen input is nullptr.");
  ConcatGradInfo info;
  MS_CHECK_RET_CODE(BuildConcatGradInfo(input_tensors, *output, *parameter, context.node.name, &info),
                    "build QAS Concat gradient info failed.");

  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  MS_CHECK_TRUE_MSG(!dy_addr.empty(), RET_ERROR, "QAS Concat backward has an empty dy address.");

  Collect(coder_context, {"nnacl_c/int8_grad/concat_grad_int8.h"}, {"concat_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  size_t offset_axis_size = 0;
  for (size_t index = 0; index < forward.inputs.size(); ++index) {
    const auto dx_id = OutputGradForTensor(context.node, forward.inputs.at(index));
    if (dx_id == kInvalidGradTensorId) {
      offset_axis_size += info.axis_sizes[index];
      continue;
    }
    const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
    if (dx_addr.empty() || dx_addr == "NULL") {
      offset_axis_size += info.axis_sizes[index];
      continue;  // legally absent gradient (e.g. frozen or unused upstream)
    }
    code.CodeFunction("ConcatGradInt8Slice", dy_addr, dx_addr, info.outer_size, info.axis_sizes[index], info.inner_size,
                      offset_axis_size, static_cast<size_t>(output->shape().at(info.axis)),
                      FloatLiteral(info.scales[index]));
    offset_axis_size += info.axis_sizes[index];
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
