/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/slice_train_node_coder.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kSliceDataInputIndex = 0;
constexpr size_t kSliceBeginInputIndex = 1;
constexpr size_t kSliceSizeInputIndex = 2;
constexpr size_t kSliceInputCount = 3;
constexpr size_t kSliceOutputCount = 1;
constexpr size_t kSliceGradientCount = 1;
constexpr int kSliceMinimumRank = 1;

// Slice (TF/TFLite SliceFusion) carries its per-axis begin/size as constant int32 tensors.
// Both are structural: they select positions, they are not differentiable.

// Identifies one const structural input (begin or size) of a Slice forward node.
struct SliceConstInput {
  size_t index;
  int expected_count;
  const char *role;
};

// Normalized per-axis slice window read from the const begin/size inputs.
struct SliceWindow {
  std::vector<int32_t> begins;
  std::vector<int32_t> sizes;
};

int ReadConstIntVector(const TrainingGraph &graph, const ForwardNode &forward, const SliceConstInput &input,
                       std::vector<int32_t> *values, const std::string &node_name) {
  const auto *tensor_holder = ForwardTensorOf(graph, forward.inputs.at(input.index));
  if (!(tensor_holder != nullptr && tensor_holder->tensor != nullptr && tensor_holder->is_const)) {
    MS_LOG(ERROR) << "FP32 Slice backward requires a constant " << input.role << " input: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const auto &tensor = *tensor_holder->tensor;
  const auto data_type = tensor.data_type();
  if (!(data_type == kNumberTypeInt32 || data_type == kNumberTypeInt64)) {
    MS_LOG(ERROR) << "FP32 Slice backward requires an int32 or int64 " << input.role << " input: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor.ElementsNum() == input.expected_count)) {
    MS_LOG(ERROR) << "FP32 Slice backward requires one " << input.role << " value per axis: " << node_name
                  << ", expected=" << input.expected_count << ", actual=" << tensor.ElementsNum();
    return RET_NOT_SUPPORT;
  }
  values->resize(static_cast<size_t>(input.expected_count));
  if (data_type == kNumberTypeInt32) {
    const auto *data = static_cast<const int32_t *>(tensor.data());
    if (!(data != nullptr)) {
      MS_LOG(ERROR) << "Slice " << input.role << " data is nullptr: " << node_name;
      return RET_NULL_PTR;
    }
    std::copy(data, data + input.expected_count, values->begin());
  } else {
    const auto *data = static_cast<const int64_t *>(tensor.data());
    if (!(data != nullptr)) {
      MS_LOG(ERROR) << "Slice " << input.role << " data is nullptr: " << node_name;
      return RET_NULL_PTR;
    }
    for (int i = 0; i < input.expected_count; ++i) {
      if (!(data[i] >= std::numeric_limits<int32_t>::min() && data[i] <= std::numeric_limits<int32_t>::max())) {
        MS_LOG(ERROR) << "Slice " << input.role << " value exceeds int32 range: " << node_name;
        return RET_NOT_SUPPORT;
      }
      values->at(static_cast<size_t>(i)) = static_cast<int32_t>(data[i]);
    }
  }
  return RET_OK;
}

// Reads, normalizes and validates the slice window. A negative size means "through the end of
// that axis", matching the forward kernel (nnacl_c/base/slice_base.c InitSliceStruct).
int CollectSliceParameters(const TrainNodeCodegenContext &context, const ForwardNode &forward, const Tensor &input,
                           const Tensor &output, SliceWindow *window) {
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank >= kSliceMinimumRank && rank <= DIMENSION_8D && output_shape.size() == input_shape.size())) {
    MS_LOG(ERROR) << "FP32 Slice backward requires equal input/output ranks from 1 to 8: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const SliceConstInput begin_input{kSliceBeginInputIndex, rank, "begin"};
  MS_CHECK_RET_CODE(ReadConstIntVector(context.graph, forward, begin_input, &window->begins, context.node.name),
                    "read Slice begin failed.");
  const SliceConstInput size_input{kSliceSizeInputIndex, rank, "size"};
  MS_CHECK_RET_CODE(ReadConstIntVector(context.graph, forward, size_input, &window->sizes, context.node.name),
                    "read Slice size failed.");
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (!(input_shape.at(axis) > 0 && output_shape.at(axis) > 0)) {
      MS_LOG(ERROR) << "FP32 Slice backward requires positive static shapes: " << context.node.name
                    << ", axis=" << axis;
      return RET_NOT_SUPPORT;
    }
    const int32_t begin = window->begins.at(axis);
    if (!(begin >= 0 && begin < input_shape.at(axis))) {
      MS_LOG(ERROR) << "FP32 Slice backward begin is out of range: " << context.node.name << ", axis=" << axis
                    << ", begin=" << begin;
      return RET_ERROR;
    }
    int32_t size = window->sizes.at(axis);
    if (size < 0) {
      size = input_shape.at(axis) - begin;
    }
    if (!(size > 0 && begin + size <= input_shape.at(axis))) {
      MS_LOG(ERROR) << "FP32 Slice backward does not support empty or out-of-range slices: " << context.node.name
                    << ", axis=" << axis << ", begin=" << begin << ", size=" << size;
      return RET_NOT_SUPPORT;
    }
    if (!(size == output_shape.at(axis))) {
      MS_LOG(ERROR) << "FP32 Slice backward output shape does not match the slice size: " << context.node.name
                    << ", axis=" << axis << ", expected=" << size << ", actual=" << output_shape.at(axis);
      return RET_ERROR;
    }
    window->sizes.at(axis) = size;
    if (!(!SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(input_shape.at(axis))) &&
          !SIZE_MUL_OVERFLOW(output_elements, static_cast<size_t>(output_shape.at(axis))))) {
      MS_LOG(ERROR) << "FP32 Slice backward tensor element count overflows size_t: " << context.node.name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(input_shape.at(axis));
    output_elements *= static_cast<size_t>(output_shape.at(axis));
  }
  if (!(!SIZE_MUL_OVERFLOW(input_elements, sizeof(float)) && !SIZE_MUL_OVERFLOW(output_elements, sizeof(float)))) {
    MS_LOG(ERROR) << "FP32 Slice backward tensor byte size overflows size_t: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int SliceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kSliceInputCount &&
        forward->outputs.size() == kSliceOutputCount)) {
    MS_LOG(ERROR) << "FP32 Slice backward requires data, begin, size inputs and one output: " << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == kSliceGradientCount &&
        context.node.output_grad_ids.size() == kSliceGradientCount)) {
    MS_LOG(ERROR) << "FP32 Slice backward requires one dy and one dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(kSliceDataInputIndex));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check Slice input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check Slice output failed.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 Slice gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  SliceWindow window;
  return CollectSliceParameters(context, *forward, *input->tensor, *output->tensor, &window);
}

int SliceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.at(kSliceDataInputIndex);
  const auto output_id = forward.outputs.front();
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *output = context.graph.forward_tensors.at(output_id).tensor;
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "Slice codegen input is nullptr.");
  SliceWindow window;
  MS_CHECK_RET_CODE(CollectSliceParameters(context, forward, *input, *output, &window),
                    "collect Slice parameters failed.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "Slice backward has no dX output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR, "Slice backward has an empty generated address.");

  const auto input_tensor_shape = input->shape();
  const auto output_tensor_shape = output->shape();
  const int rank = static_cast<int>(input_tensor_shape.size());
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  std::vector<int32_t> output_shape(output_tensor_shape.begin(), output_tensor_shape.end());
  Collect(coder_context, {"nnacl_c/fp32_grad/slice_grad_fp32.h"}, {"slice_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  // Per-node suffixes keep the local arrays unique when several Slice nodes share one model.
  const auto suffix = std::to_string(context.node.id);
  const auto input_shape_name = "slice_grad_input_shape_" + suffix;
  const auto output_shape_name = "slice_grad_output_shape_" + suffix;
  const auto begins_name = "slice_grad_begins_" + suffix;
  code.CodeArray(input_shape_name, input_shape.data(), rank);
  code.CodeArray(output_shape_name, output_shape.data(), rank);
  code.CodeArray(begins_name, window.begins.data(), rank);
  code.CodeFunction("SliceGradFp32", dy_addr, dx_addr, input_shape_name, output_shape_name, begins_name, rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
