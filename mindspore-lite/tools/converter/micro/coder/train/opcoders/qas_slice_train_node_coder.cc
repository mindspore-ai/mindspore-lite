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
#include "tools/converter/micro/coder/train/opcoders/qas_slice_train_node_coder.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/strided_slice_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
// The window advances from begins[axis] by strides[axis] while (stride > 0 ? index < end :
// index > end), a negative begin counts from the end and is folded before the
// scatter, and the derived window count must equal the output shape.
constexpr size_t kSingleTensorCount = 1;
constexpr size_t kSliceDataInputIndex = 0;
constexpr size_t kSliceBeginInputIndex = 1;
constexpr size_t kSliceSizeInputIndex = 2;
constexpr size_t kSliceInputCount = 3;

int CheckQasInt8Tensor(const ForwardTensor *tensor, const std::string &role, const std::string &node_name) {
  if (!(tensor != nullptr && tensor->tensor != nullptr)) {
    MS_LOG(ERROR) << "QAS Slice backward " << role << " forward tensor is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  if (!(tensor->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Slice backward requires INT8 " << role << " tensors: " << node_name
                  << ", tensor=" << tensor->name << ", dtype=" << tensor->tensor->data_type()
                  << " (enable full_quant_param.enable_all_ops so the slice joins the INT8 "
                     "chain; a slice left in FP32 cannot carry a QAS gradient)";
    return RET_NOT_SUPPORT;
  }
  if (!(tensor->tensor->ElementsNum() > 0)) {
    MS_LOG(ERROR) << "QAS Slice backward requires a static non-empty " << role << " tensor: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

// QAS gradients are FP32-stored while the forward tensors are INT8, so a
// gradient buffer must carry element_count * sizeof(float) bytes.
int CheckQasGradSize(const TrainingGraphMemoryPlan &plan, GradTensorId grad_id, size_t expected_elements,
                     const std::string &node_name) {
  const auto *grad = plan.GetGradObject(grad_id);
  if (!(grad != nullptr)) {
    MS_LOG(ERROR) << "QAS Slice backward gradient object is missing: " << node_name;
    return RET_ERROR;
  }
  if (!(grad->bytes == expected_elements * sizeof(float))) {
    MS_LOG(ERROR) << "QAS Slice gradient sizes do not match element counts: " << node_name;
    return RET_ERROR;
  }
  return RET_OK;
}

int ComputeQasSliceWindow(const StridedSliceParameter &parameter, const Tensor &input, const Tensor &output,
                          std::vector<int32_t> *folded_begins, const std::string &node_name) {
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  folded_begins->assign(rank, 0);
  for (int axis = 0; axis < rank; ++axis) {
    const int32_t in_extent = input_shape.at(axis);
    int32_t begin = parameter.begins_[axis];
    if (begin < 0) {
      begin += in_extent;
    }
    if (!(begin >= 0 && begin < in_extent)) {
      MS_LOG(ERROR) << "QAS StridedSlice backward begin is out of range: " << node_name << ", axis=" << axis
                    << ", begin=" << parameter.begins_[axis];
      return RET_ERROR;
    }
    const int32_t stride = parameter.strides_[axis];
    if (!(stride != 0)) {
      MS_LOG(ERROR) << "QAS StridedSlice backward requires non-zero strides: " << node_name << ", axis=" << axis
                    << ", stride=" << stride;
      return RET_NOT_SUPPORT;
    }
    const int32_t end = MSMIN(parameter.ends_[axis], in_extent);
    int64_t count = 0;
    if (stride > 0) {
      count = end > begin ? (static_cast<int64_t>(end) - begin + stride - 1) / stride : 0;
    } else {
      const int64_t magnitude = -static_cast<int64_t>(stride);
      count = begin > end ? (static_cast<int64_t>(begin) - end + magnitude - 1) / magnitude : 0;
      if (!(count == 0 || static_cast<int64_t>(begin) - (count - 1) * magnitude >= 0)) {
        MS_LOG(ERROR) << "QAS StridedSlice backward does not support descending windows below index 0: " << node_name;
        return RET_NOT_SUPPORT;
      }
    }
    if (!(count > 0)) {
      MS_LOG(ERROR) << "QAS StridedSlice backward does not support empty slices: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (!(count == output_shape.at(axis))) {
      MS_LOG(ERROR) << "QAS StridedSlice backward output shape does not match normalized parameters: " << node_name
                    << ", axis=" << axis << ", expected=" << count << ", actual=" << output_shape.at(axis);
      return RET_ERROR;
    }
    folded_begins->at(axis) = begin;
  }
  return RET_OK;
}

int ValidateQasStridedSlice(const StridedSliceParameter &parameter, const Tensor &input, const Tensor &output,
                            const std::string &node_name) {
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank > 0 && rank <= DIMENSION_8D && output_shape.size() == input_shape.size())) {
    MS_LOG(ERROR) << "QAS StridedSlice backward requires equal input/output ranks from 1 to 8: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter.num_axes_ == rank && parameter.in_shape_length_ == rank)) {
    MS_LOG(ERROR) << "QAS StridedSlice backward requires normalized full-rank parameters: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter.begins_mask_ == 0 && parameter.ends_mask_ == 0 && parameter.ellipsisMask_ == 0 &&
        parameter.newAxisMask_ == 0 && parameter.shrinkAxisMask_ == 0)) {
    MS_LOG(ERROR) << "QAS StridedSlice backward does not support slice masks: " << node_name;
    return RET_NOT_SUPPORT;
  }
  std::vector<int32_t> folded_begins;
  MS_CHECK_RET_CODE(ComputeQasSliceWindow(parameter, input, output, &folded_begins, node_name),
                    "compute QAS StridedSlice window failed.");
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (!(input_shape.at(axis) > 0 && output_shape.at(axis) > 0 && parameter.in_shape_[axis] == input_shape.at(axis))) {
      MS_LOG(ERROR) << "QAS StridedSlice backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    if (!(!SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(input_shape.at(axis))) &&
          !SIZE_MUL_OVERFLOW(output_elements, static_cast<size_t>(output_shape.at(axis))))) {
      MS_LOG(ERROR) << "QAS StridedSlice backward tensor element count overflows size_t: " << node_name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(input_shape.at(axis));
    output_elements *= static_cast<size_t>(output_shape.at(axis));
  }
  // FP32 and QAS training both store gradients in FP32 (grad_tensor_resolver),
  // so element_count * sizeof(float) is the gradient buffer size here too.
  if (!(!SIZE_MUL_OVERFLOW(input_elements, sizeof(float)) && !SIZE_MUL_OVERFLOW(output_elements, sizeof(float)))) {
    MS_LOG(ERROR) << "QAS StridedSlice backward tensor byte size overflows size_t: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

// Reads one constant int32/int64 structural input (begin or size) into int32
// values. Structural inputs select positions; they are never differentiable.
int ReadQasConstInts(const ForwardTensor *holder, int expected_count, std::vector<int32_t> *values,
                     const std::string &role, const std::string &node_name) {
  if (!(holder != nullptr && holder->tensor != nullptr && holder->is_const)) {
    MS_LOG(ERROR) << "QAS Slice backward requires a constant " << role << " input: " << node_name;
    return RET_NOT_SUPPORT;
  }
  const auto &tensor = *holder->tensor;
  const auto data_type = tensor.data_type();
  if (!(data_type == kNumberTypeInt32 || data_type == kNumberTypeInt64)) {
    MS_LOG(ERROR) << "QAS Slice backward requires an int32 or int64 " << role << " input: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(tensor.ElementsNum() == expected_count)) {
    MS_LOG(ERROR) << "QAS Slice backward requires one " << role << " value per axis: " << node_name
                  << ", expected=" << expected_count << ", actual=" << tensor.ElementsNum();
    return RET_NOT_SUPPORT;
  }
  values->resize(static_cast<size_t>(expected_count));
  if (data_type == kNumberTypeInt32) {
    const auto *data = static_cast<const int32_t *>(tensor.data());
    if (!(data != nullptr)) {
      MS_LOG(ERROR) << "QAS Slice backward " << role << " data is nullptr: " << node_name;
      return RET_NULL_PTR;
    }
    std::copy(data, data + expected_count, values->begin());
    return RET_OK;
  }
  const auto *data = static_cast<const int64_t *>(tensor.data());
  if (!(data != nullptr)) {
    MS_LOG(ERROR) << "QAS Slice backward " << role << " data is nullptr: " << node_name;
    return RET_NULL_PTR;
  }
  for (int i = 0; i < expected_count; ++i) {
    if (!(data[i] >= std::numeric_limits<int32_t>::min() && data[i] <= std::numeric_limits<int32_t>::max())) {
      MS_LOG(ERROR) << "QAS Slice backward " << role << " value exceeds int32 range: " << node_name;
      return RET_NOT_SUPPORT;
    }
    values->at(static_cast<size_t>(i)) = static_cast<int32_t>(data[i]);
  }
  return RET_OK;
}

// Reads, normalizes and validates the QAS SliceFusion window from its constant
// begin/size inputs; `size < 0` means "through the end of that axis", matching
// the forward kernel (nnacl_c/base/slice_base.c InitSliceStruct).
int CollectQasSliceParameters(const TrainNodeCodegenContext &context, const Tensor &input, const Tensor &output,
                              std::vector<int32_t> *begins, std::vector<int32_t> *sizes) {
  const auto &forward = *context.node.forward_node;
  const auto &node_name = context.node.name;
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank >= 1 && rank <= DIMENSION_8D && output_shape.size() == input_shape.size())) {
    MS_LOG(ERROR) << "QAS Slice backward requires equal input/output ranks from 1 to 8: " << node_name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_RET_CODE(ReadQasConstInts(ForwardTensorOf(context.graph, forward.inputs.at(kSliceBeginInputIndex)), rank,
                                     begins, "begin", node_name),
                    "read QAS Slice begin failed.");
  MS_CHECK_RET_CODE(ReadQasConstInts(ForwardTensorOf(context.graph, forward.inputs.at(kSliceSizeInputIndex)), rank,
                                     sizes, "size", node_name),
                    "read QAS Slice size failed.");
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (!(input_shape.at(axis) > 0 && output_shape.at(axis) > 0)) {
      MS_LOG(ERROR) << "QAS Slice backward requires positive static shapes: " << node_name << ", axis=" << axis;
      return RET_NOT_SUPPORT;
    }
    const int32_t begin = begins->at(axis);
    if (!(begin >= 0 && begin < input_shape.at(axis))) {
      MS_LOG(ERROR) << "QAS Slice backward begin is out of range: " << node_name << ", axis=" << axis
                    << ", begin=" << begin;
      return RET_ERROR;
    }
    int32_t size = sizes->at(axis);
    if (size < 0) {
      size = input_shape.at(axis) - begin;
    }
    if (!(size > 0 && begin + size <= input_shape.at(axis))) {
      MS_LOG(ERROR) << "QAS Slice backward does not support empty or out-of-range slices: " << node_name
                    << ", axis=" << axis << ", begin=" << begin << ", size=" << size;
      return RET_NOT_SUPPORT;
    }
    if (!(size == output_shape.at(axis))) {
      MS_LOG(ERROR) << "QAS Slice backward output shape does not match the slice size: " << node_name
                    << ", axis=" << axis << ", expected=" << size << ", actual=" << output_shape.at(axis);
      return RET_ERROR;
    }
    sizes->at(axis) = size;
    if (!(!SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(input_shape.at(axis))) &&
          !SIZE_MUL_OVERFLOW(output_elements, static_cast<size_t>(output_shape.at(axis))))) {
      MS_LOG(ERROR) << "QAS Slice backward tensor element count overflows size_t: " << node_name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(input_shape.at(axis));
    output_elements *= static_cast<size_t>(output_shape.at(axis));
  }
  // Gradient buffers are FP32 in QAS mode (see ValidateQasStridedSlice).
  if (!(!SIZE_MUL_OVERFLOW(input_elements, sizeof(float)) && !SIZE_MUL_OVERFLOW(output_elements, sizeof(float)))) {
    MS_LOG(ERROR) << "QAS Slice backward tensor byte size overflows size_t: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int QasStridedSliceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && !forward->inputs.empty() &&
        forward->outputs.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "QAS StridedSlice backward requires one forward output: " << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == kSingleTensorCount &&
        context.node.output_grad_ids.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "QAS StridedSlice backward requires one dy and one dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(input, "input", context.node.name), "check QAS StridedSlice input failed.");
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(output, "output", context.node.name), "check QAS StridedSlice output failed.");
  MS_CHECK_RET_CODE(CheckQasGradSize(context.memory_plan, context.node.input_grad_ids.front(),
                                     static_cast<size_t>(output->tensor->ElementsNum()), context.node.name),
                    "check QAS StridedSlice dy size failed.");
  MS_CHECK_RET_CODE(CheckQasGradSize(context.memory_plan, context.node.output_grad_ids.front(),
                                     static_cast<size_t>(input->tensor->ElementsNum()), context.node.name),
                    "check QAS StridedSlice dx size failed.");
  const auto *parameter = reinterpret_cast<const StridedSliceParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "QAS StridedSlice parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  return ValidateQasStridedSlice(*parameter, *input->tensor, *output->tensor, context.node.name);
}

int QasStridedSliceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.front();
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  const auto *parameter = reinterpret_cast<const StridedSliceParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && parameter != nullptr, RET_NULL_PTR,
                    "QAS StridedSlice codegen input is nullptr.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS StridedSlice backward has no dX output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS StridedSlice backward has an empty generated address.");

  const auto input_tensor_shape = input->shape();
  const auto output_tensor_shape = output->shape();
  const int rank = static_cast<int>(input_tensor_shape.size());
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  std::vector<int32_t> output_shape(output_tensor_shape.begin(), output_tensor_shape.end());
  std::vector<int32_t> begins;
  MS_CHECK_RET_CODE(ComputeQasSliceWindow(*parameter, *input, *output, &begins, context.node.name),
                    "compute QAS StridedSlice window failed.");
  std::vector<int32_t> strides(parameter->strides_, parameter->strides_ + rank);
  // The same FP32 scatter kernel the FP32 coder emits: QAS gradient buffers are
  // FP32-stored and a slice only moves values, so no requant step exists here.
  Collect(coder_context, {"nnacl_c/fp32_grad/strided_slice_grad_fp32.h"}, {"strided_slice_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  // qas_ prefixes + per-node suffixes keep the arrays distinct from the INT8
  // forward code and from other slice backward nodes in one model.
  const auto suffix = std::to_string(context.node.id);
  const auto input_shape_name = "qas_slice_input_shape_" + suffix;
  const auto output_shape_name = "qas_slice_output_shape_" + suffix;
  const auto begins_name = "qas_slice_begins_" + suffix;
  const auto strides_name = "qas_slice_strides_" + suffix;
  code.CodeArray(input_shape_name, input_shape.data(), rank);
  code.CodeArray(output_shape_name, output_shape.data(), rank);
  code.CodeArray(begins_name, begins.data(), rank);
  code.CodeArray(strides_name, strides.data(), rank);
  code.CodeFunction("StridedSliceGradFp32", dy_addr, dx_addr, input_shape_name, output_shape_name, begins_name,
                    strides_name, rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}

int QasSliceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kSliceInputCount &&
        forward->outputs.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "QAS Slice backward requires data, begin, size inputs and one output: " << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == kSingleTensorCount &&
        context.node.output_grad_ids.size() == kSingleTensorCount)) {
    MS_LOG(ERROR) << "QAS Slice backward requires one dy and one dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.at(kSliceDataInputIndex));
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(input, "input", context.node.name), "check QAS Slice input failed.");
  MS_CHECK_RET_CODE(CheckQasInt8Tensor(output, "output", context.node.name), "check QAS Slice output failed.");
  MS_CHECK_RET_CODE(CheckQasGradSize(context.memory_plan, context.node.input_grad_ids.front(),
                                     static_cast<size_t>(output->tensor->ElementsNum()), context.node.name),
                    "check QAS Slice dy size failed.");
  MS_CHECK_RET_CODE(CheckQasGradSize(context.memory_plan, context.node.output_grad_ids.front(),
                                     static_cast<size_t>(input->tensor->ElementsNum()), context.node.name),
                    "check QAS Slice dx size failed.");
  std::vector<int32_t> begins;
  std::vector<int32_t> sizes;
  return CollectQasSliceParameters(context, *input->tensor, *output->tensor, &begins, &sizes);
}

int QasSliceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.at(kSliceDataInputIndex);
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *output = context.graph.forward_tensors.at(forward.outputs.front()).tensor;
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "QAS Slice codegen input is nullptr.");
  std::vector<int32_t> begins;
  std::vector<int32_t> sizes;
  MS_CHECK_RET_CODE(CollectQasSliceParameters(context, *input, *output, &begins, &sizes),
                    "collect QAS Slice parameters failed.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS Slice backward has no dX output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "QAS Slice backward has an empty generated address.");

  const auto input_tensor_shape = input->shape();
  const auto output_tensor_shape = output->shape();
  const int rank = static_cast<int>(input_tensor_shape.size());
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  std::vector<int32_t> output_shape(output_tensor_shape.begin(), output_tensor_shape.end());
  Collect(coder_context, {"nnacl_c/fp32_grad/slice_grad_fp32.h"}, {"slice_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto input_shape_name = "qas_slice_grad_input_shape_" + suffix;
  const auto output_shape_name = "qas_slice_grad_output_shape_" + suffix;
  const auto begins_name = "qas_slice_grad_begins_" + suffix;
  code.CodeArray(input_shape_name, input_shape.data(), rank);
  code.CodeArray(output_shape_name, output_shape.data(), rank);
  code.CodeArray(begins_name, begins.data(), rank);
  code.CodeFunction("SliceGradFp32", dy_addr, dx_addr, input_shape_name, output_shape_name, begins_name, rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
