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
#include "tools/converter/micro/coder/train/opcoders/strided_slice_train_node_coder.h"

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
int32_t FoldSliceBegin(int32_t begin, int32_t extent) { return begin < 0 ? begin + extent : begin; }

int CheckSliceAxis(const StridedSliceParameter &parameter, int axis, int output_size, const std::string &node_name) {
  const int32_t extent = parameter.in_shape_[axis];
  const int32_t begin = FoldSliceBegin(parameter.begins_[axis], extent);
  const int32_t end = MSMIN(parameter.ends_[axis], extent);
  const int64_t stride = parameter.strides_[axis];
  if (begin < 0 || begin >= extent) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward begin is out of range: " << node_name << ", axis=" << axis;
    return RET_ERROR;
  }
  if (stride == 0 || (stride > 0 ? begin >= end : begin <= end)) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward requires a non-empty slice and non-zero stride: " << node_name
                  << ", axis=" << axis;
    return RET_NOT_SUPPORT;
  }
  // The last selected index must be inside the slice, and the next step must reach or cross the exclusive end.
  const int64_t last = begin + (output_size - 1) * stride;
  const int64_t next = last + stride;
  if (last < 0 || last >= extent || next > std::numeric_limits<int32_t>::max() ||
      (stride > 0 ? (last >= end || next < end) : (last <= end || next > end))) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward output shape does not match the slice: " << node_name
                  << ", axis=" << axis;
    return RET_ERROR;
  }
  return RET_OK;
}

int ValidateStridedSliceParameter(const StridedSliceParameter &parameter, const Tensor &input, const Tensor &output,
                                  const std::string &node_name) {
  const auto &input_shape = input.shape();
  const auto &output_shape = output.shape();
  const int rank = static_cast<int>(input_shape.size());
  if (!(rank > 0 && rank <= DIMENSION_8D && output_shape.size() == input_shape.size())) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward requires equal input/output "
                     "ranks from 1 to 8: "
                  << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter.num_axes_ == rank && parameter.in_shape_length_ == rank)) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward requires normalized full-rank parameters: " << node_name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter.begins_mask_ == 0 && parameter.ends_mask_ == 0 && parameter.ellipsisMask_ == 0 &&
        parameter.newAxisMask_ == 0 && parameter.shrinkAxisMask_ == 0)) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward does not support slice masks: " << node_name;
    return RET_NOT_SUPPORT;
  }
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (!(input_shape.at(axis) > 0 && output_shape.at(axis) > 0 && parameter.in_shape_[axis] == input_shape.at(axis))) {
      MS_LOG(ERROR) << "FP32 StridedSlice backward requires positive static shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
    const auto ret = CheckSliceAxis(parameter, axis, output_shape.at(axis), node_name);
    if (ret != RET_OK) {
      return ret;
    }
    if (!(!SIZE_MUL_OVERFLOW(input_elements, static_cast<size_t>(input_shape.at(axis))) &&
          !SIZE_MUL_OVERFLOW(output_elements, static_cast<size_t>(output_shape.at(axis))))) {
      MS_LOG(ERROR) << "FP32 StridedSlice backward tensor element count overflows size_t: " << node_name;
      return RET_NOT_SUPPORT;
    }
    input_elements *= static_cast<size_t>(input_shape.at(axis));
    output_elements *= static_cast<size_t>(output_shape.at(axis));
  }
  if (!(!SIZE_MUL_OVERFLOW(input_elements, sizeof(float)) && !SIZE_MUL_OVERFLOW(output_elements, sizeof(float)))) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward tensor byte size overflows size_t: " << node_name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace

int StridedSliceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && !forward->inputs.empty() &&
        forward->outputs.size() == 1)) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward requires one forward output: " << context.node.name;
    return RET_ERROR;
  }
  if (!(context.node.input_grad_ids.size() == 1 && context.node.output_grad_ids.size() == 1)) {
    MS_LOG(ERROR) << "FP32 StridedSlice backward requires one dy and one dx: " << context.node.name;
    return RET_ERROR;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check StridedSlice input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check StridedSlice output failed.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 StridedSlice gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  const auto *parameter = reinterpret_cast<const StridedSliceParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "StridedSlice parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  return ValidateStridedSliceParameter(*parameter, *input->tensor, *output->tensor, context.node.name);
}

int StridedSliceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto input_id = forward.inputs.front();
  const auto output_id = forward.outputs.front();
  const auto *input = context.graph.forward_tensors.at(input_id).tensor;
  const auto *output = context.graph.forward_tensors.at(output_id).tensor;
  const auto *parameter = reinterpret_cast<const StridedSliceParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && parameter != nullptr, RET_NULL_PTR,
                    "StridedSlice codegen input is nullptr.");
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, input_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "StridedSlice backward has no dX output.");
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "StridedSlice backward has an empty generated address.");

  const auto input_tensor_shape = input->shape();
  const auto output_tensor_shape = output->shape();
  const int rank = static_cast<int>(input_tensor_shape.size());
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  std::vector<int32_t> output_shape(output_tensor_shape.begin(), output_tensor_shape.end());
  std::vector<int32_t> begins(rank);
  for (int axis = 0; axis < rank; ++axis) {
    begins[axis] = FoldSliceBegin(parameter->begins_[axis], input_shape[axis]);
  }
  std::vector<int32_t> strides(parameter->strides_, parameter->strides_ + rank);
  Collect(coder_context, {"nnacl_c/fp32_grad/strided_slice_grad_fp32.h"}, {"strided_slice_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("slice_input_shape", input_shape.data(), rank);
  code.CodeArray("slice_output_shape", output_shape.data(), rank);
  code.CodeArray("slice_begins", begins.data(), rank);
  code.CodeArray("slice_strides", strides.data(), rank);
  code.CodeFunction("StridedSliceGradFp32", dy_addr, dx_addr, "slice_input_shape", "slice_output_shape", "slice_begins",
                    "slice_strides", rank);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
