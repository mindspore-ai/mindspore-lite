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
 *
 * FP32 MaxPool backward: routes dy to the argmax of each pooling window
 * (NNACL window/tie-break semantics). dx accumulates, so the generated code
 * zeroes it before the kernel call, matching the runtime PoolingGradCPUKernel.
 * A fused ReLU keeps only contributions whose forward output survived ReLU.
 */
#include "tools/converter/micro/coder/train/opcoders/pooling_train_node_coder.h"

#include <algorithm>
#include <string>

#include "include/errorcode.h"
#include "nnacl_c/kernel/pooling.h"
#include "nnacl_c/pooling_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kPoolingTensorCount = 1;
constexpr size_t kPoolingTensorRank = 4;
constexpr size_t kNhwcN = 0;
constexpr size_t kNhwcH = 1;
constexpr size_t kNhwcW = 2;
constexpr size_t kNhwcC = 3;

struct PoolingGradShape {
  int input_batch{0};
  int input_h{0};
  int input_w{0};
  int input_channel{0};
  int output_h{0};
  int output_w{0};
  int window_h{0};
  int window_w{0};
};

bool IsSamePadding(PadType mode) {
#ifdef MSLITE_ENABLE_MICRO
  return mode == Pad_same || mode == Pad_same_lower;
#else
  return mode == Pad_same;
#endif
}

// Per-axis pooling geometry (H or W) for recomputing the forward output length.
struct PoolingAxisGeom {
  int in_dim{0};
  int window{0};
  int stride{0};
  int pad_before{0};
  int pad_after{0};
};

int PoolingOutputDim(const PoolingAxisGeom &axis, bool ceil_round) {
  // Same formula as nnacl_c/infer/pooling_infer.c HandleOutputHW (Pad_same is
  // validated separately; this covers PAD/FLOOR/CEIL with explicit pads).
  int total = axis.in_dim + axis.pad_before + axis.pad_after - axis.window;
  if (total < 0) {
    return -1;
  }
  return (ceil_round ? (total + axis.stride - 1) / axis.stride : total / axis.stride) + 1;
}

// Validates shapes and fills the PoolingComputeParam fields the backward needs.
int ValidatePoolingBackward(const ForwardTensor &input, const ForwardTensor &output, const PoolingParameter &parameter,
                            const std::string &node_name, PoolingGradShape *grad_shape) {
  const auto &in_shape = input.tensor->shape();
  const auto &out_shape = output.tensor->shape();
  for (size_t dim = 0; dim < kPoolingTensorRank; ++dim) {
    if (!(in_shape.at(dim) > 0 && out_shape.at(dim) > 0)) {
      MS_LOG(ERROR) << "FP32 MaxPool backward requires positive static NHWC shapes: " << node_name;
      return RET_NOT_SUPPORT;
    }
  }
  if (!(in_shape.at(kNhwcN) == out_shape.at(kNhwcN) && in_shape.at(kNhwcC) == out_shape.at(kNhwcC))) {
    MS_LOG(ERROR) << "FP32 MaxPool backward batch/channel mismatch: " << node_name;
    return RET_NOT_SUPPORT;
  }
  grad_shape->input_batch = in_shape.at(kNhwcN);
  grad_shape->input_h = in_shape.at(kNhwcH);
  grad_shape->input_w = in_shape.at(kNhwcW);
  grad_shape->input_channel = in_shape.at(kNhwcC);
  grad_shape->window_h = parameter.window_h_;
  grad_shape->window_w = parameter.window_w_;
  if (parameter.global_) {
    grad_shape->window_h = grad_shape->input_h;
    grad_shape->window_w = grad_shape->input_w;
  } else {
    if (!(parameter.window_h_ > 0 && parameter.window_w_ > 0 && parameter.stride_h_ > 0 && parameter.stride_w_ > 0)) {
      MS_LOG(ERROR) << "FP32 MaxPool backward requires positive window/stride: " << node_name;
      return RET_NOT_SUPPORT;
    }
  }
  const bool ceil_round = parameter.round_type_ == RoundType_Ceil;
  int expect_h = -1;
  int expect_w = -1;
  if (IsSamePadding(parameter.pad_mode_)) {
    expect_h = (grad_shape->input_h + parameter.stride_h_ - 1) / parameter.stride_h_;
    expect_w = (grad_shape->input_w + parameter.stride_w_ - 1) / parameter.stride_w_;
  } else {
    const PoolingAxisGeom h_axis{grad_shape->input_h, grad_shape->window_h, parameter.stride_h_, parameter.pad_u_,
                                 parameter.pad_d_};
    const PoolingAxisGeom w_axis{grad_shape->input_w, grad_shape->window_w, parameter.stride_w_, parameter.pad_l_,
                                 parameter.pad_r_};
    expect_h = PoolingOutputDim(h_axis, ceil_round);
    expect_w = PoolingOutputDim(w_axis, ceil_round);
  }
  if (!(expect_h > 0 && expect_w > 0 && out_shape.at(kNhwcH) == expect_h && out_shape.at(kNhwcW) == expect_w)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward output shape does not match the pooling formula: " << node_name
                  << ", expect HxW " << expect_h << "x" << expect_w << ", got " << out_shape.at(kNhwcH) << "x"
                  << out_shape.at(kNhwcW);
    return RET_NOT_SUPPORT;
  }
  grad_shape->output_h = out_shape.at(kNhwcH);
  grad_shape->output_w = out_shape.at(kNhwcW);
  return RET_OK;
}
int ValidatePoolingInputs(const TrainNodeCodegenContext &context) {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr && forward->inputs.size() == kPoolingTensorCount &&
        forward->outputs.size() == kPoolingTensorCount)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward requires one input and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_tensor_ids.size() == kPoolingTensorCount &&
        context.node.input_tensor_ids.front() == forward->outputs.front() &&
        context.node.input_grad_ids.size() == kPoolingTensorCount &&
        context.node.output_tensor_ids.size() == kPoolingTensorCount &&
        context.node.output_tensor_ids.front() == forward->inputs.front() &&
        context.node.output_grad_ids.size() == kPoolingTensorCount)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward requires one position-matched dy and dx: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int PoolingTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_RET_CODE(ValidatePoolingInputs(context), "Invalid pooling inputs.");
  const auto *parameter = reinterpret_cast<const PoolingParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "MaxPool parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(parameter->pool_mode_ == PoolMode_MaxPool)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward supports only MaxPool mode: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter->act_type_ == ActType_No || parameter->act_type_ == ActType_Relu)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward only supports no activation or ReLU: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "MaxPool forward tensor is nullptr.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, context.node.name), "check MaxPool input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, context.node.name), "check MaxPool output failed.");
  if (!(input->tensor->shape().size() == kPoolingTensorRank && output->tensor->shape().size() == kPoolingTensorRank)) {
    MS_LOG(ERROR) << "FP32 MaxPool backward requires rank-4 NHWC input: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  // The retained forward input (argmax source) and, for fused ReLU, the
  // retained forward output (mask) must be alive in the backward phase.
  if (!(std::find(context.node.required_forward_tensor_ids.begin(), context.node.required_forward_tensor_ids.end(),
                  forward->inputs.front()) != context.node.required_forward_tensor_ids.end())) {
    MS_LOG(ERROR) << "FP32 MaxPool backward input is not retained: " << context.node.name;
    return RET_ERROR;
  }
  if (parameter->act_type_ == ActType_Relu) {
    if (!(std::find(context.node.required_forward_tensor_ids.begin(), context.node.required_forward_tensor_ids.end(),
                    forward->outputs.front()) != context.node.required_forward_tensor_ids.end())) {
      MS_LOG(ERROR) << "FP32 MaxPool backward ReLU output is not retained: " << context.node.name;
      return RET_ERROR;
    }
  }

  PoolingGradShape grad_shape;
  MS_CHECK_RET_CODE(ValidatePoolingBackward(*input, *output, *parameter, context.node.name, &grad_shape),
                    "validate MaxPool backward failed.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  if (!(dy != nullptr && dx != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "FP32 MaxPool gradient sizes do not match forward tensors: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}

int PoolingTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto x_id = forward.inputs.front();
  const auto y_id = forward.outputs.front();
  const auto *input = ForwardTensorOf(context.graph, x_id);
  const auto *output = ForwardTensorOf(context.graph, y_id);
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr, RET_NULL_PTR, "MaxPool codegen tensor is nullptr.");
  const auto *parameter = reinterpret_cast<const PoolingParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "MaxPool codegen parameter is nullptr.");
  const bool fused_relu = parameter->act_type_ == ActType_Relu;
  PoolingGradShape grad_shape;
  MS_CHECK_RET_CODE(ValidatePoolingBackward(*input, *output, *parameter, context.node.name, &grad_shape),
                    "validate MaxPool backward codegen failed.");

  const auto x_addr = context.addresses.ForwardAddr(x_id);
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_id = OutputGradForTensor(context.node, x_id);
  const auto dx_addr = context.addresses.GradAddr(dx_id);
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId && !x_addr.empty() && !dy_addr.empty() && !dx_addr.empty(), RET_ERROR,
                    "FP32 MaxPool backward has an empty generated address.");
  std::string y_addr = "NULL";
  if (fused_relu) {
    y_addr = context.addresses.ForwardAddr(y_id);
    MS_CHECK_TRUE_MSG(!y_addr.empty(), RET_ERROR, "FP32 MaxPool backward ReLU output address is empty.");
  }

  Collect(coder_context,
          {"nnacl_c/fp32_grad/pooling_grad.h", "nnacl_c/kernel/pooling.h", "nnacl_c/pooling_parameter.h"},
          {"pooling_grad.c"});
  nnacl::NNaclFp32Serializer code;
  code << TrainNodeTag(context.node);
  const auto suffix = std::to_string(context.node.id);
  const auto parameter_name = "pool_grad_parameter_" + suffix;
  const auto compute_name = "pool_grad_compute_" + suffix;
  PoolingComputeParam compute{};
  compute.input_batch_ = grad_shape.input_batch;
  compute.input_channel_ = grad_shape.input_channel;
  compute.input_h_ = grad_shape.input_h;
  compute.input_w_ = grad_shape.input_w;
  compute.output_batch_ = output->tensor->Batch();
  compute.output_channel_ = output->tensor->Channel();
  compute.output_h_ = grad_shape.output_h;
  compute.output_w_ = grad_shape.output_w;
  compute.window_h_ = grad_shape.window_h;
  compute.window_w_ = grad_shape.window_w;
  code.CodeStruct(parameter_name, *parameter);
  code.CodeStruct(compute_name, compute);
  // dx accumulates window contributions; zero it before the kernel call.
  code.CodeFunction("memset", dx_addr, "0", input->tensor->Size());
  if (fused_relu) {
    code.CodeFunction("MaxPoolingGradWithRelu", x_addr, dy_addr, y_addr, dx_addr, grad_shape.input_batch,
                      "&" + parameter_name, "&" + compute_name);
  } else {
    code.CodeFunction("MaxPoolingGrad", x_addr, dy_addr, dx_addr, grad_shape.input_batch, "&" + parameter_name,
                      "&" + compute_name);
  }
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
