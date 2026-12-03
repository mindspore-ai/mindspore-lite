/** Copyright 2026 Huawei Technologies Co., Ltd */
#include "tools/converter/micro/coder/train/opcoders/resize_train_node_coder.h"
#include <vector>
#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/resize_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"
namespace mindspore::lite::micro {
namespace {
constexpr size_t kResizeMaximumInputCount = 4;
constexpr size_t kSingleOutputCount = 1;

int ValidateResize(const ForwardNode &forward, const TrainingGraph &graph, const std::string &name) {
  if (!(!forward.inputs.empty() && forward.inputs.size() <= kResizeMaximumInputCount &&
        forward.outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "Resize backward input/output count is unsupported: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(graph, forward.inputs.front());
  const auto *output = ForwardTensorOf(graph, forward.outputs.front());
  MS_CHECK_RET_CODE(CheckFp32Tensor(input, name), "check Resize input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(output, name), "check Resize output failed.");
  if (!(input->tensor->shape().size() == DIMENSION_4D && output->tensor->shape().size() == DIMENSION_4D)) {
    MS_LOG(ERROR) << "Resize backward requires rank-4 tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto &is = input->tensor->shape();
  const auto &os = output->tensor->shape();
  if (!(is[kNHWC_N] > 0 && is[kNHWC_H] > 0 && is[kNHWC_W] > 0 && is[kNHWC_C] > 0 && os[kNHWC_N] > 0 &&
        os[kNHWC_H] > 0 && os[kNHWC_W] > 0 && os[kNHWC_C] > 0 && is[kNHWC_N] == os[kNHWC_N] &&
        is[kNHWC_C] == os[kNHWC_C])) {
    MS_LOG(ERROR) << "Resize backward requires matching NHWC batch/channel: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter = reinterpret_cast<const ResizeParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "Resize parameter is nullptr: " << name);
  if (!(parameter->method_ == static_cast<int>(schema::ResizeMethod_LINEAR) ||
        parameter->method_ == static_cast<int>(schema::ResizeMethod_NEAREST))) {
    MS_LOG(ERROR) << "Resize backward supports only linear and nearest: " << name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter->coordinate_transform_mode_ >= static_cast<int>(schema::CoordinateTransformMode_ASYMMETRIC) &&
        parameter->coordinate_transform_mode_ <= static_cast<int>(schema::CoordinateTransformMode_HALF_PIXEL))) {
    MS_LOG(ERROR) << "Resize coordinate mode is unsupported: " << name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace
int ResizeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr, RET_NULL_PTR, "Resize forward node is nullptr.");
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "Resize backward requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ValidateResize(*forward, context.graph, context.node.name), "validate Resize backward failed.");
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.front());
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR,
                    "Resize backward cannot resolve dx: " << context.node.name);
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  if (!(dy != nullptr && dx != nullptr && input != nullptr && input->tensor != nullptr && output != nullptr &&
        output->tensor != nullptr && dy->bytes == output->tensor->Size() && dx->bytes == input->tensor->Size())) {
    MS_LOG(ERROR) << "Resize gradient sizes do not match: " << context.node.name;
    return RET_ERROR;
  }
  return RET_OK;
}
int ResizeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input_tensor = ForwardTensorOf(context.graph, forward.inputs.front());
  const auto *output_tensor = ForwardTensorOf(context.graph, forward.outputs.front());
  if (!(input_tensor != nullptr && input_tensor->tensor != nullptr && output_tensor != nullptr &&
        output_tensor->tensor != nullptr)) {
    MS_LOG(ERROR) << "Resize forward tensor is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto *input = input_tensor->tensor;
  const auto *output = output_tensor->tensor;
  const auto *parameter = reinterpret_cast<const ResizeParameter *>(forward.op_coder->get_parameter());
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && dx_addr != "NULL" && !dx_addr.empty(), RET_ERROR,
                    "Resize backward generated address is empty: " << context.node.name);
  const auto is = input->shape();
  const auto os = output->shape();
  Collect(coder_context, {"nnacl_c/fp32_grad/resize_grad_fp32.h"}, {"resize_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("resize_grad_input_shape", is.data(), static_cast<int>(is.size()));
  code.CodeArray("resize_grad_output_shape", os.data(), static_cast<int>(os.size()));
  code.CodeFunctionWithCheck("ResizeGradFp32", dy_addr, dx_addr, "resize_grad_input_shape", "resize_grad_output_shape",
                             parameter->method_, parameter->coordinate_transform_mode_, parameter->nearest_method_);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
