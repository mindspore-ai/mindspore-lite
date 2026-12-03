/** Copyright 2026 Huawei Technologies Co., Ltd */
#include "tools/converter/micro/coder/train/opcoders/qas_resize_train_node_coder.h"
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

int ValidateQasResize(const ForwardNode &forward, const TrainingGraph &graph, const std::string &name) {
  if (!(!forward.inputs.empty() && forward.inputs.size() <= kResizeMaximumInputCount &&
        forward.outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Resize input/output count is unsupported: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(graph, forward.inputs.front());
  const auto *output = ForwardTensorOf(graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && input->tensor != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS Resize tensor is nullptr: " << name);
  if (!(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Resize requires INT8 tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  if (!(input->tensor->shape().size() == DIMENSION_4D && output->tensor->shape().size() == DIMENSION_4D)) {
    MS_LOG(ERROR) << "QAS Resize requires rank-4 tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto &is = input->tensor->shape();
  const auto &os = output->tensor->shape();
  if (!(is[kNHWC_N] > 0 && is[kNHWC_H] > 0 && is[kNHWC_W] > 0 && is[kNHWC_C] > 0 && os[kNHWC_N] > 0 &&
        os[kNHWC_H] > 0 && os[kNHWC_W] > 0 && os[kNHWC_C] > 0 && is[kNHWC_N] == os[kNHWC_N] &&
        is[kNHWC_C] == os[kNHWC_C])) {
    MS_LOG(ERROR) << "QAS Resize requires matching NHWC batch/channel: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *parameter = reinterpret_cast<const ResizeParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Resize parameter is nullptr: " << name);
  if (!(parameter->method_ == static_cast<int>(schema::ResizeMethod_LINEAR) ||
        parameter->method_ == static_cast<int>(schema::ResizeMethod_NEAREST))) {
    MS_LOG(ERROR) << "QAS Resize supports only linear and nearest: " << name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !output->tensor->quant_params().empty() &&
                      input->tensor->quant_params().front().scale > 0 &&
                      output->tensor->quant_params().front().scale > 0,
                    RET_ERROR, "QAS Resize quantization parameters are invalid: " << name);
  return RET_OK;
}
}  // namespace
int QasResizeTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr, RET_NULL_PTR, "QAS Resize forward node is nullptr.");
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Resize requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ValidateQasResize(*forward, context.graph, context.node.name), "validate QAS Resize failed.");
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.front());
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS Resize cannot resolve dx.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && input->tensor != nullptr && output != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS Resize forward tensor is nullptr.");
  const size_t dy_bytes = static_cast<size_t>(output->tensor->ElementsNum()) * sizeof(float);
  const size_t dx_bytes = static_cast<size_t>(input->tensor->ElementsNum()) * sizeof(float);
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == dy_bytes && dx->bytes == dx_bytes, RET_ERROR,
                    "QAS Resize gradient sizes mismatch.");
  return RET_OK;
}
int QasResizeTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *input_tensor = ForwardTensorOf(context.graph, forward.inputs.front());
  const auto *output_tensor = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input_tensor != nullptr && input_tensor->tensor != nullptr && output_tensor != nullptr &&
                      output_tensor->tensor != nullptr,
                    RET_NULL_PTR, "QAS Resize forward tensor is nullptr.");
  const auto *input = input_tensor->tensor;
  const auto *output = output_tensor->tensor;
  const auto *parameter = reinterpret_cast<const ResizeParameter *>(forward.op_coder->get_parameter());
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && dx_addr != "NULL" && !dx_addr.empty(), RET_ERROR,
                    "QAS Resize generated address is empty.");
  // shape() and quant_params() return values. Materialize them before taking
  // iterators/references so generated arrays never use dangling temporaries.
  const auto input_quant_params = input->quant_params();
  const auto output_quant_params = output->quant_params();
  MS_CHECK_TRUE_MSG(input_quant_params.size() > 0 && output_quant_params.size() > 0 &&
                      input_quant_params.front().scale > 0.0 && output_quant_params.front().scale > 0.0,
                    RET_ERROR, "QAS Resize quantization parameters are empty or invalid.");
  const auto is = input->shape();
  const auto os = output->shape();
  const float ratio = static_cast<float>(input_quant_params.front().scale / output_quant_params.front().scale);
  Collect(coder_context, {"nnacl_c/int8_grad/resize_grad_int8.h", "nnacl_c/fp32_grad/resize_grad_fp32.h"},
          {"resize_grad_int8.c", "resize_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("qas_resize_input_shape", is.data(), static_cast<int>(is.size()));
  code.CodeArray("qas_resize_output_shape", os.data(), static_cast<int>(os.size()));
  code.CodeFunctionWithCheck("ResizeGradInt8", dy_addr, dx_addr, "qas_resize_input_shape", "qas_resize_output_shape",
                             parameter->method_, parameter->coordinate_transform_mode_, parameter->nearest_method_,
                             FloatLiteral(ratio));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
