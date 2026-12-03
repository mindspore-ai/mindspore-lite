/** Copyright 2026 Huawei Technologies Co., Ltd */
#include "tools/converter/micro/coder/train/opcoders/qas_reduce_train_node_coder.h"
#include <algorithm>
#include <limits>
#include <vector>
#include "include/errorcode.h"
#include "nnacl_c/reduce_parameter.h"
#include "schema/inner/ops_generated.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"
namespace mindspore::lite::micro {
namespace {
constexpr size_t kReduceInputCount = 2;
constexpr size_t kSingleOutputCount = 1;
constexpr int kMaxReduceRank = 8;

int ReadAxes(const ForwardTensor *axes_tensor, int rank, const std::string &name, std::vector<int32_t> *axes) {
  MS_CHECK_TRUE_MSG(axes_tensor != nullptr && axes != nullptr, RET_NULL_PTR, "QAS Reduce axes is nullptr: " << name);
  if (!(axes_tensor->is_const && axes_tensor->tensor != nullptr &&
        axes_tensor->tensor->data_type() == kNumberTypeInt32)) {
    MS_LOG(ERROR) << "QAS Reduce requires constant int32 axes: " << name;
    return RET_NOT_SUPPORT;
  }
  const int count = axes_tensor->tensor->ElementsNum();
  if (!(count >= 0 && count <= rank)) {
    MS_LOG(ERROR) << "QAS Reduce axes count is invalid: " << name;
    return RET_NOT_SUPPORT;
  }
  if (count > 0) {
    MS_CHECK_TRUE_MSG(axes_tensor->tensor->data() != nullptr, RET_NOT_SUPPORT,
                      "QAS Reduce axes data is nullptr: " << name);
  }
  const auto *values = static_cast<const int32_t *>(axes_tensor->tensor->data());
  std::vector<bool> seen(static_cast<size_t>(rank), false);
  for (int i = 0; i < count; ++i) {
    int axis = values[i] < 0 ? values[i] + rank : values[i];
    if (!(axis >= 0 && axis < rank && !seen[static_cast<size_t>(axis)])) {
      MS_LOG(ERROR) << "QAS Reduce axis is invalid: " << name;
      return RET_NOT_SUPPORT;
    }
    seen[static_cast<size_t>(axis)] = true;
    axes->push_back(axis);
  }
  if (axes->empty()) {
    for (int axis = 0; axis < rank; ++axis) {
      axes->push_back(axis);
    }
  }
  return RET_OK;
}
int ValidateQasReduce(const ForwardNode &forward, const TrainingGraph &graph, const std::string &name,
                      std::vector<int32_t> *axes, float *scale) {
  if (!(forward.inputs.size() == kReduceInputCount && forward.outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Reduce requires data, axes and output: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *input = ForwardTensorOf(graph, forward.inputs.at(0));
  const auto *axes_tensor = ForwardTensorOf(graph, forward.inputs.at(1));
  const auto *output = ForwardTensorOf(graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && output != nullptr && input->tensor != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS Reduce tensor is nullptr: " << name);
  if (!(input->tensor->data_type() == kNumberTypeInt8 && output->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Reduce requires INT8 data tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  const int rank = static_cast<int>(input->tensor->shape().size());
  if (!(rank > 0 && rank <= kMaxReduceRank)) {
    MS_LOG(ERROR) << "QAS Reduce rank is unsupported: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto &shape = input->tensor->shape();
  if (std::any_of(shape.begin(), shape.end(), [](int dim) { return dim <= 0; })) {
    MS_LOG(ERROR) << "QAS Reduce requires positive static shape: " << name;
    return RET_NOT_SUPPORT;
  }
  MS_CHECK_RET_CODE(ReadAxes(axes_tensor, rank, name, axes), "read QAS Reduce axes failed.");
  const auto *parameter = reinterpret_cast<const ReduceParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Reduce parameter is nullptr: " << name);
  const bool sum = parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceSum);
  const bool mean = parameter->mode_ == static_cast<int>(schema::ReduceMode_ReduceMean);
  if (!(sum || mean)) {
    MS_LOG(ERROR) << "QAS Reduce supports only ReduceSum and ReduceMean: " << name;
    return RET_NOT_SUPPORT;
  }
  size_t reduced = 1;
  for (int axis : *axes) {
    reduced *= static_cast<size_t>(input->tensor->shape().at(static_cast<size_t>(axis)));
  }
  MS_CHECK_TRUE_MSG(!input->tensor->quant_params().empty() && !output->tensor->quant_params().empty() &&
                      input->tensor->quant_params().front().scale > 0 &&
                      output->tensor->quant_params().front().scale > 0,
                    RET_ERROR, "QAS Reduce quantization parameters are invalid: " << name);
  *scale =
    static_cast<float>(input->tensor->quant_params().front().scale / output->tensor->quant_params().front().scale) *
    (mean ? 1.0f / static_cast<float>(reduced) : 1.0f);
  return RET_OK;
}
}  // namespace
int QasReduceTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr, RET_NULL_PTR, "QAS Reduce forward node is nullptr.");
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Reduce requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  std::vector<int32_t> axes;
  float scale = 1.0f;
  MS_CHECK_RET_CODE(ValidateQasReduce(*forward, context.graph, context.node.name, &axes, &scale),
                    "validate QAS Reduce failed.");
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.front());
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS Reduce cannot resolve dx.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  const auto *input = ForwardTensorOf(context.graph, forward->inputs.front());
  const auto *output = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(input != nullptr && input->tensor != nullptr && output != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "QAS Reduce forward tensor is nullptr.");
  const size_t dy_bytes = static_cast<size_t>(output->tensor->ElementsNum()) * sizeof(float);
  const size_t dx_bytes = static_cast<size_t>(input->tensor->ElementsNum()) * sizeof(float);
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == dy_bytes && dx->bytes == dx_bytes, RET_ERROR,
                    "QAS Reduce gradient sizes mismatch.");
  return RET_OK;
}
int QasReduceTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  std::vector<int32_t> axes;
  float scale = 1.0f;
  MS_CHECK_RET_CODE(ValidateQasReduce(forward, context.graph, context.node.name, &axes, &scale),
                    "validate QAS Reduce failed.");
  const auto *input_forward = ForwardTensorOf(context.graph, forward.inputs.front());
  MS_CHECK_TRUE_MSG(input_forward != nullptr && input_forward->tensor != nullptr, RET_NULL_PTR,
                    "QAS Reduce input tensor is nullptr.");
  const auto *input = input_forward->tensor;
  // Tensor::shape() returns a temporary vector; retain it before taking
  // iterators for the generated static shape array.
  const auto input_tensor_shape = input->shape();
  std::vector<int32_t> input_shape(input_tensor_shape.begin(), input_tensor_shape.end());
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.front());
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && dx_addr != "NULL" && !dx_addr.empty(), RET_ERROR,
                    "QAS Reduce generated address is empty.");
  Collect(coder_context, {"nnacl_c/int8_grad/reduce_grad_int8.h"}, {"reduce_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("qas_reduce_input_shape", input_shape.data(), static_cast<int>(input_shape.size()));
  code.CodeArray("qas_reduce_axes", axes.data(), static_cast<int>(axes.size()));
  code.CodeFunctionWithCheck("ReduceGradInt8", dy_addr, dx_addr, "qas_reduce_input_shape", "qas_reduce_axes",
                             static_cast<int>(input_shape.size()), static_cast<int>(axes.size()), FloatLiteral(scale));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
