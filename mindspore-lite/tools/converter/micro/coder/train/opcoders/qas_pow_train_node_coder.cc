/** Copyright 2026 Huawei Technologies Co., Ltd */
#include "tools/converter/micro/coder/train/opcoders/qas_pow_train_node_coder.h"
#include <algorithm>
#include <vector>
#include "include/errorcode.h"
#include "nnacl_c/pow_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"
namespace mindspore::lite::micro {
namespace {
constexpr size_t kPowInputCount = 2;
constexpr size_t kSingleOutputCount = 1;
constexpr size_t kMaxPowRank = 8;

int ValidateQasPow(const ForwardNode &forward, const TrainingGraph &graph, const std::string &name) {
  if (!(forward.inputs.size() == kPowInputCount && forward.outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Pow requires two inputs and one output: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto *x = ForwardTensorOf(graph, forward.inputs.at(0));
  const auto *e = ForwardTensorOf(graph, forward.inputs.at(1));
  const auto *y = ForwardTensorOf(graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(x != nullptr && e != nullptr && y != nullptr && x->tensor != nullptr && e->tensor != nullptr &&
                      y->tensor != nullptr,
                    RET_NULL_PTR, "QAS Pow tensor is nullptr: " << name);
  if (!(x->tensor->data_type() == kNumberTypeInt8 && e->tensor->data_type() == kNumberTypeInt8 &&
        y->tensor->data_type() == kNumberTypeInt8)) {
    MS_LOG(ERROR) << "QAS Pow requires INT8 tensors: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto &xs = x->tensor->shape();
  const auto &es = e->tensor->shape();
  const auto &ys = y->tensor->shape();
  const size_t rank = std::max<size_t>(1, std::max(xs.size(), es.size()));
  if (!(rank <= kMaxPowRank && (ys.size() == rank || (rank == 1 && ys.empty())))) {
    MS_LOG(ERROR) << "QAS Pow requires a static broadcast output rank: " << name;
    return RET_NOT_SUPPORT;
  }
  const size_t x_offset = rank - xs.size();
  const size_t e_offset = rank - es.size();
  const size_t y_offset = rank - ys.size();
  for (size_t i = 0; i < rank; ++i) {
    const int x_dim = i < x_offset ? 1 : xs[i - x_offset];
    const int e_dim = i < e_offset ? 1 : es[i - e_offset];
    const int y_dim = i < y_offset ? 1 : ys[i - y_offset];
    if (!(x_dim > 0 && e_dim > 0 && y_dim > 0 && (x_dim == y_dim || x_dim == 1) && (e_dim == y_dim || e_dim == 1))) {
      MS_LOG(ERROR) << "QAS Pow broadcast shape is unsupported: " << name;
      return RET_NOT_SUPPORT;
    }
  }
  MS_CHECK_TRUE_MSG(
    !x->tensor->quant_params().empty() && !e->tensor->quant_params().empty() && !y->tensor->quant_params().empty(),
    RET_ERROR, "QAS Pow requires quantization parameters: " << name);
  MS_CHECK_TRUE_MSG(x->tensor->quant_params().front().scale > 0 && e->tensor->quant_params().front().scale > 0 &&
                      y->tensor->quant_params().front().scale > 0,
                    RET_ERROR, "QAS Pow quantization scale must be positive: " << name);
  return RET_OK;
}

std::vector<int> PaddedShape(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank, 1);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    padded[offset + i] = shape[i];
  }
  return padded;
}
}  // namespace
int QasPowTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  MS_CHECK_TRUE_MSG(forward != nullptr, RET_NULL_PTR, "QAS Pow forward node is nullptr.");
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "QAS Pow requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ValidateQasPow(*forward, context.graph, context.node.name), "validate QAS Pow failed.");
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *e = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_TRUE_MSG(x != nullptr && x->tensor != nullptr && e != nullptr && e->tensor != nullptr && y != nullptr &&
                      y->tensor != nullptr,
                    RET_NULL_PTR, "QAS Pow forward tensor is nullptr.");
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.at(0));
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "QAS Pow cannot resolve dx.");
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  const size_t dy_bytes = static_cast<size_t>(y->tensor->ElementsNum()) * sizeof(float);
  const size_t dx_bytes = static_cast<size_t>(x->tensor->ElementsNum()) * sizeof(float);
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == dy_bytes && dx->bytes == dx_bytes, RET_ERROR,
                    "QAS Pow gradient sizes mismatch.");
  const auto de_id = OutputGradForTensor(context.node, forward->inputs.at(1));
  if (de_id != kInvalidGradTensorId) {
    const auto *de = context.memory_plan.GetGradObject(de_id);
    const size_t de_bytes = static_cast<size_t>(e->tensor->ElementsNum()) * sizeof(float);
    MS_CHECK_TRUE_MSG(de != nullptr && de->bytes == de_bytes, RET_ERROR, "QAS Pow exponent gradient size mismatch.");
  }
  return RET_OK;
}
int QasPowTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *x_tensor = ForwardTensorOf(context.graph, forward.inputs.at(0));
  const auto *e_tensor = ForwardTensorOf(context.graph, forward.inputs.at(1));
  const auto *y_tensor = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(x_tensor != nullptr && x_tensor->tensor != nullptr && e_tensor != nullptr &&
                      e_tensor->tensor != nullptr && y_tensor != nullptr && y_tensor->tensor != nullptr,
                    RET_NULL_PTR, "QAS Pow forward tensor is nullptr.");
  const auto *x = x_tensor->tensor;
  const auto *e = e_tensor->tensor;
  const auto *y = y_tensor->tensor;
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.at(0));
  const auto de_id = OutputGradForTensor(context.node, forward.inputs.at(1));
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto x_addr = context.addresses.ForwardAddr(forward.inputs.at(0));
  const auto e_addr = context.addresses.ForwardAddr(forward.inputs.at(1));
  const auto y_addr = context.addresses.ForwardAddr(forward.outputs.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  const auto de_addr = OptionalGradAddr(context.addresses, de_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !x_addr.empty() && !e_addr.empty() && !y_addr.empty() && dx_addr != "NULL" &&
                      (de_id == kInvalidGradTensorId || !de_addr.empty()),
                    RET_ERROR, "QAS Pow generated address is empty.");
  const size_t rank = std::max<size_t>(1, std::max(x->shape().size(), e->shape().size()));
  std::vector<int> xs = PaddedShape(x->shape(), rank);
  std::vector<int> es = PaddedShape(e->shape(), rank);
  std::vector<int> ys = PaddedShape(y->shape(), rank);
  const auto *parameter = reinterpret_cast<const PowParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "QAS Pow parameter is nullptr.");
  Collect(coder_context, {"nnacl_c/int8_grad/pow_grad_int8.h"}, {"pow_grad_int8.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("qas_pow_x_shape", xs.data(), static_cast<int>(xs.size()));
  code.CodeArray("qas_pow_exponent_shape", es.data(), static_cast<int>(es.size()));
  code.CodeArray("qas_pow_output_shape", ys.data(), static_cast<int>(ys.size()));
  // Tensor::quant_params() returns a vector by value. Keep owned copies while
  // serializing the call; references to .front() of the temporary vector
  // produce dangling quantization metadata in generated C.
  const auto x_quant_params = x->quant_params();
  const auto e_quant_params = e->quant_params();
  const auto y_quant_params = y->quant_params();
  MS_CHECK_TRUE_MSG(!x_quant_params.empty() && !e_quant_params.empty() && !y_quant_params.empty(), RET_ERROR,
                    "QAS Pow quantization parameters are empty.");
  const auto &xq = x_quant_params.front();
  const auto &eq = e_quant_params.front();
  const auto &yq = y_quant_params.front();
  code.CodeFunctionWithCheck("PowGradInt8Ex", dy_addr, x_addr, e_addr, y_addr, dx_addr, de_addr, "qas_pow_x_shape",
                             "qas_pow_exponent_shape", "qas_pow_output_shape", static_cast<int>(rank),
                             e_tensor->is_const ? 1 : 0, FloatLiteral(static_cast<float>(xq.scale)),
                             FloatLiteral(static_cast<float>(eq.scale)), FloatLiteral(static_cast<float>(yq.scale)),
                             xq.zeroPoint, eq.zeroPoint, yq.zeroPoint, FloatLiteral(parameter->scale_),
                             FloatLiteral(parameter->shift_));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
