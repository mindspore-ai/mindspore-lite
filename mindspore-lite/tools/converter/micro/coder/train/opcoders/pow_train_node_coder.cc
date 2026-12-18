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
#include "tools/converter/micro/coder/train/opcoders/pow_train_node_coder.h"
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

bool IsPowDimValid(int x, int exponent, int output) {
  return x > 0 && exponent > 0 && output == std::max(x, exponent) && (x == output || x == 1) &&
         (exponent == output || exponent == 1);
}
int CheckPowShapes(const Tensor *x, const Tensor *e, const Tensor *y, const std::string &name) {
  MS_CHECK_TRUE_MSG(x != nullptr && e != nullptr && y != nullptr, RET_NULL_PTR, "Pow tensor is nullptr: " << name);
  if (!(x->data_type() == kNumberTypeFloat32 && e->data_type() == kNumberTypeFloat32 &&
        y->data_type() == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << "Pow backward requires FP32: " << name;
    return RET_NOT_SUPPORT;
  }
  const auto &xs = x->shape();
  const auto &es = e->shape();
  const auto &ys = y->shape();
  const size_t rank = std::max<size_t>(1, std::max(xs.size(), es.size()));
  if (!(rank <= kMaxPowRank && (ys.size() == rank || (rank == 1 && ys.empty())))) {
    MS_LOG(ERROR) << "Pow backward requires a static broadcast output rank: " << name;
    return RET_NOT_SUPPORT;
  }
  const size_t x_offset = rank - xs.size();
  const size_t e_offset = rank - es.size();
  const size_t y_offset = rank - ys.size();
  for (size_t i = 0; i < rank; ++i) {
    const int x_dim = i < x_offset ? 1 : xs[i - x_offset];
    const int e_dim = i < e_offset ? 1 : es[i - e_offset];
    const int y_dim = i < y_offset ? 1 : ys[i - y_offset];
    if (!IsPowDimValid(x_dim, e_dim, y_dim)) {
      MS_LOG(ERROR) << "Pow broadcast shape is unsupported: " << name;
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

std::vector<int> PaddedShape(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank, 1);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    padded[offset + i] = static_cast<int>(shape[i]);
  }
  return padded;
}
}  // namespace
int PowTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() == kPowInputCount &&
        forward->outputs.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "Pow backward requires two inputs and one output: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(context.node.input_grad_ids.size() == kSingleOutputCount)) {
    MS_LOG(ERROR) << "Pow backward requires one dy: " << context.node.name;
    return RET_ERROR;
  }
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(0));
  const auto *e = ForwardTensorOf(context.graph, forward->inputs.at(1));
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.front());
  MS_CHECK_RET_CODE(CheckPowShapes(x == nullptr ? nullptr : x->tensor, e == nullptr ? nullptr : e->tensor,
                                   y == nullptr ? nullptr : y->tensor, context.node.name),
                    "check Pow tensors failed.");
  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.at(0));
  MS_CHECK_TRUE_MSG(dx_id != kInvalidGradTensorId, RET_ERROR, "Pow backward cannot resolve dx: " << context.node.name);
  const auto *dy = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *dx = context.memory_plan.GetGradObject(dx_id);
  MS_CHECK_TRUE_MSG(dy != nullptr && dx != nullptr && dy->bytes == y->tensor->Size() && dx->bytes == x->tensor->Size(),
                    RET_ERROR, "Pow gradient sizes do not match: " << context.node.name);
  const auto de_id = OutputGradForTensor(context.node, forward->inputs.at(1));
  if (de_id != kInvalidGradTensorId) {
    const auto *de = context.memory_plan.GetGradObject(de_id);
    MS_CHECK_TRUE_MSG(de != nullptr && de->bytes == e->tensor->Size(), RET_ERROR,
                      "Pow exponent gradient size mismatch: " << context.node.name);
  }
  return RET_OK;
}
int PowTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto *node = context.node.forward_node;
  MS_CHECK_TRUE_MSG(node != nullptr && node->op_coder != nullptr && node->inputs.size() == kPowInputCount &&
                      node->outputs.size() == kSingleOutputCount &&
                      context.node.input_grad_ids.size() == kSingleOutputCount,
                    RET_ERROR, "Invalid Pow backward node: " << context.node.name);
  const auto &forward = *node;
  const auto *base = ForwardTensorOf(context.graph, forward.inputs.at(0));
  const auto *exponent = ForwardTensorOf(context.graph, forward.inputs.at(1));
  const auto *output = ForwardTensorOf(context.graph, forward.outputs.front());
  MS_CHECK_TRUE_MSG(base != nullptr && base->tensor != nullptr && exponent != nullptr && exponent->tensor != nullptr &&
                      output != nullptr && output->tensor != nullptr,
                    RET_NULL_PTR, "Missing Pow forward tensor: " << context.node.name);
  const auto *x = base->tensor;
  const auto *e = exponent->tensor;
  const auto *y = output->tensor;
  const auto dx_id = OutputGradForTensor(context.node, forward.inputs.at(0));
  const auto de_id = OutputGradForTensor(context.node, forward.inputs.at(1));
  const auto dy_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto x_addr = context.addresses.ForwardAddr(forward.inputs.at(0));
  const auto e_addr = context.addresses.ForwardAddr(forward.inputs.at(1));
  const auto y_addr = context.addresses.ForwardAddr(forward.outputs.front());
  const auto dx_addr = OptionalGradAddr(context.addresses, dx_id);
  const auto de_addr = OptionalGradAddr(context.addresses, de_id);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !x_addr.empty() && !e_addr.empty() && !y_addr.empty() && dx_addr != "NULL" &&
                      !dx_addr.empty() && (de_id == kInvalidGradTensorId || !de_addr.empty()),
                    RET_ERROR, "Pow backward generated address is empty: " << context.node.name);
  const size_t rank = std::max<size_t>(1, std::max(x->shape().size(), e->shape().size()));
  std::vector<int> xs = PaddedShape(x->shape(), rank);
  std::vector<int> es = PaddedShape(e->shape(), rank);
  std::vector<int> ys = PaddedShape(y->shape(), rank);
  const auto *parameter = reinterpret_cast<const PowParameter *>(forward.op_coder->get_parameter());
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "Pow parameter is nullptr: " << context.node.name);
  Collect(coder_context, {"nnacl_c/fp32_grad/pow_grad_fp32.h"}, {"pow_grad_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeArray("pow_grad_x_shape", xs.data(), static_cast<int>(xs.size()));
  code.CodeArray("pow_grad_exponent_shape", es.data(), static_cast<int>(es.size()));
  code.CodeArray("pow_grad_output_shape", ys.data(), static_cast<int>(ys.size()));
  code.CodeFunctionWithCheck("PowGradFp32Ex", dy_addr, x_addr, e_addr, y_addr, dx_addr, de_addr, "pow_grad_x_shape",
                             "pow_grad_exponent_shape", "pow_grad_output_shape", static_cast<int>(rank),
                             exponent->is_const ? 1 : 0, FloatLiteral(parameter->scale_),
                             FloatLiteral(parameter->shift_));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
