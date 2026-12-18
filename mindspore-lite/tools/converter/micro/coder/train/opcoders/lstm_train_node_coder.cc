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

#include "tools/converter/micro/coder/train/opcoders/lstm_train_node_coder.h"

#include <cfloat>
#include <cstddef>
#include <string>

#include "include/errorcode.h"
#include "nnacl_c/fp32_grad/lstm_grad_micro_fp32.h"
#include "nnacl_c/lstm_parameter.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kLstmInputCount = 6;
constexpr size_t kLstmOutputCount = 3;
constexpr size_t kXInputIndex = 0;
constexpr size_t kWeightIIndex = 1;
constexpr size_t kWeightHIndex = 2;
constexpr size_t kLstmBiasIndex = 3;
constexpr size_t kInitHIndex = 4;
constexpr size_t kInitCIndex = 5;
constexpr size_t kTensorRank3 = 3;
constexpr size_t kSequenceDim = 0;
constexpr size_t kBatchDim = 1;
constexpr size_t kInputSizeDim = 2;
constexpr size_t kDirectionDim = 0;
constexpr size_t kGateRowsDim = 1;
constexpr size_t kGateColsDim = 2;
constexpr int kNumGates = 4;
constexpr int kNumBiasPerGate = 2;

int CheckGradTensor(const TrainingGraph &graph, GradTensorId grad_id, const ForwardTensor *forward,
                    const std::string &owner, const std::string &grad_name) {
  if (!(grad_id < graph.grad_tensors.size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " id is out of range.";
    return RET_ERROR;
  }
  const auto &grad = graph.grad_tensors.at(grad_id);
  if (!(forward != nullptr && forward->tensor != nullptr)) {
    MS_LOG(ERROR) << owner << " " << grad_name << " forward tensor is nullptr.";
    return RET_NULL_PTR;
  }
  if (!(grad.data_type == kNumberTypeFloat32)) {
    MS_LOG(ERROR) << owner << " only supports FP32 " << grad_name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.shape == forward->tensor->shape())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " shape does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  if (!(grad.forward_tensor != nullptr && grad.forward_tensor->Size() == forward->tensor->Size())) {
    MS_LOG(ERROR) << owner << " " << grad_name << " byte size does not match " << forward->name << ".";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

// Maps the backward node's resolved output gradients onto the forward output
// slots: index 0 is y (required), 1 is h_T and 2 is c_T (optional seeds).
GradTensorId OutputGradForForwardOutput(const TrainNode &node, const ForwardNode &forward, size_t output_index) {
  if (output_index >= forward.outputs.size()) {
    return kInvalidGradTensorId;
  }
  const auto tensor_id = forward.outputs.at(output_index);
  for (size_t i = 0; i < node.input_tensor_ids.size() && i < node.input_grad_ids.size(); ++i) {
    if (node.input_tensor_ids.at(i) == tensor_id) {
      return node.input_grad_ids.at(i);
    }
  }
  return kInvalidGradTensorId;
}

struct LstmBackwardShapes {
  int seq_len = 0;
  int batch = 0;
  int input_size = 0;
  int hidden_size = 0;
};
}  // namespace

int LSTMTrainNodeCoder::QueryScratchBytes(const TrainNodeScratchQueryContext &context, size_t *bytes) const {
  MS_CHECK_TRUE_MSG(bytes != nullptr, RET_NULL_PTR, "FP32 LSTM scratch byte output is nullptr.");
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->inputs.size() == kLstmInputCount)) {
    MS_LOG(ERROR) << "FP32 LSTM scratch query requires six inputs: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(forward->op_coder != nullptr)) {
    MS_LOG(ERROR) << "FP32 LSTM scratch query forward coder is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kXInputIndex));
  const auto *w_i = ForwardTensorOf(context.graph, forward->inputs.at(kWeightIIndex));
  MS_CHECK_TRUE_MSG(x != nullptr && w_i != nullptr && x->tensor != nullptr && w_i->tensor != nullptr, RET_NULL_PTR,
                    "FP32 LSTM scratch query tensors are nullptr.");
  if (!(x->tensor->shape().size() == kTensorRank3 && w_i->tensor->shape().size() == kTensorRank3)) {
    MS_LOG(ERROR) << "FP32 LSTM scratch query requires rank-3 tensors: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const int seq_len = x->tensor->shape().at(kSequenceDim);
  const int batch = x->tensor->shape().at(kBatchDim);
  const int input_size = x->tensor->shape().at(kInputSizeDim);
  const int hidden_size = w_i->tensor->shape().at(kGateRowsDim) / kNumGates;
  const int workspace_floats = LstmBackwardWorkspaceFloats(seq_len, batch, input_size, hidden_size);
  if (!(workspace_floats > 0)) {
    MS_LOG(ERROR) << "FP32 LSTM scratch size is invalid: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  *bytes = static_cast<size_t>(workspace_floats) * sizeof(float);
  return RET_OK;
}

static int CheckLstmWeights(const TrainNodeCodegenContext &context, const LstmParameter *parameter,
                            LstmBackwardShapes &shapes) {
  const auto *forward = context.node.forward_node;
  const auto *w_i = ForwardTensorOf(context.graph, forward->inputs.at(kWeightIIndex));
  const auto *w_h = ForwardTensorOf(context.graph, forward->inputs.at(kWeightHIndex));
  const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kLstmBiasIndex));
  MS_CHECK_TRUE_MSG(w_i != nullptr && w_i->tensor != nullptr, RET_NULL_PTR, "Missing LSTM w_i.");
  MS_CHECK_TRUE_MSG(w_h != nullptr && w_h->tensor != nullptr, RET_NULL_PTR, "Missing LSTM w_h.");
  MS_CHECK_TRUE_MSG(bias != nullptr && bias->tensor != nullptr, RET_NULL_PTR, "Missing LSTM bias.");
  const auto &w_i_shape = w_i->tensor->shape();
  const auto &w_h_shape = w_h->tensor->shape();
  if (!(w_i_shape.size() == kTensorRank3 && w_i_shape[kDirectionDim] == 1 && w_i_shape[kGateRowsDim] > 0 &&
        w_i_shape[kGateRowsDim] % kNumGates == 0 && w_i_shape[kGateColsDim] == shapes.input_size)) {
    MS_LOG(ERROR) << "FP32 LSTM backward requires w_i shaped [1, 4*hidden, input_size]: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  shapes.hidden_size = w_i_shape[kGateRowsDim] / kNumGates;
  if (!(w_h_shape.size() == kTensorRank3 && w_h_shape[kDirectionDim] == 1 &&
        w_h_shape[kGateRowsDim] == kNumGates * shapes.hidden_size && w_h_shape[kGateColsDim] == shapes.hidden_size)) {
    MS_LOG(ERROR) << "FP32 LSTM backward requires w_h shaped [1, 4*hidden, hidden]: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter->hidden_size_ == shapes.hidden_size)) {
    MS_LOG(ERROR) << "FP32 LSTM backward weight shape does not match LstmParameter: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (parameter->has_bias_) {
    if (!(bias->tensor->shape().size() == kTensorRank3 - 1 &&
          bias->tensor->ElementsNum() == kNumGates * kNumBiasPerGate * shapes.hidden_size)) {
      MS_LOG(ERROR) << "FP32 LSTM backward requires a bias of 8*hidden elements: " << context.node.name;
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

static int CheckLstmShapes(const TrainNodeCodegenContext &context, const LstmParameter *parameter) {
  const auto *forward = context.node.forward_node;
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kXInputIndex));
  const auto *init_h = ForwardTensorOf(context.graph, forward->inputs.at(kInitHIndex));
  const auto *init_c = ForwardTensorOf(context.graph, forward->inputs.at(kInitCIndex));
  MS_CHECK_TRUE_MSG(x != nullptr && x->tensor != nullptr, RET_NULL_PTR, "Missing LSTM x.");
  MS_CHECK_TRUE_MSG(init_h != nullptr && init_h->tensor != nullptr, RET_NULL_PTR, "Missing LSTM init_h.");
  MS_CHECK_TRUE_MSG(init_c != nullptr && init_c->tensor != nullptr, RET_NULL_PTR, "Missing LSTM init_c.");
  LstmBackwardShapes shapes;
  const auto &x_shape = x->tensor->shape();
  if (!(x_shape.size() == kTensorRank3 && x_shape[kSequenceDim] > 0 && x_shape[kBatchDim] > 0 &&
        x_shape[kInputSizeDim] > 0)) {
    MS_LOG(ERROR) << "FP32 LSTM backward requires a static non-empty rank-3 input: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  shapes.seq_len = x_shape[kSequenceDim];
  shapes.batch = x_shape[kBatchDim];
  shapes.input_size = x_shape[kInputSizeDim];
  if (!(parameter->seq_len_ == shapes.seq_len && parameter->batch_ == shapes.batch &&
        parameter->input_size_ == shapes.input_size)) {
    MS_LOG(ERROR) << "FP32 LSTM backward input shape does not match LstmParameter: " << context.node.name;
    return RET_NOT_SUPPORT;
  }

  MS_CHECK_RET_CODE(CheckLstmWeights(context, parameter, shapes), "Invalid LSTM weights");
  const int ws_floats =
    LstmBackwardWorkspaceFloats(shapes.seq_len, shapes.batch, shapes.input_size, shapes.hidden_size);
  if (!(ws_floats > 0)) {
    MS_LOG(ERROR) << "FP32 LSTM backward workspace size is invalid: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }
  const int state_elems = shapes.batch * shapes.hidden_size;
  if (!(init_h->tensor->ElementsNum() == state_elems && init_c->tensor->ElementsNum() == state_elems)) {
    MS_LOG(ERROR) << "FP32 LSTM backward initial states must hold batch*hidden elements: " << context.node.name;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

static int CheckLstmGradients(const TrainNodeCodegenContext &context, const LstmParameter *parameter) {
  const auto *forward = context.node.forward_node;
  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kXInputIndex));
  const auto *w_i = ForwardTensorOf(context.graph, forward->inputs.at(kWeightIIndex));
  const auto *w_h = ForwardTensorOf(context.graph, forward->inputs.at(kWeightHIndex));
  const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kLstmBiasIndex));
  // Output gradient seeds: dY (output 0), dH (output 1) and dC (output 2) are
  // each optional — only the outputs on the active loss path carry one. At
  // least one seed must exist, otherwise the node would not be backward-active.
  const auto *y = ForwardTensorOf(context.graph, forward->outputs.at(0));
  const auto *h_out = ForwardTensorOf(context.graph, forward->outputs.at(1));
  const auto *c_out = ForwardTensorOf(context.graph, forward->outputs.at(2));
  const auto dy_id = OutputGradForForwardOutput(context.node, *forward, 0);
  const auto dh_id = OutputGradForForwardOutput(context.node, *forward, 1);
  const auto dc_id = OutputGradForForwardOutput(context.node, *forward, 2);
  if (!(dy_id != kInvalidGradTensorId || dh_id != kInvalidGradTensorId || dc_id != kInvalidGradTensorId)) {
    MS_LOG(ERROR) << "FP32 LSTM backward requires at least one output gradient (y, h_T or c_T): " << context.node.name;
    return RET_ERROR;
  }
  if (dy_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dy_id, y, context.node.name, "dY"), "check LSTM dY failed.");
  }
  if (dh_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dh_id, h_out, context.node.name, "dH"), "check LSTM dH failed.");
  }
  if (dc_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dc_id, c_out, context.node.name, "dC"), "check LSTM dC failed.");
  }

  const auto dx_id = OutputGradForTensor(context.node, forward->inputs.at(kXInputIndex));
  if (dx_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dx_id, x, context.node.name, "dX"), "check LSTM dX failed.");
  }
  const auto dw_i_id = OutputGradForTensor(context.node, forward->inputs.at(kWeightIIndex));
  const auto dw_h_id = OutputGradForTensor(context.node, forward->inputs.at(kWeightHIndex));
  if (dw_i_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dw_i_id, w_i, context.node.name, "dW_i"),
                      "check LSTM dW_i failed.");
  }
  if (dw_h_id != kInvalidGradTensorId) {
    MS_CHECK_RET_CODE(CheckGradTensor(context.graph, dw_h_id, w_h, context.node.name, "dW_h"),
                      "check LSTM dW_h failed.");
  }
  if (parameter->has_bias_) {
    const auto db_id = OutputGradForTensor(context.node, forward->inputs.at(kLstmBiasIndex));
    if (db_id != kInvalidGradTensorId) {
      MS_CHECK_RET_CODE(CheckGradTensor(context.graph, db_id, bias, context.node.name, "dB"), "check LSTM dB failed.");
    }
  }
  return RET_OK;
}

int LSTMTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  const auto *forward = context.node.forward_node;
  if (!(forward != nullptr && forward->op_coder != nullptr)) {
    MS_LOG(ERROR) << "FP32 LSTM backward forward node or operator coder is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (!(forward->inputs.size() == kLstmInputCount && forward->outputs.size() == kLstmOutputCount)) {
    MS_LOG(ERROR) << "FP32 LSTM backward requires six inputs (x, w_i, w_h, bias, init_h, init_c) and three "
                     "outputs (y, h_T, c_T): "
                  << context.node.name << ", inputs=" << forward->inputs.size()
                  << ", outputs=" << forward->outputs.size();
    return RET_NOT_SUPPORT;
  }
  const auto *parameter = reinterpret_cast<const LstmParameter *>(forward->op_coder->get_parameter());
  if (!(parameter != nullptr)) {
    MS_LOG(ERROR) << "LSTM parameter is nullptr: " << context.node.name;
    return RET_NULL_PTR;
  }
  if (parameter->bidirectional_) {
    MS_LOG(ERROR) << "FP32 LSTM backward only supports unidirectional: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (!(parameter->zoneout_cell_ >= -FLT_EPSILON && parameter->zoneout_cell_ <= FLT_EPSILON) ||
      !(parameter->zoneout_hidden_ >= -FLT_EPSILON && parameter->zoneout_hidden_ <= FLT_EPSILON)) {
    MS_LOG(ERROR) << "FP32 LSTM backward does not support zoneout: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }
  if (parameter->project_size_ != 0) {
    MS_LOG(ERROR) << "FP32 LSTM backward does not support projection: node=" << context.node.name;
    return RET_NOT_SUPPORT;
  }

  const auto *x = ForwardTensorOf(context.graph, forward->inputs.at(kXInputIndex));
  const auto *w_i = ForwardTensorOf(context.graph, forward->inputs.at(kWeightIIndex));
  const auto *w_h = ForwardTensorOf(context.graph, forward->inputs.at(kWeightHIndex));
  const auto *bias = ForwardTensorOf(context.graph, forward->inputs.at(kLstmBiasIndex));
  const auto *init_h = ForwardTensorOf(context.graph, forward->inputs.at(kInitHIndex));
  const auto *init_c = ForwardTensorOf(context.graph, forward->inputs.at(kInitCIndex));
  MS_CHECK_RET_CODE(CheckFp32Tensor(x, context.node.name), "check LSTM input failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(w_i, context.node.name), "check LSTM input weight failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(w_h, context.node.name), "check LSTM state weight failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(init_h, context.node.name), "check LSTM initial hidden state failed.");
  MS_CHECK_RET_CODE(CheckFp32Tensor(init_c, context.node.name), "check LSTM initial cell state failed.");
  if (parameter->has_bias_) {
    MS_CHECK_RET_CODE(CheckFp32Tensor(bias, context.node.name), "check LSTM bias failed.");
  }

  MS_CHECK_RET_CODE(CheckLstmShapes(context, parameter), "Invalid LSTM shapes");
  return CheckLstmGradients(context, parameter);
}

int LSTMTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto &forward = *context.node.forward_node;
  const auto *x = context.graph.forward_tensors.at(forward.inputs.at(kXInputIndex)).tensor;
  const auto *w_i = context.graph.forward_tensors.at(forward.inputs.at(kWeightIIndex)).tensor;
  const auto *w_h = context.graph.forward_tensors.at(forward.inputs.at(kWeightHIndex)).tensor;
  const auto *bias = context.graph.forward_tensors.at(forward.inputs.at(kLstmBiasIndex)).tensor;

  const int seq_len = x->shape()[kSequenceDim];
  const int batch = x->shape()[kBatchDim];
  const int input_size = x->shape()[kInputSizeDim];
  const int hidden_size = w_i->shape()[kGateRowsDim] / kNumGates;
  const int ws_floats = LstmBackwardWorkspaceFloats(seq_len, batch, input_size, hidden_size);
  const auto scratch_addr = context.addresses.ScratchAddr(context.node.id);
  if (!(!scratch_addr.empty())) {
    MS_LOG(ERROR) << "FP32 LSTM backward scratch address is empty: " << context.node.name;
    return RET_ERROR;
  }

  Collect(
    coder_context,
    {"nnacl_c/fp32_grad/lstm_grad_micro_fp32.h", "nnacl_c/fp32_grad/lstm_grad_fp32.h", "nnacl_c/lstm_parameter.h"},
    {"lstm_grad_micro_fp32.c", "lstm_grad_fp32.c", "gemm.c", "activation_fp32.c", "add_fp32.c", "mul_fp32.c",
     "sub_fp32.c", "arithmetic_fp32.c", "pack_fp32.c"});

  LstmGradParameter grad_param = {};
  grad_param.input_size_ = input_size;
  grad_param.hidden_size_ = hidden_size;
  grad_param.seq_len_ = seq_len;
  grad_param.batch_ = batch;
  grad_param.output_step_ = batch * hidden_size;
  grad_param.bidirectional_ = false;
  grad_param.zoneout_cell_ = 0.0f;
  grad_param.zoneout_hidden_ = 0.0f;
  grad_param.input_row_align_ = 1;
  grad_param.input_col_align_ = 1;
  grad_param.state_row_align_ = 1;
  grad_param.state_col_align_ = 1;
  const auto db_id = OutputGradForTensor(context.node, forward.inputs.at(kLstmBiasIndex));
  grad_param.has_bias_ = (db_id != kInvalidGradTensorId) ? 1 : 0;

  const auto x_addr = context.addresses.ForwardAddr(forward.inputs.at(kXInputIndex));
  const auto w_i_addr = context.addresses.ForwardAddr(forward.inputs.at(kWeightIIndex));
  const auto w_h_addr = context.addresses.ForwardAddr(forward.inputs.at(kWeightHIndex));
  const auto bias_addr = context.addresses.ForwardAddr(forward.inputs.at(kLstmBiasIndex));
  const auto init_h_addr = context.addresses.ForwardAddr(forward.inputs.at(kInitHIndex));
  const auto init_c_addr = context.addresses.ForwardAddr(forward.inputs.at(kInitCIndex));
  const auto dy_addr = OptionalGradAddr(context.addresses, OutputGradForForwardOutput(context.node, forward, 0));
  const auto dh_addr = OptionalGradAddr(context.addresses, OutputGradForForwardOutput(context.node, forward, 1));
  const auto dc_addr = OptionalGradAddr(context.addresses, OutputGradForForwardOutput(context.node, forward, 2));
  const auto dx_addr =
    OptionalGradAddr(context.addresses, OutputGradForTensor(context.node, forward.inputs.at(kXInputIndex)));
  const auto db_addr = OptionalGradAddr(context.addresses, db_id);
  for (const auto *addr : {&x_addr, &w_i_addr, &w_h_addr, &bias_addr, &init_h_addr, &init_c_addr, &dy_addr, &dh_addr,
                           &dc_addr, &dx_addr, &db_addr}) {
    if (addr->empty()) {
      MS_LOG(ERROR) << "LSTM has an empty generated address: " << context.node.name;
      return RET_ERROR;
    }
  }
  const auto dw_i_id = OutputGradForTensor(context.node, forward.inputs.at(kWeightIIndex));
  const auto dw_h_id = OutputGradForTensor(context.node, forward.inputs.at(kWeightHIndex));
  const auto dw_i_addr = OptionalGradAddr(context.addresses, dw_i_id);
  const auto dw_h_addr = OptionalGradAddr(context.addresses, dw_h_id);
  if (!(!dw_i_addr.empty() && !dw_h_addr.empty())) {
    MS_LOG(ERROR) << "FP32 LSTM backward has an empty dW address: " << context.node.name;
    return RET_ERROR;
  }

  nnacl::NNaclFp32Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeStruct("lstm_grad_parameter", grad_param);
  // Parameter gradients accumulate across timesteps, so every present output
  // starts from zero; frozen parameters have no gradient output and map to NULL.
  if (dw_i_id != kInvalidGradTensorId) {
    code.CodeFunction("memset", dw_i_addr, "0", w_i->Size());
  }
  if (dw_h_id != kInvalidGradTensorId) {
    code.CodeFunction("memset", dw_h_addr, "0", w_h->Size());
  }
  if (db_id != kInvalidGradTensorId) {
    code.CodeFunction("memset", db_addr, "0", bias->Size());
  }
  code.CodeFunctionWithCheck("LstmBackwardFp32", x_addr, w_i_addr, w_h_addr, bias_addr, init_h_addr, init_c_addr,
                             dy_addr, dh_addr, dc_addr, dx_addr, dw_i_addr, dw_h_addr, db_addr, scratch_addr,
                             std::to_string(static_cast<size_t>(ws_floats)), "&lstm_grad_parameter");
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
