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

#include "coder/opcoders/nnacl/int8/lstm_int8_coder.h"
#include <algorithm>
#include <climits>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "coder/utils/common.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"

using mindspore::schema::PrimitiveType_LSTM;

namespace mindspore::lite::micro::nnacl {

constexpr int64_t kNum0 = 0;
constexpr int64_t kNum1 = 1;
constexpr int64_t kNum2 = 2;
constexpr int64_t kNum3 = 3;
constexpr int64_t kNum4 = 4;
constexpr int64_t kNum5 = 5;

int LstmInt8Coder::Prepare(CoderContext *const context) {
  lstm_param_ = reinterpret_cast<LstmParameter *>(parameter_);
  MS_CHECK_PTR(lstm_param_);
  MS_CHECK_TRUE_MSG(input_tensors_.size() >= C6NUM && output_tensors_.size() >= C2NUM, RET_ERROR,
                    "Missing INT8 LSTM inputs or outputs.");
  MS_CHECK_PTR(input_tensor_);
  MS_CHECK_PTR(input_tensors_.at(kNum1));
  MS_CHECK_PTR(input_tensors_.at(kNum2));
  const auto &shape = input_tensor_->shape();
  const auto &weights = input_tensors_.at(kNum1)->shape();
  const auto &recurrent = input_tensors_.at(kNum2)->shape();
  MS_CHECK_TRUE_MSG(shape.size() == C3NUM && shape[0] > 0 && shape[0] <= INT_MAX - row_tile_ && shape[1] == 1 &&
                      shape[kNum2] > 0 && !lstm_param_->bidirectional_,
                    RET_ERROR, "Expected a single-batch INT8 LSTM.");
  MS_CHECK_TRUE_MSG(weights.size() == C3NUM && weights[1] > 0 && weights[1] % C4NUM == 0 &&
                      weights[kNum2] == shape[kNum2] && recurrent.size() == C3NUM && recurrent[1] == weights[1] &&
                      recurrent[kNum2] == weights[1] / C4NUM,
                    RET_ERROR, "Invalid INT8 LSTM gate dimensions.");
  const int hidden = weights[1] / C4NUM;
  const int64_t gate_size = weights[1];
  const int64_t steps = shape[0];
  // The matmul kernel indexes both weight matrices with int. The bias stores two consecutive gate vectors.
  MS_CHECK_FALSE_MSG(gate_size * shape[kNum2] > INT_MAX || gate_size * hidden > INT_MAX ||
                       gate_size * C2NUM > INT_MAX || steps * shape[kNum2] > INT_MAX || steps * hidden > INT_MAX,
                     RET_ERROR, "INT8 LSTM tensor size overflow.");
  MS_CHECK_RET_CODE(InitParam(), "init params of lstm coder failed");

  // Allocate all buffers in Prepare so the planner gives them distinct addresses for each time step.
  const size_t gate_elements = static_cast<size_t>(gate_size);
  for (size_t i = 0; i < C2NUM; ++i) {
    buffer_[i] =
      static_cast<float *>(allocator_->Malloc(kNumberTypeInt32, gate_elements * sizeof(int32_t), kWorkspace));
    MS_CHECK_PTR(buffer_[i]);
  }
  for (size_t i = C2NUM; i < C4NUM; ++i) {
    buffer_[i] =
      static_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, gate_elements * sizeof(float), kWorkspace));
    MS_CHECK_PTR(buffer_[i]);
  }
  buffer_[kNum4] = static_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, hidden * sizeof(float), kWorkspace));
  MS_CHECK_PTR(buffer_[kNum4]);
  cell_state_ = static_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, hidden * sizeof(float), kWorkspace));
  MS_CHECK_PTR(cell_state_);
  return RET_OK;
}

int LstmInt8Coder::DoCode(CoderContext *context) {
  Collect(context,
          {
            "nnacl_c/lstm_parameter.h",
            "nnacl_c/int8/lstm_int8_low_memory.h",
            "nnacl_c/int8/matmul_int8.h",
            "nnacl_c/int8/quant_dtype_cast_int8.h",
          },
          {
            "activation_fp32.c",
            "arithmetic_fp32.c",
            "lstm_int8_low_memory.c",
            "matmul_int8.c",
            "quant_dtype_cast_int8.c",
          });

  int hidden = lstm_param_->hidden_size_;
  int gate_size = 4 * hidden;

  Tensor *input_tensor = input_tensors_.at(kNum0);
  Tensor *weight_i_tensor = input_tensors_.at(kNum1);
  Tensor *weight_h_tensor = input_tensors_.at(kNum2);
  Tensor *bias_tensor = input_tensors_.at(kNum3);
  Tensor *hidden_init_tensor = input_tensors_.at(kNum4);
  Tensor *cell_init_tensor = input_tensors_.at(kNum5);
  Tensor *output_tensor = output_tensors_.at(kNum0);
  Tensor *output_hidden_state_t = output_tensors_.at(kNum1);

  auto get_qp = [](const Tensor *t, float *scale, int *zp) {
    auto qp = t->quant_params();
    *scale = qp.empty() ? 1.0f : static_cast<float>(qp.front().scale);
    *zp = qp.empty() ? 0 : qp.front().zeroPoint;
  };

  float in_scale;
  float w_i_scale;
  float w_h_scale;
  int in_zp;
  int w_i_zp;
  int w_h_zp;
  get_qp(input_tensor, &in_scale, &in_zp);
  get_qp(weight_i_tensor, &w_i_scale, &w_i_zp);
  get_qp(weight_h_tensor, &w_h_scale, &w_h_zp);

  // INT32-accumulator path: each gate matmul emits its int32 accumulator and the caller dequantizes
  // with the exact accumulator scale (act_scale * weight_scale). No requantize-to-int8, no saturation,
  // and no need to know the gate output range at conversion time.
  float input_acc_scale = in_scale * w_i_scale;

  // hidden_state persists across timesteps in the LSTM output Y quant domain.
  float hidden_out_scale;
  int32_t hidden_out_zp;
  get_qp(output_tensor, &hidden_out_scale, &hidden_out_zp);
  float hidden_acc_scale = hidden_out_scale * w_h_scale;
  float out_scale_f = hidden_out_scale;
  int32_t out_zp = hidden_out_zp;

  NNaclInt8Serializer code;
  LstmInferParameter infer_param = {0};
  infer_param.hidden_size_ = lstm_param_->hidden_size_;
  infer_param.seq_len_ = lstm_param_->seq_len_;
  infer_param.input_size_ = lstm_param_->input_size_;
  infer_param.input_act_zp = in_zp;
  infer_param.input_filter_zp = w_i_zp;
  infer_param.input_acc_scale = input_acc_scale;
  infer_param.hidden_act_zp = hidden_out_zp;
  infer_param.hidden_filter_zp = w_h_zp;
  infer_param.hidden_acc_scale = hidden_acc_scale;
  infer_param.hidden_out_scale = hidden_out_scale;
  infer_param.hidden_out_zp = hidden_out_zp;
  infer_param.out_scale = out_scale_f;
  infer_param.out_zp = out_zp;
  code.CodeStruct("lstm_infer_param", infer_param);

  // Buffers array
  std::vector<std::string> buffers_addr;
  for (const auto &buf : buffer_) {
    if (buf != nullptr) {
      buffers_addr.push_back(allocator_->GetRuntimeAddr(buf));
    }
  }
  code.CodeArray("buffer", buffers_addr.data(), buffers_addr.size(), false);

  // hidden_state init: initial_h is int8 in its OWN quant domain (often a tiny zero-scale, e.g.
  // 3.9e-13 with zp -128 for a zero tensor). The LSTM reads hidden_state in the hidden_out domain,
  // so a raw memcpy would misinterpret the bytes — e.g. initial_h=0 stored as -128 would read as
  // (-128-zp)*hidden_out_scale ≈ -0.83, corrupting t=0. Re-quantize across domains:
  // dequant initial_h → fp32 → quant to hidden_out domain.
  float h_init_scale;
  int h_init_zp;
  get_qp(hidden_init_tensor, &h_init_scale, &h_init_zp);
  std::string hidden_state_addr = allocator_->GetRuntimeAddr(output_hidden_state_t, true);

  auto *packed_h_init = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, hidden, kOfflinePackWeight));
  MS_CHECK_TRUE_MSG(packed_h_init != nullptr, RET_ERROR, "Malloc packed_h_init failed.");
  const auto *h_init_addr = static_cast<const int8_t *>(hidden_init_tensor->MutableData());
  MS_CHECK_TRUE_MSG(h_init_addr != nullptr, RET_ERROR, "hidden_init_tensor data is nullptr.");
  for (int i = 0; i < hidden; i++) {
    float tmp = (static_cast<float>(h_init_addr[i]) - h_init_zp) * h_init_scale;
    int32_t tmp_fp32 = (tmp / hidden_out_scale) + hidden_out_zp;
    tmp_fp32 = (tmp_fp32 < INT8_MAX) ? tmp_fp32 : INT8_MAX;
    tmp_fp32 = (tmp_fp32 > INT8_MIN) ? tmp_fp32 : INT8_MIN;
    packed_h_init[i] = static_cast<int8_t>(tmp_fp32);
  }
  code.CodeFunction("memcpy", hidden_state_addr, packed_h_init, hidden);

  float cell_init_scale;
  int cell_init_zp;
  get_qp(cell_init_tensor, &cell_init_scale, &cell_init_zp);
  // cell_state: fp32 buffer allocated in Prepare (cell_state_); dequantize int8 init into it.
  auto *packed_c_init =
    static_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, hidden * sizeof(float), kOfflinePackWeight));
  MS_CHECK_TRUE_MSG(packed_c_init != nullptr, RET_ERROR, "Malloc packed_c_init failed.");
  std::string cell_fp32 = allocator_->GetRuntimeAddr(cell_state_);
  const auto *c_init_addr = static_cast<const int8_t *>(cell_init_tensor->MutableData());
  MS_CHECK_PTR(c_init_addr);
  for (int i = 0; i < hidden; i++) {
    float tmp = (static_cast<float>(c_init_addr[i]) - cell_init_zp) * cell_init_scale;
    packed_c_init[i] = tmp;
  }
  code.CodeFunction("memcpy", cell_fp32, packed_c_init, hidden * sizeof(float));

  // bias: the quantizer stores the LSTM ONNX bias B[64] as INT8 ([Wb(32) | Rb(32)]). Fold the dequant
  // at CODEGEN time into baked-in fp32 constant arrays — no runtime DoDequantizeInt8ToFp32 needed.
  float bias_scale_f;
  int bias_zp;
  get_qp(bias_tensor, &bias_scale_f, &bias_zp);
  const auto *bias_data = static_cast<const int8_t *>(bias_tensor->data());
  MS_CHECK_PTR(bias_data);
  // Format a float as a valid C literal (always has a decimal point so 0.0 -> "0.0" not "0",
  // which would make "0f" an invalid integer-with-f-suffix).
  auto fmt_f = [](double v) {
    std::ostringstream ss;
    ss << std::setprecision(9) << v;
    std::string s = ss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('i') == std::string::npos &&
        s.find('I') == std::string::npos) {
      s += ".0";
    }
    return s + "f";
  };
  auto emit_fp32_bias = [&](const std::string &name, int offset) {
    code << "    static float " << name << "[" << gate_size << "] = {";
    for (int i = 0; i < gate_size; i++) {
      if (i > 0) code << ", ";
      code << fmt_f((static_cast<float>(bias_data[offset + i]) - static_cast<float>(bias_zp)) * bias_scale_f);
    }
    code << "};\n";
  };
  emit_fp32_bias("lstm_input_bias_fp32", 0);
  emit_fp32_bias("lstm_state_bias_fp32", gate_size);
  std::string input_bias_fp32 = "lstm_input_bias_fp32";
  std::string state_bias_fp32 = "lstm_state_bias_fp32";

  std::string w_i_str = allocator_->GetRuntimeAddr(weight_i_tensor, weight_i_tensor->IsConst());
  std::string w_h_str = allocator_->GetRuntimeAddr(weight_h_tensor, weight_h_tensor->IsConst());

  code.CodeFunction("LstmLowMemorySingleBatchInt8", input_tensor, output_tensor, "buffer", w_i_str, w_h_str,
                    input_bias_fp32, state_bias_fp32, hidden_state_addr, cell_fp32, "&lstm_infer_param");

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kRiscV, kNumberTypeInt8, PrimitiveType_LSTM, CPUOpCoderCreator<LstmInt8Coder>)

}  // namespace mindspore::lite::micro::nnacl
