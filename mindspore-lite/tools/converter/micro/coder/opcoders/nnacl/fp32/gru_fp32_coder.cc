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

#include "coder/opcoders/nnacl/fp32/gru_fp32_coder.h"

#include <cfloat>
#include <initializer_list>
#include <string>

#include "coder/opcoders/nnacl/fp32/micro_validation.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/log.h"
#include "coder/opcoders/file_collector.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_GRU;

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr int kGateNum = 3;
constexpr int kWeightGIndex = 1;
constexpr int kWeightRIndex = 2;
constexpr int kGruBiasIndex = 3;
constexpr int kSeqLenIndex = 4;
constexpr int kHiddenStateIndex = 5;
bool CalcGruFloatBufferBytes(std::initializer_list<int> dims, size_t *bytes) {
  return CalcMicroFloatBufferBytes(dims, bytes);
}
}  // namespace

bool IsGruInitialHTensor(const Tensor *tensor, int num_directions, int batch, int hidden_size) {
  if (tensor == nullptr) {
    return false;
  }
  auto shape = tensor->shape();
  return shape.size() == kThree && shape[0] == num_directions && shape[1] == batch && shape[C2NUM] == hidden_size;
}

int GruFP32Coder::InitParam() {
  std::vector<int> in_shape = input_tensor_->shape();
  gru_param_->seq_len_ = in_shape.at(0);
  gru_param_->batch_ = in_shape.at(1);
  gru_param_->input_size_ = in_shape.at(kTwo);

  auto weight_g = input_tensors_.at(kWeightGIndex);
  MS_ASSERT(weight_g != nullptr);
  std::vector<int> w_shape = weight_g->shape();
  gru_param_->hidden_size_ = w_shape.at(1) / kGateNum;

  gru_param_->input_row_align_ = UP_ROUND(gru_param_->seq_len_ * gru_param_->batch_, row_tile_);
  gru_param_->input_col_align_ = UP_ROUND(gru_param_->hidden_size_, col_tile_);

  is_vec_ = gru_param_->batch_ == 1;
  gru_param_->state_row_align_ = is_vec_ ? 1 : UP_ROUND(gru_param_->batch_, row_tile_);
  gru_param_->state_col_align_ = is_vec_ ? gru_param_->hidden_size_ : UP_ROUND(gru_param_->hidden_size_, col_tile_);

  if (gru_param_->bidirectional_) {
    gru_param_->output_step_ = C2NUM * gru_param_->batch_ * gru_param_->hidden_size_;
    weight_batch_ = C2NUM * kGateNum;
  } else {
    gru_param_->output_step_ = gru_param_->batch_ * gru_param_->hidden_size_;
    weight_batch_ = kGateNum;
  }
  return RET_OK;
}

int GruFP32Coder::MallocRunBuffer(CoderContext *const context) {
  // LowMemory: only need gate buffer and tmp buffer
  buffer_[0] = nullptr;
  size_t bytes = 0;
  if (!CalcGruFloatBufferBytes({gru_param_->seq_len_, kGateNum, gru_param_->hidden_size_, gru_param_->batch_},
                               &bytes)) {
    MS_LOG(ERROR) << "GRU gate workspace size overflows.";
    return RET_ERROR;
  }
  buffer_[1] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
  MS_CHECK_PTR(buffer_[1]);
  buffer_[C2NUM] = nullptr;
  if (!CalcGruFloatBufferBytes({kGateNum, gru_param_->hidden_size_, gru_param_->batch_}, &bytes)) {
    MS_LOG(ERROR) << "GRU state workspace size overflows.";
    return RET_ERROR;
  }
  buffer_[C3NUM] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
  MS_CHECK_PTR(buffer_[C3NUM]);
  return RET_OK;
}

int GruFP32Coder::Prepare(CoderContext *const context) {
  gru_param_ = reinterpret_cast<GruParameter *>(parameter_);
  MS_CHECK_PTR(gru_param_);
  MS_CHECK_RET_CODE(InitParam(), "init params of gru coder failed");

  // Read optional input flags from GruParameter (set by populate)
  has_bias_ = gru_param_->has_bias_;
  has_seq_lens_ = gru_param_->has_seq_lens_;
  has_initial_h_ = gru_param_->has_initial_h_;
  const int num_directions = gru_param_->bidirectional_ ? C2NUM : C1NUM;
  for (size_t i = kGruBiasIndex; i < input_tensors_.size(); ++i) {
    auto *tensor = input_tensors_.at(i);
    MS_CHECK_PTR(tensor);
    auto shape = tensor->shape();
    if (shape.size() == kTwo && shape[0] == num_directions && shape[1] == C6NUM * gru_param_->hidden_size_) {
      has_bias_ = true;
      bias_tensor_index_ = static_cast<int>(i);
      continue;
    }
    if (!tensor->IsConst() && shape.size() == 1 &&
        (shape[0] == gru_param_->batch_ || tensor->data_type() == kNumberTypeInt32 ||
         tensor->data_type() == kNumberTypeInt64)) {
      has_seq_lens_ = true;
      seq_lens_tensor_index_ = static_cast<int>(i);
      continue;
    }
    if (IsGruInitialHTensor(tensor, num_directions, gru_param_->batch_, gru_param_->hidden_size_)) {
      has_initial_h_ = true;
      hidden_state_tensor_index_ = static_cast<int>(i);
    }
  }

  MS_CHECK_RET_CODE(MallocRunBuffer(context), "malloc run buffer failed");
  return RET_OK;
}

int GruFP32Coder::DoCode(CoderContext *const context) {
  // 1. Collect NNACL files
  Collect(context, {"nnacl_c/gru_parameter.h", "nnacl_c/fp32/gru_fp32.h"},
          {"gru_fp32.c", "activation_fp32.c", "arithmetic_fp32.c", "matmul_fp32.c", "add_fp32.c", "mul_fp32.c",
           "sub_fp32.c", "lstm_fp32.c", "pack_fp32.c", "arithmetic_base.c"});

  NNaclFp32Serializer code;
  code.CodeStruct("gru_param", *gru_param_);

  // 2. Serialize buffer array
  constexpr size_t kBufferSize = sizeof(buffer_) / sizeof(buffer_[0]);
  std::vector<std::string> buffers_addr(kBufferSize);
  std::transform(buffer_, buffer_ + kBufferSize, buffers_addr.begin(),
                 [this](float *buf) { return buf == nullptr ? "NULL" : allocator_->GetRuntimeAddr(buf); });
  code.CodeArray("buffer", buffers_addr.data(), buffers_addr.size(), false);

  // 3. Handle hidden state initialization
  Tensor *output_hidden_state = output_tensors_.at(1);
  MS_CHECK_PTR(output_hidden_state);
  if (hidden_state_tensor_index_ < static_cast<int>(input_tensors_.size()) &&
      IsGruInitialHTensor(input_tensors_.at(hidden_state_tensor_index_), gru_param_->bidirectional_ ? C2NUM : C1NUM,
                          gru_param_->batch_, gru_param_->hidden_size_)) {
    Tensor *hidden_state = input_tensors_.at(hidden_state_tensor_index_);
    MS_CHECK_PTR(hidden_state);
    code.CodeFunction("memcpy", output_hidden_state, hidden_state, hidden_state->Size());
  } else {
    code.CodeFunction("memset", output_hidden_state, 0, output_hidden_state->Size());
  }

  // 4. Handle optional sequence_lens input
  std::string check_seq_len = std::to_string(gru_param_->seq_len_);
  if (has_seq_lens_ && seq_lens_tensor_index_ < static_cast<int>(input_tensors_.size())) {
    code << "  int check_seq_len = " << gru_param_->seq_len_ << ";\n";
    auto seq_tensor = input_tensors_.at(seq_lens_tensor_index_);
    code << "  {\n";
    code << "    int *seq_len_ptr = (int *)" << allocator_->GetRuntimeAddr(seq_tensor) << ";\n";
    code << "    check_seq_len = MSMIN(check_seq_len, MSMAX(0, seq_len_ptr[0]));\n";
    code << "  }\n";
    check_seq_len = "check_seq_len";
  }

  // 5. LowMemory path: use original weights directly, no pack
  if (!has_bias_ || bias_tensor_index_ >= static_cast<int>(input_tensors_.size())) {
    MS_LOG(ERROR) << "GRU without bias input is not supported by the low memory kernel.";
    return RET_ERROR;
  }
  auto weight_g = allocator_->GetRuntimeAddr(input_tensors_[kWeightGIndex], true);
  auto weight_r = allocator_->GetRuntimeAddr(input_tensors_[kWeightRIndex], true);
  auto bias = allocator_->GetRuntimeAddr(input_tensors_[bias_tensor_index_], true);
  auto input_bias_str = bias;
  auto state_bias_str = bias + " + 3 * " + std::to_string(gru_param_->hidden_size_);
  code.CodeFunction("GruLowMemory", output_tensor_, input_tensor_, weight_g, weight_r, input_bias_str, state_bias_str,
                    output_hidden_state, "buffer", check_seq_len, "&gru_param");

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_GRU, CPUOpCoderCreator<GruFP32Coder>)
REG_OPERATOR_CODER(kX86, kNumberTypeFloat32, PrimitiveType_GRU, CPUOpCoderCreator<GruFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
