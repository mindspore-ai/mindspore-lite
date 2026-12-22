/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/fp32/lstm_fp32_coder.h"

#include <cfloat>
#include <initializer_list>
#include <string>

#include "coder/opcoders/nnacl/fp32/micro_validation.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/log.h"
#include "coder/opcoders/file_collector.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_LSTM;

namespace mindspore::lite::micro::nnacl {
namespace {
bool CalcFloatBufferBytes(std::initializer_list<int> dims, size_t *bytes) {
  return CalcMicroFloatBufferBytes(dims, bytes);
}
}  // namespace

int LstmFP32Coder::InitInputWeightBias(CoderContext *const context) {
  NNaclFp32Serializer init_code;
  Tensor *weight_i = input_tensors_.at(kWeightIndex);
  MS_CHECK_PTR(weight_i);
  size_t weight_i_size =
    weight_batch_ * lstm_param_->input_col_align_ * lstm_param_->input_size_ * DataTypeSize(data_type_);
  weight_i_ptr_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(weight_i_ptr_);

  size_t w_buf_size = 0;

  init_code.CodeBufferOffsetExpression(weight_i_ptr_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), weight_i_size);
  w_buf_size += weight_i_size;
  auto packed_weight_i_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(reinterpret_cast<float *>(weight_i_ptr_));
  init_code.CodeFunction("PackLstmWeight", packed_weight_i_str, weight_i, weight_batch_, lstm_param_->input_size_,
                         lstm_param_->hidden_size_, lstm_param_->input_col_align_, "NULL");

  Tensor *bias_i = input_tensors_.at(kInputSize2);
  MS_CHECK_PTR(bias_i);
  input_bias_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(input_bias_);
  size_t bias_i_size = weight_batch_ * lstm_param_->input_col_align_ * DataTypeSize(data_type_);
  w_buf_size += bias_i_size;
  init_code.CodeBufferOffsetExpression(input_bias_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), bias_i_size);
  auto input_bias_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(reinterpret_cast<float *>(input_bias_));
  init_code.CodeFunction("memset", input_bias_str, 0, bias_i_size);
  init_code.CodeFunction("PackLstmBias", input_bias_str, bias_i, weight_batch_, lstm_param_->hidden_size_,
                         lstm_param_->input_col_align_, lstm_param_->bidirectional_, "NULL");

  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

int LstmFP32Coder::InitStateWeightBias(CoderContext *const context) {
  NNaclFp32Serializer init_code;
  size_t w_buf_size = 0;

  Tensor *weight_h = input_tensors().at(kInputSize1);
  MS_CHECK_PTR(weight_h);
  if (!is_vec_) {
    size_t weight_h_size =
      weight_batch_ * lstm_param_->state_col_align_ * lstm_param_->output_size_ * DataTypeSize(data_type_);
    weight_h_ptr_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
    MS_CHECK_PTR(weight_h_ptr_);
    init_code.CodeBufferOffsetExpression(weight_h_ptr_, context->weight_name(), context->weight_offset_name(),
                                         context->weight_size_name(), weight_h_size);
    w_buf_size += weight_h_size;
    auto packed_weight_h_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(reinterpret_cast<float *>(weight_h_ptr_));

    init_code.CodeFunction("PackLstmWeight", packed_weight_h_str, weight_h, weight_batch_, lstm_param_->hidden_size_,
                           lstm_param_->hidden_size_, lstm_param_->state_col_align_, "NULL");
  }

  size_t state_bias_size = weight_batch_ * lstm_param_->state_col_align_ * DataTypeSize(data_type_);
  state_bias_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(state_bias_);
  init_code.CodeBufferOffsetExpression(state_bias_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), state_bias_size);
  w_buf_size += state_bias_size;

  Tensor *bias_i = input_tensors_.at(kInputSize2);
  MS_CHECK_PTR(bias_i);
  std::string state_bias_addr =
    allocator_->GetRuntimeAddr(bias_i) + "+" + std::to_string(kFour * lstm_param_->hidden_size_);
  auto state_bias_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(reinterpret_cast<float *>(state_bias_));
  init_code.CodeFunction("PackLstmBias", state_bias_str, state_bias_addr, weight_batch_, lstm_param_->hidden_size_,
                         lstm_param_->state_col_align_, lstm_param_->bidirectional_, "NULL");

  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

int LstmFP32Coder::InitParam() {
  std::vector<int> in_shape = input_tensor_->shape();
  lstm_param_->seq_len_ = in_shape.at(0);
  lstm_param_->batch_ = in_shape.at(1);
  lstm_param_->input_size_ = in_shape.at(kTwo);

  const auto *weight_i = input_tensors_.at(1);
  MS_ASSERT(weight_i != nullptr);
  std::vector<int> w_shape = weight_i->shape();
  lstm_param_->hidden_size_ = w_shape.at(SECOND_INPUT) / kFour;
  const auto *weight_h = input_tensors_.at(THIRD_INPUT);
  std::vector<int> h_shape = weight_h->shape();
  lstm_param_->output_size_ = h_shape.back();
  lstm_param_->output_step_ = lstm_param_->bidirectional_ ? kTwo * lstm_param_->batch_ * lstm_param_->output_size_
                                                          : lstm_param_->batch_ * lstm_param_->output_size_;
  weight_batch_ = lstm_param_->bidirectional_ ? kEight : kFour;

  if (input_tensor_->data_type() == kNumberTypeFloat32) {
    if (target_ == kARM32 || target_ == kCortex_M) {
      col_tile_ = C4NUM;
    }
  }
  lstm_param_->input_row_align_ = UP_ROUND(lstm_param_->seq_len_ * lstm_param_->batch_, row_tile_);
  lstm_param_->input_col_align_ = UP_ROUND(lstm_param_->hidden_size_, col_tile_);

  is_vec_ = lstm_param_->batch_ == 1;
  lstm_param_->state_row_align_ = is_vec_ ? lstm_param_->batch_ : UP_ROUND(lstm_param_->batch_, row_tile_);
  lstm_param_->state_col_align_ = is_vec_ ? lstm_param_->hidden_size_ : UP_ROUND(lstm_param_->hidden_size_, col_tile_);
  if (target_ == kARM64) {
    lstm_param_->proj_col_align_ = UP_ROUND(lstm_param_->output_size_, col_tile_);
  } else {
    lstm_param_->proj_col_align_ = is_vec_ ? lstm_param_->output_size_ : UP_ROUND(lstm_param_->output_size_, col_tile_);
  }
  return RET_OK;
}

int LstmFP32Coder::MallocRunBuffer(CoderContext *const context) {
  constexpr int kMultiply = 4;
  constexpr int kThirdInput = 2;
  size_t bytes = 0;

  if (!CalcFloatBufferBytes({lstm_param_->input_row_align_, lstm_param_->input_size_}, &bytes)) {
    MS_LOG(ERROR) << "LSTM input workspace size overflows.";
    return RET_ERROR;
  }
  buffer_[0] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
  MS_CHECK_PTR(buffer_[0]);
  if (!CalcFloatBufferBytes({kMultiply, lstm_param_->seq_len_, lstm_param_->batch_, lstm_param_->hidden_size_},
                            &bytes)) {
    MS_LOG(ERROR) << "LSTM gate workspace size overflows.";
    return RET_ERROR;
  }
  buffer_[1] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
  MS_CHECK_PTR(buffer_[1]);
  if (!is_vec_) {
    if (!CalcFloatBufferBytes({lstm_param_->state_row_align_, lstm_param_->hidden_size_}, &bytes)) {
      MS_LOG(ERROR) << "LSTM packed state size overflows.";
      return RET_ERROR;
    }
    buffer_[kThirdInput] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[kThirdInput]);
  }
  if (!CalcFloatBufferBytes({kMultiply, lstm_param_->batch_, lstm_param_->hidden_size_}, &bytes)) {
    MS_LOG(ERROR) << "LSTM state gate workspace size overflows.";
    return RET_ERROR;
  }
  buffer_[kThree] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
  MS_CHECK_PTR(buffer_[kThree]);
  if (!(lstm_param_->zoneout_cell_ >= -FLT_EPSILON && lstm_param_->zoneout_cell_ <= FLT_EPSILON)) {
    if (!CalcFloatBufferBytes({lstm_param_->batch_, lstm_param_->hidden_size_}, &bytes)) {
      MS_LOG(ERROR) << "LSTM zoneout cell workspace size overflows.";
      return RET_ERROR;
    }
    buffer_[kFour] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[kFour]);
  }
  if (!(lstm_param_->zoneout_hidden_ >= -FLT_EPSILON && lstm_param_->zoneout_hidden_ <= FLT_EPSILON)) {
    if (!CalcFloatBufferBytes({lstm_param_->batch_, lstm_param_->hidden_size_}, &bytes)) {
      MS_LOG(ERROR) << "LSTM zoneout hidden workspace size overflows.";
      return RET_ERROR;
    }
    buffer_[kFive] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[kFive]);
  }
  buffer_[kSix] = nullptr;
  if (input_tensors_.size() == kSeven || lstm_param_->project_size_ != 0) {
    if (!is_vec_) {
      const int scale = lstm_param_->bidirectional_ ? kTwo : 1;
      if (!CalcFloatBufferBytes({lstm_param_->state_row_align_, lstm_param_->hidden_size_, scale}, &bytes)) {
        MS_LOG(ERROR) << "LSTM projection workspace size overflows.";
        return RET_ERROR;
      }
      buffer_[kSeven] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
      MS_CHECK_PTR(buffer_[kSeven]);
    } else {
      buffer_[kSeven] = nullptr;
    }
  }
  buffer_[kEight] = nullptr;
  return RET_OK;
}

int LstmFP32Coder::Prepare(CoderContext *const context) {
  lstm_param_ = reinterpret_cast<LstmParameter *>(parameter_);
  MS_CHECK_RET_CODE(InitParam(), "init params of lstm coder failed");
  if (target_ == kRiscV) {
    // Low-memory path: no weight packing. The raw fp32 weight tensors are fed
    // directly to LstmLowMemory at runtime. It supports any batch >= 1 but only the
    // unidirectional / no-zoneout / no-projection form; anything else fails conversion
    // explicitly instead of computing silently wrong results.
    MS_CHECK_TRUE_MSG(!lstm_param_->bidirectional_, RET_NOT_SUPPORT,
                      "RISCV low-memory LSTM does not support bidirectional.");
    MS_CHECK_TRUE_MSG(lstm_param_->zoneout_cell_ >= -FLT_EPSILON && lstm_param_->zoneout_cell_ <= FLT_EPSILON,
                      RET_NOT_SUPPORT, "RISCV low-memory LSTM does not support zoneout_cell.");
    MS_CHECK_TRUE_MSG(lstm_param_->zoneout_hidden_ >= -FLT_EPSILON && lstm_param_->zoneout_hidden_ <= FLT_EPSILON,
                      RET_NOT_SUPPORT, "RISCV low-memory LSTM does not support zoneout_hidden.");
    MS_CHECK_TRUE_MSG(lstm_param_->project_size_ == 0, RET_NOT_SUPPORT,
                      "RISCV low-memory LSTM does not support projection.");
    // LstmLowMemory uses buffer[0..2], others stay nullptr:
    //   buffer[0] gates of the one-shot input matmul  [seq * batch, 4*hidden]
    //   buffer[1] gates of the per-step state matmul  [batch, 4*hidden]
    //   buffer[2] per-batch cell/hidden staging temp   [2*hidden]
    constexpr int kMultiply = 4;
    constexpr int kThirdInput = 2;
    size_t bytes = 0;
    if (!CalcFloatBufferBytes({kMultiply, lstm_param_->seq_len_, lstm_param_->batch_, lstm_param_->hidden_size_},
                              &bytes)) {
      MS_LOG(ERROR) << "LSTM low-memory gate workspace size overflows.";
      return RET_ERROR;
    }
    buffer_[0] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[0]);
    if (!CalcFloatBufferBytes({kMultiply, lstm_param_->batch_, lstm_param_->hidden_size_}, &bytes)) {
      MS_LOG(ERROR) << "LSTM low-memory state workspace size overflows.";
      return RET_ERROR;
    }
    buffer_[1] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[1]);
    if (!CalcFloatBufferBytes({kThirdInput, lstm_param_->hidden_size_}, &bytes)) {
      MS_LOG(ERROR) << "LSTM low-memory staging workspace size overflows.";
      return RET_ERROR;
    }
    buffer_[kThirdInput] = reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, bytes, kWorkspace));
    MS_CHECK_PTR(buffer_[kThirdInput]);
    return RET_OK;
  }
  MS_CHECK_RET_CODE(InitInputWeightBias(context), "init input weight and bias failed");
  MS_CHECK_RET_CODE(InitStateWeightBias(context), "init state weight and bias failed");
  MS_CHECK_RET_CODE(MallocRunBuffer(context), "malloc run buffer failed");
  return RET_OK;
}

int LstmFP32Coder::DoCode(CoderContext *context) {
  Collect(context,
          {
            "nnacl_c/lstm_parameter.h",
            "nnacl_c/fp32/lstm_fp32.h",
          },
          {
            "activation_fp32.c",
            "arithmetic_fp32.c",
            "arithmetic_base.c",
            "add_fp32.c",
            "matmul_fp32.c",
            "pack_fp32.c",
            "lstm_fp32.c",
            "mul_fp32.c",
          });
  if (target_ == kARM32 || target_ == kARM64) {
    Collect(context, {}, {},
            {
              "MatVecMulFp32.S",
            });
  }
  Tensor *hidden_state = input_tensors_.at(FIFTH_INPUT);
  MS_CHECK_PTR(hidden_state);
  Tensor *cell_state = input_tensors_.at(SIXTH_INPUT);
  MS_CHECK_PTR(cell_state);
  Tensor *output_hidden_state = output_tensors_[1];
  MS_CHECK_PTR(output_hidden_state);
  Tensor *output_cell_state = output_tensors_[kTwo];
  MS_CHECK_PTR(output_hidden_state);

  std::vector<std::string> buffers_addr;
  for (const auto &buf : buffer_) {
    std::string addr = buf == nullptr ? "NULL" : allocator_->GetRuntimeAddr(buf);
    buffers_addr.push_back(addr);
  }
  NNaclFp32Serializer code;
  code.CodeStruct("lstm_param", *lstm_param_);
  code.CodeArray("buffer", buffers_addr.data(), buffers_addr.size(), false);
  code.CodeFunction("memcpy", output_hidden_state, hidden_state, hidden_state->Size());
  code.CodeFunction("memcpy", output_cell_state, cell_state, cell_state->Size());

  if (target_ == kRiscV) {
    // Low-memory path: feed raw weight tensors directly to LstmLowMemory or LstmLowMemorySingleBatch.
    Collect(context,
            {
              "nnacl_c/fp32/lstm_fp32_low_memory.h",
            },
            {
              "lstm_fp32_low_memory.c",
            });
    Tensor *weight_i_tensor = input_tensors_.at(SECOND_INPUT);
    Tensor *weight_h_tensor = input_tensors_.at(THIRD_INPUT);
    Tensor *bias_tensor = input_tensors_.at(FOURTH_INPUT);
    std::string weight_i_str = allocator_->GetRuntimeAddr(weight_i_tensor, weight_i_tensor->IsConst());
    std::string weight_h_str = allocator_->GetRuntimeAddr(weight_h_tensor, weight_h_tensor->IsConst());
    std::string bias_base = allocator_->GetRuntimeAddr(bias_tensor, bias_tensor->IsConst());
    std::string input_bias_str = bias_base;
    std::string state_bias_str = bias_base + " + " + std::to_string(4 * lstm_param_->hidden_size_);
    if (lstm_param_->batch_ == 1) {
      code.CodeFunction("LstmLowMemorySingleBatch", output_tensor_, input_tensor_, weight_i_str, weight_h_str,
                        input_bias_str, state_bias_str, output_hidden_state, output_cell_state, "buffer",
                        "&lstm_param");
    } else {
      code.CodeFunction("LstmLowMemory", output_tensor_, input_tensor_, weight_i_str, weight_h_str, input_bias_str,
                        state_bias_str, output_hidden_state, output_cell_state, "buffer", "&lstm_param");
    }
    context->AppendCode(code.str());
    return RET_OK;
  }

  auto weight_i_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(weight_i_ptr_));
  auto weight_h_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(weight_h_ptr_));
  auto input_bias_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(input_bias_));
  auto state_bias_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(state_bias_));
  if (weight_h_ptr_ != nullptr) {
    code.CodeFunction("Lstm", output_tensor_, input_tensor_, weight_i_str, weight_h_str, input_bias_str, state_bias_str,
                      output_hidden_state, output_cell_state, "buffer", "&lstm_param");
  } else {
    auto *weight_h_tensor = input_tensors().at(kInputSize1);
    auto weight_h = allocator_->GetRuntimeAddr(weight_h_tensor, weight_h_tensor->IsConst());
    code.CodeFunction("Lstm", output_tensor_, input_tensor_, weight_i_str, weight_h, input_bias_str, state_bias_str,
                      output_hidden_state, output_cell_state, "buffer", "&lstm_param");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_LSTM, CPUOpCoderCreator<LstmFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
