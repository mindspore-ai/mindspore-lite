/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/int8/matmul_base_int8_coder.h"

#include <string>
#include <vector>

#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "tools/converter/micro/coder/config.h"
#include "coder/wrapper/int8/matmul_int8_wrapper.h"
#include "nnacl_c/int8/matmul_int8.h"
#include "src/litert/kernel/cpu/fp32/matmul_fp32_base.h"

namespace mindspore::lite::micro::nnacl {
int MatMulBaseInt8Coder::ReSize(CoderContext *const context) {
  auto ret = mindspore::kernel::MatmulFp32BaseCPUKernel::InitBroadcastParams(
    input_tensors_[kInputIndex]->shape(), input_tensors_[kWeightIndex]->shape(), param_, &a_offset_, &b_offset_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InitBroadcastParams failed.";
    return RET_ERROR;
  }
  ResizeParameter();
  if (InitTmpBuffer() != RET_OK) {
    FreeQuantParam();
    return RET_ERROR;
  }
  return RET_OK;
}

int MatMulBaseInt8Coder::CalcWeightBiasSumsMatrixBOffline() {
  if (bias_tensor_ != nullptr) {
    for (int i = 0; i < param_->batch; ++i) {
      int8_t *cur_b = reinterpret_cast<int8_t *>(filter_tensor_->data()) + i * param_->deep_ * param_->col_;
      if (param_->b_transpose_) {
        CalcWeightBiasSums(cur_b, param_->deep_, param_->col_, quant_.input_.zp_, quant_.filter_zp_,
                           reinterpret_cast<int *>(bias_tensor_->data()), weight_bias_sums_ + i * param_->col_,
                           ColMajor, filter_per_channel_);
      } else {
        CalcWeightBiasSums(cur_b, param_->deep_, param_->col_, quant_.input_.zp_, quant_.filter_zp_,
                           reinterpret_cast<int *>(bias_tensor_->data()), weight_bias_sums_ + i * param_->col_,
                           RowMajor, false);
      }
    }
    // Training codegen keeps bias as a writable model parameter for backward update.
    if (Configurator::GetInstance()->code_mode() != CodeMode::Train) {
      MemoryAllocator::GetInstance()->FreeTensor(bias_tensor_);
      bias_tensor_ = nullptr;
    }
  } else {
    for (int i = 0; i < param_->batch; ++i) {
      int8_t *cur_b = reinterpret_cast<int8_t *>(filter_tensor_->data()) + i * param_->deep_ * param_->col_;
      if (param_->b_transpose_) {
        CalcWeightBiasSums(cur_b, param_->deep_, param_->col_, quant_.input_.zp_, quant_.filter_zp_, nullptr,
                           weight_bias_sums_ + i * param_->col_, ColMajor, filter_per_channel_);
      } else {
        CalcWeightBiasSums(cur_b, param_->deep_, param_->col_, quant_.input_.zp_, quant_.filter_zp_, nullptr,
                           weight_bias_sums_ + i * param_->col_, RowMajor, false);
      }
    }
  }
  return RET_OK;
}

int MatMulBaseInt8Coder::CalcWeightBiasSumsMatrixBOnline(std::string filter_tensor_name, std::string bias_ptr_str,
                                                         NNaclInt8Serializer &code) {
  std::string weight_bias_sums_str = allocator_->GetRuntimeAddr(weight_bias_sums_);
  for (int i = 0; i < param_->batch; i++) {
    code << "\n  {\n";
    std::string current_src_b = filter_tensor_name + "+" + std::to_string(b_offset_[i] * param_->col_ * param_->deep_);
    std::string pack_b_ptr_str = allocator_->GetRuntimeAddr(pack_b_ptr_);
    std::string current_pack_b_str =
      pack_b_ptr_str + "+" + std::to_string(b_offset_[i] * param_->col_align_ * param_->deep_16_);
    std::string current_sums_str = "";
    if (target_ == kRiscV) {
      current_sums_str = weight_bias_sums_str + "+" + std::to_string(b_offset_[i] * param_->col_);
    } else {
      current_sums_str = weight_bias_sums_str + "+" + std::to_string(b_offset_[i] * param_->col_align_);
    }
    if (param_->b_transpose_) {
      if (target_ != kRiscV) {
        code.CodeFunction("RowMajor2Row16x4MajorInt8", current_src_b, current_pack_b_str, param_->col_, param_->deep_);
      }
      code.CodeFunction("CalcWeightBiasSums", current_src_b, param_->deep_, param_->col_, quant_.input_.zp_,
                        quant_.filter_zp_, bias_ptr_str, current_sums_str, ColMajor, filter_per_channel_);
    } else {
      if (target_ != kRiscV) {
        code.CodeFunction("RowMajor2Col16x4MajorInt8", current_src_b, current_pack_b_str, param_->deep_, param_->col_);
      }
      std::string value_str_end = ";\n";
      // get filter_zp of quant parameters
      std::string tmp_weight_zp = "int32_t tmp_filter_zp[" + std::to_string(weight_quant_num_) + "] = {";
      if (weight_quant_num_ > 0) {
        tmp_weight_zp += std::to_string(quant_.filter_zp_[0]);
      }
      for (int index = 1; index < weight_quant_num_; index++) {
        tmp_weight_zp += ", " + std::to_string(quant_.filter_zp_[index]);
      }
      tmp_weight_zp += "}";
      code << tmp_weight_zp << value_str_end;
      code.CodeFunction("CalcWeightBiasSums", current_src_b, param_->deep_, param_->col_, quant_.input_.zp_,
                        "tmp_filter_zp", bias_ptr_str, current_sums_str, RowMajor, filter_per_channel_);
    }
    code << "\n  }\n";
  }
  return RET_OK;
}

int *MatMulBaseInt8Coder::MallocWeightBiasSums() {
  if (UseOnlineWeightBiasSums()) {
    // Online sums must be writable workspace because generated code recomputes them before each pass.
    return reinterpret_cast<int *>(allocator_->Malloc(kNumberTypeInt32, weight_bias_sums_size_, kWorkspace));
  }
  if (param_->b_const_) {
    if ((target_ == kCortex_M) || (target_ == kRiscV)) {
      return reinterpret_cast<int *>(allocator_->Malloc(kNumberTypeInt32, weight_bias_sums_size_, kOfflinePackWeight));
    }
    return reinterpret_cast<int *>(allocator_->Malloc(kNumberTypeInt32, kOnlineSize, kOnlinePackWeight));
  }
  return reinterpret_cast<int *>(allocator_->Malloc(kNumberTypeInt32, weight_bias_sums_size_, kWorkspace));
}

int MatMulBaseInt8Coder::InitTmpBuffer() {
  // c = a * b + bias
  if (target_ != kRiscV) {
    // allocate buffer for a
    a_pack_ptr_size_ = param_->row_align_ * param_->deep_16_ * sizeof(int8_t);
    pack_a_ptr_ = reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, a_pack_ptr_size_, kWorkspace));
    MS_CHECK_PTR(pack_a_ptr_);

    // allocate buffer for b
    b_pack_ptr_size_ = param_->batch * param_->col_align_ * param_->deep_16_ * sizeof(int8_t);
    if (param_->b_const_) {
      if (target_ == kCortex_M) {
        pack_b_ptr_ =
          reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, b_pack_ptr_size_, kOfflinePackWeight));
      } else {
        pack_b_ptr_ = reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, kOnlineSize, kOnlinePackWeight));
      }
    } else {
      pack_b_ptr_ = reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, b_pack_ptr_size_, kWorkspace));
    }
    MS_CHECK_PTR(pack_b_ptr_);
  }

  // allocate buffer or bias
  if (target_ == kRiscV) {
    input_sums_size_ = static_cast<size_t>(param_->row_ * sizeof(int));
    weight_bias_sums_size_ = static_cast<size_t>(param_->batch * param_->col_ * sizeof(int));
  } else {
    input_sums_size_ = static_cast<size_t>(param_->row_align_ * sizeof(int));
    weight_bias_sums_size_ = static_cast<size_t>(param_->batch * param_->col_align_ * sizeof(int));
  }
  input_sums_ = reinterpret_cast<int *>(allocator_->Malloc(kNumberTypeInt32, input_sums_size_, kWorkspace));
  MS_CHECK_PTR(input_sums_);
  weight_bias_sums_ = MallocWeightBiasSums();
  MS_CHECK_PTR(weight_bias_sums_);

  if (param_->b_const_) {
    if (target_ == kRiscV && !UseOnlineWeightBiasSums()) {
      CalcWeightBiasSumsMatrixBOffline();
      if (!param_->b_transpose_) {
        repacked_b_ptr_size_ = static_cast<size_t>(param_->batch) * static_cast<size_t>(param_->deep_) *
                               static_cast<size_t>(param_->col_) * sizeof(int8_t);
        repacked_b_ptr_ =
          reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, repacked_b_ptr_size_, kOfflinePackWeight));
        MS_CHECK_PTR(repacked_b_ptr_);
        RepackWeight(reinterpret_cast<int8_t *>(filter_tensor_->data()), repacked_b_ptr_, param_->batch, param_->deep_,
                     param_->col_);
        MemoryAllocator::GetInstance()->FreeTensor(filter_tensor_);
        filter_tensor_ = nullptr;
      }
    } else if (target_ == kCortex_M) {
      // For MCU init filter offline
      memset(weight_bias_sums_, 0, weight_bias_sums_size_);
      if (bias_tensor_ != nullptr) {
        InitInt8MatrixB(reinterpret_cast<int8_t *>(filter_tensor_->data()), weight_bias_sums_, pack_b_ptr_,
                        param_->batch, param_->deep_, param_->col_, param_->col_align_, param_->deep_16_,
                        quant_.input_.zp_, quant_.filter_zp_, reinterpret_cast<int *>(bias_tensor_->data()),
                        param_->b_transpose_, filter_per_channel_);
        MemoryAllocator::GetInstance()->FreeTensor(bias_tensor_);
        bias_tensor_ = nullptr;
      } else {
        InitInt8MatrixB(reinterpret_cast<int8_t *>(filter_tensor_->data()), weight_bias_sums_, pack_b_ptr_,
                        param_->batch, param_->deep_, param_->col_, param_->col_align_, param_->deep_16_,
                        quant_.input_.zp_, quant_.filter_zp_, nullptr, param_->b_transpose_, filter_per_channel_);
      }

      MemoryAllocator::GetInstance()->FreeTensor(filter_tensor_);
      filter_tensor_ = nullptr;
    }
  } else if (target_ == kRiscV && !param_->b_transpose_) {
    // Online weight (variable or QAS-trainable): allocate workspace for the repacked weight, repack at runtime.
    repacked_b_ptr_size_ = static_cast<size_t>(param_->batch) * static_cast<size_t>(param_->deep_) *
                           static_cast<size_t>(param_->col_) * sizeof(int8_t);
    repacked_b_ptr_ = reinterpret_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, repacked_b_ptr_size_, kWorkspace));
    MS_CHECK_PTR(repacked_b_ptr_);
  }
  return RET_OK;
}

MatMulBaseInt8Coder::~MatMulBaseInt8Coder() { FreeQuantParam(); }

void MatMulBaseInt8Coder::ResizeParameter() {
  param_->row_align_ = UP_ROUND(param_->row_, row_tile_);
  param_->col_align_ = UP_ROUND(param_->col_, col_tile_);
  param_->deep_16_ = UP_ROUND(param_->deep_, C16NUM);

  thread_count_ = MSMIN(kDefaultThreadNum, UP_DIV(param_->col_align_, col_tile_));
  thread_stride_ = UP_DIV(UP_DIV(param_->col_align_, col_tile_), thread_count_);
}

void MatMulBaseInt8Coder::FreeQuantParam() {
  if (quant_.filter_scale_ != nullptr) {
    free(quant_.filter_scale_);
    quant_.filter_scale_ = nullptr;
  }
  if (quant_.filter_zp_ != nullptr) {
    free(quant_.filter_zp_);
    quant_.filter_zp_ = nullptr;
  }
  if (quant_.left_shift_ != nullptr) {
    free(quant_.left_shift_);
    quant_.left_shift_ = nullptr;
  }
  if (quant_.right_shift_ != nullptr) {
    free(quant_.right_shift_);
    quant_.right_shift_ = nullptr;
  }
  if (quant_.quant_multiplier_ != nullptr) {
    free(quant_.quant_multiplier_);
    quant_.quant_multiplier_ = nullptr;
  }
}

int MatMulBaseInt8Coder::MallocQuantParam() {
  std::vector<LiteQuantParam> weight_quant_params = filter_tensor_->quant_params();
  size_t col = weight_quant_params.size();
  filter_per_channel_ = (weight_quant_params.size() > 1);
  weight_quant_num_ = filter_per_channel_ ? static_cast<int>(col) : 1;
  quant_.filter_scale_ = reinterpret_cast<float *>(malloc(weight_quant_num_ * sizeof(float)));
  MS_CHECK_PTR(quant_.filter_scale_);
  quant_.filter_zp_ = reinterpret_cast<int32_t *>(malloc(weight_quant_num_ * sizeof(int32_t)));
  MS_CHECK_PTR(quant_.filter_zp_);
  quant_.left_shift_ = reinterpret_cast<int32_t *>(malloc(weight_quant_num_ * sizeof(int32_t)));
  MS_CHECK_PTR(quant_.left_shift_);
  quant_.right_shift_ = reinterpret_cast<int32_t *>(malloc(weight_quant_num_ * sizeof(int32_t)));
  MS_CHECK_PTR(quant_.right_shift_);
  quant_.quant_multiplier_ = reinterpret_cast<int32_t *>(malloc(weight_quant_num_ * sizeof(int32_t)));
  MS_CHECK_PTR(quant_.quant_multiplier_);
  return RET_OK;
}

int MatMulBaseInt8Coder::InitQuantParam() {
  std::vector<LiteQuantParam> in_quant_params = input_tensor_->quant_params();
  MS_CHECK_TRUE(!in_quant_params.empty(), "in_quant_params is empty");
  quant_.input_.zp_ = in_quant_params.front().zeroPoint;
  quant_.input_.scale_ = static_cast<float>(in_quant_params.front().scale);

  std::vector<LiteQuantParam> out_quant_params = output_tensor_->quant_params();
  MS_CHECK_TRUE(!out_quant_params.empty(), "out_quant_params is empty");
  quant_.output_.zp_ = out_quant_params.front().zeroPoint;
  quant_.output_.scale_ = static_cast<float>(out_quant_params.front().scale);
  std::vector<LiteQuantParam> weight_quant_params = filter_tensor_->quant_params();
  for (int i = 0; i < weight_quant_num_; i++) {
    quant_.filter_zp_[i] = weight_quant_params[i].zeroPoint;
    quant_.filter_scale_[i] = static_cast<float>(weight_quant_params[i].scale);
  }

  for (int i = 0; i < weight_quant_num_; ++i) {
    const auto in_scale = static_cast<double>(quant_.input_.scale_ * quant_.filter_scale_[i]);
    double real_multiplier = in_scale / static_cast<double>(quant_.output_.scale_);
    QuantizeRoundParameterWithDoublePrecision(real_multiplier, &quant_.quant_multiplier_[i], &quant_.left_shift_[i],
                                              &quant_.right_shift_[i]);
  }

  CalculateActivationRangeQuantized(param_->act_type_ == ActType_Relu, param_->act_type_ == ActType_Relu6,
                                    quant_.output_.zp_, quant_.output_.scale_, &quant_.out_act_min_,
                                    &quant_.out_act_max_);
  return RET_OK;
}

void MatMulBaseInt8Coder::InitParameter() {
  param_->a_const_ = (input_tensor_->data() != nullptr);
  param_->b_const_ = (filter_tensor_->data() != nullptr);
  row_tile_ = C4NUM;
  if (target_ == kARM32) {
    col_tile_ = C2NUM;
  } else {
    col_tile_ = C4NUM;
  }
}

int MatMulBaseInt8Coder::InitBias() {
  if (bias_tensor_ != nullptr) {
    int max_bias_data_elements = UP_ROUND(bias_tensor_->ElementsNum(), C4NUM);
    // to pack to init
    bias_ptr_size_ = static_cast<size_t>(max_bias_data_elements * sizeof(int));
  }
  return RET_OK;
}

int MatMulBaseInt8Coder::Init() {
  if (MallocQuantParam() != RET_OK) {
    FreeQuantParam();
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(InitQuantParam(), "matmul int8 init quant_param failed");
  if (InitBias() != RET_OK) {
    FreeQuantParam();
    return RET_ERROR;
  }
  return RET_OK;
}

int MatMulBaseInt8Coder::Prepare(CoderContext *const context) { return RET_OK; }

void MatMulBaseInt8Coder::DoBatchCode(NNaclInt8Serializer *code_ptr) {
  NNaclInt8Serializer &code = *code_ptr;
  std::string value_str_end = ";\n";
  std::string a_ptr_str = allocator_->GetRuntimeAddr(input_tensor_);
  // repack condition: target=kRiscV && repacked_b_ptr_!=nullptr && !b_transpose
  std::string b_ptr_str = "";
  if (target_ == kRiscV) {
    if (repacked_b_ptr_ != nullptr) {
      b_ptr_str = allocator_->GetRuntimeAddr(repacked_b_ptr_, true);
    } else {
      b_ptr_str = allocator_->GetRuntimeAddr(filter_tensor_, true);
    }
  }
  std::string c_ptr_str = allocator_->GetRuntimeAddr(output_tensor_);
  std::string pack_b_ptr_str = "";
  if (target_ != kRiscV) {
    pack_b_ptr_str = allocator_->GetRuntimeAddr(pack_b_ptr_);
  }
  std::string weight_bias_sums_str = allocator_->GetRuntimeAddr(weight_bias_sums_);
  code.precision(kPrecision);
  std::string tmp_weight_zp =
    "int32_t tmp_weight_zp = " + (filter_per_channel_ ? std::to_string(1) : std::to_string(quant_.filter_zp_[0]));
  code << tmp_weight_zp << value_str_end;
  for (int i = 0; i < param_->batch; i++) {
    code << "\n  {\n";
    std::string current_src_a = a_ptr_str + "+" + std::to_string(a_offset_[i] * param_->row_ * param_->deep_);
    if (param_->a_transpose_) {
      if (target_ != kRiscV) {
        code.CodeFunction("RowMajor2Col16x4MajorInt8", current_src_a, pack_a_ptr_, param_->deep_, param_->row_);
      }
      code.CodeFunction("CalcInputSums", current_src_a, param_->row_, param_->deep_, "tmp_weight_zp", input_sums_,
                        ColMajor);
    } else {
      if (target_ != kRiscV) {
        code.CodeFunction("RowMajor2Row16x4MajorInt8", current_src_a, pack_a_ptr_, param_->row_, param_->deep_);
      }
      code.CodeFunction("CalcInputSums", current_src_a, param_->row_, param_->deep_, "tmp_weight_zp", input_sums_,
                        RowMajor);
    }
    std::string batch_b_ptr_str = "";
    std::string batch_weight_bias_sums_str = "";
    if (target_ == kRiscV) {
      batch_b_ptr_str = b_ptr_str + "+" + std::to_string(b_offset_[i] * param_->col_ * param_->deep_);
      batch_weight_bias_sums_str = weight_bias_sums_str + "+" + std::to_string(b_offset_[i] * param_->col_);
    } else {
      batch_b_ptr_str = pack_b_ptr_str + "+" + std::to_string(b_offset_[i] * param_->col_align_ * param_->deep_16_);
      batch_weight_bias_sums_str = weight_bias_sums_str + "+" + std::to_string(b_offset_[i] * param_->col_align_);
    }
    std::string batch_c_ptr_str = c_ptr_str + "+" + std::to_string(i * param_->row_ * param_->col_);
    int stride = thread_stride_ * col_tile_;
    int cur_stride = kDefaultTaskId * stride;
    int res_stride = param_->col_ - cur_stride;
    int cur_oc = MSMIN(stride, res_stride);
    if (cur_oc <= 0) {
      code << "\n  }\n";
      return;
    }
    code.CodeStruct("matmul_quant_parameter", quant_, weight_quant_num_);
    std::string cur_left = "int32_t *cur_left = matmul_quant_parameter.left_shift_";
    std::string cur_right = "int32_t *cur_right = matmul_quant_parameter.right_shift_";
    std::string cur_mul = "int32_t *cur_mul = matmul_quant_parameter.quant_multiplier_ ";
    std::string cur_zp = "int32_t *cur_zp = matmul_quant_parameter.filter_zp_ ";
    if (filter_per_channel_) {
      code << cur_left << " + " << cur_stride << value_str_end;
      code << cur_right << " + " << cur_stride << value_str_end;
      code << cur_mul << " + " << cur_stride << value_str_end;
      code << cur_zp << " + " << cur_stride << value_str_end;
    } else {
      code << cur_left << value_str_end;
      code << cur_right << value_str_end;
      code << cur_mul << value_str_end;
      code << cur_zp << value_str_end;
    }
    std::string batch_b_ptr_str_final = batch_b_ptr_str + " + " + std::to_string(cur_stride * param_->deep_16_);
    std::string batch_c_ptr_final = batch_c_ptr_str + "+" + std::to_string(cur_stride);
    std::string weight_bias_sums_str_final = batch_weight_bias_sums_str + "+" + std::to_string(cur_stride);
    if (target_ == kRiscV) {
      constexpr uint32_t prefetch_csr = (1u << 0) | (1u << 1) | (1u << 4) | (1u << 5);
      code << "    // Enable Linx131 D-cache auto-prefetch only around the MatMul kernel.\n";
      code.CodeFunctionWithRet("uint32_t prev_csr", "SetDCacheAutoPrefetchLinx131", prefetch_csr);
      code.CodeFunction("MatmulInt8LowMemoryInlineRequant", current_src_a, batch_b_ptr_str_final, batch_c_ptr_final,
                        param_->row_, param_->col_, param_->deep_, input_sums_, weight_bias_sums_str_final,
                        quant_.out_act_min_, quant_.out_act_max_, quant_.output_.zp_, "cur_mul", "cur_left",
                        "cur_right", param_->col_, filter_per_channel_, "cur_zp", param_->a_transpose_);
      code << "    // Restore prefetch state after MatMul finishes.\n";
      code.CodeFunction("(void)SetDCacheAutoPrefetchLinx131", "prev_csr");
    } else {
      code.CodeFunction("MatmulInt8Opt", pack_a_ptr_, batch_b_ptr_str_final, batch_c_ptr_final, param_->row_, cur_oc,
                        param_->deep_16_, input_sums_, weight_bias_sums_str_final, quant_.out_act_min_,
                        quant_.out_act_max_, quant_.output_.zp_, "cur_mul", "cur_left", "cur_right", param_->col_,
                        filter_per_channel_, "cur_zp");
    }
    code << "\n  }\n";
  }
}

bool MatMulBaseInt8Coder::UseOnlineWeightBiasSums() const {
  // Non-constant weights already need runtime sums. RISC-V training also treats constant weights as RAM-backed
  // trainable parameters, so cached offline sums would become stale after SGD updates.
  return !param_->b_const_ || (target_ == kRiscV && Configurator::GetInstance()->code_mode() == CodeMode::Train);
}

int MatMulBaseInt8Coder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");
  MS_CHECK_TRUE_MSG(filter_tensor_ != nullptr, RET_NULL_PTR, "matmul training filter tensor is nullptr.");
  const size_t dy_bytes = output_tensor_->ElementsNum() * sizeof(float);
  const size_t dx_bytes = input_tensor_->ElementsNum() * sizeof(float);
  const size_t dw_bytes = filter_tensor_->ElementsNum() * sizeof(float);
  // RISC-V const-B forward may fold bias into weight_bias_sums_ and release bias_tensor_ before training planning.
  // The bias gradient shape is still the output column count, so derive db size from param_->col_ instead.
  const size_t db_bytes = input_tensors_.size() == kInputSize2 ? static_cast<size_t>(param_->col_) * sizeof(float) : 0;
  // MatMul training can tile weight-gradient/update code; the planner selects the tile size later.
  TrainingTensorMemory tensor_memory(dy_bytes, dx_bytes, false);
  const size_t tile_count = static_cast<size_t>(param_->col_);
  const size_t tile_dw_bytes = static_cast<size_t>(param_->deep_) * sizeof(float);
  const size_t tile_db_bytes = db_bytes == 0 ? 0 : sizeof(float);
  TrainingParamGradMemory param_grad_memory(dw_bytes, db_bytes,
                                            TrainingParamGradTile(tile_count, tile_dw_bytes, tile_db_bytes));
  TrainingMemoryInfo memory_info(name(), tensor_memory, param_grad_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int MatMulBaseInt8Coder::PrepareTrainingScales(std::vector<float> *effective_scale,
                                               std::vector<float> *weight_inv_scale_square,
                                               std::vector<float> *bias_inv_scale_square) const {
  MS_CHECK_TRUE_MSG(effective_scale != nullptr, RET_NULL_PTR, "effective scale is nullptr.");
  MS_CHECK_TRUE_MSG(weight_inv_scale_square != nullptr, RET_NULL_PTR, "weight inv scale square is nullptr.");
  MS_CHECK_TRUE_MSG(bias_inv_scale_square != nullptr, RET_NULL_PTR, "bias inv scale square is nullptr.");
  MS_CHECK_TRUE_MSG(param_->col_ > 0, RET_ERROR, "matmul col is invalid.");
  MS_CHECK_TRUE_MSG(weight_quant_num_ > 0, RET_ERROR, "matmul weight quant num is invalid.");

  effective_scale->resize(param_->col_);
  weight_inv_scale_square->resize(param_->col_);
  bias_inv_scale_square->resize(param_->col_);
  for (int col = 0; col < param_->col_; ++col) {
    const int quant_idx = filter_per_channel_ ? col : 0;
    MS_CHECK_TRUE_MSG(quant_.filter_zp_[quant_idx] == 0, RET_NOT_SUPPORT,
                      "matmul int8 training only supports symmetric weight now.");
    const float weight_scale = quant_.filter_scale_[quant_idx];
    MS_CHECK_TRUE_MSG(weight_scale != 0.0f, RET_ERROR, "matmul weight scale is zero.");
    const float bias_scale = quant_.input_.scale_ * weight_scale;
    MS_CHECK_TRUE_MSG(bias_scale != 0.0f, RET_ERROR, "matmul bias scale is zero.");
    effective_scale->at(col) = bias_scale / quant_.output_.scale_;
    weight_inv_scale_square->at(col) = 1.0f / (weight_scale * weight_scale);
    bias_inv_scale_square->at(col) = 1.0f / (bias_scale * bias_scale);
  }
  return RET_OK;
}

int MatMulBaseInt8Coder::DoTrainingTileCode(NNaclInt8Serializer *code) const {
  MS_CHECK_TRUE_MSG(code != nullptr, RET_NULL_PTR, "code is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_ != nullptr, RET_ERROR, "matmul training memory is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_->param_grad.NeedTile(), RET_NOT_SUPPORT,
                    "matmul training requires tiled param grad memory.");
  MS_CHECK_TRUE_MSG(training_memory_->param_grad.tile_size > 0, RET_ERROR, "matmul training tile size is zero.");
  MS_CHECK_TRUE_MSG(param_->batch == 1, RET_NOT_SUPPORT, "matmul int8 training only supports batch=1 now.");
  // row_ > 1 is a normal multi-row activation inside one MatMul, not batched MatMul. The grad kernel accumulates
  // dw/db across rows and writes dx by row offset, so only the true batched-matmul dimension above stays restricted.
  MS_CHECK_TRUE_MSG(param_->row_ > 0, RET_ERROR, "matmul row is invalid.");
  MS_CHECK_TRUE_MSG(!param_->a_transpose_, RET_NOT_SUPPORT, "matmul int8 training only supports non-transpose A.");
  MS_CHECK_TRUE_MSG(param_->b_transpose_, RET_NOT_SUPPORT, "matmul int8 training only supports transpose B.");

  const bool has_bias = input_tensors_.size() > kBiasIndex;
  const auto dy_addr = TrainingDyAddr("float");
  const auto dx_addr = TrainingDxAddr("float");
  const auto dw_addr = TrainingDwAddr("float");
  const auto db_addr = TrainingDbAddr("float");
  const auto momentum_addr = TrainingOptimizerStateAddr("float");
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty() && !dw_addr.empty() && !momentum_addr.empty(), RET_ERROR,
                    "matmul training address is empty.");
  MS_CHECK_TRUE_MSG(!has_bias || !db_addr.empty(), RET_ERROR, "matmul training bias grad address is empty.");

  std::vector<float> effective_scale;
  std::vector<float> weight_inv_scale_square;
  std::vector<float> bias_inv_scale_square;
  MS_CHECK_RET_CODE(PrepareTrainingScales(&effective_scale, &weight_inv_scale_square, &bias_inv_scale_square),
                    "prepare matmul training scales failed.");

  const std::string input_addr = allocator_->GetRuntimeAddr(input_tensor_);
  const std::string weight_addr = allocator_->GetRuntimeAddr(filter_tensor_, true);
  const std::string bias_addr = has_bias ? allocator_->GetRuntimeAddr(bias_tensor_, true) : "";
  MS_CHECK_TRUE_MSG(!input_addr.empty() && !weight_addr.empty(), RET_ERROR, "matmul training tensor addr is empty.");
  MS_CHECK_TRUE_MSG(!has_bias || !bias_addr.empty(), RET_ERROR, "matmul training bias addr is empty.");

  code->precision(kPrecision);
  code->CodeArray("effective_scale", effective_scale.data(), static_cast<int>(effective_scale.size()));
  code->CodeArray("weight_inv_scale_square", weight_inv_scale_square.data(),
                  static_cast<int>(weight_inv_scale_square.size()));
  if (has_bias) {
    code->CodeArray("bias_inv_scale_square", bias_inv_scale_square.data(),
                    static_cast<int>(bias_inv_scale_square.size()));
  }
  *code << "    MatMulParameter matmul_param;\n";
  *code << "    memset(&matmul_param, 0, sizeof(MatMulParameter));\n";
  *code << "    matmul_param.has_bias_ = " << (has_bias ? "true" : "false") << ";\n";
  *code << "    matmul_param.a_transpose_ = " << (param_->a_transpose_ ? "true" : "false") << ";\n";
  *code << "    matmul_param.b_transpose_ = " << (param_->b_transpose_ ? "true" : "false") << ";\n";
  *code << "    matmul_param.row_ = " << param_->row_ << ";\n";
  *code << "    matmul_param.col_ = " << param_->col_ << ";\n";
  *code << "    matmul_param.deep_ = " << param_->deep_ << ";\n";

  const size_t tile_size = training_memory_->param_grad.tile_size;
  const size_t tile_dw_elems = tile_size * static_cast<size_t>(param_->deep_);
  const size_t tile_db_elems = has_bias ? tile_size : 0;
  *code << "    for (int i = 0; i < " << input_tensor_->ElementsNum() << "; ++i) {\n";
  *code << "      " << dx_addr << "[i] = 0.0f;\n";
  *code << "    }\n";
  *code << "    const int tile_size = " << tile_size << ";\n";
  *code << "    for (int out_col = 0; out_col < " << param_->col_ << "; out_col += tile_size) {\n";
  *code << "      const int cur_tile_size = MSMIN(tile_size, " << param_->col_ << " - out_col);\n";
  *code << "      for (int i = 0; i < " << tile_dw_elems << "; ++i) {\n";
  *code << "        " << dw_addr << "[i] = 0.0f;\n";
  *code << "      }\n";
  if (has_bias) {
    *code << "      for (int i = 0; i < " << tile_db_elems << "; ++i) {\n";
    *code << "        " << db_addr << "[i] = 0.0f;\n";
    *code << "      }\n";
  }
  code->CodeFunction("MatMulInt8GradOutColTile", dy_addr, input_addr, weight_addr, "&matmul_param", "effective_scale",
                     quant_.input_.zp_, "out_col", "cur_tile_size", dx_addr, dw_addr, has_bias ? db_addr : "NULL");
  code->CodeFunction(
    "SgdMomentumUpdateInt8", "((int8_t *)" + weight_addr + " + out_col * " + std::to_string(param_->deep_) + ")",
    momentum_addr + " + out_col * " + std::to_string(param_->deep_), dw_addr, "weight_inv_scale_square + out_col",
    "cur_tile_size", param_->deep_, Configurator::GetInstance()->train_param().learning_rate,
    Configurator::GetInstance()->train_param().momentum);
  if (has_bias) {
    const std::string bias_momentum_addr = momentum_addr + " + " + std::to_string(filter_tensor_->ElementsNum());
    code->CodeFunction("SgdMomentumUpdateInt32", "((int32_t *)" + bias_addr + " + out_col)",
                       bias_momentum_addr + " + out_col", db_addr, "bias_inv_scale_square + out_col", "cur_tile_size",
                       1, Configurator::GetInstance()->train_param().learning_rate,
                       Configurator::GetInstance()->train_param().momentum);
  }
  *code << "    }\n";
  return RET_OK;
}

int MatMulBaseInt8Coder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  Collect(context,
          {
            "nnacl_c/int8_grad/matmul_grad_int8.h",
            "nnacl_c/int8_grad/sgd_int8.h",
          },
          {
            "matmul_grad_int8.c",
            "sgd_int8.c",
          });

  std::string memory_code;
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlanCode(&memory_code), "build matmul training memory plan code failed.");
  NNaclInt8Serializer code;
  code << memory_code;
  MS_CHECK_RET_CODE(DoTrainingTileCode(&code), "do matmul training code failed.");
  context->AppendCode(code.str());
  return RET_OK;
}

int MatMulBaseInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/common_func.h",
            "nnacl_c/int8/common_func_int8.h",
            "nnacl_c/intrinsics/ms_dcache_prefetch_instructions.h",
            "nnacl_c/int8/matmul_int8.h",
            "nnacl_c/int8/fixed_point.h",
            "nnacl_c/int8/relux_int8.h",
            "wrapper/int8/matmul_int8_wrapper.h",
          },
          {
            "common_func.c",
            "common_func_int8.c",
            "ms_dcache_prefetch_instructions.c",
            "matmul_int8.c",
            "fixed_point.c",
            "relux_int8.c",
            "matmul_int8_wrapper.c",
          });
  NNaclInt8Serializer init_code, code;
  size_t w_buf_size = 0;
  auto filter_tensor_name = MemoryAllocator::GetInstance()->GetRuntimeAddr(filter_tensor_);
  std::string bias_ptr_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(bias_tensor_);
  bias_ptr_str = (bias_ptr_str == "") ? "NULL" : bias_ptr_str;
  if ((target_ != kCortex_M) && (target_ != kRiscV)) {
    if (param_->b_const_) {
      init_code.CodeBufferOffsetExpression(weight_bias_sums_, context->weight_name(), context->weight_offset_name(),
                                           context->weight_size_name(), weight_bias_sums_size_);
      init_code.CodeBufferOffsetExpression(pack_b_ptr_, context->weight_name(), context->weight_offset_name(),
                                           context->weight_size_name(), b_pack_ptr_size_);
      w_buf_size += weight_bias_sums_size_ + b_pack_ptr_size_;
      init_code.CodeArray("init_filter_zp", quant_.filter_zp_, weight_quant_num_, false);
      init_code.CodeFunction("InitInt8MatrixB", filter_tensor_name, weight_bias_sums_, pack_b_ptr_, param_->batch,
                             param_->deep_, param_->col_, param_->col_align_, param_->deep_16_, quant_.input_.zp_,
                             "init_filter_zp", bias_ptr_str, param_->b_transpose_, filter_per_channel_);
    } else {
      code.CodeArray("init_filter_zp", quant_.filter_zp_, weight_quant_num_, false);
      code.CodeFunction("InitInt8MatrixB", filter_tensor_name, weight_bias_sums_, pack_b_ptr_, param_->batch,
                        param_->deep_, param_->col_, param_->col_align_, param_->deep_16_, quant_.input_.zp_,
                        "init_filter_zp", bias_ptr_str, param_->b_transpose_, filter_per_channel_);
    }
  }
  if (UseOnlineWeightBiasSums()) {
    CalcWeightBiasSumsMatrixBOnline(filter_tensor_name, bias_ptr_str, code);
    if (target_ == kRiscV && !param_->b_transpose_ && repacked_b_ptr_ != nullptr) {
      // Online variable weight: repack [batch, deep, col] -> [batch, col, deep] at runtime per inference.
      code.CodeFunction("RepackWeight", filter_tensor_name, repacked_b_ptr_, param_->batch, param_->deep_,
                        param_->col_);
    }
  }
  DoBatchCode(&code);

  MS_LOG(DEBUG) << "FullConnectionInt8Coder has been called";
  context->AppendInitCode(init_code.str());
  context->AppendCode(code.str());
  context->AppendInitWeightSizeCode(w_buf_size);
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
