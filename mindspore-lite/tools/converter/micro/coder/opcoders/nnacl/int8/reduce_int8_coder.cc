/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "coder/opcoders/nnacl/int8/reduce_int8_coder.h"
#include <vector>
#include <string>
#include "mindapi/base/types.h"
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "coder/opcoders/parallel.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_ReduceFusion;
namespace mindspore::lite::micro::nnacl {
int ReduceInt8Coder::CalReduceMeanQuantParam() {
  int shift;
  if (axes_hw_pattern_) {
    int reduce_num = input_tensor_->shape()[1] * input_tensor_->shape()[kTwo];
    bias_ = quant_arg_.out_zp_ - quant_arg_.in_zp_ * quant_arg_.in_scale_ / quant_arg_.out_scale_;
    double reciprocal = quant_arg_.in_scale_ / (quant_arg_.out_scale_ * reduce_num);
    QuantizeMultiplierSmallerThanOne(reciprocal, &reduce_mean_quant_param_.multiplier_, &shift);
    reduce_mean_quant_param_.left_shift_ = shift < 0 ? -shift : 0;
    reduce_mean_quant_param_.right_shift_ = shift > 0 ? shift : 0;
  } else {
    for (int i = 0; i < num_axes_; ++i) {
      auto axis = axes_[i];
      std::vector<int> in_shape = input_tensor_->shape();
      if (static_cast<int>(in_shape.size()) - 1 < axis) {
        MS_LOG(ERROR) << "input tensor shape is invalid";
        return RET_ERROR;
      }
      double reciprocal = 1.0 / in_shape.at(axis);
      auto *qm = new (std::nothrow) QuantMulArg;
      MS_CHECK_PTR(qm);
      QuantizeMultiplierSmallerThanOne(reciprocal, &qm->multiplier_, &shift);
      qm->left_shift_ = shift < 0 ? -shift : 0;
      qm->right_shift_ = shift > 0 ? shift : 0;
      mean_multipliers_.push_back(qm);
    }
  }
  return RET_OK;
}

int ReduceInt8Coder::CalReduceProdQuantParam() {
  int shift;
  for (int i = 0; i < num_axes_; ++i) {
    int axis = axes_[i];
    std::vector<int> in_shape = input_tensors_.at(kInputIndex)->shape();
    if (static_cast<int>(in_shape.size()) - 1 < axis) {
      MS_LOG(ERROR) << "input tensor shape is invalid";
      return RET_ERROR;
    }
    int axis_size = in_shape.at(axis);
    double prod_multiplier = std::pow(quant_arg_.in_scale_, axis_size - 1);
    auto *qm = new (std::nothrow) QuantMulArg;
    MS_CHECK_PTR(qm);
    QuantizeMultiplierSmallerThanOne(prod_multiplier, &qm->multiplier_, &shift);
    qm->left_shift_ = shift < 0 ? -shift : 0;
    qm->right_shift_ = shift > 0 ? shift : 0;
    prod_multipliers_.push_back(qm);
  }
  return RET_OK;
}

int ReduceInt8Coder::CalReduceSumSquareQuantParam() {
  int shift;
  for (int i = 0; i < num_axes_ - 1; ++i) {
    auto *qm = new (std::nothrow) QuantMulArg;
    MS_CHECK_PTR(qm);
    double sum_square_multiplier = quant_arg_.in_scale_;
    QuantizeMultiplierSmallerThanOne(sum_square_multiplier, &qm->multiplier_, &shift);
    qm->left_shift_ = shift < 0 ? -shift : 0;
    qm->right_shift_ = shift > 0 ? shift : 0;
    sum_square_multipliers_.push_back(qm);
  }
  // for last num_axes
  auto *qm = new (std::nothrow) QuantMulArg;
  MS_CHECK_PTR(qm);
  double sum_square_multiplier = quant_arg_.in_scale_ * (quant_arg_.in_scale_ / quant_arg_.out_scale_);
  QuantizeMultiplierSmallerThanOne(sum_square_multiplier, &qm->multiplier_, &shift);
  qm->left_shift_ = shift < 0 ? -shift : 0;
  qm->right_shift_ = shift > 0 ? shift : 0;
  sum_square_multipliers_.push_back(qm);
  return RET_OK;
}

int ReduceInt8Coder::CalculateQuantArgs() {
  LiteQuantParam input_quant = input_tensor_->quant_params().at(0);
  LiteQuantParam output_quant = output_tensor_->quant_params().at(0);
  quant_arg_.in_scale_ = input_quant.scale;
  quant_arg_.in_zp_ = input_quant.zeroPoint;
  quant_arg_.out_scale_ = output_quant.scale;
  quant_arg_.out_zp_ = output_quant.zeroPoint;
  const double input_output_multiplier = quant_arg_.in_scale_ / quant_arg_.out_scale_;
  int shift;
  QuantizeMultiplierSmallerThanOne(input_output_multiplier, &quant_arg_.in_out_multiplier_, &shift);
  quant_arg_.in_out_left_shift_ = shift < 0 ? -shift : 0;
  quant_arg_.in_out_right_shift_ = shift > 0 ? shift : 0;
  MS_CHECK_TRUE(num_axes_ < MAX_SHAPE_SIZE, "the number of axes should be less the max num");
  int ret = RET_OK;
  MS_LOG(INFO) << "Reduce mode currently is: " << mode_;
  switch (mode_) {
    case static_cast<int>(schema::ReduceMode_ReduceSum):
    case static_cast<int>(schema::ReduceMode_ReduceMax):
    case static_cast<int>(schema::ReduceMode_ReduceMin):
      break;
    case static_cast<int>(schema::ReduceMode_ReduceMean):
      ret = CalReduceMeanQuantParam();
      break;
    case static_cast<int>(schema::ReduceMode_ReduceProd):
      ret = CalReduceProdQuantParam();
      break;
    case static_cast<int>(schema::ReduceMode_ReduceSumSquare):
      ret = CalReduceSumSquareQuantParam();
      break;
    case static_cast<int>(schema::ReduceMode_ReduceL2):
    case static_cast<int>(schema::ReduceMode_ReduceL1):
      ret = RET_OK;
      break;
    case static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum):
    case static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum_Exp):
      // Hybrid fp32 path: only basic in/out quant params are needed.
      ret = RET_OK;
      break;
    default:
      ret = RET_ERROR;
      MS_LOG(ERROR) << "Reduce mode not currently supported: " << mode_;
      break;
  }
  return ret;
}

int ReduceInt8Coder::MallocTmpBuffer() {
  data_buffers_.clear();
  if (num_axes_ != static_cast<int>(buffer_sizes_.size())) {
    MS_LOG(ERROR) << "num_axes_ size is invalid";
    return RET_ERROR;
  }
  for (auto buffer_size : buffer_sizes_) {
    auto *buffer =
      static_cast<int32_t *>(allocator_->Malloc(kNumberTypeInt32, buffer_size * sizeof(int32_t), kWorkspace));
    MS_CHECK_PTR(buffer);
    data_buffers_.emplace_back(buffer);
  }
  return RET_OK;
}

void ReduceInt8Coder::GetQuantArgs(size_t index) {
  if (index > static_cast<size_t>(num_axes_)) {
    MS_LOG(ERROR) << "index is invalid, beyond num_axes_";
    return;
  }
  if (mode_ == static_cast<int>(schema::ReduceMode_ReduceMean)) {
    quant_arg_.mean_multiplier_ = mean_multipliers_.at(index)->multiplier_;
    quant_arg_.mean_left_shift_ = mean_multipliers_.at(index)->left_shift_;
    quant_arg_.mean_right_shift_ = mean_multipliers_.at(index)->right_shift_;
  }
  if (mode_ == static_cast<int>(schema::ReduceMode_ReduceProd)) {
    quant_arg_.prod_multiplier_ = prod_multipliers_.at(index)->multiplier_;
    quant_arg_.prod_left_shift_ = prod_multipliers_.at(index)->left_shift_;
    quant_arg_.prod_right_shift_ = prod_multipliers_.at(index)->right_shift_;
  }

  if (mode_ == static_cast<int>(schema::ReduceMode_ReduceSumSquare)) {
    quant_arg_.sum_square_multiplier_ = sum_square_multipliers_.at(index)->multiplier_;
    quant_arg_.sum_square_left_shift_ = sum_square_multipliers_.at(index)->left_shift_;
    quant_arg_.sum_square_right_shift_ = sum_square_multipliers_.at(index)->right_shift_;
  }
}

int ReduceInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_RET_CODE(ReduceBaseCoder::Init(), "Init failed");
  // Detect LogSum / LogSumExp up front: these run a hybrid fp32 path
  // (Dequantize → ExpFp32 → ReduceSum → ElementLog → Quantize) because
  // exp/log cannot be represented in int8 domain.
  if (mode_ == static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum) ||
      mode_ == static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum_Exp)) {
    is_log_mode_ = true;
    if (mode_ == static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum_Exp)) {
      is_exp_log_mode_ = true;
    }
  }
  // Detect L1 / L2 norm: these run a hybrid fp32 path because abs/sqrt
  // cannot be represented correctly in int8 quantized domain.
  if (mode_ == static_cast<int>(schema::ReduceMode_ReduceL1) ||
      mode_ == static_cast<int>(schema::ReduceMode_ReduceL2)) {
    is_hybrid_norm_mode_ = true;
  }
  // if axes = [1,2] or [2,1], pattern=true
  bool pattern = false;
  if (num_axes_ == kTwo) {
    const int axis1 = axes_[0];
    const int axis2 = axes_[1];
    if ((axis1 + axis2 == kThree) && (axis1 != 0 && axis1 != kThree)) {
      pattern = true;
    }
  }
  if (input_tensor_->shape().size() == DIMENSION_4D && pattern &&
      mode_ == static_cast<int>(schema::ReduceMode_ReduceMean)) {
    axes_hw_pattern_ = true;
  }
  std::vector<int> in_shape = input_tensor_->shape();
  MS_CHECK_RET_CODE(ReduceBaseCoder::ReSize(), "ReSize failed");
  if (!in_shape.empty()) {
    this->valid_shape_ = true;
  } else {
    this->valid_shape_ = false;
  }
  if (!is_log_mode_ && !is_hybrid_norm_mode_) {
    switch (mode_) {
      case static_cast<int>(schema::ReduceMode_ReduceMean): {
        reducer_ = "ReduceMeanInt8";
        last_reducer_ = "ReduceMeanLastAxis";
        break;
      }
      case static_cast<int>(schema::ReduceMode_ReduceSum): {
        reducer_ = "ReduceSumInt8";
        last_reducer_ = "ReduceSumLastAxis";
        break;
      }
      case static_cast<int>(schema::ReduceMode_ReduceMax): {
        reducer_ = "ReduceMaxInt8";
        last_reducer_ = "ReduceMaxLastAxis";
        break;
      }
      case static_cast<int>(schema::ReduceMode_ReduceMin): {
        reducer_ = "ReduceMinInt8";
        last_reducer_ = "ReduceMinLastAxis";
        break;
      }
      case static_cast<int>(schema::ReduceMode_ReduceProd): {
        reducer_ = "ReduceProdInt8";
        last_reducer_ = "ReduceProdLastAxis";
        break;
      }
      case static_cast<int>(schema::ReduceMode_ReduceSumSquare): {
        reducer_ = "ReduceSumSquareInt8";
        last_reducer_ = "ReduceSumSquareLastAxis";
        break;
      }
      default:
        MS_LOG(ERROR) << "Reduce unsupported reduce mode" << mode_;
        return RET_ERROR;
    }
  }
  MS_CHECK_RET_CODE(CalculateQuantArgs(), "CalculateQuantArgs failed");
  if (is_log_mode_ || is_hybrid_norm_mode_) {
    MS_CHECK_RET_CODE(MallocLogReduceTmpBuffer(), "MallocLogReduceTmpBuffer failed");
    return RET_OK;
  }
  if (axes_hw_pattern_) {
    nchw_in_data_ = static_cast<int8_t *>(
      allocator_->Malloc(kNumberTypeInt8, sizeof(int8_t) * input_tensor_->ElementsNum(), kWorkspace));
    MS_CHECK_PTR(nchw_in_data_);
  } else {
    MS_CHECK_RET_CODE(MallocTmpBuffer(), "MallocTmpBuffer failed");
    begin_src_data_ = static_cast<int32_t *>(
      allocator_->Malloc(kNumberTypeInt32, sizeof(int32_t) * input_tensor_->ElementsNum(), kWorkspace));
    MS_CHECK_PTR(begin_src_data_);
  }
  return RET_OK;
}

int ReduceInt8Coder::DoCode(CoderContext *const context) {
  if (is_log_mode_) {
    return DoCodeLogReduce(context);
  }
  if (is_hybrid_norm_mode_) {
    return DoCodeNormReduce(context);
  }
  NNaclInt8Serializer code;
  if (axes_hw_pattern_) {
    Collect(context,
            {
              "nnacl_c/int8/pack_int8.h",
              "nnacl_c/int8/reduce_int8.h",
            },
            {
              "pack_int8.c",
              "reduce_int8.c",
              "fixed_point.c",
            });
    std::string input_origin = allocator_->GetRuntimeAddr(input_tensor_);
    std::string input_nchw = allocator_->GetRuntimeAddr(nchw_in_data_);
    std::string output = allocator_->GetRuntimeAddr(output_tensor_);
    auto in_shape = input_tensor_->shape();
    int n = in_shape.at(C0NUM);
    int h = in_shape.at(C1NUM);
    int w = in_shape.at(C2NUM);
    int plane = h * w;
    int c = in_shape.at(C3NUM);
    code.CodeFunction("PackNHWCToNCHWInt8", input_origin, input_nchw, n, plane, c);
    std::string quant_param = "quant_param";
    code.CodeStruct(quant_param, reduce_mean_quant_param_);
    code.CodeFunction("ReduceMeanHW", n, plane, c, c, input_nchw, output, quant_param, bias_);
  } else {
    Collect(context,
            {
              "nnacl_c/int8/reduce_int8.h",
            },
            {
              "reduce_int8.c",
              "fixed_point.c",
            });
    std::string src_addr = allocator_->GetRuntimeAddr(input_tensor_);
    std::string dst_addr;
    std::string begin_src_data_src = allocator_->GetRuntimeAddr(begin_src_data_);

    code << "int *begin_data = (int *)(" << begin_src_data_src << ");\n";
    code << "int8_t *ori_data = (int8_t *)(" << src_addr << ");\n";
    code << "for (int i = 0; i < " << input_tensor_->ElementsNum() << "; ++i) {\n"
         << "    begin_data[i] = (int)ori_data[i];\n"
         << "  }\n";
    for (int i = 0; i < num_axes_; ++i) {
      GetQuantArgs(i);
      std::string quant_arg_i = "quant_arg_" + std::to_string(i);
      std::string ptr_quan_arg_i = "&" + quant_arg_i;
      code.CodeStruct(quant_arg_i, quant_arg_);
      if (i != num_axes_ - 1) {
        is_last_axis = false;
        dst_addr = allocator_->GetRuntimeAddr(data_buffers_.at(i));
      } else {
        is_last_axis = true;
        dst_addr = allocator_->GetRuntimeAddr(output_tensor_);
      }
      outer_size_ = outer_sizes_.at(i);
      inner_size_ = inner_sizes_.at(i);
      axis_size_ = axis_sizes_.at(i);
      if (!is_last_axis) {
        code.CodeFunction(reducer_, outer_size_, inner_size_, axis_size_, begin_src_data_src, dst_addr, ptr_quan_arg_i,
                          kDefaultTaskId, thread_num_);
      } else {
        code.CodeFunction(last_reducer_, outer_size_, inner_size_, axis_size_, begin_src_data_src, dst_addr,
                          ptr_quan_arg_i, kDefaultTaskId, thread_num_);
      }
      begin_src_data_src = dst_addr;
    }
  }
  context->AppendCode(code.str());
  return RET_OK;
}

int ReduceInt8Coder::MallocLogReduceTmpBuffer() {
  float_data_buffers_.clear();
  if (num_axes_ != static_cast<int>(buffer_sizes_.size())) {
    MS_LOG(ERROR) << "num_axes_ size is invalid";
    return RET_ERROR;
  }
  // fp32 buffer for dequantized input
  float_begin_src_ = static_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat32, sizeof(float) * input_tensor_->ElementsNum(), kWorkspace));
  MS_CHECK_PTR(float_begin_src_);
  // fp32 buffer for exp(input) (LogSumExp only)
  if (is_exp_log_mode_) {
    float_exp_buf_ = static_cast<float *>(
      allocator_->Malloc(kNumberTypeFloat32, sizeof(float) * input_tensor_->ElementsNum(), kWorkspace));
    MS_CHECK_PTR(float_exp_buf_);
  }
  // fp32 buffers for intermediate reductions (all but last axis)
  for (auto buffer_size : buffer_sizes_) {
    auto *buf = static_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, sizeof(float) * buffer_size, kWorkspace));
    MS_CHECK_PTR(buf);
    float_data_buffers_.emplace_back(buf);
  }
  // fp32 buffer for the final reduce output (before ElementLog / Quantize)
  float_output_buf_ = static_cast<float *>(
    allocator_->Malloc(kNumberTypeFloat32, sizeof(float) * output_tensor_->ElementsNum(), kWorkspace));
  MS_CHECK_PTR(float_output_buf_);
  return RET_OK;
}
int ReduceInt8Coder::DoCodeLogReduce(CoderContext *const context) {
  NNaclInt8Serializer code;
  // Hybrid path: int8 → fp32 (Dequantize) → [ExpFp32] → ReduceSum → ElementLog → fp32 → int8 (Quantize).
  Collect(context,
          {
            "nnacl_c/int8/quantize.h",
            "nnacl_c/fp32/reduce_fp32.h",
            "nnacl_c/fp32/arithmetic_self_fp32.h",
            "nnacl_c/fp32/exp_fp32.h",
          },
          {
            "quantize.c",
            "reduce_fp32.c",
            "arithmetic_self_fp32.c",
            "exp_fp32.c",
            "fixed_point.c",
          });

  std::string src_int8 = allocator_->GetRuntimeAddr(input_tensor_);
  std::string fp32_in = allocator_->GetRuntimeAddr(float_begin_src_);
  std::string fp32_out = allocator_->GetRuntimeAddr(float_output_buf_);
  std::string dst_int8 = allocator_->GetRuntimeAddr(output_tensor_);

  int input_count = input_tensor_->ElementsNum();
  int output_count = output_tensor_->ElementsNum();

  // Step 1: int8 → fp32
  code << "#define DEQUANT_INPUT_SIZE " << input_count << "\n";
  code.CodeFunction("Dequantize", src_int8, "DEQUANT_INPUT_SIZE", quant_arg_.in_scale_, quant_arg_.in_zp_, fp32_in);

  // Step 2 (LogSumExp only): exp(input)
  std::string reduce_src = fp32_in;
  if (is_exp_log_mode_) {
    std::string exp_buf = allocator_->GetRuntimeAddr(float_exp_buf_);
    code << "#define EXP_INPUT_SIZE " << input_count << "\n";
    code.CodeFunction("ExpFp32", fp32_in, exp_buf, "EXP_INPUT_SIZE");
    reduce_src = exp_buf;
  }

  // Step 3: fp32 ReduceSum across each axis (last axis writes to fp32_out)
  for (int i = 0; i < num_axes_; ++i) {
    std::string dst_addr;
    if (i != num_axes_ - 1) {
      dst_addr = allocator_->GetRuntimeAddr(float_data_buffers_.at(i));
    } else {
      dst_addr = fp32_out;
    }
    outer_size_ = outer_sizes_.at(i);
    inner_size_ = inner_sizes_.at(i);
    axis_size_ = axis_sizes_.at(i);
    code.CodeFunction("ReduceSum", outer_size_, inner_size_, axis_size_, reduce_src, dst_addr, 0, thread_num_);
    reduce_src = dst_addr;
  }

  // Step 4: log(reduce_sum)
  code << "#define LOG_OUTPUT_SIZE " << output_count << "\n";
  code.CodeFunction("ElementLog", fp32_out, fp32_out, "LOG_OUTPUT_SIZE");

  // Step 5: fp32 → int8
  code << "#define QUANT_OUTPUT_SIZE " << output_count << "\n";
  code.CodeFunction("Quantize", fp32_out, "QUANT_OUTPUT_SIZE", quant_arg_.out_scale_, quant_arg_.out_zp_, dst_int8);

  context->AppendCode(code.str());
  return RET_OK;
}

int ReduceInt8Coder::DoCodeNormReduce(CoderContext *const context) {
  // Hybrid path for L1/L2 norm: int8 → fp32 (Dequantize) → [ElementAbs] →
  // ReduceSum/ReduceL2Norm → fp32 → int8 (Quantize).
  // L1 (Reduce_L1): Dequantize → ElementAbs → ReduceSum → Quantize
  // L2 (Reduce_L2): Dequantize → ReduceL2Norm → Quantize
  NNaclInt8Serializer code;
  bool is_l1 = (mode_ == static_cast<int>(schema::ReduceMode_ReduceL1));

  Collect(context,
          {
            "nnacl_c/int8/quantize.h",
            "nnacl_c/fp32/reduce_fp32.h",
          },
          {
            "quantize.c",
            "reduce_fp32.c",
            "fixed_point.c",
          });
  if (is_l1) {
    Collect(context,
            {
              "nnacl_c/fp32/arithmetic_self_fp32.h",
            },
            {
              "arithmetic_self_fp32.c",
            });
  }

  std::string src_int8 = allocator_->GetRuntimeAddr(input_tensor_);
  std::string fp32_in = allocator_->GetRuntimeAddr(float_begin_src_);
  std::string fp32_out = allocator_->GetRuntimeAddr(float_output_buf_);
  std::string dst_int8 = allocator_->GetRuntimeAddr(output_tensor_);

  int input_count = input_tensor_->ElementsNum();
  int output_count = output_tensor_->ElementsNum();

  // Step 1: int8 → fp32
  code << "#define DEQUANT_INPUT_SIZE " << input_count << "\n";
  code.CodeFunction("Dequantize", src_int8, "DEQUANT_INPUT_SIZE", quant_arg_.in_scale_, quant_arg_.in_zp_, fp32_in);

  // Step 2 (L1 only): abs(input)
  std::string reduce_src = fp32_in;
  if (is_l1) {
    code << "#define ABS_INPUT_SIZE " << input_count << "\n";
    code.CodeFunction("ElementAbs", fp32_in, fp32_in, "ABS_INPUT_SIZE");
  }

  // Step 3: fp32 reduce across each axis
  const char *reduce_fn = is_l1 ? "ReduceSum" : "ReduceL2Norm";
  for (int i = 0; i < num_axes_; ++i) {
    std::string dst_addr;
    if (i != num_axes_ - 1) {
      dst_addr = allocator_->GetRuntimeAddr(float_data_buffers_.at(i));
    } else {
      dst_addr = fp32_out;
    }
    outer_size_ = outer_sizes_.at(i);
    inner_size_ = inner_sizes_.at(i);
    axis_size_ = axis_sizes_.at(i);
    code << "#define REDUCE_OUTER " << outer_size_ << "\n"
         << "#define REDUCE_INNER " << inner_size_ << "\n"
         << "#define REDUCE_AXIS " << axis_size_ << "\n";
    code.CodeFunction(reduce_fn, "REDUCE_OUTER", "REDUCE_INNER", "REDUCE_AXIS", reduce_src, dst_addr, 0, thread_num_);
    reduce_src = dst_addr;
  }

  // Step 4: fp32 → int8
  code << "#define QUANT_OUTPUT_SIZE " << output_count << "\n";
  code.CodeFunction("Quantize", fp32_out, "QUANT_OUTPUT_SIZE", quant_arg_.out_scale_, quant_arg_.out_zp_, dst_int8);

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ReduceFusion, CPUOpCoderCreator<ReduceInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
