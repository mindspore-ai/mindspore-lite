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

#include "src/litert/kernel/cpu/int8/cumsum_int8_cpu_kernel.h"
#include <climits>
#include <cstdint>
#include "include/errorcode.h"
#include "nnacl_c/int8/quantize.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_NO_CHANGE;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_CumSum;

namespace mindspore::kernel {
namespace {
int CumsumInt8Launch(void *cdata, int task_id, float, float) {
  if (cdata == nullptr) {
    MS_LOG(ERROR) << "cdata is nullptr.";
    return RET_NULL_PTR;
  }
  auto kernel = reinterpret_cast<CumSumInt8CPUKernel *>(cdata);
  return kernel->DoCumsum(task_id);
}
}  // namespace

int CumSumInt8CPUKernel::ReadAxis() {
  CHECK_LESS_RETURN(in_tensors_.size(), kInputSize1);
  auto axis_tensor = in_tensors_.at(SECOND_INPUT);
  CHECK_NULL_RETURN(axis_tensor);
  // During quantizer calibration, Build() calls Prepare()/ReSize() before feeding input data,
  // so axis data can be null. Defer to Run() which will call ReSize() again with actual data.
  if (axis_tensor->data() == nullptr) {
    return RET_NO_CHANGE;
  }
  MS_CHECK_TRUE_MSG(axis_tensor->ElementsNum() == 1, RET_ERROR, "Cumsum axis should contain one element.");
  // ONNX converter normalizes int64/int32 axis inputs to int32 before runtime execution.
  // Keep this check to fail fast if that dtype adjustment is bypassed or disabled.
  MS_CHECK_TRUE_MSG(axis_tensor->data_type() == kNumberTypeInt || axis_tensor->data_type() == kNumberTypeInt32,
                    RET_ERROR,
                    "Cumsum axis should be int32 after dtype conversion, but got " << axis_tensor->data_type());
  param_->axis_ = static_cast<int>(reinterpret_cast<int32_t *>(axis_tensor->data())[0]);
  return RET_OK;
}

int CumSumInt8CPUKernel::InitQuantArgs() {
  auto input_tensor = in_tensors_.at(kInputIndex);
  auto output_tensor = out_tensors_.at(kOutputIndex);
  CHECK_NULL_RETURN(input_tensor);
  CHECK_NULL_RETURN(output_tensor);
  auto input_quant_params = input_tensor->quant_params();
  auto output_quant_params = output_tensor->quant_params();
  MS_CHECK_TRUE_MSG(!input_quant_params.empty(), RET_ERROR, "Cumsum input quant params is empty.");
  MS_CHECK_TRUE_MSG(!output_quant_params.empty(), RET_ERROR, "Cumsum output quant params is empty.");

  const auto &input_quant = input_quant_params.front();
  const auto &output_quant = output_quant_params.front();
  MS_CHECK_TRUE_MSG(input_quant.scale > 0, RET_ERROR, "Cumsum input quant scale should be greater than 0.");
  MS_CHECK_TRUE_MSG(output_quant.scale > 0, RET_ERROR, "Cumsum output quant scale should be greater than 0.");
  quant_arg_.input_zp_ = input_quant.zeroPoint;
  quant_arg_.output_zp_ = output_quant.zeroPoint;
  quant_arg_.output_activation_min_ = INT8_MIN;
  quant_arg_.output_activation_max_ = INT8_MAX;

  QuantizeRoundParameterWithDoublePrecision(input_quant.scale / output_quant.scale, &quant_arg_.multiplier_,
                                            &quant_arg_.left_shift_, &quant_arg_.right_shift_);
  return RET_OK;
}

int CumSumInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), kInputSize1);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  CHECK_NULL_RETURN(param_);
  if (InitQuantArgs() != RET_OK) {
    MS_LOG(ERROR) << "Init cumsum int8 quant args failed.";
    return RET_ERROR;
  }
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int CumSumInt8CPUKernel::ReSize() {
  auto input_tensor = in_tensors_.at(kInputIndex);
  CHECK_NULL_RETURN(input_tensor);
  MS_CHECK_TRUE_MSG(!input_tensor->shape().empty(), RET_ERROR, "Cumsum input rank should be greater than 0.");
  int ret = ReadAxis();
  if (ret == RET_NO_CHANGE) {
    return RET_OK;
  }
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Read cumsum axis failed.";
    return RET_ERROR;
  }

  int rank = static_cast<int>(input_tensor->shape().size());
  if (param_->axis_ < 0) {
    param_->axis_ += rank;
  }
  if (param_->axis_ < 0 || param_->axis_ >= rank) {
    MS_LOG(ERROR) << "axis " << param_->axis_ << " error.";
    return RET_ERROR;
  }

  outer_dim_ = 1;
  for (int i = 0; i < param_->axis_; ++i) {
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(outer_dim_, input_tensor->shape().at(i)), RET_ERROR, "mul overflow.");
    outer_dim_ *= input_tensor->shape().at(i);
  }
  axis_dim_ = input_tensor->shape().at(param_->axis_);
  inner_dim_ = 1;
  for (int i = param_->axis_ + 1; i < rank; ++i) {
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(inner_dim_, input_tensor->shape().at(i)), RET_ERROR, "mul overflow.");
    inner_dim_ *= input_tensor->shape().at(i);
  }
  MS_CHECK_FALSE(op_parameter_->thread_num_ == 0, RET_ERROR);
  unit_ = UP_DIV(outer_dim_, op_parameter_->thread_num_);
  return RET_OK;
}

int CumSumInt8CPUKernel::DoCumsum(int task_id) {
  auto input_data = reinterpret_cast<int8_t *>(in_tensors_.at(kInputIndex)->data());
  auto output_data = reinterpret_cast<int8_t *>(out_tensors_.at(kOutputIndex)->data());
  CHECK_NULL_RETURN(input_data);
  CHECK_NULL_RETURN(output_data);

  MS_CHECK_INT_MUL_NOT_OVERFLOW(task_id, unit_, RET_ERROR);
  int total_unit = task_id * unit_;
  MS_CHECK_INT_MUL_NOT_OVERFLOW(total_unit, axis_dim_, RET_ERROR);
  int total_axis_dim = total_unit * axis_dim_;
  MS_CHECK_INT_MUL_NOT_OVERFLOW(total_axis_dim, inner_dim_, RET_ERROR);
  int total_axis_inner_dim = total_axis_dim * inner_dim_;
  int outer_dim = MSMIN(outer_dim_ - unit_ * task_id, unit_);
  if (outer_dim <= 0) {
    return RET_OK;
  }

  auto input = input_data + total_axis_inner_dim;
  auto output = output_data + total_axis_inner_dim;
  if (param_->reverse_) {
    CumsumReverseInt8(input, output, outer_dim, axis_dim_, inner_dim_, param_->exclusive_, &quant_arg_);
  } else {
    CumsumInt8(input, output, outer_dim, axis_dim_, inner_dim_, param_->exclusive_, &quant_arg_);
  }
  return RET_OK;
}

int CumSumInt8CPUKernel::Run() {
  int ret = ReSize();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Cumsum ReSize fail in Run!";
    return ret;
  }
  ret = ParallelLaunch(this->ms_context_, CumsumInt8Launch, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Cumsum int8 launch failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_CumSum, LiteKernelCreator<CumSumInt8CPUKernel>)
}  // namespace mindspore::kernel
