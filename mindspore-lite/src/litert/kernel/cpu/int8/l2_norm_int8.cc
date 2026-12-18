/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/cpu/int8/l2_norm_int8.h"
#include <algorithm>
#include <cmath>
#include "src/litert/allocator_dispatch.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_L2NormalizeFusion;

namespace mindspore::kernel {
namespace {
bool IsSupportedL2NormInt8P(int p) { return p == Num1 || p == Num2 || p == 0; }
bool IsInt8ZeroPoint(int64_t zp) { return zp >= INT8_MIN && zp <= INT8_MAX; }
}  // namespace

const int kPrecisionQ15 = 15;
L2NormInt8CPUKernel::~L2NormInt8CPUKernel() {
  if (quant_param_ != nullptr) {
    MSLiteFree(quant_param_);
    quant_param_ = nullptr;
  }
}

int L2NormInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C1NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), C1NUM);
  CHECK_NULL_RETURN(in_tensors_[0]);
  CHECK_NULL_RETURN(out_tensors_[0]);
  if (in_tensors_[0]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[0]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input0 data_type is " << in_tensors_[0]->data_type() << ", output data_type is "
                  << out_tensors_[0]->data_type();
    return RET_ERROR;
  }
  lite::Tensor *input = in_tensors_.at(0);
  lite::Tensor *output = out_tensors_.at(0);
  MS_ASSERT(input);
  MS_ASSERT(output);

  quant_param_ = reinterpret_cast<L2NormQuantArg *>(MSLiteMalloc(sizeof(L2NormQuantArg)));
  if (quant_param_ == nullptr) {
    MS_LOG(ERROR) << "Malloc L2NormQuantArg for L2Norm int8 op failed!";
    return RET_ERROR;
  }
  const auto &input_params = input->quant_params();
  const auto &output_params = output->quant_params();
  MS_CHECK_TRUE_MSG(!input_params.empty(), RET_ERROR, "Input quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!output_params.empty(), RET_ERROR, "Output quant param cannot be empty.");

  quant_param_->in_.scale_ = static_cast<float>(input_params.front().scale);
  quant_param_->in_.zp_ = input_params.front().zeroPoint;
  quant_param_->out_.scale_ = static_cast<float>(output_params.front().scale);
  quant_param_->out_.zp_ = output_params.front().zeroPoint;
  if (!std::isfinite(quant_param_->in_.scale_) || quant_param_->in_.scale_ <= 0.0f ||
      !std::isfinite(quant_param_->out_.scale_) || quant_param_->out_.scale_ <= 0.0f ||
      quant_param_->in_.zp_ < INT8_MIN || quant_param_->in_.zp_ > INT8_MAX || quant_param_->out_.zp_ < INT8_MIN ||
      quant_param_->out_.zp_ > INT8_MAX) {
    MS_LOG(ERROR) << "L2Norm int8 op requires finite positive scales and int8 zero points.";
    return RET_ERROR;
  }
  float divisor = 128.0f * quant_param_->out_.scale_;
  if (!std::isfinite(divisor) || divisor <= 0.0f) {
    MS_LOG(ERROR) << "L2Norm int8 output quantization scale is out of range.";
    return RET_ERROR;
  }
  float multiplier_f = 1.0f / divisor;
  quant_param_->out_shift_ = kPrecisionQ15;
  if (multiplier_f > (float)INT_MAX / (1 << kPrecisionQ15)) {
    quant_param_->out_multiplier_ = INT_MAX;
  } else {
    quant_param_->out_multiplier_ = (int32_t)roundf(multiplier_f * (1 << kPrecisionQ15));
  }
  auto ret = ReSize();
  if (ret != RET_OK) {
    return ret;
  }
  return CheckInt8Contract();
}

int L2NormInt8CPUKernel::CheckInt8Contract() const {
  if (l2_norm_param_ == nullptr || quant_param_ == nullptr) {
    return RET_ERROR;
  }
  if (in_tensors_.empty() || in_tensors_[0] == nullptr) {
    return RET_ERROR;
  }
  const auto shape = in_tensors_[0]->shape();
  if (l2_norm_param_->axis_num_ != 1 || shape.empty() || l2_norm_param_->shape_num_ != shape.size()) {
    return RET_ERROR;
  }
  const int p = l2_norm_param_->p_;
  if (!IsSupportedL2NormInt8P(p)) {
    return RET_ERROR;
  }
  const int axis = l2_norm_param_->axis_[0];
  if (axis < 0 || axis >= static_cast<int>(shape.size()) || shape[axis] < 0) {
    return RET_ERROR;
  }
  if (shape[axis] == 0) {
    return RET_OK;
  }
  const int64_t zp = quant_param_->in_.zp_;
  if (!IsInt8ZeroPoint(zp)) {
    return RET_ERROR;
  }
  const int64_t max_diff =
    std::max(std::llabs(static_cast<int64_t>(INT8_MIN) - zp), std::llabs(static_cast<int64_t>(INT8_MAX) - zp));
  const int64_t elements = shape[axis];
  const int64_t max_norm = (p == Num2 || p == 0) ? max_diff * max_diff * elements : max_diff * elements;
  if (max_norm > INT32_MAX) {
    MS_LOG(ERROR) << "L2Norm int8 reduction size " << elements << " can overflow the fixed-point accumulator.";
    return RET_ERROR;
  }
  return RET_OK;
}

int L2NormInt8Run(void *cdata, int task_id, float, float) {
  auto kernel = reinterpret_cast<L2NormInt8CPUKernel *>(cdata);
  auto ret = kernel->DoExecute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "L2NormInt8Run task id " << task_id << " failed.";
    return ret;
  }
  return lite::RET_OK;
}

int L2NormInt8CPUKernel::Run() {
  if (CheckInt8Contract() != RET_OK) {
    MS_LOG(ERROR) << "L2Norm int8 contract is not satisfied.";
    return RET_ERROR;
  }
  auto ret = ParallelLaunch(this->ms_context_, L2NormInt8Run, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "L2Norm error: error_code[" << ret << "]";
  }
  return ret;
}

int L2NormInt8CPUKernel::L2NormalizationInt8Run(int task_id) {
  auto input_tensor = static_cast<lite::Tensor *>(in_tensors().front());
  int8_t *input_data = static_cast<int8_t *>(in_tensors().front()->MutableData());
  CHECK_NULL_RETURN(input_data);
  MS_CHECK_TRUE_MSG(!input_tensor->shape().empty(), RET_ERROR, "Input shape of L2Norm is empty.");
  MS_CHECK_GT(input_tensor->shape().back(), 0, RET_ERROR);
  MS_CHECK_GT(input_tensor->ElementsNum(), 0, RET_ERROR);
  int8_t *output_data = static_cast<int8_t *>(out_tensors().front()->MutableData());
  CHECK_NULL_RETURN(output_data);
  int outer_size = input_tensor->ElementsNum() / input_tensor->shape().back();
  int stride = UP_DIV(outer_size, op_parameter_->thread_num_);
  if (INT_MUL_OVERFLOW(task_id, stride)) {
    MS_LOG(ERROR) << "int mul overflow.";
    return RET_ERROR;
  }
  int begin = task_id * stride;
  int end = MSMIN(begin + stride, outer_size);
  return L2NormalizationInt8(input_data, output_data, l2_norm_param_, quant_param_, begin, end);
}

int L2NormInt8CPUKernel::L2NormalizationWithAxisInt8Run(int task_id) {
  auto input_tensor = static_cast<lite::Tensor *>(in_tensors().front());
  int8_t *input_data = static_cast<int8_t *>(in_tensors().front()->MutableData());
  CHECK_NULL_RETURN(input_data);
  CHECK_EQUAL_RETURN(out_tensors().size(), 0);
  int8_t *output_data = static_cast<int8_t *>(out_tensors().front()->MutableData());
  CHECK_NULL_RETURN(output_data);
  int target_axis = l2_norm_param_->axis_[0];
  if (target_axis < 0 || target_axis >= static_cast<int>(input_tensor->shape().size())) {
    MS_LOG(ERROR) << "L2NormInt8 invalid target_axis: " << target_axis
                  << ", shape size: " << input_tensor->shape().size();
    return RET_ERROR;
  }
  int axis_size = input_tensor->shape()[target_axis];
  int left_size = 1;
  for (int i = 0; i < target_axis; ++i) {
    left_size *= input_tensor->shape()[i];
  }
  int stride = 1;
  for (int i = target_axis + 1; i < static_cast<int>(l2_norm_param_->shape_num_); ++i) {
    stride *= input_tensor->shape()[i];
  }
  int outer_size = left_size * stride;
  int unit = UP_DIV(outer_size, op_parameter_->thread_num_);
  if (INT_MUL_OVERFLOW(task_id, unit)) {
    MS_LOG(ERROR) << "int mul overflow.";
    return RET_ERROR;
  }
  int begin = task_id * unit;
  int end = MSMIN(begin + unit, outer_size);
  return L2NormalizationWithAxisInt8(input_data, output_data, l2_norm_param_, quant_param_, target_axis, axis_size,
                                     stride, left_size, begin, end);
}

int L2NormInt8CPUKernel::DoExecute(int task_id) {
  CHECK_LESS_RETURN(in_tensors().size(), C1NUM);
  CHECK_LESS_RETURN(out_tensors().size(), C1NUM);
  CHECK_EQUAL_RETURN(out_tensors().size(), 0);
  MS_ASSERT(l2_norm_param_);
  if (l2_norm_param_->axis_num_ == 1 && l2_norm_param_->axis_[0] == static_cast<int>(l2_norm_param_->shape_num_) - 1) {
    return L2NormalizationInt8Run(task_id);
  } else if (l2_norm_param_->axis_num_ == 1) {
    return L2NormalizationWithAxisInt8Run(task_id);
  } else {
    return RET_ERROR;
  }
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_L2NormalizeFusion, LiteKernelCreator<L2NormInt8CPUKernel>)
}  // namespace mindspore::kernel
