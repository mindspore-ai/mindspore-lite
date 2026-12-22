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

#include "src/litert/kernel/cpu/int8/pad_int8.h"
#include <cfloat>
#include <cmath>
#include "src/litert/kernel_registry.h"
#include "nnacl_c/op_base.h"
#include "src/litert/allocator_dispatch.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_NULL_PTR;
using mindspore::lite::RET_OK;

using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_PadFusion;
namespace mindspore::kernel {
namespace {
constexpr size_t kMirrorPadInputSize = 2;
constexpr int kPaddingsPerDim = 2;
bool IsValidInt8QuantArg(const lite::LiteQuantParam &quant_arg) {
  return std::isfinite(quant_arg.scale) && quant_arg.scale > 0.0f && quant_arg.zeroPoint >= INT8_MIN &&
         quant_arg.zeroPoint <= INT8_MAX;
}
}  // namespace

void PadInt8CPUKernel::FreeQuantParam() {
  if (pad_quant_arg_.in_quant_args_ != nullptr) {
    MSLiteFree(pad_quant_arg_.in_quant_args_);
    pad_quant_arg_.in_quant_args_ = nullptr;
  }
  if (pad_quant_arg_.out_quanr_args_ != nullptr) {
    MSLiteFree(pad_quant_arg_.out_quanr_args_);
    pad_quant_arg_.out_quanr_args_ = nullptr;
  }
  if (pad_quant_arg_.constant_value_ != nullptr) {
    MSLiteFree(pad_quant_arg_.constant_value_);
    pad_quant_arg_.constant_value_ = nullptr;
  }
}

int PadInt8CPUKernel::SetQuantParam() {
  auto *input_tensor = in_tensors_.at(kInputIndex);
  auto *out_tensor = out_tensors_.at(kOutputIndex);
  auto in_quant_arg = input_tensor->quant_params();
  auto out_quant_arg = out_tensor->quant_params();
  if (in_quant_arg.empty() || !IsValidInt8QuantArg(in_quant_arg.front()) || out_quant_arg.empty() ||
      !IsValidInt8QuantArg(out_quant_arg.front())) {
    MS_LOG(ERROR) << "Pad int8 op requires valid input and output quantization parameters.";
    return RET_ERROR;
  }
  float fp32_constant_value = 0.0f;
  if (in_tensors_.size() == Num3) {
    auto *constant_value_tensor = in_tensors_.at(THIRD_INPUT);
    CHECK_NULL_RETURN(constant_value_tensor);
    if (constant_value_tensor->data_type() != kNumberTypeInt8) {
      MS_LOG(ERROR) << "Pad int8 op requires an int8 constant value input.";
      return RET_ERROR;
    }
    const auto *raw_value = static_cast<const int8_t *>(constant_value_tensor->data());
    CHECK_NULL_RETURN(raw_value);
    const auto constant_value_quant_arg = constant_value_tensor->quant_params();
    if (constant_value_quant_arg.empty() || !IsValidInt8QuantArg(constant_value_quant_arg.front())) {
      MS_LOG(ERROR) << "Pad int8 op requires valid quantization parameters for the constant value input.";
      return RET_ERROR;
    }
    const int32_t const_value = *raw_value;
    fp32_constant_value =
      constant_value_quant_arg.front().scale * (const_value - constant_value_quant_arg.front().zeroPoint);
  } else {
    fp32_constant_value = pad_param_->constant_value_;
  }

  PadQuantArg *pad_quant_args = &pad_quant_arg_;
  pad_quant_args->in_quant_args_ = reinterpret_cast<QuantArg *>(MSLiteMalloc(sizeof(QuantArg)));
  if (pad_quant_args->in_quant_args_ == nullptr) {
    return RET_MEMORY_FAILED;
  }
  pad_quant_args->out_quanr_args_ = reinterpret_cast<QuantArg *>(MSLiteMalloc(sizeof(QuantArg)));
  if (pad_quant_args->out_quanr_args_ == nullptr) {
    FreeQuantParam();
    return RET_MEMORY_FAILED;
  }
  pad_quant_args->constant_value_ = reinterpret_cast<int8_t *>(MSLiteMalloc(sizeof(int8_t)));
  if (pad_quant_args->constant_value_ == nullptr) {
    FreeQuantParam();
    return RET_MEMORY_FAILED;
  }

  pad_quant_args->in_quant_args_->zp_ = in_quant_arg.front().zeroPoint;
  pad_quant_args->in_quant_args_->scale_ = in_quant_arg.front().scale;
  pad_quant_args->out_quanr_args_->zp_ = out_quant_arg.front().zeroPoint;
  pad_quant_args->out_quanr_args_->scale_ = out_quant_arg.front().scale;
  pad_quant_args->constant_value_[0] =
    QuantizeToInt8(fp32_constant_value, pad_quant_args->out_quanr_args_->scale_, pad_quant_args->out_quanr_args_->zp_);
  // for constant pad, there are two situations, set is_within_boundary flag to distinguish.
  // 1.pad constant_value in [input_min, input_max], such as input is (-127, -127) and pad value is -127
  // 2.pad constant_value not in [input_min, input_max], such as input is (-127, -127) and pad value is 128
  float input_min = pad_quant_args->in_quant_args_->scale_ * (INT8_MIN - pad_quant_args->in_quant_args_->zp_);
  float input_max = pad_quant_args->in_quant_args_->scale_ * (INT8_MAX - pad_quant_args->in_quant_args_->zp_);
  is_within_boundary_ = (fp32_constant_value >= input_min) && (fp32_constant_value <= input_max);

  // if pad constant_value in [input_min, input_max], input_quant_args should equal output_quant_args
  if (is_within_boundary_) {
    if (std::abs(pad_quant_args->in_quant_args_->scale_ - pad_quant_args->out_quanr_args_->scale_) > FLT_EPSILON ||
        pad_quant_args->in_quant_args_->zp_ != pad_quant_args->out_quanr_args_->zp_) {
      MS_LOG(ERROR) << "Pad int8 op : scale & zp of output and input must be equal.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int PadInt8CPUKernel::InitPadParam() {
  auto in_dims = in_tensors_.at(0)->shape();
  auto out_dims = out_tensors_.at(0)->shape();
  int ndims = static_cast<int>(in_dims.size());
  if (ndims <= 0 || ndims > COMM_SHAPE_SIZE || static_cast<int>(out_dims.size()) != ndims) {
    MS_LOG(ERROR) << "Pad int8 only supports 1 to " << COMM_SHAPE_SIZE << " dimensions with matching output rank.";
    return RET_ERROR;
  }

  int in[] = {1, 1, 1, 1};
  int out[] = {1, 1, 1, 1};

  for (int i = 0; i < ndims; i++) {
    in[COMM_SHAPE_SIZE - ndims + i] = in_dims[i];
    out[COMM_SHAPE_SIZE - ndims + i] = out_dims[i];
  }

  memcpy(in_dims_, in, COMM_SHAPE_SIZE * sizeof(int));
  memcpy(out_dims_, out, COMM_SHAPE_SIZE * sizeof(int));

  return RET_OK;
}

int PadInt8CPUKernel::ReSize() {
  int error_code = InitPadParam();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "InitPadParam failed. errorcode: " << error_code;
    return error_code;
  }
  return RET_OK;
}

int PadInt8CPUKernel::Prepare() {
  MS_CHECK_TRUE_RET(in_tensors_.size() == kInputSize1 || in_tensors_.size() == kInputSize2, RET_ERROR);
  MS_CHECK_TRUE_RET(out_tensors_.size() == 1, RET_ERROR);
  CHECK_NULL_RETURN(pad_param_);
  CHECK_NULL_RETURN(in_tensors_[0]);
  CHECK_NULL_RETURN(in_tensors_[1]);
  CHECK_NULL_RETURN(out_tensors_[0]);
  if (in_tensors_.size() == Num3) {
    CHECK_NULL_RETURN(in_tensors_[THIRD_INPUT]);
    CHECK_NULL_RETURN(in_tensors_[THIRD_INPUT]->data());
    MS_CHECK_TRUE_RET(in_tensors_[THIRD_INPUT]->data_type() == kNumberTypeInt8, RET_ERROR);
  }
  if (in_tensors_[0]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[0]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input0 data_type is " << in_tensors_[0]->data_type() << ", output data_type is "
                  << out_tensors_[0]->data_type();
    return RET_ERROR;
  }
  // param check, padding length must equal 2 * len(input_x)
  if (in_tensors_[kInputIndex]->shape().size() * 2 != static_cast<size_t>(pad_param_->padding_length)) {
    MS_LOG(ERROR) << "Input shape size not match padding length.";
    return RET_ERROR;
  }
  auto error_code = SetQuantParam();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SetQuantParam failed. errorcode: " << error_code;
    return error_code;
  }
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int PadInt8CPUKernel::RunImpl(int task_id) {
  CHECK_NULL_RETURN(in_data_);
  CHECK_NULL_RETURN(out_data_);
  CHECK_NULL_RETURN(out_dims_);
  return PadConstant4D(in_data_, out_data_, in_dims_, out_dims_, pad_param_->paddings_, task_id,
                       op_parameter_->thread_num_);
}

int PadInt8Impl(void *cdata, int task_id, float, float) {
  auto resize = reinterpret_cast<PadInt8CPUKernel *>(cdata);
  auto error_code = resize->RunImpl(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Resize Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadInt8CPUKernel::HandleMirrorPad() {
  auto ret = CopyPaddingFromInput();
  if (ret != RET_OK) {
    return ret;
  }
  ret = CheckPaddings(pad_param_->paddings_, COMM_SHAPE_SIZE, in_dims_, pad_param_->pad_mode_);
  if (ret != RET_OK) {
    return ret;
  }
  ret = CalculateStrides();
  if (ret != RET_OK) {
    return ret;
  }
  if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_REFLECT)) {
    mirror_offset_ = 1;
  } else if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_SYMMETRIC)) {
    mirror_offset_ = 0;
  } else {
    mirror_offset_ = -1;
  }
  return RET_OK;
}

int PadInt8CPUKernel::CalculateStrides() {
  in_strides[COMM_SHAPE_SIZE - 1] = 1;
  for (auto i = COMM_SHAPE_SIZE - 2; i >= 0; --i) {
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(in_dims_[i + 1], in_strides[i + 1]), RET_ERROR, "mul overflow");
    in_strides[i] = in_dims_[i + 1] * in_strides[i + 1];
  }
  for (auto i = 0; i < COMM_SHAPE_SIZE; ++i) {
    out_dims_[i] = in_dims_[i] + pad_param_->paddings_[i * 2] + pad_param_->paddings_[i * 2 + 1];
  }
  out_strides[COMM_SHAPE_SIZE - 1] = 1;
  for (auto i = COMM_SHAPE_SIZE - 2; i >= 0; --i) {
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(out_dims_[i + 1], out_strides[i + 1]), RET_ERROR, "mul overflow");
    out_strides[i] = out_dims_[i + 1] * out_strides[i + 1];
  }
  return RET_OK;
}

int PadInt8CPUKernel::ExtendPaddings(int *paddings, int length, const int *ori_paddings, int ori_length) const {
  if (paddings == nullptr || ori_paddings == nullptr) {
    return RET_NULL_PTR;
  }
  MS_CHECK_TRUE_MSG(length >= 0 && ori_length >= 0 && ori_length <= length && length <= MAX_PAD_SIZE, RET_ERROR,
                    "invalid paddings length");
  for (auto i = 0; i < length - ori_length; ++i) {
    paddings[i] = 0;
  }
  for (auto i = length - ori_length; i < length; ++i) {
    paddings[i] = ori_paddings[i - (length - ori_length)];
  }
  return RET_OK;
}

int PadInt8CPUKernel::RunMirrorPadImpl(int task_id) {
  auto input = in_tensors_.at(0);
  auto output = out_tensors_.at(0);
  auto in = reinterpret_cast<int8_t *>(input->MutableData());
  CHECK_NULL_RETURN(in);
  auto out = reinterpret_cast<int8_t *>(output->MutableData());
  CHECK_NULL_RETURN(out);

  MS_CHECK_FALSE_MSG(op_parameter_->thread_num_ == 0, RET_ERROR, "div zero");
  MS_CHECK_GT(output->ElementsNum(), 0, RET_ERROR);
  int unit = UP_DIV(output->ElementsNum(), op_parameter_->thread_num_);
  int begin = unit * task_id;
  int end = MSMIN(begin + unit, output->ElementsNum());
  MirrorPadInt8(in, out, in_dims_, mirror_offset_, in_strides, out_strides, pad_param_->paddings_, begin, end);
  return RET_OK;
}

int MirrorPadImplInt8(void *cdata, int task_id, float, float) {
  auto padKernel = reinterpret_cast<PadInt8CPUKernel *>(cdata);
  int error_code = padKernel->RunMirrorPadImpl(task_id);
  if (error_code != NNACL_OK) {
    MS_LOG(ERROR) << "Pad Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadInt8CPUKernel::CheckPaddings(const int *paddings, int length, const int *input_shape, int mode) {
  if (paddings == nullptr || input_shape == nullptr) {
    return RET_NULL_PTR;
  }
  std::string prefix = "For Pad ";
  if (mode == static_cast<int>(schema::PaddingMode_SYMMETRIC)) {
    prefix = "For Pad SYMMETRIC ";
  } else if (mode == static_cast<int>(schema::PaddingMode_REFLECT)) {
    prefix = "For Pad REFLECT ";
  }
  // padding width is unbounded: mirror indexing folds out-of-range positions by repeated
  // reflection (np.pad semantics, exact for any width, incl. pad >= dim and size-1 dims);
  // negative widths and empty input dims cannot be mirrored
  for (auto i = 0; i < length; ++i) {
    if (paddings[i * kPaddingsPerDim] < 0 || paddings[i * kPaddingsPerDim + 1] < 0 || input_shape[i] < 1) {
      MS_LOG(ERROR) << prefix << "paddings are invalid at dimension " << i << ": " << paddings[i * kPaddingsPerDim]
                    << ", " << paddings[i * kPaddingsPerDim + 1] << ", input dimension " << input_shape[i];
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int PadInt8CPUKernel::CopyPaddingFromInput() {
  // assume Pad Reflect or Symmetric or Edge mode has input/paddings/constant_value.
  if (in_tensors_.size() < kMirrorPadInputSize) {
    MS_LOG(ERROR) << "Pad Reflect or Symmetric mode need at least 2 inputs, got " << in_tensors_.size();
    return RET_ERROR;
  }
  auto padding_tensor = in_tensors_.at(1);
  auto paddings = reinterpret_cast<int *>(padding_tensor->MutableData());
  if (paddings == nullptr) {
    MS_LOG(ERROR) << "Pad second input data nullptr";
    return RET_ERROR;
  }
  auto input_shape = in_tensors_.at(0)->shape();
  int rank = static_cast<int>(input_shape.size());
  MS_CHECK_GT(padding_tensor->ElementsNum(), 0, RET_ERROR);
  if (padding_tensor->ElementsNum() != rank * 2) {
    MS_LOG(ERROR) << "Pad second input elements num" << padding_tensor->ElementsNum() << ", should be " << rank * 2;
    return RET_ERROR;
  }

  auto ret = ExtendPaddings(pad_param_->paddings_, MAX_PAD_SIZE, paddings, padding_tensor->ElementsNum());
  if (ret != RET_OK) {
    return ret;
  }
  pad_param_->padding_length = MAX_PAD_SIZE;
  return RET_OK;
}

int PadInt8CPUKernel::Run() {
  in_data_ = reinterpret_cast<int8_t *>(in_tensors_.at(0)->MutableData());
  CHECK_NULL_RETURN(in_data_);
  out_data_ = reinterpret_cast<int8_t *>(out_tensors_.at(0)->MutableData());
  CHECK_NULL_RETURN(out_data_);
  int error_code;
  MS_CHECK_GT(out_tensors_[0]->ElementsNum(), 0, RET_ERROR);
  if (out_tensors_[0]->ElementsNum() == in_tensors_[0]->ElementsNum()) {
    (void)memcpy(out_data_, in_data_, out_tensors_[0]->Size());
    return RET_OK;
  }
  if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_CONSTANT)) {
    (void)memset(out_data_, pad_quant_arg_.constant_value_[0],
                 static_cast<size_t>(out_tensors_[0]->ElementsNum()) * sizeof(int8_t));
    error_code = ParallelLaunch(this->ms_context_, PadInt8Impl, this, op_parameter_->thread_num_);
    if (error_code != RET_OK) {
      MS_LOG(ERROR) << "Resize run error, error_code[" << error_code << "]";
      return RET_ERROR;
    }
  } else {
    // mirror pad case
    error_code = HandleMirrorPad();
    if (error_code != RET_OK) {
      MS_LOG(ERROR) << "Handle mirror pad failed, error_code[" << error_code << "]";
      return error_code;
    }

    error_code = ParallelLaunch(this->ms_context_, MirrorPadImplInt8, this, op_parameter_->thread_num_);
    if (error_code != RET_OK) {
      MS_LOG(ERROR) << "Pad Reflect or Symmetric mode run error, error_code[" << error_code << "]";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_PadFusion, LiteKernelCreator<PadInt8CPUKernel>)
}  // namespace mindspore::kernel
