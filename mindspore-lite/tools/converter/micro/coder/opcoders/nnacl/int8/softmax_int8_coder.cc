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

#include "coder/opcoders/nnacl/int8/softmax_int8_coder.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <type_traits>
#include <limits>
#include "schema/inner/ops_generated.h"
#include "nnacl_c/softmax_parameter.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_Softmax;

namespace mindspore::lite::micro::nnacl {
namespace {
// INT8 has 256 representable levels and 255 intervals between its endpoints.
constexpr int kInt8QuantizationRange = std::numeric_limits<int8_t>::max() - std::numeric_limits<int8_t>::min();
constexpr int kInt8QuantizationLevels = kInt8QuantizationRange + 1;
// Upper limit applied to the input span when estimating the maximum probability.
constexpr double kMaxSoftmaxInputRange = 16.0;
// Reserve 10% headroom when deriving the output quantization scale.
constexpr double kSoftmaxOutputScaleMargin = 1.1;
}  // namespace

int SoftMaxInt8Coder::Prepare(CoderContext *const context) {
  static_cast<void>(context);
  MS_CHECK_RET_CODE(SoftmaxBaseCoder::Init(), "Softmax base init failed.");
  std::vector<LiteQuantParam> in_quant_args = input_tensor_->quant_params();
  quant_params_.in_quant_args_.scale_ = in_quant_args.at(0).scale;
  quant_params_.in_quant_args_.zp_ = -in_quant_args.at(0).zeroPoint;

  std::vector<LiteQuantParam> out_quant_args = output_tensor_->quant_params();
  quant_params_.out_quant_arg_.scale_ = out_quant_args.at(0).scale;
  quant_params_.out_quant_arg_.zp_ = -out_quant_args.at(0).zeroPoint;
  quant_params_.output_activation_min_ = std::numeric_limits<int8_t>::min();
  quant_params_.output_activation_max_ = std::numeric_limits<int8_t>::max();

  const double input_real_multiplier =
    MSMIN(quant_params_.in_quant_args_.scale_ * (1 << (unsigned int)(31 - kFive)), (1ll << 31) - 1.0);
  int right_shift = 0;
  QuantizeMultiplierSmallerThanOne(input_real_multiplier, &quant_params_.output_multiplier_, &right_shift);
  quant_params_.shift_left_ = right_shift < 0 ? -right_shift : 0;
  quant_params_.shift_right_ = right_shift > 0 ? right_shift : 0;
  MS_CHECK_TRUE(n_dim_ <= static_cast<int>(std::extent<decltype(input_shape_)>::value),
                "n_dim should be less than the length of maximum value of input_shape");
  MS_CHECK_TRUE(softmax_param_->axis_ >= -n_dim_ && softmax_param_->axis_ < n_dim_,
                "SoftMaxInt8Coder::Prepare failed!, Softmax axis must be in [-n_dim, n_dim-1]");
  MS_CHECK_RET_CODE(ReSize(), "SoftMaxInt8Coder::Prepare resize failed");
  if (softmax_param_->axis_ < 0) {
    softmax_param_->axis_ += n_dim_;
  }

  // A large softmax axis produces probabilities much smaller than the
  // conventional 1/256 int8 step. Derive a safe finer output scale from the
  // quantized input range so those probabilities remain representable.
  const int axis_size = input_shape_[softmax_param_->axis_];
  const double input_range =
    std::max(0.0, std::min(kMaxSoftmaxInputRange, in_quant_args.at(0).max - in_quant_args.at(0).min));
  if (axis_size > kInt8QuantizationLevels && input_range > 0.0 && quant_params_.out_quant_arg_.scale_ > 0.0) {
    const double max_probability = 1.0 / (1.0 + static_cast<double>(axis_size - 1) * std::exp(-input_range));
    const double finer_scale = (max_probability * kSoftmaxOutputScaleMargin) / kInt8QuantizationRange;
    if (finer_scale < quant_params_.out_quant_arg_.scale_) {
      out_quant_args.at(0).scale = finer_scale;
      output_tensor_->set_quant_params(out_quant_args);
      quant_params_.out_quant_arg_.scale_ = static_cast<float>(finer_scale);
    }
  }

  int inner_size = 1;
  for (int i = softmax_param_->axis_ + 1; i < n_dim_; i++) {
    inner_size *= input_shape_[i];
  }
  // SoftmaxInt8 indexes sum_data per outer row (sum_data[o * inner_size + c]),
  // and micro emits one kernel call over the whole outer extent, so the buffer
  // must cover every outer row, not just one.
  int outer_size = 1;
  for (int i = 0; i < softmax_param_->axis_; i++) {
    outer_size *= input_shape_[i];
  }
  exp_data_size_ = static_cast<size_t>(element_size_) * sizeof(int);
  exp_data_ = static_cast<int *>(allocator_->Malloc(kNumberTypeInt32, exp_data_size_, kWorkspace));
  MS_CHECK_PTR(exp_data_);
  sum_data_size_ = static_cast<size_t>(outer_size) * static_cast<size_t>(inner_size) * sizeof(int);
  sum_data_ = static_cast<int *>(allocator_->Malloc(kNumberTypeInt32, sum_data_size_, kWorkspace));
  MS_CHECK_PTR(sum_data_);
  return RET_OK;
}

int SoftMaxInt8Coder::DoCode(CoderContext *const context) {
  int outter_size = 1;
  for (int i = 0; i < softmax_param_->axis_; i++) {
    outter_size *= input_shape_[i];
  }
  MS_CHECK_TRUE(n_dim_ <= static_cast<int>(std::extent<decltype(input_shape_)>::value),
                "n_dim should be less than the length of maximum value of input_shape");
  Collect(context,
          {
            "nnacl_c/int8/softmax_int8.h",
          },
          {
            "softmax_int8.c",
            "fixed_point.c",
          });

  NNaclInt8Serializer code;
  code.precision(kPrecision);

  code.CodeStruct("quant_params", quant_params_);
  code.CodeStruct("softmax_parameter", *softmax_param_);
  code.CodeStruct("input_shape", input_shape_, DIMENSION_5D);

  code.CodeFunction("memset", exp_data_, 0, exp_data_size_);
  code.CodeFunction("memset", sum_data_, 0, sum_data_size_);

  // Micro Softmax emits one direct kernel call, so it must cover the whole outer extent.
  code.CodeFunction("SoftmaxInt8", input_tensor_, output_tensor_, outter_size, exp_data_, sum_data_, "input_shape",
                    n_dim_, "softmax_parameter.axis_", "&quant_params");
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Softmax, CPUOpCoderCreator<SoftMaxInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
