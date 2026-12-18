/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/int8/slice_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"
#include "nnacl_c/int8/slice_int8.h"
#include "nnacl_c/base/slice_base.h"

using mindspore::schema::PrimitiveType_SliceFusion;

namespace mindspore::lite::micro::nnacl {
constexpr int kNumInput0 = 0;
constexpr int kNumInput1 = 1;
constexpr int kNumInput2 = 2;
constexpr int kNumInputSize = 3;
int SliceInt8Coder::ReSize() {
  slice_struct_.param_length_ = static_cast<int>(input->shape().size());
  auto begin_data = reinterpret_cast<int32_t *>(begin_tensor->data());
  CHECK_NULL_RETURN(begin_data);
  auto size_data = reinterpret_cast<int32_t *>(size_tensor->data());
  CHECK_NULL_RETURN(size_data);
  MS_CHECK_TRUE_MSG(input->shape().size() == static_cast<size_t>(begin_tensor->ElementsNum()), RET_ERROR,
                    "The begin tensor is invalid.");
  MS_CHECK_TRUE_MSG(input->shape().size() == static_cast<size_t>(size_tensor->ElementsNum()), RET_ERROR,
                    "The size tensor is invalid.");

  if (slice_struct_.param_length_ > DIMENSION_8D) {
    MS_LOG(ERROR) << "input dimension num should <= " << DIMENSION_8D;
    return RET_ERROR;
  }
  for (int i = 0; i < slice_struct_.param_length_; ++i) {
    slice_struct_.shape_[i] = input->shape().at(i);
    slice_struct_.begin_[i] = begin_data[i];
    slice_struct_.size_[i] = size_data[i] < 0 ? slice_struct_.shape_[i] - slice_struct_.begin_[i] : size_data[i];
    slice_struct_.end_[i] = slice_struct_.begin_[i] + slice_struct_.size_[i];
  }
  if (slice_struct_.param_length_ < DIMENSION_8D) {
    PadSliceParameterTo8D(&slice_struct_);
  }
  return RET_OK;
}

int SliceInt8Coder::Prepare(CoderContext *const context) {
  CHECK_LESS_RETURN(input_tensors_.size(), kNumInputSize);
  CHECK_LESS_RETURN(output_tensors_.size(), 1);
  input = input_tensors_.at(kNumInput0);
  begin_tensor = input_tensors_.at(kNumInput1);
  size_tensor = input_tensors_.at(kNumInput2);
  output = output_tensors_.at(0);
  CHECK_NULL_RETURN(input);
  CHECK_NULL_RETURN(begin_tensor);
  CHECK_NULL_RETURN(size_tensor);
  CHECK_NULL_RETURN(output);

  auto in_quant_args = input->quant_params();
  MS_CHECK_TRUE_MSG(!in_quant_args.empty(), RET_ERROR, "Input quant param cannot be empty.");
  quant_arg_.in_args_.scale_ = static_cast<float>(in_quant_args.front().scale);
  quant_arg_.in_args_.zp_ = in_quant_args.front().zeroPoint;

  auto out_quant_args = output->quant_params();
  MS_CHECK_TRUE_MSG(!out_quant_args.empty(), RET_ERROR, "Output quant param cannot be empty.");
  quant_arg_.out_args_.scale_ = static_cast<float>(out_quant_args.front().scale);
  quant_arg_.out_args_.zp_ = out_quant_args.front().zeroPoint;

  QuantizeRoundParameterWithDoublePrecision(quant_arg_.in_args_.scale_ / quant_arg_.out_args_.scale_,
                                            &quant_arg_.multiplier_.multiplier_, &quant_arg_.multiplier_.left_shift_,
                                            &quant_arg_.multiplier_.right_shift_);

  quant_arg_.output_activation_max_ = std::numeric_limits<int8_t>::max();
  quant_arg_.output_activation_min_ = std::numeric_limits<int8_t>::min();
  return ReSize();
}

int SliceInt8Coder::DoCode(CoderContext *context) {
  NNaclInt8Serializer code;
  Collect(context,
          {
            "nnacl_c/int8/slice_int8.h",
          },
          {
            "slice_int8.c",
            "fixed_point.c",
          });
  code.CodeStruct("slice_struct", slice_struct_);
  code.CodeStruct("quant_arg", quant_arg_);
  code.CodeFunction("SliceInt8", input_tensor_, output_tensor_, "&slice_struct", "&quant_arg", 0, 1);
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_SliceFusion, CPUOpCoderCreator<SliceInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
