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

#include "coder/opcoders/nnacl/int8/mod_int8_coder.h"
#include <limits>
#include "include/errorcode.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"

using mindspore::schema::PrimitiveType_Mod;

namespace mindspore::lite::micro::nnacl {
int ModInt8Coder::Prepare(CoderContext *context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() == kInputSize1, RET_ERROR);
  input0_ = input_tensors_.at(0);
  input1_ = input_tensors_.at(1);
  MS_CHECK_TRUE_MSG(input0_ != nullptr, RET_ERROR, "input0_ is nullptr");
  MS_CHECK_TRUE_MSG(input1_ != nullptr, RET_ERROR, "input1_ is nullptr");

  auto input0_shape = input0_->shape();
  auto input1_shape = input1_->shape();
  broadcast_ = (input0_shape != input1_shape);

  param_.in0_args_.scale_ = static_cast<float>(input0_->quant_params().front().scale);
  param_.in0_args_.zp_ = -input0_->quant_params().front().zeroPoint;
  param_.in1_args_.scale_ = static_cast<float>(input1_->quant_params().front().scale);
  param_.in1_args_.zp_ = -input1_->quant_params().front().zeroPoint;
  param_.out_args_.scale_ = static_cast<float>(output_tensor_->quant_params().front().scale);
  param_.out_args_.zp_ = output_tensor_->quant_params().front().zeroPoint;

  auto *arith_param = reinterpret_cast<ArithmeticParameter *>(parameter_);
  param_.fmod_ = arith_param->fmod_;

  const double real_multiplier =
    static_cast<double>(param_.in0_args_.scale_) / static_cast<double>(param_.out_args_.scale_);
  QuantizeMultiplier(real_multiplier, &param_.output_multiplier_, &param_.output_shift_);

  param_.output_activation_min_ = std::numeric_limits<int8_t>::min();
  param_.output_activation_max_ = std::numeric_limits<int8_t>::max();

  return RET_OK;
}

int ModInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/mod_int8.h",
            "nnacl_c/int8/arithmetic_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "mod_int8.c",
            "arithmetic_int8.c",
            "arithmetic_base.c",
            "fixed_point.c",
          });
  NNaclInt8Serializer code;
  int element_num = static_cast<int>(output_tensor_->ElementsNum());
  code.CodeStruct("param", param_);
  if (broadcast_) {
    ArithmeticParameter tile_para = {0};
    tile_para.broadcasting_ = broadcast_;
    auto out_shape = output_tensor_->shape();
    tile_para.ndim_ = out_shape.size();
    auto in_shape0 = input0_->shape();
    MS_CHECK_TRUE_MSG(out_shape.size() >= in_shape0.size(), RET_ERROR,
                      "Mod first-input shape size is larger than out.");
    for (size_t i = 0; i < out_shape.size() - in_shape0.size(); ++i) {
      tile_para.in_shape0_[i] = 1;
    }
    for (size_t i = out_shape.size() - in_shape0.size(); i < out_shape.size(); ++i) {
      tile_para.in_shape0_[i] = input0_->DimensionSize(i - (out_shape.size() - in_shape0.size()));
    }
    auto in_shape1 = input1_->shape();
    MS_CHECK_TRUE_MSG(out_shape.size() >= in_shape1.size(), RET_ERROR,
                      "Mod second-input shape size is larger than out.");
    for (size_t i = 0; i < out_shape.size() - in_shape1.size(); ++i) {
      tile_para.in_shape1_[i] = 1;
    }
    for (size_t i = out_shape.size() - in_shape1.size(); i < out_shape.size(); ++i) {
      tile_para.in_shape1_[i] = input1_->DimensionSize(i - (out_shape.size() - in_shape1.size()));
    }
    for (size_t i = 0; i < out_shape.size(); ++i) {
      tile_para.out_shape_[i] = out_shape[i];
    }
    tile0_data_ = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, output_tensor_->Size(), kWorkspace));
    tile1_data_ = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, output_tensor_->Size(), kWorkspace));
    MS_CHECK_PTR(tile0_data_);
    MS_CHECK_PTR(tile1_data_);
    code.CodeStruct("tile_para", tile_para);
    code.CodeFunction("TileDimensionsInt8", input0_, input1_, tile0_data_, tile1_data_, "&tile_para");
    code.CodeFunction("ElementModInt8", tile0_data_, tile1_data_, output_tensor_, element_num, "&param");
  } else {
    code.CodeFunction("ElementModInt8", input0_, input1_, output_tensor_, element_num, "&param");
  }

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Mod, CPUOpCoderCreator<ModInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
