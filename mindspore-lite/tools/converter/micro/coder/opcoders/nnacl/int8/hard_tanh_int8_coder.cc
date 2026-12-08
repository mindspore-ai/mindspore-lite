/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#include <limits>
#include <algorithm>
#include "coder/log.h"
#include "include/errorcode.h"
#include "nnacl_c/activation_parameter.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/nnacl/int8/hard_tanh_int8_coder.h"

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr size_t K_CLIP_INPUT_SIZE_ONE = 1;
constexpr size_t K_CLIP_INPUT_SIZE_TWO = 2;
constexpr int32_t K_INT8_MAX_VALUE = std::numeric_limits<int8_t>::max();
constexpr int32_t K_INT8_MIN_VALUE = std::numeric_limits<int8_t>::min();
}  // namespace
int HardTanhInt8Coder::Prepare(CoderContext *const context) { return RET_OK; }

void HardTanhInt8Coder::GenQuantCode(NNaclInt8Serializer *code, ActivationParameter *clip_parameter,
                                     HardTanhQuantArg *qa, bool has_min_const, bool has_max_const) {
  int count = input_tensor_->ElementsNum();
  code->CodeBaseStruct("HardTanhQuantArg", "hard_tanh_quant_param", qa->quant_type, qa->in_zp_, qa->out_zp_,
                       qa->in_scale_, qa->out_scale_);
  if (!has_min_const && !has_max_const) {
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count,
                       input_tensors_.at(K_CLIP_INPUT_SIZE_ONE), input_tensors_.at(K_CLIP_INPUT_SIZE_TWO),
                       "&hard_tanh_quant_param");
  } else if (!has_min_const) {
    *code << "    int8_t maxVal[1] = {" << K_INT8_MAX_VALUE << "};";
    *code << "\n";
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count,
                       input_tensors_.at(K_CLIP_INPUT_SIZE_ONE), "maxVal", "&hard_tanh_quant_param");
  } else if (!has_max_const) {
    *code << "    int8_t minVal[1] = {" << K_INT8_MIN_VALUE << "};";
    *code << "\n";
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count, "minVal",
                       input_tensors_.at(K_CLIP_INPUT_SIZE_TWO), "&hard_tanh_quant_param");
  } else {
    float min_tmp = round(clip_parameter->min_val_ / qa->in_scale_ + qa->in_zp_);
    float max_tmp = round(clip_parameter->max_val_ / qa->in_scale_ + qa->in_zp_);
    clip_parameter->min_val_ = MSMAX(MSMIN(min_tmp, K_INT8_MAX_VALUE), K_INT8_MIN_VALUE);
    clip_parameter->max_val_ = MSMAX(MSMIN(max_tmp, K_INT8_MAX_VALUE), K_INT8_MIN_VALUE);
    code->CodeFunction("HardTanhQuantInt8", input_tensor_, output_tensor_, count, clip_parameter->min_val_,
                       clip_parameter->max_val_, "&hard_tanh_quant_param");
  }
}

void HardTanhInt8Coder::GenNotQuantCode(NNaclInt8Serializer *code, ActivationParameter *clip_parameter,
                                        HardTanhQuantArg *qa, bool has_min_const, bool has_max_const) {
  clip_parameter->min_val_ = MSMAX(MSMIN(clip_parameter->min_val_, K_INT8_MAX_VALUE), K_INT8_MIN_VALUE);
  clip_parameter->max_val_ = MSMAX(MSMIN(clip_parameter->max_val_, K_INT8_MAX_VALUE), K_INT8_MIN_VALUE);
  int count = input_tensor_->ElementsNum();
  code->CodeBaseStruct("HardTanhQuantArg", "hard_tanh_quant_param", qa->quant_type, qa->in_zp_, qa->out_zp_,
                       qa->in_scale_, qa->out_scale_);
  if (!has_min_const && !has_max_const) {
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count,
                       input_tensors_.at(K_CLIP_INPUT_SIZE_ONE), input_tensors_.at(K_CLIP_INPUT_SIZE_TWO),
                       "&hard_tanh_quant_param");
  } else if (!has_min_const) {
    *code << "    int8_t maxVal[1] = {" << K_INT8_MAX_VALUE << "};";
    *code << "\n";
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count,
                       input_tensors_.at(K_CLIP_INPUT_SIZE_ONE), "maxVal", "&hard_tanh_quant_param");
  } else if (!has_max_const) {
    *code << "    int8_t minVal[1] = {" << K_INT8_MIN_VALUE << "};";
    *code << "\n";
    code->CodeFunction("DynamicHardTanhQuantInt8", input_tensor_, output_tensor_, count, "minVal",
                       input_tensors_.at(K_CLIP_INPUT_SIZE_TWO), "&hard_tanh_quant_param");
  } else {
    code->CodeFunction("HardTanhQuantInt8", input_tensor_, output_tensor_, count, clip_parameter->min_val_,
                       clip_parameter->max_val_, "&hard_tanh_quant_param");
  }
}

void HardTanhInt8Coder::HardTanhInt8Code(NNaclInt8Serializer *code, ActivationParameter *clip_parameter,
                                         HardTanhQuantArg *qa) {
  if (clip_parameter->min_val_ > clip_parameter->max_val_) {
    clip_parameter->min_val_ = clip_parameter->max_val_;
  }
  bool has_min_const = true;
  bool has_max_const = true;
  if (input_tensors_.size() > K_CLIP_INPUT_SIZE_ONE) {
    has_min_const = input_tensors_.at(K_CLIP_INPUT_SIZE_ONE)->IsConst();
  }
  if (input_tensors_.size() > K_CLIP_INPUT_SIZE_TWO) {
    has_max_const = input_tensors_.at(K_CLIP_INPUT_SIZE_TWO)->IsConst();
  }
  if (input_tensor_->quant_params().size() != 0) {
    GenQuantCode(code, clip_parameter, qa, has_min_const, has_max_const);
  } else {
    GenNotQuantCode(code, clip_parameter, qa, has_min_const, has_max_const);
  }
}

int HardTanhInt8Coder::DoCode(CoderContext *const context) {
  auto clip_parameter = reinterpret_cast<ActivationParameter *>(parameter_);
  MS_CHECK_PTR(clip_parameter);
  Collect(context,
          {
            "nnacl_c/int8/hard_tanh_int8.h",
          },
          {
            "hard_tanh_int8.c",
          });

  NNaclInt8Serializer code;
  HardTanhQuantArg quantArg;
  quantArg.quant_type = false;
  quantArg.in_scale_ = 1.0;
  quantArg.in_zp_ = 0;
  quantArg.out_scale_ = 1.0;
  quantArg.out_zp_ = 0;
  if (input_tensor_->quant_params().size() != 0 && output_tensor_->quant_params().size() != 0) {
    quantArg.quant_type = true;
    auto input_scale = input_tensor_->quant_params().at(0).scale;
    quantArg.in_scale_ = (input_scale == 0) ? 1.0 : input_scale;
    quantArg.in_zp_ = input_tensor_->quant_params().at(0).zeroPoint;
    quantArg.out_scale_ = output_tensor_->quant_params().at(0).scale;
    quantArg.out_zp_ = output_tensor_->quant_params().at(0).zeroPoint;
  }
  HardTanhInt8Code(&code, clip_parameter, &quantArg);

  context->AppendCode(code.str());

  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
