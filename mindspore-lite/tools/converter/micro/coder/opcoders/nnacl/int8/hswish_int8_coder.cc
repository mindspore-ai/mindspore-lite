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

#include "coder/opcoders/nnacl/int8/hswish_int8_coder.h"
#include <limits>
#include "include/errorcode.h"
#include "nnacl_c/int8/quantize.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr int kPrecisionQ15 = 15;
constexpr int kPrecisionQ16 = 16;

void MultiplierInt32ToInt16(int32_t input, int16_t *output) {
  if (input >= std::numeric_limits<int32_t>::max() - (1 << kPrecisionQ15)) {
    *output = std::numeric_limits<int16_t>::max();
    return;
  }
  *output = static_cast<int16_t>((input + (1 << kPrecisionQ15)) >> kPrecisionQ16);
}
}  // namespace

int HswishInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(!input_tensor_->quant_params().empty(), RET_ERROR, "Input quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!output_tensor_->quant_params().empty(), RET_ERROR, "Output quant param cannot be empty.");

  quant_arg_.input_scale = input_tensor_->quant_params().front().scale;
  quant_arg_.input_zp = input_tensor_->quant_params().front().zeroPoint;
  quant_arg_.output_scale = output_tensor_->quant_params().front().scale;
  quant_arg_.output_zp = output_tensor_->quant_params().front().zeroPoint;

  const float output_multiplier =
    (1.0f / 128.0f) * static_cast<float>(quant_arg_.input_scale) / static_cast<float>(quant_arg_.output_scale);
  int32_t output_multiplier_fixedpoint;
  QuantizeMultiplier(output_multiplier, &output_multiplier_fixedpoint, &quant_arg_.output_multiplier_exponent);
  MultiplierInt32ToInt16(output_multiplier_fixedpoint, &quant_arg_.output_multiplier_fixedpoint_int16);

  const float relu6_multiplier = (1.0f / 128.0f) * static_cast<float>(quant_arg_.input_scale) / (3.0f / 32768.0f);
  int32_t relu6_multiplier_fixedpoint;
  QuantizeMultiplier(relu6_multiplier, &relu6_multiplier_fixedpoint, &quant_arg_.relu6_multiplier_exponent);
  MultiplierInt32ToInt16(relu6_multiplier_fixedpoint, &quant_arg_.relu6_multiplier_fixedpoint_int16);

  return RET_OK;
}

int HswishInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/hswish_int8.h",
            "nnacl_c/int8/fixed_point.h",
          },
          {
            "hswish_int8.c",
            "fixed_point.c",
          });

  NNaclInt8Serializer code;
  code.CodeStruct("quant_arg", quant_arg_);
  int length = static_cast<int>(input_tensor_->ElementsNum());
  code.CodeFunction("HSwishInt8", input_tensor_, length, output_tensor_, "&quant_arg");

  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
