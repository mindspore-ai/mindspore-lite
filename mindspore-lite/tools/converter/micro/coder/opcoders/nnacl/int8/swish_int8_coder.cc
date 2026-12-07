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

#include "coder/opcoders/nnacl/int8/swish_int8_coder.h"
#include <cmath>
#include <limits>
#include <algorithm>
#include "coder/log.h"
#include "include/errorcode.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"

namespace mindspore::lite::micro::nnacl {
constexpr auto kInt8Range = 256;

// Mirrors SigmoidInt8Coder::CalculateTableList but applies swish(x) = x * sigmoid(alpha * x)
static void CalculateSwishTableList(int8_t *table, const LiteQuantParam &input_quant,
                                    const LiteQuantParam &output_quant, float alpha) {
  constexpr int32_t min_value = std::numeric_limits<int8_t>::min();
  constexpr int32_t max_value = std::numeric_limits<int8_t>::max();

  for (int i = min_value; i <= max_value; ++i) {
    // swish(x) = x * sigmoid(alpha * x) = x / (1 + exp(-alpha * x))
    const float real_input_value = input_quant.scale * (i - input_quant.zeroPoint);
    const float swish_value = real_input_value / (1.0f + std::exp(-alpha * real_input_value));
    const int32_t quantized =
      static_cast<int32_t>(std::round(swish_value / output_quant.scale) + output_quant.zeroPoint);
    auto out_value = static_cast<int8_t>(std::max(std::min(quantized, max_value), min_value));
    const size_t index = static_cast<size_t>(i + 128);
    table[index] = out_value;
  }
}

int SwishInt8Coder::Prepare(CoderContext *const context) {
  table_list_ = static_cast<int8_t *>(allocator_->Malloc(kNumberTypeInt8, kInt8Range, kOfflinePackWeight));
  MS_CHECK_PTR(table_list_);

  auto in_quant_args = input_tensor_->quant_params();
  auto out_quant_args = output_tensor_->quant_params();
  MS_CHECK_TRUE_MSG(!in_quant_args.empty(), RET_ERROR, "Swish int8 input quant param cannot be empty.");
  MS_CHECK_TRUE_MSG(!out_quant_args.empty(), RET_ERROR, "Swish int8 output quant param cannot be empty.");

  const float alpha = reinterpret_cast<ActivationParameter *>(parameter_)->alpha_;

  CalculateSwishTableList(table_list_, in_quant_args.front(), out_quant_args.front(), alpha);
  return RET_OK;
}

int SwishInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/int8/swish_int8.h",
          },
          {
            "swish_int8.c",
          });

  NNaclInt8Serializer code;

  int length = static_cast<int>(input_tensor_->ElementsNum());
  code.CodeFunction("SwishInt8", input_tensor_, length, output_tensor_, table_list_);

  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
