/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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

#include <math.h>
#include "nnacl_c/int8/leaky_relu_int8.h"
#include "nnacl_c/errorcode.h"

static int LeakyReluInt8Impl(const int8_t *inputs, int8_t *output_ptr, const LeakyReluQuantArg *quant_prelu_parm,
                             int task_id, bool center_input) {
  if (inputs == NULL || output_ptr == NULL || quant_prelu_parm == NULL) {
    return NNACL_NULL_PTR;
  }
  const int input_zp = quant_prelu_parm->in_args_.zp_;
  const int output_zp = quant_prelu_parm->out_args_.zp_;
  const int threads = quant_prelu_parm->thread_num_;
  if (task_id < 0 || task_id >= threads || input_zp < INT8_MIN || input_zp > INT8_MAX || output_zp < INT8_MIN ||
      output_zp > INT8_MAX || quant_prelu_parm->out_args_.scale_ <= 0.0f) {
    return NNACL_PARAM_INVALID;
  }
  const float scale = quant_prelu_parm->in_args_.scale_ * (1.0f / quant_prelu_parm->out_args_.scale_);
  if (!isfinite(scale) || scale <= 0.0f || !isfinite(quant_prelu_parm->slope_)) {
    return NNACL_PARAM_INVALID;
  }
  for (int64_t j = task_id; j < quant_prelu_parm->element_num; j += threads) {
    float value;
    if (center_input) {
      const int centered = inputs[j] - input_zp;
      const float activated = centered < 0 ? centered * quant_prelu_parm->slope_ : (float)centered;
      value = activated * scale;
    } else {
      // Existing inference models apply the slope to the stored code before subtracting the scaled zero point.
      const float activated = inputs[j] < 0 ? inputs[j] * quant_prelu_parm->slope_ : (float)inputs[j];
      value = activated * scale - input_zp * scale;
    }
    const float quantized = roundf(value) + output_zp;
    output_ptr[j] = (int8_t)MSMAX(MSMIN(quantized, INT8_MAX), INT8_MIN);
  }
  return NNACL_OK;
}

int DoLeakReluInt8(const int8_t *inputs, int8_t *output_ptr, const LeakyReluQuantArg *param, int task_id) {
  return LeakyReluInt8Impl(inputs, output_ptr, param, task_id, false);
}

int DoLeakyReluInt8WithZeroPoint(const int8_t *inputs, int8_t *output_ptr, const LeakyReluQuantArg *param,
                                 int task_id) {
  return LeakyReluInt8Impl(inputs, output_ptr, param, task_id, true);
}
