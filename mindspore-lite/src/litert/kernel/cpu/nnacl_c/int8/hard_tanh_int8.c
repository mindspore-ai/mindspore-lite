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

#include <math.h>
#include "nnacl_c/int8/hard_tanh_int8.h"
#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif

void HardTanhInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t min, int8_t max) {
  int8_t q_min = min;
  int8_t q_max = max;
  for (int32_t i = 0; i < size; ++i) {
    if (input_ptr[i] < q_min) {
      output_ptr[i] = q_min;
    } else {
      output_ptr[i] = (input_ptr[i] > q_max) ? q_max : input_ptr[i];
    }
  }
  return;
}

void HardTanhQuantInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t min, int8_t max,
                       const HardTanhQuantArg *quant) {
  int32_t in_zp = quant->in_zp_;
  int32_t out_zp = quant->out_zp_;
  float in_scale = quant->in_scale_;
  float out_scale = quant->out_scale_;
  if (!quant->quant_type) {
    HardTanhInt8(input_ptr, output_ptr, size, min, max);
    return;
  }
  float bias = in_zp * in_scale;
  float q_min = (min - in_zp) * in_scale + bias;
  float q_max = (max - in_zp) * in_scale + bias;
  float output_tmp;
  for (int32_t i = 0; i < size; ++i) {
    float fp32_dst = (input_ptr[i] - in_zp) * in_scale + bias;
    if (fp32_dst < q_min) {
      output_tmp = round(q_min / out_scale + out_zp);
    } else {
      output_tmp = (fp32_dst > q_max) ? round(q_max / out_scale + out_zp) : round(fp32_dst / out_scale + out_zp);
    }
    output_ptr[i] = (int8_t)MSMAX(MSMIN(output_tmp, 127), -128);
  }
  return;
}

void DynamicHardTanhQuantInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t *min, int8_t *max,
                              const HardTanhQuantArg *quant) {
  int8_t tmp_min = min[0];
  int8_t tmp_max = max[0];
  if (tmp_min > tmp_max) {
    tmp_min = tmp_max;
  }
  HardTanhQuantInt8(input_ptr, output_ptr, size, tmp_min, tmp_max, quant);
}
