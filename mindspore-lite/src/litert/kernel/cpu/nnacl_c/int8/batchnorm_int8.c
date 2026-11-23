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

#include "nnacl_c/int8/batchnorm_int8.h"
#include <math.h>
#include "nnacl_c/batchnorm_parameter.h"

void BatchNormInt8(int8_t *output_ptr, const int8_t *input_ptr, const float *alpha_ptr, const float *beta_ptr,
                   int task_id, int unit, int units, int channel) {
  int unit_st = task_id * unit;
  int unit_end = MSMIN((task_id + 1) * unit, units);
  for (int u = unit_st; u < unit_end; u++) {
    for (int c = 0; c < channel; c++) {
      int32_t output_tmp = round(input_ptr[u * channel + c] * alpha_ptr[c] + beta_ptr[c]);
      output_tmp = output_tmp > 127 ? 127 : output_tmp;
      output_tmp = output_tmp < -128 ? -128 : output_tmp;
      output_ptr[u * channel + c] = (int8_t)output_tmp;
    }
  }
}

void BatchNormDynamicInt8(int8_t *output_ptr, const int8_t *input_ptr, const int8_t *scale_ptr, const int8_t *bias_ptr,
                          const int8_t *mean_ptr, const int8_t *var_ptr, const BatchNormQuantArg *quant_param_,
                          float epsilon, int task_id, int unit, int units, int channel) {
  int unit_st = task_id * unit;
  int unit_end = MSMIN((task_id + 1) * unit, units);
  int zp_in = quant_param_->in_.zp_;
  int zp_scale = quant_param_->scale_.zp_;
  int zp_offset = quant_param_->bias_.zp_;
  int zp_mean = quant_param_->mean_.zp_;
  int zp_var = quant_param_->var_.zp_;
  int zp_out = quant_param_->out_.zp_;
  float s_in = quant_param_->in_.scale_;
  float s_scale = quant_param_->scale_.scale_;
  float s_offset = quant_param_->bias_.scale_;
  float s_mean = quant_param_->mean_.scale_;
  float s_var = quant_param_->var_.scale_;
  float s_out = quant_param_->out_.scale_;
  float mul_12 = s_in * s_scale;
  float mul_24 = s_scale * s_mean;
  float div_36 = s_offset / s_out;

  for (int c = 0; c < channel; c++) {
    float tmp_var = s_var * (var_ptr[c] - zp_var);
    float tmp_sqrt = sqrt(epsilon + tmp_var);
    float tmp_denominator = s_out * tmp_sqrt;
    float scale_val = scale_ptr[c] - zp_scale;
    float alpha = (mul_12 * scale_val) / tmp_denominator;
    float bias_val = bias_ptr[c] - zp_offset;
    float mean_val = mean_ptr[c] - zp_mean;
    float beta = zp_out + div_36 * bias_val - alpha * zp_in - (mul_24 * scale_val * mean_val) / tmp_denominator;
    for (int u = unit_st; u < unit_end; u++) {
      int32_t output_tmp = round(input_ptr[u * channel + c] * alpha + beta);
      output_tmp = output_tmp > 127 ? 127 : output_tmp;
      output_tmp = output_tmp < -128 ? -128 : output_tmp;
      output_ptr[u * channel + c] = (int8_t)output_tmp;
    }
  }
}
