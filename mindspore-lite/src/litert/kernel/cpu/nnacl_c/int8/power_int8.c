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

#include "nnacl_c/int8/power_int8.h"
#include <math.h>

int PowerInt8(const int8_t *input, const int8_t *exp_ptr, int8_t *output, int count, const PowQuantArg *args,
              bool broadcast, int scale, int shift) {
  double input_scale = args->in_args_.scale_;
  int input_zp = args->in_args_.zp_;
  double output_scale = args->out_args_.scale_;
  int output_zp = args->out_args_.zp_;
  int act_min = args->output_activation_min_;
  int act_max = args->output_activation_max_;
  double exp_scale = args->exp_args_.scale_;
  int exp_zp = args->exp_args_.zp_;

  if (broadcast) {
    float exp_val = exp_scale * (exp_ptr[0] - exp_zp);
    for (int i = 0; i < count; ++i) {
      float input_val = input_scale * (input[i] - input_zp);
      float output_val = pow(scale * input_val + shift, exp_val);
      int32_t output_scaled = round(output_val / output_scale) + output_zp;
      output[i] = (int8_t)MSMAX(act_min, MSMIN(output_scaled, act_max));
    }
  } else {
    for (int i = 0; i < count; ++i) {
      float input_val = input_scale * (input[i] - input_zp);
      float exp_val = exp_scale * (exp_ptr[i] - exp_zp);
      float output_val = pow(scale * input_val + shift, exp_val);
      int32_t output_scaled = round(output_val / output_scale) + output_zp;
      output[i] = (int8_t)MSMAX(act_min, MSMIN(output_scaled, act_max));
    }
  }
  return 0;
}

int PowerInt8WithBroadcast(const int8_t *input, const int8_t *exp_ptr, int8_t *output, int count,
                           const PowQuantArg *args, int scale, int shift, const PowParameter *param) {
  double input_scale = args->in_args_.scale_;
  int input_zp = args->in_args_.zp_;
  double output_scale = args->out_args_.scale_;
  int output_zp = args->out_args_.zp_;
  int act_min = args->output_activation_min_;
  int act_max = args->output_activation_max_;
  double exp_scale = args->exp_args_.scale_;
  int exp_zp = args->exp_args_.zp_;

  if (param->broadcasting_) {
    int ndim = param->ndim_;
    if (ndim < 1 || ndim > DIMENSION_4D) {
      return -1;
    }
    if (param->out_shape_[0] > 0 && param->out_strides_[0] > 0 &&
        (int64_t)param->out_shape_[0] * param->out_strides_[0] > (int64_t)INT_MAX) {
      return -1;
    }
    for (int i = 0; i < count; ++i) {
      int in_idx = 0;
      int exp_idx = 0;
      int remaining = i;
      for (int d = ndim - 1; d >= 0; d--) {
        int out_dim = param->out_shape_[d];
        if (out_dim <= 0) {
          return -1;
        }
        int coord = remaining % out_dim;
        remaining /= out_dim;
        in_idx += (param->in_shape0_[d] == 1 ? 0 : coord) * param->in_strides0_[d];
        exp_idx += (param->in_shape1_[d] == 1 ? 0 : coord) * param->in_strides1_[d];
      }
      float input_val = input_scale * (input[in_idx] - input_zp);
      float exp_val = exp_scale * (exp_ptr[exp_idx] - exp_zp);
      float output_val = pow(scale * input_val + shift, exp_val);
      int32_t output_scaled = round(output_val / output_scale) + output_zp;
      output[i] = (int8_t)MSMAX(act_min, MSMIN(output_scaled, act_max));
    }
  } else {
    for (int i = 0; i < count; ++i) {
      float input_val = input_scale * (input[i] - input_zp);
      float exp_val = exp_scale * (exp_ptr[i] - exp_zp);
      float output_val = pow(scale * input_val + shift, exp_val);
      int32_t output_scaled = round(output_val / output_scale) + output_zp;
      output[i] = (int8_t)MSMAX(act_min, MSMIN(output_scaled, act_max));
    }
  }
  return 0;
}
