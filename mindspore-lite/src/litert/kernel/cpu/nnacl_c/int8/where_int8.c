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

#include "nnacl_c/int8/where_int8.h"
#include <math.h>
#include "nnacl_c/common_func.h"

void WhereWithTripleInputsInt8(const int8_t *x, const int8_t *y, int8_t *output, const WhereArgs *param, int task_id,
                               int thread_num, const WhereQuantArg *quant_arg) {
  if (param == NULL || x == NULL || y == NULL || output == NULL || param->condition_ == NULL || quant_arg == NULL) {
    return;
  }
  const bool *condition = param->condition_;
  float x_scale = quant_arg->in_args_.scale_;
  int32_t x_zp = quant_arg->in_args_.zp_;
  float y_scale = quant_arg->y_args_.scale_;
  int32_t y_zp = quant_arg->y_args_.zp_;
  float out_scale = quant_arg->out_args_.scale_;
  int32_t out_zp = quant_arg->out_args_.zp_;
  float x_bias = -(float)x_zp * x_scale;
  float y_bias = -(float)y_zp * y_scale;

  int stride = UP_DIV(param->max_num_, thread_num);
  int begin = task_id * stride;
  int end = MSMIN(begin + stride, param->max_num_);

  for (int i = begin; i < end; ++i) {
    bool cond = condition[param->condition_num_ > 1 ? i : 0];
    float real_val;
    if (cond) {
      real_val = (float)x[param->x_num_ > 1 ? i : 0] * x_scale + x_bias;
    } else {
      real_val = (float)y[param->y_num_ > 1 ? i : 0] * y_scale + y_bias;
    }
    int32_t out_val = (int32_t)roundf(real_val / out_scale) + out_zp;
    out_val = MSMAX(-128, MSMIN(127, out_val));
    output[i] = (int8_t)out_val;
  }
}
