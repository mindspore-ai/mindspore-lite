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

#include "nnacl_c/fp32/l2_norm_fp32.h"
#include <math.h>
#include "nnacl_c/errorcode.h"

int CalcThreadSquareSum(const float *input_ptr, float *sum, int begin, int end) {
  *sum = 0.0f;
  int i;
  for (i = begin; i < end; ++i) {
    *sum += input_ptr[i] * input_ptr[i];
  }
  return NNACL_OK;
}

int ThreadDivSqrtSum(const float *input_ptr, float *output_ptr, const L2NormParameter *param, const float sqrt_sum,
                     const int begin, const int end) {
  bool is_relu = param->act_type_ == ActType_Relu;
  bool is_relu6 = param->act_type_ == ActType_Relu6;
  int i;
  if (sqrt_sum == 0) {
    return NNACL_ERRCODE_DIVISOR_ZERO;
  }
  for (i = begin; i < end; i++) {
    float tmp = input_ptr[i] / sqrt_sum;
    if (is_relu) {
      output_ptr[i] = MSMAX(0, tmp);
    } else if (is_relu6) {
      output_ptr[i] = MSMIN(6, MSMAX(0, tmp));
    } else {
      output_ptr[i] = tmp;
    }
  }
  return NNACL_OK;
}

int ThreadTrailingAxis(const float *input_ptr, float *output_ptr, const L2NormParameter *param, const int begin,
                       const int end) {
  bool is_relu = param->act_type_ == ActType_Relu;
  bool is_relu6 = param->act_type_ == ActType_Relu6;

  const int c = param->shape_[param->shape_num_ - 1];
  const int p = param->p_;
  int i = 0;
  for (i = begin; i < end; ++i) {
    float norm = 0.0f;
    int j = 0;
    if (p == Num2 || p == 0) {
      for (j = 0; j < c; ++j) {
        const float val = input_ptr[i * c + j];
        norm += val * val;
      }
      norm = sqrtf(norm > param->epsilon_ ? norm : param->epsilon_);
    } else if (p == Num1) {
      for (j = 0; j < c; ++j) {
        const float val = input_ptr[i * c + j];
        norm += fabsf(val);
      }
      norm = norm > param->epsilon_ ? norm : param->epsilon_;
    } else {
      return NNACL_PARAM_INVALID;
    }
    for (j = 0; j < c; ++j) {
      float tmp = input_ptr[i * c + j] / norm;
      if (is_relu) {
        output_ptr[i * c + j] = MSMAX(0, tmp);
      } else if (is_relu6) {
        output_ptr[i * c + j] = MSMIN(6, MSMAX(0, tmp));
      } else {
        output_ptr[i * c + j] = tmp;
      }
    }
  }
  return NNACL_OK;
}

int ThreadSpecifiedAxis(const float *input_ptr, float *output_ptr, const L2NormParameter *param, int axis,
                        int axis_size, int stride, int left_size, const int begin, const int end) {
  const bool is_relu = param->act_type_ == ActType_Relu;
  const bool is_relu6 = param->act_type_ == ActType_Relu6;
  const int p = param->p_;
  for (int outer_idx = begin; outer_idx < end; outer_idx++) {
    const int left_idx = outer_idx / stride;
    const int right_idx = outer_idx % stride;
    const int base_idx = left_idx * axis_size * stride + right_idx;
    float norm = 0.0f;
    if (p == Num1) {
      for (int j = 0; j < axis_size; ++j) {
        const int idx = base_idx + j * stride;
        norm += fabsf(input_ptr[idx]);
      }
      norm = norm > param->epsilon_ ? norm : param->epsilon_;
    } else if (p == Num2 || p == 0) {
      for (int j = 0; j < axis_size; ++j) {
        const int idx = base_idx + j * stride;
        norm += input_ptr[idx] * input_ptr[idx];
      }
      norm = sqrtf(norm > param->epsilon_ ? norm : param->epsilon_);
    } else {
      return NNACL_PARAM_INVALID;
    }
    for (int j = 0; j < axis_size; j++) {
      const int idx = base_idx + j * stride;
      float tmp = input_ptr[idx] / norm;
      if (is_relu) {
        output_ptr[idx] = MSMAX(0.0f, tmp);
      } else if (is_relu6) {
        output_ptr[idx] = MSMIN(6.0f, MSMAX(0.0f, tmp));
      } else {
        output_ptr[idx] = tmp;
      }
    }
  }
  return NNACL_OK;
}
