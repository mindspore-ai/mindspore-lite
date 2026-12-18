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
#include "nnacl_c/int8/l2_norm_int8.h"
#include <limits.h>
#include "nnacl_c/int8/fixed_point.h"
#include "nnacl_c/errorcode.h"

#define X_DIGITS 31

static int IsL2NormAccumulatorSafe(int axis_size, int zero_point, int p) {
  if (axis_size < 0 || zero_point < INT8_MIN || zero_point > INT8_MAX) {
    return 0;
  }
  if (axis_size == 0) {
    return 1;
  }
  int64_t max_diff = (int64_t)INT8_MAX - zero_point;
  const int64_t low_diff = (int64_t)zero_point - INT8_MIN;
  if (low_diff > max_diff) {
    max_diff = low_diff;
  }
  const int64_t max_norm = (p == Num2 || p == 0) ? max_diff * max_diff * axis_size : max_diff * axis_size;
  return max_norm <= INT32_MAX;
}

static int IsL2NormParamsSafe(int p, int axis_size, int zero_point) {
  if ((p != Num1 && p != Num2 && p != 0) || !IsL2NormAccumulatorSafe(axis_size, zero_point, p)) {
    return 0;
  }
  return 1;
}

int L2NormalizationInt8(const int8_t *input_data, int8_t *output_data, const L2NormParameter *param,
                        const L2NormQuantArg *quant_param, const int begin, const int end) {
  if (param == NULL || quant_param == NULL || param->shape_num_ == 0) {
    return NNACL_PARAM_INVALID;
  }
  const int inner_size = param->shape_[param->shape_num_ - 1];
  const int p = param->p_;
  if (!IsL2NormParamsSafe(p, inner_size, quant_param->in_.zp_)) {
    return NNACL_PARAM_INVALID;
  }
  for (int i = begin; i < end; ++i) {
    int32_t norm = 0;
    int32_t multiplier;
    int32_t shift;
    if (p == Num2 || p == 0) {
      for (int j = 0; j < inner_size; ++j) {
        int32_t in = input_data[i * inner_size + j] - quant_param->in_.zp_;
        norm += in * in;
      }
      GetSqrtQuantMultiplierExp(norm, -1, &multiplier, &shift);
    } else if (p == Num1) {
      for (int j = 0; j < inner_size; ++j) {
        int32_t in = input_data[i * inner_size + j] - quant_param->in_.zp_;
        norm += (in >= 0) ? in : -in;
      }
      multiplier = ComputerReciprocal(norm, X_DIGITS, &shift);
      shift *= -1;
    } else {
      return NNACL_PARAM_INVALID;
    }
    for (int k = 0; k < inner_size; ++k) {
      int32_t in = input_data[i * inner_size + k] - quant_param->in_.zp_;
      int32_t out = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(in * (1 << 7), multiplier), -shift);
      int32_t temp = out * quant_param->out_multiplier_;
      temp = RoundingDivideByPOT(temp, quant_param->out_shift_);
      int32_t new_out = temp + quant_param->out_.zp_;
      output_data[i * inner_size + k] = MSMIN(INT8_MAX, MSMAX(INT8_MIN, new_out));
    }
  }
  return NNACL_OK;
}

int L2NormalizationWithAxisInt8(const int8_t *input_data, int8_t *output_data, const L2NormParameter *param,
                                const L2NormQuantArg *quant_param, int axis, int axis_size, int stride, int left_size,
                                const int begin, const int end) {
  if (param == NULL || quant_param == NULL || stride < 0 || left_size < 0) {
    return NNACL_PARAM_INVALID;
  }
  if (stride == 0 || left_size == 0 || axis_size == 0) {
    return NNACL_OK;
  }
  const int p = param->p_;
  if (!IsL2NormParamsSafe(p, axis_size, quant_param->in_.zp_)) {
    return NNACL_PARAM_INVALID;
  }
  for (int outer_idx = begin; outer_idx < end; outer_idx++) {
    const int left_idx = outer_idx / stride;
    const int right_idx = outer_idx % stride;
    const int base_idx = left_idx * axis_size * stride + right_idx;
    int32_t norm = 0;
    int32_t multiplier;
    int32_t shift;
    if (p == Num1) {
      for (int j = 0; j < axis_size; ++j) {
        const int idx = base_idx + j * stride;
        int32_t in = input_data[idx] - quant_param->in_.zp_;
        norm += (in > 0) ? in : -in;
      }
      multiplier = ComputerReciprocal(norm, X_DIGITS, &shift);
      shift *= -1;
    } else if (p == Num2 || p == 0) {
      for (int j = 0; j < axis_size; ++j) {
        const int idx = base_idx + j * stride;
        int32_t in = input_data[idx] - quant_param->in_.zp_;
        norm += in * in;
      }
      GetSqrtQuantMultiplierExp(norm, -1, &multiplier, &shift);
    } else {
      return NNACL_PARAM_INVALID;
    }
    for (int j = 0; j < axis_size; j++) {
      const int idx = base_idx + j * stride;
      int32_t in = input_data[idx] - quant_param->in_.zp_;
      int32_t out = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(in * (1 << 7), multiplier), -shift);
      int32_t temp = out * quant_param->out_multiplier_;
      temp = RoundingDivideByPOT(temp, quant_param->out_shift_);
      int32_t new_out = temp + quant_param->out_.zp_;
      output_data[idx] = MSMIN(127, MSMAX(-128, new_out));
    }
  }
  return NNACL_OK;
}
