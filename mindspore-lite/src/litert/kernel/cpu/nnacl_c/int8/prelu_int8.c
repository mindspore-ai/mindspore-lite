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

#include "nnacl_c/int8/prelu_int8.h"

void PReluShareChannelInt8(const int8_t *input, int8_t *output, const QuantArg *in_arg, const QuantArg *out_arg,
                           float slope, int element_num, int thread_num, int task_id) {
  const float requant_scale = in_arg->scale_ / out_arg->scale_;
  const float requant_bias = -in_arg->zp_ * requant_scale;

  for (int i = task_id; i < element_num; i += thread_num) {
    int8_t q = input[i];
    float in_fp = (float)q * requant_scale + requant_bias;
    if (q < in_arg->zp_) {
      in_fp *= slope;
    }

    int32_t out_q = (int32_t)roundf(in_fp) + out_arg->zp_;
    if (out_q > INT8_MAX) {
      output[i] = INT8_MAX;
    } else if (out_q < INT8_MIN) {
      output[i] = INT8_MIN;
    } else {
      output[i] = (int8_t)out_q;
    }
  }
}

void PReluPerChannelInt8(const int8_t *input, int8_t *output, const QuantArg *in_arg, const QuantArg *out_arg,
                         const float *slope, int plane, int channel, int thread_num, int task_id) {
  const float requant_scale = in_arg->scale_ / out_arg->scale_;
  const float requant_bias = -(float)in_arg->zp_ * requant_scale;

  for (int p = task_id; p < plane; p += thread_num) {
    int base = p * channel;
    for (int c = 0; c < channel; ++c) {
      int idx = base + c;
      int8_t q = input[idx];
      float in_fp = (float)q * requant_scale + requant_bias;
      if (q < in_arg->zp_) {
        in_fp *= slope[c];
      }

      int32_t out_q = (int32_t)roundf(in_fp) + out_arg->zp_;
      if (out_q > INT8_MAX) {
        output[idx] = INT8_MAX;
      } else if (out_q < INT8_MIN) {
        output[idx] = INT8_MIN;
      } else {
        output[idx] = (int8_t)out_q;
      }
    }
  }
}

void PReluBroadcastInt8(const int8_t *input, int8_t *output, const QuantArg *in_arg, const QuantArg *out_arg,
                        const float *slope, const int *input_shape, const int *slope_shape, const int *slope_strides,
                        int rank, int element_num, int thread_num, int task_id) {
  const float requant_scale = in_arg->scale_ / out_arg->scale_;
  const float requant_bias = -(float)in_arg->zp_ * requant_scale;

  for (int i = task_id; i < element_num; i += thread_num) {
    int remaining_index = i;
    int slope_offset = 0;
    for (int j = rank - 1; j >= 0; --j) {
      int coord = remaining_index % input_shape[j];
      remaining_index /= input_shape[j];
      if (slope_shape[j] != 1) {
        slope_offset += coord * slope_strides[j];
      }
    }

    int8_t q = input[i];
    float in_fp = (float)q * requant_scale + requant_bias;
    if (q < in_arg->zp_) {
      in_fp *= slope[slope_offset];
    }

    int32_t out_q = (int32_t)roundf(in_fp) + out_arg->zp_;
    if (out_q > INT8_MAX) {
      output[i] = INT8_MAX;
    } else if (out_q < INT8_MIN) {
      output[i] = INT8_MIN;
    } else {
      output[i] = (int8_t)out_q;
    }
  }
}
