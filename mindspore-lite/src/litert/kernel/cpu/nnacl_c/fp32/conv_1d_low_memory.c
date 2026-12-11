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

#include "nnacl_c/fp32/conv_common_fp32_low_memory.h"

// input and output are NHWC with N == 1 and H == 1, filter is [oc, kw, ic] in row major.
static void Conv1DFp32LowMemoryImpl(const float *input, const float *filter, const float *bias, float *output,
                                    int input_w, int input_channel, int output_w, int output_channel, int kernel_w,
                                    int stride_w, int dilation_w, int pad_w, ActType act_type, float leaky_alpha) {
  for (int oc = 0; oc < output_channel; oc++) {
    const float *filter_oc = filter + oc * kernel_w * input_channel;
    for (int w = 0; w < output_w; w++) {
      float value = 0.0f;
      for (int kw = 0; kw < kernel_w; kw++) {
        int w_in = w * stride_w - pad_w + kw * dilation_w;
        if (w_in < 0 || w_in >= input_w) {
          continue;
        }
        const float *x = input + w_in * input_channel;
        const float *f = filter_oc + kw * input_channel;
        for (int ic = 0; ic < input_channel; ic++) {
          value += f[ic] * x[ic];
        }
      }
      if (bias != NULL) {
        value += bias[oc];
      }
      if (act_type == ActType_Relu) {
        value = MSMAX(0.0f, value);
      } else if (act_type == ActType_Relu6) {
        value = MSMIN(6.0f, MSMAX(0.0f, value));
      } else if (act_type == ActType_LeakyRelu && value < 0.0f) {
        value *= leaky_alpha;
      }
      output[w * output_channel + oc] = value;
    }
  }
}

void Conv1DFp32LowMemory(const float *input, const float *filter, const float *bias, float *output,
                         const uint8_t *input_shape, const uint8_t *out_shape, Conv1DInferParameter conv_param) {
  Conv1DFp32LowMemoryImpl(input, filter, bias, output, input_shape[kNHWC_W], input_shape[kNHWC_C], out_shape[kNHWC_W],
                          out_shape[kNHWC_C], conv_param.kernel_w_, conv_param.stride_w_, conv_param.dilation_w_,
                          conv_param.pad_l_, conv_param.act_type_, conv_param.leaky_alpha_);
}

void Conv1DFp32LowMemory32(const float *input, const float *filter, const float *bias, float *output,
                           const int32_t *input_shape, const int32_t *out_shape, Conv1DInferParameter32 conv_param) {
  Conv1DFp32LowMemoryImpl(input, filter, bias, output, input_shape[kNHWC_W], input_shape[kNHWC_C], out_shape[kNHWC_W],
                          out_shape[kNHWC_C], conv_param.kernel_w_, conv_param.stride_w_, conv_param.dilation_w_,
                          conv_param.pad_l_, conv_param.act_type_, conv_param.leaky_alpha_);
}
