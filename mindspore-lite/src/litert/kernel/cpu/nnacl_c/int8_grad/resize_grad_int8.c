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
#include "nnacl_c/int8_grad/resize_grad_int8.h"
#include "nnacl_c/fp32_grad/resize_grad_fp32.h"
int ResizeGradInt8(const float *dy, float *dx, const int *input_shape, const int *output_shape, int method,
                   int coordinate_transform_mode, int nearest_mode, float input_output_scale_ratio) {
  if (input_output_scale_ratio <= 0.0f) return -1;
  int ret = ResizeGradFp32(dy, dx, input_shape, output_shape, method, coordinate_transform_mode, nearest_mode);
  if (ret != 0) return ret;
  int elements = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3];
  for (int i = 0; i < elements; ++i) dx[i] *= input_output_scale_ratio;
  return 0;
}
