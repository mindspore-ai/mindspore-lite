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
#include "nnacl_c/fp32_grad/grad_accum_fp32.h"
void GradAccumFp32(const float *const *inputs, size_t input_count, float *output, size_t elements) {
  for (size_t i = 0; i < elements; ++i) {
    float sum = 0.0f;
    for (size_t input_index = 0; input_index < input_count; ++input_index) {
      sum += inputs[input_index][i];
    }
    output[i] = sum;
  }
}
