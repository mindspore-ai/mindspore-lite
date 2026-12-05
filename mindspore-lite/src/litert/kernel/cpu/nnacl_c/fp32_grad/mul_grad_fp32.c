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
#include "nnacl_c/fp32_grad/mul_grad_fp32.h"
void MulGradFp32(const float *dy, const float *output, const float *x0, const float *x1, float *dx0, float *dx1,
                 size_t elements, int apply_relu) {
  for (size_t i = 0; i < elements; ++i) {
    const float grad = apply_relu && output[i] <= 0.0f ? 0.0f : dy[i];
    if (dx0 != NULL) {
      dx0[i] = grad * x1[i];
    }
    if (dx1 != NULL) {
      dx1[i] = grad * x0[i];
    }
  }
}
