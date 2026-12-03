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

#include "nnacl_c/fp32_grad/adam_update_fp32.h"
#include <math.h>

static const float kUnitValue = 1.0f;

void AdamUpdateFp32(float *weight, const float *gradient, float *m, float *v, float *step, size_t elements,
                    float learning_rate, float beta1, float beta2, float epsilon) {
  const float current_step = *step + kUnitValue;
  const float one_minus_beta1 = kUnitValue - beta1;
  const float one_minus_beta2 = kUnitValue - beta2;
  const float first_moment_correction = kUnitValue - powf(beta1, current_step);
  const float second_moment_correction = kUnitValue - powf(beta2, current_step);
  for (size_t i = 0; i < elements; ++i) {
    const float grad = gradient[i];
    m[i] = beta1 * m[i] + one_minus_beta1 * grad;
    v[i] = beta2 * v[i] + one_minus_beta2 * grad * grad;
    const float corrected_m = m[i] / first_moment_correction;
    const float corrected_v = v[i] / second_moment_correction;
    weight[i] -= learning_rate * corrected_m / (sqrtf(corrected_v) + epsilon);
  }
  *step = current_step;
}
