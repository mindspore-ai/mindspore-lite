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

#include "nnacl_c/fp32_grad/bce_with_logits_fp32.h"
#include <math.h>

void BceWithLogitsFp32(const float *logits, const float *targets, float *loss, float *grads, int element_num) {
  const float count = (float)element_num;
  float total = 0.0f;
  for (int i = 0; i < element_num; ++i) {
    const float z = logits[i];
    const float t = targets[i];
    /* Numerically stable elementwise BCE: max(z,0) - z*t + log1p(exp(-|z|)) */
    const float max_z = z > 0.0f ? z : 0.0f;
    total += max_z - z * t + log1pf(expf(-fabsf(z)));
    grads[i] = (1.0f / (1.0f + expf(-z)) - t) / count;
  }
  loss[0] = total / count;
}
