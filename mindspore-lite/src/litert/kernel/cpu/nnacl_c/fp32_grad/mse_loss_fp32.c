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

#include "nnacl_c/fp32_grad/mse_loss_fp32.h"

static const float kMseGradientFactor = 2.0f;
static const float kInitialSquaredError = 0.0f;

void MseLossFp32(const float *prediction, const float *target, float *loss, float *d_prediction, size_t elements) {
  float squared_error_sum = kInitialSquaredError;
  const float gradient_scale = kMseGradientFactor / (float)elements;
  for (size_t i = 0; i < elements; ++i) {
    const float difference = prediction[i] - target[i];
    squared_error_sum += difference * difference;
    d_prediction[i] = gradient_scale * difference;
  }
  loss[0] = squared_error_sum / (float)elements;
}
