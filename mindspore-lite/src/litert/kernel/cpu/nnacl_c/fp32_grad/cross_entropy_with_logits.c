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

#include "nnacl_c/fp32_grad/cross_entropy_with_logits.h"
#include <math.h>

void CrossEntropyWithLogitsFp32(const float *logits, const float *labels, float *loss, float *grads, int batch_size,
                                int number_of_classes) {
  if (number_of_classes <= 0) {
    return;
  }
  for (int batch = 0; batch < batch_size; ++batch) {
    const int offset = batch * number_of_classes;
    float max_logit = logits[offset];
    for (int cls = 1; cls < number_of_classes; ++cls) {
      max_logit = logits[offset + cls] > max_logit ? logits[offset + cls] : max_logit;
    }
    float sum = 0.0f;
    for (int cls = 0; cls < number_of_classes; ++cls) {
      grads[offset + cls] = expf(logits[offset + cls] - max_logit);
      sum += grads[offset + cls];
    }
    for (int cls = 0; cls < number_of_classes; ++cls) {
      grads[offset + cls] /= sum;
    }
    float dot = 0.0f;
    for (int cls = 0; cls < number_of_classes; ++cls) {
      dot += labels[offset + cls] * logits[offset + cls];
    }
    if (sum <= 0.0f) {
      return;
    }
    loss[batch] = logf(sum) + max_logit - dot;
    for (int cls = 0; cls < number_of_classes; ++cls) {
      grads[offset + cls] -= labels[offset + cls];
    }
  }
}
