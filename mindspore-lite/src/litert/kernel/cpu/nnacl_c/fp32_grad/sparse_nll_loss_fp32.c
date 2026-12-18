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

#include "nnacl_c/fp32_grad/sparse_nll_loss_fp32.h"

void SparseNllLossFp32(const float *log_probs, const int32_t *labels, float *loss, float *grads, int batch_size,
                       int number_of_classes) {
  for (int batch = 0; batch < batch_size; ++batch) {
    const int offset = batch * number_of_classes;
    const int label = labels[batch];
    for (int cls = 0; cls < number_of_classes; ++cls) {
      grads[offset + cls] = 0.0f;
    }
    loss[batch] = -log_probs[offset + label];
    grads[offset + label] = -1.0f;
  }
}
