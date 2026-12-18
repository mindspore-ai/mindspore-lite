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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SPARSE_NLL_LOSS_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SPARSE_NLL_LOSS_FP32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Sparse-label negative log likelihood, micro training synthetic loss.
 * log_probs holds per-row log-probabilities (model-side responsibility;
 * the kernel performs a pure negative index pick without normalization);
 * labels are INT32 class indices. grads must not alias log_probs/labels.
 */
void SparseNllLossFp32(const float *log_probs, const int32_t *labels, float *loss, float *grads, int batch_size,
                       int number_of_classes);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SPARSE_NLL_LOSS_FP32_H
