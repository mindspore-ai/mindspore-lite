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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CROSS_ENTROPY_WITH_LOGITS_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CROSS_ENTROPY_WITH_LOGITS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Dense-label cross entropy over raw logits, micro training synthetic loss.
 * labels are FP32 with the same layout as logits (one-hot or soft targets);
 * grads must not alias logits/labels: softmax is recomputed in place.
 */
void CrossEntropyWithLogitsFp32(const float *logits, const float *labels, float *loss, float *grads, int batch_size,
                                int number_of_classes);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CROSS_ENTROPY_WITH_LOGITS_H
