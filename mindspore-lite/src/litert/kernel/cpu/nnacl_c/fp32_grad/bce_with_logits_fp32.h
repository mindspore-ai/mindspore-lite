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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BCE_WITH_LOGITS_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BCE_WITH_LOGITS_FP32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Binary cross entropy with fused sigmoid, micro training synthetic loss.
 * logits are raw scores (any real value); targets are FP32 with the same
 * layout (binary {0,1} or soft values in [0,1]). Mean reduction over all
 * elements. grads must not alias logits/targets.
 */
void BceWithLogitsFp32(const float *logits, const float *targets, float *loss, float *grads, int element_num);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BCE_WITH_LOGITS_FP32_H
