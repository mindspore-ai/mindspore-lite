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

#ifndef MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_MSE_LOSS_FP32_H_
#define MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_MSE_LOSS_FP32_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void MseLossFp32(const float *prediction, const float *target, float *loss, float *d_prediction, size_t elements);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_LITE_SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_MSE_LOSS_FP32_H_
