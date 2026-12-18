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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_GATHER_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_GATHER_GRAD_FP32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Gather backward for both FP32 and QAS INT8 training: gradients are always
// FP32 buffers sized by the forward tensor element counts. Negative indices
// are normalized with axis_size like the forward Gather kernel; repeated
// indices accumulate into the same dx element. dy/dx and indices/dx must not
// overlap; dx is zeroed before the scatter-add.
int GatherGradFp32(const float *dy, const int32_t *indices, float *dx, int outer_size, int axis_size, int indices_num,
                   int inner_size);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_GATHER_GRAD_FP32_H
