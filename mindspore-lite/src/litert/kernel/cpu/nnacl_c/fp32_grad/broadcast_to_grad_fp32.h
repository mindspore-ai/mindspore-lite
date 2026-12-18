/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BROADCAST_TO_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BROADCAST_TO_GRAD_FP32_H

#ifdef __cplusplus
extern "C" {
#endif

// Reduces an output gradient to a right-aligned broadcast input shape.
// Shape validity is checked by the converter. dy and dx must not overlap.
void BroadcastToGradFp32(const float *dy, float *dx, const int *input_shape, const int *output_shape, int input_rank,
                         int output_rank);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_BROADCAST_TO_GRAD_FP32_H
