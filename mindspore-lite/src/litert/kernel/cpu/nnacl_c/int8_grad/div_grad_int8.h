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
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_DIV_GRAD_INT8_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_DIV_GRAD_INT8_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int DivGradInt8(const float *dy, const int8_t *input0, const int8_t *input1, float *dx0, float *dx1,
                const int32_t *input0_shape, const int32_t *input1_shape, const int32_t *output_shape, int rank,
                float input0_scale, float input1_scale, float output_scale, int32_t input0_zero_point,
                int32_t input1_zero_point);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_DIV_GRAD_INT8_H
