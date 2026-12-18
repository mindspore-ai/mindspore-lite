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
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_POW_GRAD_INT8_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_POW_GRAD_INT8_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int PowGradInt8(const float *dy, const int8_t *x, const int8_t *exponent, float *dx, float *d_exponent,
                const int *x_shape, const int *exponent_shape, const int *output_shape, int rank, int input_zero_point,
                float input_scale, int exponent_zero_point, float exponent_scale, float output_scale,
                int output_zero_point, float shift);
int PowGradInt8Ex(const float *dy, const int8_t *x, const int8_t *exponent, const int8_t *y, float *dx,
                  float *d_exponent, const int *x_shape, const int *exponent_shape, const int *output_shape, int rank,
                  int exponent_const, float input_scale, float exponent_scale, float output_scale, int input_zero_point,
                  int exponent_zero_point, int output_zero_point, float scale, float shift);
#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_POW_GRAD_INT8_H
