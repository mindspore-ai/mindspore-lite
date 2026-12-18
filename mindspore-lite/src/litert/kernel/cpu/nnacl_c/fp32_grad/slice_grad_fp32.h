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
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SLICE_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SLICE_GRAD_FP32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The caller must validate static shapes and slice parameters before invoking this kernel.
// `begins` are non-negative, per-axis first input coordinates and every output element maps to
// exactly one input element (`begins[axis] + coordinate < input_shape[axis]`). `dx` is fully
// overwritten: it is zeroed, then the selected positions accumulate `dy`.
void SliceGradFp32(const float *dy, float *dx, const int32_t *input_shape, const int32_t *output_shape,
                   const int32_t *begins, int rank);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_SLICE_GRAD_FP32_H
