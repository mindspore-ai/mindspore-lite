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
#ifndef NNACL_FP32_GRAD_STRIDED_SLICE_GRAD_FP32_H_
#define NNACL_FP32_GRAD_STRIDED_SLICE_GRAD_FP32_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The caller must validate shapes and slicing parameters before invoking this kernel.
void StridedSliceGradFp32(const float *dy, float *dx, const int32_t *input_shape, const int32_t *output_shape,
                          const int32_t *begins, const int32_t *strides, int rank);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_FP32_GRAD_STRIDED_SLICE_GRAD_FP32_H_
