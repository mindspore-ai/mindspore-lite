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
#ifndef NNACL_FP32_GRAD_CONCAT_GRAD_FP32_H_
#define NNACL_FP32_GRAD_CONCAT_GRAD_FP32_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Splits the gradient of a two-input Concat. All pointers and dimensions must be validated by the caller.
void ConcatGradFp32(const float *dy, float *dx0, float *dx1, size_t outer_size, size_t axis_size0, size_t axis_size1,
                    size_t inner_size);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_FP32_GRAD_CONCAT_GRAD_FP32_H_
