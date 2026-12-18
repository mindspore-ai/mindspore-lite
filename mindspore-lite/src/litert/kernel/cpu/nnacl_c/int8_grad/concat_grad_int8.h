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
#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_CONCAT_GRAD_INT8_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_CONCAT_GRAD_INT8_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

// QAS INT8 Concat backward slice: gradient buffers are FP32 and store
// quantized-coordinate gradients of their tensor. Copies the axis slice
// [offset_axis_size, offset_axis_size + axis_size) of dy into dx and converts
// the quantization domain with scale = sx_i / sy (zero-point independent).
// scale == 1.0f takes a bit-exact memcpy branch; dy and dx must not overlap.
void ConcatGradInt8Slice(const float *dy, float *dx, size_t outer_size, size_t axis_size, size_t inner_size,
                         size_t offset_axis_size, size_t output_axis_size, float scale);

#ifdef __cplusplus
}
#endif
#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_INT8_GRAD_CONCAT_GRAD_INT8_H
