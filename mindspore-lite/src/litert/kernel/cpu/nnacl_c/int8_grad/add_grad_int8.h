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

#ifndef NNACL_C_INT8_GRAD_ADD_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_ADD_GRAD_INT8_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// QAS Add backward in quantized coordinates: dy/dx are FP32 gradients stored
// in the output/input quantization domains. Each dx rescales dy by its own
// input-to-output scale ratio; dx0/dx1 are optional and independently NULL.
void AddGradInt8(const float *dy, float *dx0, float *dx1, int elements, float dx0_scale_ratio, float dx1_scale_ratio);
#ifdef __cplusplus
}
#endif
#endif  // NNACL_C_INT8_GRAD_ADD_GRAD_INT8_H_
