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

#ifndef NNACL_INT8_CONV3X3_INT8_LOW_MEMORY_H_
#define NNACL_INT8_CONV3X3_INT8_LOW_MEMORY_H_

#include <stdbool.h>

#include "nnacl_c/int8/conv_int8_low_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

// ConvInt8LowMemory for the 3x3 kernel. A convolution with unit stride and dilation and one pixel of padding per
// side whose geometry has a compile-time kernel (see conv3x3_int8_low_memory.c) runs that kernel; every other 3x3
// conv falls back to ConvInt8LowMemory.
void Conv3x3Int8LowMemory(const int8_t *input, int8_t *output, const int8_t *filter, const int32_t *bias,
                          const int32_t *input_shape, const int32_t *output_shape, const ConvParameter *conv_param,
                          bool nearest_even);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_CONV3X3_INT8_LOW_MEMORY_H_
