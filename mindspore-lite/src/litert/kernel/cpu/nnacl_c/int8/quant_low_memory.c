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

#include <math.h>
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/errorcode.h"

// The only quantize entry the low-memory generated code references, isolated
// in its own translation unit so linking it does not drag in the full
// quant_dtype_cast_int8.o (DoQuantizeFp32ToInt8 / UInt8 variants / channel
// row-col packers).
int DoQuantizeFp32ToInt8LowMemory(const float *real_values, int8_t *quant_values, float scale, int32_t zp, int size) {
  const float multiplier = 1.0f / scale;
  for (int i = 0; i < size; ++i) {
    int32_t tmp = (int32_t)roundf(multiplier * real_values[i]) + zp;
    tmp = tmp > INT8_MAX ? INT8_MAX : (tmp < INT8_MIN ? INT8_MIN : tmp);
    quant_values[i] = (int8_t)tmp;
  }
  return NNACL_OK;
}
int DoDequantizeInt8ToFp32LowMemory(const int8_t *quant_values, float *real_values, float scale, int32_t zp, int size) {
  // low-memory variant: no arg checks, no arch branches - one flat loop
  for (int i = 0; i < size; i++) {
    real_values[i] = (quant_values[i] - zp) * scale;
  }
  return NNACL_OK;
}
