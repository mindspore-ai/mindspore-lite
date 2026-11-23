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

#ifndef NNACL_INT8_CUMSUM_INT8_H_
#define NNACL_INT8_CUMSUM_INT8_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CumsumInt8QuantArg {
  int32_t input_zp_;
  int32_t output_zp_;
  int32_t output_activation_min_;
  int32_t output_activation_max_;
  int32_t multiplier_;
  int32_t left_shift_;
  int32_t right_shift_;
} CumsumInt8QuantArg;

void CumsumInt8(const int8_t *input, int8_t *output, int outer_dim, int axis_dim, int inner_dim, int exclusive,
                const CumsumInt8QuantArg *quant_arg);

void CumsumReverseInt8(const int8_t *input, int8_t *output, int outer_dim, int axis_dim, int inner_dim, int exclusive,
                       const CumsumInt8QuantArg *quant_arg);

// Micro codegen uses this wrapper when axis is a runtime input. It keeps generated code compact by computing
// outer/axis/inner dimensions here, then dispatching to the existing CumsumInt8 or CumsumReverseInt8 implementation.
void CumsumInt8WithRuntimeAxis(const int8_t *input, int8_t *output, const int *shape, int rank, int axis, int exclusive,
                               int reverse, const CumsumInt8QuantArg *quant_arg);

#ifdef __cplusplus
}
#endif
#endif  // NNACL_INT8_CUMSUM_INT8_H_
