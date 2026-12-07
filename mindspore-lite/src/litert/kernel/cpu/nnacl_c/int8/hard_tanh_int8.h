/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#ifndef NNACL_INT8_HARD_TANH_INT8_H_
#define NNACL_INT8_HARD_TANH_INT8_H_

#include "nnacl_c/op_base.h"

typedef struct HardTanhQuantArg {
  bool quant_type;
  int32_t in_zp_;
  int32_t out_zp_;
  double in_scale_;
  double out_scale_;
} HardTanhQuantArg;

#ifdef __cplusplus
extern "C" {
#endif

void HardTanhInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t min, int8_t max);

void HardTanhQuantInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t min, int8_t max,
                       const HardTanhQuantArg *quant);

void DynamicHardTanhQuantInt8(const int8_t *input_ptr, int8_t *output_ptr, int32_t size, int8_t *min, int8_t *max,
                              const HardTanhQuantArg *quant);
#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_HARD_TANH_INT8_H_
