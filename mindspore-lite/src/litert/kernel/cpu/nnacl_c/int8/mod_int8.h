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

#ifndef NNACL_INT8_MOD_INT8_H_
#define NNACL_INT8_MOD_INT8_H_

#include "nnacl_c/op_base.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/quantize.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ModQuantArg {
  QuantArg in0_args_;  // zp_ = -zeroPoint (negated)
  QuantArg in1_args_;  // zp_ = -zeroPoint (negated)
  QuantArg out_args_;
  int output_activation_min_;
  int output_activation_max_;
  int output_multiplier_;
  int output_shift_;
  int fmod_;  // 0 = Python modulo (divisor sign), 1 = C fmod (dividend sign)
} ModQuantArg;

int ElementModInt8(const int8_t *input0, const int8_t *input1, int8_t *output, int element_size,
                   const ModQuantArg *quant_arg);
#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_MOD_INT8_H_
