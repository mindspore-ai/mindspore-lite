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

#include "nnacl_c/int8/mod_int8.h"
#include "nnacl_c/int8/fixed_point.h"

int ElementModInt8(const int8_t *input0, const int8_t *input1, int8_t *output, int element_size,
                   const ModQuantArg *quant_arg) {
  int32_t zp0 = quant_arg->in0_args_.zp_;
  int32_t zp1 = quant_arg->in1_args_.zp_;
  int32_t out_zp = quant_arg->out_args_.zp_;
  int32_t multiplier = quant_arg->output_multiplier_;
  int32_t shift = quant_arg->output_shift_;
  int32_t act_min = quant_arg->output_activation_min_;
  int32_t act_max = quant_arg->output_activation_max_;
  int fmod = quant_arg->fmod_;

  for (int i = 0; i < element_size; i++) {
    int32_t a = zp0 + (int32_t)input0[i];
    int32_t b = zp1 + (int32_t)input1[i];
    if (b == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }

    int32_t mod_int = a % b;
    if (fmod == 0) {
      // Python-style modulo: remainder sign follows divisor
      if ((mod_int < 0 && b > 0) || (mod_int > 0 && b < 0)) {
        mod_int += b;
      }
    }

    int32_t quant_val;
    if (shift >= 0) {
      // scale_in/out_scale >= 1: left-shift before multiply
      int32_t left_shift = shift > 31 ? 31 : shift;
      int32_t shifted = (int32_t)((uint32_t)mod_int << left_shift);
      int32_t raw = SaturatingRoundingDoublingHighMul(shifted, multiplier);
      quant_val = raw + out_zp;
    } else {
      // scale_in/out_scale < 1: multiply then right-shift
      int32_t raw = SaturatingRoundingDoublingHighMul(mod_int, multiplier);
      quant_val = RoundingDivideByPOT(raw, -shift) + out_zp;
    }
    output[i] = (int8_t)MSMAX(act_min, MSMIN(quant_val, act_max));
  }
  return NNACL_OK;
}
