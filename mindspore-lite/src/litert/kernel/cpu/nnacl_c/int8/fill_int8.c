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

#include "nnacl_c/int8/fill_int8.h"
#include <math.h>
#include <string.h>

void FillInt8(int8_t *output, int size, const int8_t *input, const FillQuantArg *quant) {
  if (output == NULL || input == NULL || quant == NULL) {
    return;
  }
  if (size <= 0) {
    return;
  }
  if (quant->out_scale_ <= 0.0f) {
    return;
  }
  float ratio = quant->in_scale_ / quant->out_scale_;
  int32_t val = (int32_t)lrintf((float)(input[0] - quant->in_zp_) * ratio) + quant->out_zp_;
  int8_t fill_val = (int8_t)MSMAX(MSMIN(val, INT8_MAX), INT8_MIN);
  (void)memset(output, fill_val, size * sizeof(int8_t));
}
