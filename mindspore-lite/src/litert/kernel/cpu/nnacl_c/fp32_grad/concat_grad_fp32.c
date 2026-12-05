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
#include "nnacl_c/fp32_grad/concat_grad_fp32.h"

#include <string.h>

void ConcatGradFp32(const float *dy, float *dx0, float *dx1, size_t outer_size, size_t axis_size0, size_t axis_size1,
                    size_t inner_size) {
  const size_t block0 = axis_size0 * inner_size;
  const size_t block1 = axis_size1 * inner_size;
  const size_t output_block = block0 + block1;

  for (size_t outer = 0; outer < outer_size; ++outer) {
    const float *dy_block = dy + outer * output_block;
    (void)memcpy(dx0 + outer * block0, dy_block, block0 * sizeof(float));
    (void)memcpy(dx1 + outer * block1, dy_block + block0, block1 * sizeof(float));
  }
}
