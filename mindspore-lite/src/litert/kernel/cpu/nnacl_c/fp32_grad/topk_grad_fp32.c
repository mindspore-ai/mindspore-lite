/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "nnacl_c/fp32_grad/topk_grad_fp32.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "nnacl_c/errorcode.h"

static int TopKGradSafeMultiply(size_t lhs, size_t rhs, size_t *result) {
  if (result == NULL || (rhs != 0 && lhs > SIZE_MAX / rhs)) {
    return NNACL_PARAM_INVALID;
  }
  *result = lhs * rhs;
  return NNACL_OK;
}

static int TopKGradRangesOverlap(const void *lhs, size_t lhs_size, const void *rhs, size_t rhs_size) {
  const uintptr_t lhs_begin = (uintptr_t)lhs;
  const uintptr_t rhs_begin = (uintptr_t)rhs;
  if (lhs_size > UINTPTR_MAX - lhs_begin || rhs_size > UINTPTR_MAX - rhs_begin) {
    return 1;
  }
  return lhs_begin < rhs_begin + rhs_size && rhs_begin < lhs_begin + lhs_size;
}

int TopKGradFp32(const float *dy, const int32_t *indices, float *dx, int outer_size, int axis_size, int inner_size,
                 int k) {
  if (dy == NULL || indices == NULL || dx == NULL) {
    return NNACL_NULL_PTR;
  }
  if (outer_size <= 0 || axis_size <= 0 || inner_size <= 0 || k <= 0 || k > axis_size) {
    return NNACL_PARAM_INVALID;
  }

  size_t output_elements = 0;
  size_t dy_bytes = 0;
  size_t indices_bytes = 0;
  size_t dx_elements = 0;
  size_t dx_bytes = 0;
  if (TopKGradSafeMultiply((size_t)outer_size, (size_t)k, &output_elements) != NNACL_OK ||
      TopKGradSafeMultiply(output_elements, (size_t)inner_size, &output_elements) != NNACL_OK ||
      TopKGradSafeMultiply(output_elements, sizeof(float), &dy_bytes) != NNACL_OK ||
      TopKGradSafeMultiply(output_elements, sizeof(int32_t), &indices_bytes) != NNACL_OK ||
      TopKGradSafeMultiply((size_t)outer_size, (size_t)axis_size, &dx_elements) != NNACL_OK ||
      TopKGradSafeMultiply(dx_elements, (size_t)inner_size, &dx_elements) != NNACL_OK ||
      TopKGradSafeMultiply(dx_elements, sizeof(float), &dx_bytes) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  if (TopKGradRangesOverlap(dy, dy_bytes, dx, dx_bytes) ||
      TopKGradRangesOverlap(indices, indices_bytes, dx, dx_bytes)) {
    return NNACL_PARAM_INVALID;
  }

  for (size_t output_index = 0; output_index < output_elements; ++output_index) {
    if (indices[output_index] < 0 || indices[output_index] >= axis_size) {
      return NNACL_PARAM_INVALID;
    }
  }

  (void)memset(dx, 0, dx_bytes);
  for (int outer = 0; outer < outer_size; ++outer) {
    for (int topk = 0; topk < k; ++topk) {
      for (int inner = 0; inner < inner_size; ++inner) {
        const size_t output_index = ((size_t)outer * (size_t)k + (size_t)topk) * (size_t)inner_size + (size_t)inner;
        const size_t input_index =
          ((size_t)outer * (size_t)axis_size + (size_t)indices[output_index]) * (size_t)inner_size + (size_t)inner;
        dx[input_index] += dy[output_index];
      }
    }
  }
  return NNACL_OK;
}
