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

#include "nnacl_c/fp32_grad/gather_grad_fp32.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "nnacl_c/errorcode.h"

static int GatherGradSafeMultiply(size_t lhs, size_t rhs, size_t *result) {
  if (result == NULL || (rhs != 0 && lhs > SIZE_MAX / rhs)) {
    return NNACL_PARAM_INVALID;
  }
  *result = lhs * rhs;
  return NNACL_OK;
}

static int GatherGradRangesOverlap(const void *lhs, size_t lhs_size, const void *rhs, size_t rhs_size) {
  const uintptr_t lhs_begin = (uintptr_t)lhs;
  const uintptr_t rhs_begin = (uintptr_t)rhs;
  if (lhs_size > UINTPTR_MAX - lhs_begin || rhs_size > UINTPTR_MAX - rhs_begin) {
    return 1;
  }
  return lhs_begin < rhs_begin + rhs_size && rhs_begin < lhs_begin + lhs_size;
}

static int GatherGradValidate(const float *dy, const int32_t *indices, const float *dx, int outer_size, int axis_size,
                              int indices_num, int inner_size, size_t *bytes) {
  size_t output_elements = 0;
  size_t dy_bytes = 0;
  size_t indices_bytes = 0;
  size_t dx_elements = 0;
  size_t dx_bytes = 0;
  if (GatherGradSafeMultiply((size_t)outer_size, (size_t)indices_num, &output_elements) != NNACL_OK ||
      GatherGradSafeMultiply(output_elements, (size_t)inner_size, &output_elements) != NNACL_OK ||
      GatherGradSafeMultiply(output_elements, sizeof(float), &dy_bytes) != NNACL_OK ||
      GatherGradSafeMultiply((size_t)indices_num, sizeof(int32_t), &indices_bytes) != NNACL_OK ||
      GatherGradSafeMultiply((size_t)outer_size, (size_t)axis_size, &dx_elements) != NNACL_OK ||
      GatherGradSafeMultiply(dx_elements, (size_t)inner_size, &dx_elements) != NNACL_OK ||
      GatherGradSafeMultiply(dx_elements, sizeof(float), &dx_bytes) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  if (GatherGradRangesOverlap(dy, dy_bytes, dx, dx_bytes) ||
      GatherGradRangesOverlap(indices, indices_bytes, dx, dx_bytes)) {
    return NNACL_PARAM_INVALID;
  }
  *bytes = dx_bytes;
  return NNACL_OK;
}

int GatherGradFp32(const float *dy, const int32_t *indices, float *dx, int outer_size, int axis_size, int indices_num,
                   int inner_size) {
  if (dy == NULL || indices == NULL || dx == NULL) {
    return NNACL_NULL_PTR;
  }
  if (outer_size <= 0 || axis_size <= 0 || indices_num <= 0 || inner_size <= 0) {
    return NNACL_PARAM_INVALID;
  }

  size_t dx_bytes = 0;
  if (GatherGradValidate(dy, indices, dx, outer_size, axis_size, indices_num, inner_size, &dx_bytes) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }

  for (int index = 0; index < indices_num; ++index) {
    if (indices[index] < -axis_size || indices[index] >= axis_size) {
      return NNACL_PARAM_INVALID;
    }
  }

  (void)memset(dx, 0, dx_bytes);
  for (int outer = 0; outer < outer_size; ++outer) {
    for (int index = 0; index < indices_num; ++index) {
      int axis_index = indices[index];
      if (axis_index < 0) {
        axis_index += axis_size;
      }
      const size_t output_base = ((size_t)outer * (size_t)indices_num + (size_t)index) * (size_t)inner_size;
      const size_t input_base = ((size_t)outer * (size_t)axis_size + (size_t)axis_index) * (size_t)inner_size;
      for (int inner = 0; inner < inner_size; ++inner) {
        dx[input_base + (size_t)inner] += dy[output_base + (size_t)inner];
      }
    }
  }
  return NNACL_OK;
}
