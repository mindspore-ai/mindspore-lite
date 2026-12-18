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
#include "nnacl_c/int8_grad/div_grad_int8.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/errorcode.h"

static int SafeMultiply(size_t lhs, size_t rhs, size_t *result) {
  if (result == NULL || (rhs != 0 && lhs > SIZE_MAX / rhs)) {
    return NNACL_PARAM_INVALID;
  }
  *result = lhs * rhs;
  return NNACL_OK;
}

static int RangesOverlap(const void *lhs, size_t lhs_bytes, const void *rhs, size_t rhs_bytes) {
  const uintptr_t lhs_begin = (uintptr_t)lhs;
  const uintptr_t rhs_begin = (uintptr_t)rhs;
  return lhs_begin < rhs_begin ? rhs_begin - lhs_begin < lhs_bytes : lhs_begin - rhs_begin < rhs_bytes;
}

static int CompatibleDimensions(int dim0, int dim1, int out_dim) {
  return dim0 > 0 && dim1 > 0 && (dim0 == 1 || dim0 == out_dim) && (dim1 == 1 || dim1 == out_dim) &&
         (dim0 > dim1 ? dim0 : dim1) == out_dim;
}

static int ValidateShape(const int32_t *input0_shape, const int32_t *input1_shape, const int32_t *output_shape,
                         int rank, size_t *input0_elements, size_t *input1_elements, size_t *output_elements) {
  if (input0_shape == NULL || input1_shape == NULL || output_shape == NULL || input0_elements == NULL ||
      input1_elements == NULL || output_elements == NULL || rank <= 0 || rank > ARITHMETIC_SUPPORT_DIMS_NUM) {
    return NNACL_PARAM_INVALID;
  }
  size_t input0_size = 1;
  size_t input1_size = 1;
  size_t output_size = 1;
  for (int axis = 0; axis < rank; ++axis) {
    const int32_t dim0 = input0_shape[axis];
    const int32_t dim1 = input1_shape[axis];
    const int32_t out_dim = output_shape[axis];
    if (!CompatibleDimensions(dim0, dim1, out_dim) ||
        SafeMultiply(input0_size, (size_t)dim0, &input0_size) != NNACL_OK ||
        SafeMultiply(input1_size, (size_t)dim1, &input1_size) != NNACL_OK ||
        SafeMultiply(output_size, (size_t)out_dim, &output_size) != NNACL_OK) {
      return NNACL_PARAM_INVALID;
    }
  }
  if (output_size > SIZE_MAX / sizeof(float)) {
    return NNACL_PARAM_INVALID;
  }
  *input0_elements = input0_size;
  *input1_elements = input1_size;
  *output_elements = output_size;
  return NNACL_OK;
}

static int ValidateGradDestinations(const float *dy, const int8_t *input0, const int8_t *input1, const float *dx0,
                                    const float *dx1, size_t input0_elements, size_t input1_elements,
                                    size_t output_elements) {
  if (dx0 != NULL && (RangesOverlap(dy, output_elements * sizeof(float), dx0, input0_elements * sizeof(float)) ||
                      RangesOverlap(input0, input0_elements * sizeof(int8_t), dx0, input0_elements * sizeof(float)) ||
                      RangesOverlap(input1, input1_elements * sizeof(int8_t), dx0, input0_elements * sizeof(float)))) {
    return NNACL_PARAM_INVALID;
  }
  if (dx1 != NULL && (RangesOverlap(dy, output_elements * sizeof(float), dx1, input1_elements * sizeof(float)) ||
                      RangesOverlap(input0, input0_elements * sizeof(int8_t), dx1, input1_elements * sizeof(float)) ||
                      RangesOverlap(input1, input1_elements * sizeof(int8_t), dx1, input1_elements * sizeof(float)))) {
    return NNACL_PARAM_INVALID;
  }
  if (dx0 != NULL && dx1 != NULL &&
      RangesOverlap(dx0, input0_elements * sizeof(float), dx1, input1_elements * sizeof(float))) {
    return NNACL_PARAM_INVALID;
  }
  return NNACL_OK;
}

static int PositiveScale(float scale) { return isfinite(scale) && scale > 0.0f; }

static int InitializeDivGradients(const int8_t *input1, int32_t input1_zero_point, size_t input0_elements,
                                  size_t input1_elements, float *dx0, float *dx1) {
  for (size_t i = 0; i < input1_elements; ++i) {
    if ((int32_t)input1[i] == input1_zero_point) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
  }

  if (dx0 != NULL) {
    for (size_t i = 0; i < input0_elements; ++i) {
      dx0[i] = 0.0f;
    }
  }
  if (dx1 != NULL) {
    for (size_t i = 0; i < input1_elements; ++i) {
      dx1[i] = 0.0f;
    }
  }
  return NNACL_OK;
}

static void BuildDivStrides(const int32_t *shape, int rank, size_t *strides) {
  strides[rank - 1] = 1;
  for (int axis = rank - 2; axis >= 0; --axis) {
    strides[axis] = strides[axis + 1] * (size_t)shape[axis + 1];
  }
}

int DivGradInt8(const float *dy, const int8_t *input0, const int8_t *input1, float *dx0, float *dx1,
                const int32_t *input0_shape, const int32_t *input1_shape, const int32_t *output_shape, int rank,
                float input0_scale, float input1_scale, float output_scale, int32_t input0_zero_point,
                int32_t input1_zero_point) {
  if (dy == NULL || input0 == NULL || input1 == NULL || (dx0 == NULL && dx1 == NULL) || !PositiveScale(input0_scale) ||
      !PositiveScale(input1_scale) || !PositiveScale(output_scale)) {
    return NNACL_PARAM_INVALID;
  }
  size_t input0_elements = 0;
  size_t input1_elements = 0;
  size_t output_elements = 0;
  if (ValidateShape(input0_shape, input1_shape, output_shape, rank, &input0_elements, &input1_elements,
                    &output_elements) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  if (ValidateGradDestinations(dy, input0, input1, dx0, dx1, input0_elements, input1_elements, output_elements) !=
      NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  int ret = InitializeDivGradients(input1, input1_zero_point, input0_elements, input1_elements, dx0, dx1);
  if (ret != NNACL_OK) {
    return ret;
  }
  size_t input0_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  size_t input1_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  size_t output_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  // The shape products have already been checked by ValidateShape.
  BuildDivStrides(input0_shape, rank, input0_strides);
  BuildDivStrides(input1_shape, rank, input1_strides);
  BuildDivStrides(output_shape, rank, output_strides);
  const float ratio0 = input0_scale / output_scale;
  const float ratio1 = input1_scale / output_scale;
  for (size_t output_index = 0; output_index < output_elements; ++output_index) {
    size_t remaining = output_index;
    size_t input0_index = 0;
    size_t input1_index = 0;
    for (int axis = 0; axis < rank; ++axis) {
      const size_t coordinate = remaining / output_strides[axis];
      remaining %= output_strides[axis];
      if (input0_shape[axis] != 1) {
        input0_index += coordinate * input0_strides[axis];
      }
      if (input1_shape[axis] != 1) {
        input1_index += coordinate * input1_strides[axis];
      }
    }
    const float real_input0 = input0_scale * ((float)input0[input0_index] - (float)input0_zero_point);
    const float real_input1 = input1_scale * ((float)input1[input1_index] - (float)input1_zero_point);
    const float local_dx0 = dy[output_index] * ratio0 / real_input1;
    const float local_dx1 = -dy[output_index] * ratio1 * real_input0 / (real_input1 * real_input1);
    if (dx0 != NULL) {
      dx0[input0_index] += local_dx0;
    }
    if (dx1 != NULL) {
      dx1[input1_index] += local_dx1;
    }
  }
  return NNACL_OK;
}
