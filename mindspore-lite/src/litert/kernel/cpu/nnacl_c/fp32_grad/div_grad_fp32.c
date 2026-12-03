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
#include "nnacl_c/fp32_grad/div_grad_fp32.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/errorcode.h"

static const int kPreviousStrideAxisOffset = 2;

static int SafeMultiply(size_t lhs, size_t rhs, size_t *result) {
  if (result == NULL || (rhs != 0 && lhs > SIZE_MAX / rhs)) {
    return NNACL_PARAM_INVALID;
  }
  *result = lhs * rhs;
  return NNACL_OK;
}

static int ValidateDivGradShape(const int32_t *input0_shape, const int32_t *input1_shape, const int32_t *output_shape,
                                int rank, size_t *input0_elements, size_t *input1_elements, size_t *output_elements,
                                bool *reduce_input0, bool *reduce_input1) {
  if (input0_shape == NULL || input1_shape == NULL || output_shape == NULL || input0_elements == NULL ||
      input1_elements == NULL || output_elements == NULL || reduce_input0 == NULL || reduce_input1 == NULL ||
      rank <= 0 || rank > ARITHMETIC_SUPPORT_DIMS_NUM) {
    return NNACL_PARAM_INVALID;
  }

  size_t input0_size = 1;
  size_t input1_size = 1;
  size_t output_size = 1;
  bool needs_reduce0 = false;
  bool needs_reduce1 = false;
  for (int axis = 0; axis < rank; ++axis) {
    const int32_t input0_dim = input0_shape[axis];
    const int32_t input1_dim = input1_shape[axis];
    const int32_t output_dim = output_shape[axis];
    const int32_t broadcast_dim = input0_dim > input1_dim ? input0_dim : input1_dim;
    if (input0_dim <= 0 || input1_dim <= 0 || output_dim <= 0 || (input0_dim != 1 && input0_dim != output_dim) ||
        (input1_dim != 1 && input1_dim != output_dim) || broadcast_dim != output_dim ||
        SafeMultiply(input0_size, (size_t)input0_dim, &input0_size) != NNACL_OK ||
        SafeMultiply(input1_size, (size_t)input1_dim, &input1_size) != NNACL_OK ||
        SafeMultiply(output_size, (size_t)output_dim, &output_size) != NNACL_OK) {
      return NNACL_PARAM_INVALID;
    }
    needs_reduce0 = needs_reduce0 || (input0_dim == 1 && output_dim != 1);
    needs_reduce1 = needs_reduce1 || (input1_dim == 1 && output_dim != 1);
  }
  *input0_elements = input0_size;
  *input1_elements = input1_size;
  *output_elements = output_size;
  *reduce_input0 = needs_reduce0;
  *reduce_input1 = needs_reduce1;
  return NNACL_OK;
}

int DivGradFp32(const float *dy, const float *input0, const float *input1, float *dx0, float *dx1,
                const int32_t *input0_shape, const int32_t *input1_shape, const int32_t *output_shape, int rank) {
  if (dy == NULL || input0 == NULL || input1 == NULL || dx0 == NULL || dx1 == NULL) {
    return NNACL_NULL_PTR;
  }

  size_t input0_elements = 0;
  size_t input1_elements = 0;
  size_t output_elements = 0;
  bool reduce_input0 = false;
  bool reduce_input1 = false;
  if (ValidateDivGradShape(input0_shape, input1_shape, output_shape, rank, &input0_elements, &input1_elements,
                           &output_elements, &reduce_input0, &reduce_input1) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  if ((reduce_input0 && dy == dx0) || (reduce_input1 && dy == dx1)) {
    return NNACL_PARAM_INVALID;
  }

  size_t input0_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  size_t input1_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  size_t output_strides[ARITHMETIC_SUPPORT_DIMS_NUM] = {0};
  input0_strides[rank - 1] = 1;
  input1_strides[rank - 1] = 1;
  output_strides[rank - 1] = 1;
  for (int axis = rank - kPreviousStrideAxisOffset; axis >= 0; --axis) {
    if (SafeMultiply(input0_strides[axis + 1], (size_t)input0_shape[axis + 1], &input0_strides[axis]) != NNACL_OK ||
        SafeMultiply(input1_strides[axis + 1], (size_t)input1_shape[axis + 1], &input1_strides[axis]) != NNACL_OK ||
        SafeMultiply(output_strides[axis + 1], (size_t)output_shape[axis + 1], &output_strides[axis]) != NNACL_OK) {
      return NNACL_PARAM_INVALID;
    }
  }

  if (reduce_input0) {
    for (size_t i = 0; i < input0_elements; ++i) {
      dx0[i] = 0.0f;
    }
  }
  if (reduce_input1) {
    for (size_t i = 0; i < input1_elements; ++i) {
      dx1[i] = 0.0f;
    }
  }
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
    const float grad = dy[output_index] / input1[input1_index];
    if (reduce_input0) {
      dx0[input0_index] += grad;
    } else {
      dx0[input0_index] = grad;
    }
    const float dx1_grad = -input0[input0_index] * grad / input1[input1_index];
    if (reduce_input1) {
      dx1[input1_index] += dx1_grad;
    } else {
      dx1[input1_index] = dx1_grad;
    }
  }
  return NNACL_OK;
}
