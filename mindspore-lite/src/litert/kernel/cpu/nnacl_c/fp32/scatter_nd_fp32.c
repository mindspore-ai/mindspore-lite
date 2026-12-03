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

#include "nnacl_c/fp32/scatter_nd_fp32.h"
#include <string.h>
#include "nnacl_c/op_base.h"

static int PrepareScatterND(const int *output_shape, int output_rank, const int *indices_shape, int indices_rank,
                            const int *updates_shape, int updates_rank, size_t *output_size, size_t *num_units,
                            size_t *unit_size, size_t *output_strides) {
  NNACL_CHECK_NULL_RETURN_ERR(output_shape);
  NNACL_CHECK_NULL_RETURN_ERR(indices_shape);
  NNACL_CHECK_NULL_RETURN_ERR(updates_shape);
  NNACL_CHECK_NULL_RETURN_ERR(output_size);
  NNACL_CHECK_NULL_RETURN_ERR(num_units);
  NNACL_CHECK_NULL_RETURN_ERR(unit_size);
  NNACL_CHECK_NULL_RETURN_ERR(output_strides);
  NNACL_CHECK_FALSE(output_rank <= 0 || output_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(indices_rank < 2 || indices_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(updates_rank < 0 || updates_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);

  const int index_depth = indices_shape[indices_rank - 1];
  NNACL_CHECK_FALSE(index_depth <= 0 || index_depth > output_rank, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(updates_rank != indices_rank - 1 + output_rank - index_depth, NNACL_PARAM_INVALID);

  *output_size = 1;
  for (int i = 0; i < output_rank; ++i) {
    NNACL_CHECK_FALSE(output_shape[i] < 0, NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*output_size, (size_t)output_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *output_size *= (size_t)output_shape[i];
  }
  *num_units = 1;
  for (int i = 0; i < indices_rank - 1; ++i) {
    NNACL_CHECK_FALSE(indices_shape[i] < 0 || updates_shape[i] != indices_shape[i], NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*num_units, (size_t)indices_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *num_units *= (size_t)indices_shape[i];
  }
  *unit_size = 1;
  for (int i = index_depth; i < output_rank; ++i) {
    const int updates_dim = indices_rank - 1 + i - index_depth;
    NNACL_CHECK_FALSE(updates_shape[updates_dim] != output_shape[i], NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*unit_size, (size_t)output_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *unit_size *= (size_t)output_shape[i];
  }

  output_strides[output_rank - 1] = 1;
  for (int i = output_rank - 2; i >= 0; --i) {
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(output_strides[i + 1], (size_t)output_shape[i + 1]),
                      NNACL_ERRCODE_MUL_OVERFLOW);
    output_strides[i] = output_strides[i + 1] * (size_t)output_shape[i + 1];
  }
  return NNACL_OK;
}

int ScatterNDFp32Int32(const int32_t *indices, const float *updates, float *output, const int *output_shape,
                       int output_rank, const int *indices_shape, int indices_rank, const int *updates_shape,
                       int updates_rank) {
  NNACL_CHECK_NULL_RETURN_ERR(indices);
  NNACL_CHECK_NULL_RETURN_ERR(updates);
  NNACL_CHECK_NULL_RETURN_ERR(output);
  size_t output_size = 0;
  size_t num_units = 0;
  size_t unit_size = 0;
  size_t output_strides[MAX_SHAPE_SIZE];
  int ret = PrepareScatterND(output_shape, output_rank, indices_shape, indices_rank, updates_shape, updates_rank,
                             &output_size, &num_units, &unit_size, output_strides);
  if (ret != NNACL_OK) {
    return ret;
  }
  const int index_depth = indices_shape[indices_rank - 1];
  for (size_t i = 0; i < num_units; ++i) {
    size_t output_offset = 0;
    for (int dim = 0; dim < index_depth; ++dim) {
      const int32_t coordinate = indices[i * (size_t)index_depth + (size_t)dim];
      if (coordinate < 0 || coordinate >= output_shape[dim]) {
        return NNACL_ERR;
      }
      output_offset += (size_t)coordinate * output_strides[dim];
    }
    NNACL_CHECK_FALSE(output_offset > output_size || unit_size > output_size - output_offset, NNACL_ERR);
  }
  NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(output_size, sizeof(float)), NNACL_ERRCODE_MUL_OVERFLOW);
  (void)memset(output, 0, output_size * sizeof(float));
  for (size_t i = 0; i < num_units; ++i) {
    size_t output_offset = 0;
    for (int dim = 0; dim < index_depth; ++dim) {
      output_offset += (size_t)indices[i * (size_t)index_depth + (size_t)dim] * output_strides[dim];
    }
    for (size_t j = 0; j < unit_size; ++j) {
      output[output_offset + j] += updates[i * unit_size + j];
    }
  }
  return NNACL_OK;
}
