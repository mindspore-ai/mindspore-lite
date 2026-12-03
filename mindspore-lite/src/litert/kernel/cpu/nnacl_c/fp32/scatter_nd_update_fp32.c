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

#include "nnacl_c/fp32/scatter_nd_update_fp32.h"
#include <string.h>
#include "nnacl_c/op_base.h"

static int PrepareScatterND(const int *data_shape, int data_rank, const int *indices_shape, int indices_rank,
                            const int *updates_shape, int updates_rank, size_t *data_size, size_t *num_units,
                            size_t *unit_size, size_t *data_strides) {
  NNACL_CHECK_NULL_RETURN_ERR(data_shape);
  NNACL_CHECK_NULL_RETURN_ERR(indices_shape);
  NNACL_CHECK_NULL_RETURN_ERR(updates_shape);
  NNACL_CHECK_NULL_RETURN_ERR(data_size);
  NNACL_CHECK_NULL_RETURN_ERR(num_units);
  NNACL_CHECK_NULL_RETURN_ERR(unit_size);
  NNACL_CHECK_NULL_RETURN_ERR(data_strides);
  NNACL_CHECK_FALSE(data_rank <= 0 || data_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(indices_rank <= 0 || indices_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(updates_rank < 0 || updates_rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);

  const int index_depth = indices_shape[indices_rank - 1];
  NNACL_CHECK_FALSE(index_depth <= 0 || index_depth > data_rank, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(updates_rank != indices_rank - 1 + data_rank - index_depth, NNACL_PARAM_INVALID);

  *data_size = 1;
  for (int i = 0; i < data_rank; ++i) {
    NNACL_CHECK_FALSE(data_shape[i] < 0, NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*data_size, (size_t)data_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *data_size *= (size_t)data_shape[i];
  }
  *num_units = 1;
  for (int i = 0; i < indices_rank - 1; ++i) {
    NNACL_CHECK_FALSE(indices_shape[i] < 0 || updates_shape[i] != indices_shape[i], NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*num_units, (size_t)indices_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *num_units *= (size_t)indices_shape[i];
  }
  *unit_size = 1;
  for (int i = index_depth; i < data_rank; ++i) {
    const int updates_dim = indices_rank - 1 + i - index_depth;
    NNACL_CHECK_FALSE(updates_shape[updates_dim] != data_shape[i], NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*unit_size, (size_t)data_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *unit_size *= (size_t)data_shape[i];
  }

  data_strides[data_rank - 1] = 1;
  for (int i = data_rank - 2; i >= 0; --i) {
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(data_strides[i + 1], (size_t)data_shape[i + 1]), NNACL_ERRCODE_MUL_OVERFLOW);
    data_strides[i] = data_strides[i + 1] * (size_t)data_shape[i + 1];
  }
  return NNACL_OK;
}

#define SCATTER_ND_UPDATE_FP32_IMPL(index_type, function_name)                                                  \
  int function_name(const float *data, const index_type *indices, const float *updates, float *output,          \
                    const int *data_shape, int data_rank, const int *indices_shape, int indices_rank,           \
                    const int *updates_shape, int updates_rank) {                                               \
    NNACL_CHECK_NULL_RETURN_ERR(data);                                                                          \
    NNACL_CHECK_NULL_RETURN_ERR(indices);                                                                       \
    NNACL_CHECK_NULL_RETURN_ERR(updates);                                                                       \
    NNACL_CHECK_NULL_RETURN_ERR(output);                                                                        \
    size_t data_size = 0;                                                                                       \
    size_t num_units = 0;                                                                                       \
    size_t unit_size = 0;                                                                                       \
    size_t data_strides[MAX_SHAPE_SIZE];                                                                        \
    int ret = PrepareScatterND(data_shape, data_rank, indices_shape, indices_rank, updates_shape, updates_rank, \
                               &data_size, &num_units, &unit_size, data_strides);                               \
    if (ret != NNACL_OK) {                                                                                      \
      return ret;                                                                                               \
    }                                                                                                           \
    const int index_depth = indices_shape[indices_rank - 1];                                                    \
    for (size_t i = 0; i < num_units; ++i) {                                                                    \
      size_t output_offset = 0;                                                                                 \
      for (int dim = 0; dim < index_depth; ++dim) {                                                             \
        int64_t coordinate = (int64_t)indices[i * (size_t)index_depth + (size_t)dim];                           \
        const int dim_size = data_shape[dim];                                                                   \
        if (coordinate < -dim_size || coordinate >= dim_size) {                                                 \
          return NNACL_ERR;                                                                                     \
        }                                                                                                       \
        if (coordinate < 0) {                                                                                   \
          coordinate += dim_size;                                                                               \
        }                                                                                                       \
        output_offset += (size_t)coordinate * data_strides[dim];                                                \
      }                                                                                                         \
      NNACL_CHECK_FALSE(output_offset > data_size || unit_size > data_size - output_offset, NNACL_ERR);         \
    }                                                                                                           \
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(data_size, sizeof(float)), NNACL_ERRCODE_MUL_OVERFLOW);                 \
    if (data != output) {                                                                                       \
      (void)memcpy(output, data, data_size * sizeof(float));                                                    \
    }                                                                                                           \
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(unit_size, sizeof(float)), NNACL_ERRCODE_MUL_OVERFLOW);                 \
    for (size_t i = 0; i < num_units; ++i) {                                                                    \
      size_t output_offset = 0;                                                                                 \
      for (int dim = 0; dim < index_depth; ++dim) {                                                             \
        int64_t coordinate = (int64_t)indices[i * (size_t)index_depth + (size_t)dim];                           \
        if (coordinate < 0) {                                                                                   \
          coordinate += data_shape[dim];                                                                        \
        }                                                                                                       \
        output_offset += (size_t)coordinate * data_strides[dim];                                                \
      }                                                                                                         \
      (void)memcpy(output + output_offset, updates + i * unit_size, unit_size * sizeof(float));                 \
    }                                                                                                           \
    return NNACL_OK;                                                                                            \
  }

SCATTER_ND_UPDATE_FP32_IMPL(int32_t, ScatterNDUpdateFp32Int32)
SCATTER_ND_UPDATE_FP32_IMPL(int64_t, ScatterNDUpdateFp32Int64)
