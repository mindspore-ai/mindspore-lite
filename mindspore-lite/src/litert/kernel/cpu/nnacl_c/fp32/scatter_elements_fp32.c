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

#include "nnacl_c/fp32/scatter_elements_fp32.h"
#include <string.h>
#include "nnacl_c/op_base.h"

static int PrepareScatterElements(const int *data_shape, const int *indices_shape, int rank, int axis,
                                  size_t *data_size, size_t *indices_size, size_t *data_strides) {
  NNACL_CHECK_NULL_RETURN_ERR(data_shape);
  NNACL_CHECK_NULL_RETURN_ERR(indices_shape);
  NNACL_CHECK_NULL_RETURN_ERR(data_size);
  NNACL_CHECK_NULL_RETURN_ERR(indices_size);
  NNACL_CHECK_NULL_RETURN_ERR(data_strides);
  NNACL_CHECK_FALSE(rank <= 0 || rank > MAX_SHAPE_SIZE, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(axis < 0 || axis >= rank, NNACL_PARAM_INVALID);

  *data_size = 1;
  *indices_size = 1;
  for (int i = 0; i < rank; ++i) {
    NNACL_CHECK_FALSE(data_shape[i] < 0 || indices_shape[i] < 0, NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(i != axis && indices_shape[i] > data_shape[i], NNACL_PARAM_INVALID);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*data_size, (size_t)data_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(*indices_size, (size_t)indices_shape[i]), NNACL_ERRCODE_MUL_OVERFLOW);
    *data_size *= (size_t)data_shape[i];
    *indices_size *= (size_t)indices_shape[i];
  }

  data_strides[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i) {
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(data_strides[i + 1], (size_t)data_shape[i + 1]), NNACL_ERRCODE_MUL_OVERFLOW);
    data_strides[i] = data_strides[i + 1] * (size_t)data_shape[i + 1];
  }
  return NNACL_OK;
}

#define SCATTER_ELEMENTS_IMPL(index_type, function_name)                                                              \
  int function_name(const float *data, const index_type *indices, const float *updates, float *output,                \
                    const int *data_shape, const int *indices_shape, int rank, int axis) {                            \
    NNACL_CHECK_NULL_RETURN_ERR(data);                                                                                \
    NNACL_CHECK_NULL_RETURN_ERR(indices);                                                                             \
    NNACL_CHECK_NULL_RETURN_ERR(updates);                                                                             \
    NNACL_CHECK_NULL_RETURN_ERR(output);                                                                              \
    size_t data_size = 0;                                                                                             \
    size_t indices_size = 0;                                                                                          \
    size_t data_strides[MAX_SHAPE_SIZE];                                                                              \
    int ret = PrepareScatterElements(data_shape, indices_shape, rank, axis, &data_size, &indices_size, data_strides); \
    if (ret != NNACL_OK) {                                                                                            \
      return ret;                                                                                                     \
    }                                                                                                                 \
    const int axis_size = data_shape[axis];                                                                           \
    for (size_t i = 0; i < indices_size; ++i) {                                                                       \
      const int64_t index = (int64_t)indices[i];                                                                      \
      if (index < -axis_size || index >= axis_size) {                                                                 \
        return NNACL_ERR;                                                                                             \
      }                                                                                                               \
    }                                                                                                                 \
    NNACL_CHECK_FALSE(SIZE_MUL_OVERFLOW(data_size, sizeof(float)), NNACL_ERRCODE_MUL_OVERFLOW);                       \
    if (data != output) {                                                                                             \
      (void)memcpy(output, data, data_size * sizeof(float));                                                          \
    }                                                                                                                 \
    for (size_t i = 0; i < indices_size; ++i) {                                                                       \
      int64_t index = (int64_t)indices[i];                                                                            \
      if (index < 0) {                                                                                                \
        index += axis_size;                                                                                           \
      }                                                                                                               \
      size_t remain = i;                                                                                              \
      size_t output_offset = 0;                                                                                       \
      for (int dim = rank - 1; dim >= 0; --dim) {                                                                     \
        int coordinate = 0;                                                                                           \
        if (indices_shape[dim] > 0) {                                                                                 \
          coordinate = (int)(remain % (size_t)indices_shape[dim]);                                                    \
          remain /= (size_t)indices_shape[dim];                                                                       \
        }                                                                                                             \
        if (dim == axis) {                                                                                            \
          coordinate = (int)index;                                                                                    \
        }                                                                                                             \
        output_offset += (size_t)coordinate * data_strides[dim];                                                      \
      }                                                                                                               \
      output[output_offset] = updates[i];                                                                             \
    }                                                                                                                 \
    return NNACL_OK;                                                                                                  \
  }

SCATTER_ELEMENTS_IMPL(int32_t, ScatterElementsFp32Int32)
SCATTER_ELEMENTS_IMPL(int64_t, ScatterElementsFp32Int64)
