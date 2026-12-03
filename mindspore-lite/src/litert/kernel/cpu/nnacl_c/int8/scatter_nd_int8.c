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

#include "nnacl_c/int8/scatter_nd_int8.h"
#include <math.h>
#include "nnacl_c/op_base.h"

static int PrepareScatterNDInt8(const int *output_shape, int output_rank, const int *indices_shape, int indices_rank,
                                const int *updates_shape, int updates_rank, size_t *output_size, size_t *num_units,
                                size_t *unit_size, size_t *output_strides) {
  NNACL_CHECK_NULL_RETURN_ERR(output_shape);
  NNACL_CHECK_NULL_RETURN_ERR(indices_shape);
  NNACL_CHECK_NULL_RETURN_ERR(updates_shape);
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

int ScatterNDInt8Int32(const int32_t *indices, const int8_t *updates, int8_t *output, const int *output_shape,
                       int output_rank, const int *indices_shape, int indices_rank, const int *updates_shape,
                       int updates_rank, QuantArg updates_quant, QuantArg output_quant) {
  NNACL_CHECK_NULL_RETURN_ERR(indices);
  NNACL_CHECK_NULL_RETURN_ERR(updates);
  NNACL_CHECK_NULL_RETURN_ERR(output);
  NNACL_CHECK_FALSE(!isfinite(updates_quant.scale_) || updates_quant.scale_ <= 0.0f, NNACL_PARAM_INVALID);
  NNACL_CHECK_FALSE(!isfinite(output_quant.scale_) || output_quant.scale_ <= 0.0f, NNACL_PARAM_INVALID);
  size_t output_size = 0;
  size_t num_units = 0;
  size_t unit_size = 0;
  size_t output_strides[MAX_SHAPE_SIZE];
  int ret = PrepareScatterNDInt8(output_shape, output_rank, indices_shape, indices_rank, updates_shape, updates_rank,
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
  for (size_t i = 0; i < output_size; ++i) {
    output[i] = (int8_t)MSMAX(INT8_MIN, MSMIN(INT8_MAX, output_quant.zp_));
  }
  // Quantize once after summing every update that targets the same slice. Saturating after each update would make
  // duplicate-index results order-dependent when positive and negative updates cancel.
  for (size_t i = 0; i < num_units; ++i) {
    size_t output_offset = 0;
    for (int dim = 0; dim < index_depth; ++dim) {
      output_offset += (size_t)indices[i * (size_t)index_depth + (size_t)dim] * output_strides[dim];
    }
    bool processed = false;
    for (size_t k = 0; k < i; ++k) {
      size_t previous_offset = 0;
      for (int dim = 0; dim < index_depth; ++dim) {
        previous_offset += (size_t)indices[k * (size_t)index_depth + (size_t)dim] * output_strides[dim];
      }
      if (previous_offset == output_offset) {
        processed = true;
        break;
      }
    }
    if (processed) {
      continue;
    }
    for (size_t j = 0; j < unit_size; ++j) {
      float sum = 0.0f;
      for (size_t k = i; k < num_units; ++k) {
        size_t candidate_offset = 0;
        for (int dim = 0; dim < index_depth; ++dim) {
          candidate_offset += (size_t)indices[k * (size_t)index_depth + (size_t)dim] * output_strides[dim];
        }
        if (candidate_offset == output_offset) {
          sum += ((int32_t)updates[k * unit_size + j] - updates_quant.zp_) * updates_quant.scale_;
        }
      }
      const int32_t quantized = (int32_t)roundf(sum / output_quant.scale_) + output_quant.zp_;
      output[output_offset + j] = (int8_t)MSMAX(INT8_MIN, MSMIN(INT8_MAX, quantized));
    }
  }
  return NNACL_OK;
}
