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

#include "nnacl_c/base/mat_mul_integer.h"
#include <stddef.h>
#include <string.h>
#include "nnacl_c/errorcode.h"

typedef struct MatMulIntegerContext {
  const void *a_;
  const void *b_;
  const void *a_zero_point_;
  const void *b_zero_point_;
  const int *a_shape_;
  const int *b_shape_;
  const int *a_zero_point_shape_;
  const int *b_zero_point_shape_;
  int a_rank_;
  int b_rank_;
  int a_zero_point_rank_;
  int b_zero_point_rank_;
  int a_type_;
  int b_type_;
  size_t a_strides_[DIMENSION_4D];
  size_t b_strides_[DIMENSION_4D];
  size_t a_zero_point_strides_[DIMENSION_4D];
  size_t b_zero_point_strides_[DIMENSION_4D];
  size_t output_strides_[DIMENSION_4D];
  int output_shape_[DIMENSION_4D];
  int batch_shape_[DIMENSION_4D];
  size_t batch_strides_[DIMENSION_4D];
  int output_rank_;
  int batch_rank_;
  int row_;
  int deep_;
  int col_;
  size_t batch_count_;
  size_t output_count_;
} MatMulIntegerContext;

static bool IsMatMulIntegerType(int type) { return type == kNumberTypeInt8 || type == kNumberTypeUInt8; }

static int ValidateShape(const int *shape, int rank, int min_rank) {
  if (rank < min_rank || rank > DIMENSION_4D || (rank > 0 && shape == NULL)) {
    return NNACL_PARAM_INVALID;
  }
  for (int i = 0; i < rank; ++i) {
    if (shape[i] < 0) {
      return NNACL_PARAM_INVALID;
    }
  }
  return NNACL_OK;
}

int MatMulIntegerInferShape(const int *a_shape, int a_rank, const int *b_shape, int b_rank, int *output_shape,
                            int *output_rank) {
  if (output_shape == NULL || output_rank == NULL || ValidateShape(a_shape, a_rank, DIMENSION_1D) != NNACL_OK ||
      ValidateShape(b_shape, b_rank, DIMENSION_1D) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  int a_deep = a_shape[a_rank - 1];
  int b_deep = b_rank == DIMENSION_1D ? b_shape[0] : b_shape[b_rank - DIMENSION_2D];
  if (a_deep != b_deep) {
    return NNACL_INPUT_TENSOR_ERROR;
  }

  int a_batch_rank = a_rank > C2NUM ? a_rank - DIMENSION_2D : 0;
  int b_batch_rank = b_rank > C2NUM ? b_rank - DIMENSION_2D : 0;
  int batch_rank = NNACL_MAX(a_batch_rank, b_batch_rank);
  int output_index = 0;
  for (int i = 0; i < batch_rank; ++i) {
    int a_index = i - (batch_rank - a_batch_rank);
    int b_index = i - (batch_rank - b_batch_rank);
    int a_dim = a_index < 0 ? 1 : a_shape[a_index];
    int b_dim = b_index < 0 ? 1 : b_shape[b_index];
    if (a_dim != b_dim && a_dim != 1 && b_dim != 1) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    output_shape[output_index++] = a_dim == 1 ? b_dim : a_dim;
  }
  if (a_rank != DIMENSION_1D) {
    output_shape[output_index++] = a_shape[a_rank - DIMENSION_2D];
  }
  if (b_rank != DIMENSION_1D) {
    output_shape[output_index++] = b_shape[b_rank - 1];
  }
  *output_rank = output_index;
  return NNACL_OK;
}

int MatMulIntegerValidateZeroPointShape(const int *operand_shape, int operand_rank, const int *zero_point_shape,
                                        int zero_point_rank, bool is_a) {
  if (ValidateShape(operand_shape, operand_rank, DIMENSION_1D) != NNACL_OK || zero_point_rank < 0 ||
      zero_point_rank > DIMENSION_4D) {
    return NNACL_PARAM_INVALID;
  }
  if (zero_point_rank == 0) {
    return NNACL_OK;
  }
  if (ValidateShape(zero_point_shape, zero_point_rank, DIMENSION_1D) != NNACL_OK) {
    return NNACL_PARAM_INVALID;
  }
  if (zero_point_rank == DIMENSION_1D) {
    if (zero_point_shape[0] == 1) {
      return NNACL_OK;
    }
    if (operand_rank != DIMENSION_2D) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    int channel = is_a ? operand_shape[operand_rank - DIMENSION_2D] : operand_shape[operand_rank - 1];
    return zero_point_shape[0] == channel ? NNACL_OK : NNACL_INPUT_TENSOR_ERROR;
  }
  if (operand_rank < C3NUM || zero_point_rank != operand_rank) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  for (int i = 0; i < operand_rank - DIMENSION_2D; ++i) {
    if (zero_point_shape[i] != operand_shape[i]) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
  }
  int row = operand_shape[operand_rank - DIMENSION_2D];
  int col = operand_shape[operand_rank - 1];
  bool valid = is_a ? zero_point_shape[operand_rank - DIMENSION_2D] == row && zero_point_shape[operand_rank - 1] == 1
                    : zero_point_shape[operand_rank - DIMENSION_2D] == 1 && zero_point_shape[operand_rank - 1] == col;
  return valid ? NNACL_OK : NNACL_INPUT_TENSOR_ERROR;
}

static int InitStrides(const int *shape, int rank, size_t *strides, size_t *element_count) {
  if (element_count == NULL || (rank > 0 && (shape == NULL || strides == NULL))) {
    return NNACL_NULL_PTR;
  }
  if (rank == 0) {
    *element_count = 1;
    return NNACL_OK;
  }
  strides[rank - 1] = 1;
  for (int i = rank - DIMENSION_2D; i >= 0; --i) {
    if (SIZE_MUL_OVERFLOW(strides[i + 1], (size_t)shape[i + 1])) {
      return NNACL_TENSOR_SIZE_INVALID;
    }
    strides[i] = strides[i + 1] * (size_t)shape[i + 1];
  }
  if (SIZE_MUL_OVERFLOW(strides[0], (size_t)shape[0])) {
    return NNACL_TENSOR_SIZE_INVALID;
  }
  *element_count = strides[0] * (size_t)shape[0];
  return NNACL_OK;
}

static int InitZeroPoint(const void *data, const int *shape, int rank, int type, int operand_type,
                         const int *operand_shape, int operand_rank, bool is_a, size_t *strides) {
  if (data == NULL) {
    return NNACL_OK;
  }
  if (type != operand_type) {
    return NNACL_INPUT_OUTPUT_DATA_TYPE_UNMATCH;
  }
  int ret = MatMulIntegerValidateZeroPointShape(operand_shape, operand_rank, shape, rank, is_a);
  if (ret != NNACL_OK) {
    return ret;
  }
  size_t element_count = 0;
  return InitStrides(shape, rank, strides, &element_count);
}

static int InitMatMulIntegerContext(MatMulIntegerContext *ctx, int a_zero_point_type, int b_zero_point_type) {
  if (ctx == NULL || !IsMatMulIntegerType(ctx->a_type_) || !IsMatMulIntegerType(ctx->b_type_)) {
    return NNACL_UNSUPPORTED_DATA_TYPE;
  }
  int ret = MatMulIntegerInferShape(ctx->a_shape_, ctx->a_rank_, ctx->b_shape_, ctx->b_rank_, ctx->output_shape_,
                                    &ctx->output_rank_);
  if (ret != NNACL_OK) {
    return ret;
  }
  ctx->batch_rank_ = NNACL_MAX(ctx->a_rank_ > C2NUM ? ctx->a_rank_ - DIMENSION_2D : 0,
                               ctx->b_rank_ > C2NUM ? ctx->b_rank_ - DIMENSION_2D : 0);
  for (int i = 0; i < ctx->batch_rank_; ++i) {
    ctx->batch_shape_[i] = ctx->output_shape_[i];
  }
  ctx->row_ = ctx->a_rank_ == DIMENSION_1D ? 1 : ctx->a_shape_[ctx->a_rank_ - DIMENSION_2D];
  ctx->deep_ = ctx->a_shape_[ctx->a_rank_ - 1];
  ctx->col_ = ctx->b_rank_ == DIMENSION_1D ? 1 : ctx->b_shape_[ctx->b_rank_ - 1];

  size_t a_elements = 0;
  size_t b_elements = 0;
  ret = InitStrides(ctx->a_shape_, ctx->a_rank_, ctx->a_strides_, &a_elements);
  ret = ret == NNACL_OK ? InitStrides(ctx->b_shape_, ctx->b_rank_, ctx->b_strides_, &b_elements) : ret;
  ret =
    ret == NNACL_OK ? InitStrides(ctx->batch_shape_, ctx->batch_rank_, ctx->batch_strides_, &ctx->batch_count_) : ret;
  ret = ret == NNACL_OK ? InitStrides(ctx->output_shape_, ctx->output_rank_, ctx->output_strides_, &ctx->output_count_)
                        : ret;
  if (ret != NNACL_OK || (a_elements > 0 && ctx->a_ == NULL) || (b_elements > 0 && ctx->b_ == NULL)) {
    return ret != NNACL_OK ? ret : NNACL_NULL_PTR;
  }
  ret = InitZeroPoint(ctx->a_zero_point_, ctx->a_zero_point_shape_, ctx->a_zero_point_rank_, a_zero_point_type,
                      ctx->a_type_, ctx->a_shape_, ctx->a_rank_, true, ctx->a_zero_point_strides_);
  return ret == NNACL_OK
           ? InitZeroPoint(ctx->b_zero_point_, ctx->b_zero_point_shape_, ctx->b_zero_point_rank_, b_zero_point_type,
                           ctx->b_type_, ctx->b_shape_, ctx->b_rank_, false, ctx->b_zero_point_strides_)
           : ret;
}

static int32_t ReadMatMulIntegerValue(const void *data, size_t index, int type) {
  return type == kNumberTypeInt8 ? (int32_t)((const int8_t *)data)[index] : (int32_t)((const uint8_t *)data)[index];
}

static void DecodeBatchCoordinates(const MatMulIntegerContext *ctx, size_t batch_index, int *coordinates) {
  size_t remaining = batch_index;
  for (int i = 0; i < ctx->batch_rank_; ++i) {
    coordinates[i] = (int)(remaining / ctx->batch_strides_[i]);
    remaining %= ctx->batch_strides_[i];
  }
}

static size_t SourceBatchOffset(const int *coordinates, int batch_rank, const int *shape, int rank,
                                const size_t *strides) {
  int source_batch_rank = rank > C2NUM ? rank - DIMENSION_2D : 0;
  int alignment = batch_rank - source_batch_rank;
  size_t offset = 0;
  for (int i = 0; i < source_batch_rank; ++i) {
    int coordinate = shape[i] == 1 ? 0 : coordinates[alignment + i];
    offset += (size_t)coordinate * strides[i];
  }
  return offset;
}

static int32_t GetZeroPoint(const MatMulIntegerContext *ctx, bool is_a, const int *coordinates, int row, int col) {
  const void *data = is_a ? ctx->a_zero_point_ : ctx->b_zero_point_;
  if (data == NULL) {
    return 0;
  }
  const int *shape = is_a ? ctx->a_zero_point_shape_ : ctx->b_zero_point_shape_;
  const size_t *strides = is_a ? ctx->a_zero_point_strides_ : ctx->b_zero_point_strides_;
  int rank = is_a ? ctx->a_zero_point_rank_ : ctx->b_zero_point_rank_;
  int type = is_a ? ctx->a_type_ : ctx->b_type_;
  if (rank == 0 || (rank == DIMENSION_1D && shape[0] == 1)) {
    return ReadMatMulIntegerValue(data, 0, type);
  }
  if (rank == DIMENSION_1D) {
    return ReadMatMulIntegerValue(data, (size_t)(is_a ? row : col), type);
  }
  size_t index = SourceBatchOffset(coordinates, ctx->batch_rank_, shape, rank, strides);
  index += is_a ? (size_t)row * strides[rank - DIMENSION_2D] : (size_t)col * strides[rank - 1];
  return ReadMatMulIntegerValue(data, index, type);
}

static void ComputeMatMulIntegerBatch(const MatMulIntegerContext *ctx, size_t batch_index, int32_t *output) {
  int coordinates[DIMENSION_4D] = {0};
  DecodeBatchCoordinates(ctx, batch_index, coordinates);
  size_t a_base = SourceBatchOffset(coordinates, ctx->batch_rank_, ctx->a_shape_, ctx->a_rank_, ctx->a_strides_);
  size_t b_base = SourceBatchOffset(coordinates, ctx->batch_rank_, ctx->b_shape_, ctx->b_rank_, ctx->b_strides_);
  for (int row = 0; row < ctx->row_; ++row) {
    int32_t a_zero_point = ctx->deep_ == 0 ? 0 : GetZeroPoint(ctx, true, coordinates, row, 0);
    for (int col = 0; col < ctx->col_; ++col) {
      int32_t b_zero_point = ctx->deep_ == 0 ? 0 : GetZeroPoint(ctx, false, coordinates, 0, col);
      int32_t accumulator = 0;
      for (int deep = 0; deep < ctx->deep_; ++deep) {
        size_t a_index = ctx->a_rank_ == DIMENSION_1D
                           ? (size_t)deep
                           : a_base + (size_t)row * ctx->a_strides_[ctx->a_rank_ - DIMENSION_2D] + (size_t)deep;
        size_t b_index = ctx->b_rank_ == DIMENSION_1D
                           ? (size_t)deep
                           : b_base + (size_t)deep * ctx->b_strides_[ctx->b_rank_ - DIMENSION_2D] + (size_t)col;
        int32_t a_centered = ReadMatMulIntegerValue(ctx->a_, a_index, ctx->a_type_) - a_zero_point;
        int32_t b_centered = ReadMatMulIntegerValue(ctx->b_, b_index, ctx->b_type_) - b_zero_point;
        int32_t product = a_centered * b_centered;
        accumulator += product;
      }
      size_t output_index = (batch_index * (size_t)ctx->row_ + (size_t)row) * (size_t)ctx->col_ + (size_t)col;
      output[output_index] = accumulator;
    }
  }
}

int MatMulIntegerCompute(const void *a, const int *a_shape, int a_rank, int a_type, const void *b, const int *b_shape,
                         int b_rank, int b_type, const void *a_zero_point, const int *a_zero_point_shape,
                         int a_zero_point_rank, int a_zero_point_type, const void *b_zero_point,
                         const int *b_zero_point_shape, int b_zero_point_rank, int b_zero_point_type, int32_t *output) {
  MatMulIntegerContext ctx = {0};
  ctx.a_ = a;
  ctx.b_ = b;
  ctx.a_zero_point_ = a_zero_point;
  ctx.b_zero_point_ = b_zero_point;
  ctx.a_shape_ = a_shape;
  ctx.b_shape_ = b_shape;
  ctx.a_zero_point_shape_ = a_zero_point_shape;
  ctx.b_zero_point_shape_ = b_zero_point_shape;
  ctx.a_rank_ = a_rank;
  ctx.b_rank_ = b_rank;
  ctx.a_zero_point_rank_ = a_zero_point_rank;
  ctx.b_zero_point_rank_ = b_zero_point_rank;
  ctx.a_type_ = a_type;
  ctx.b_type_ = b_type;
  int ret = InitMatMulIntegerContext(&ctx, a_zero_point_type, b_zero_point_type);
  if (ret != NNACL_OK || (ctx.output_count_ > 0 && output == NULL)) {
    return ret != NNACL_OK ? ret : NNACL_NULL_PTR;
  }
  for (size_t batch = 0; batch < ctx.batch_count_; ++batch) {
    ComputeMatMulIntegerBatch(&ctx, batch, output);
  }
  return NNACL_OK;
}
