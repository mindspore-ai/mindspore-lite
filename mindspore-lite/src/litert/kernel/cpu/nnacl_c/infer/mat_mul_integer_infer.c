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

#include "nnacl_c/infer/mat_mul_integer_infer.h"
#include "nnacl_c/base/mat_mul_integer.h"
#include "nnacl_c/infer/infer_register.h"
#include "nnacl_c/mat_mul_integer_parameter.h"

static bool IsMatMulIntegerInputType(int type) { return type == kNumberTypeInt8 || type == kNumberTypeUInt8; }

static int ValidateMatMulIntegerTensorTypes(const TensorC *a, const TensorC *b, const TensorC *a_zero_point,
                                            const TensorC *b_zero_point) {
  if (!IsMatMulIntegerInputType(a->data_type_) || !IsMatMulIntegerInputType(b->data_type_)) {
    return NNACL_UNSUPPORTED_DATA_TYPE;
  }
  if ((a_zero_point != NULL && a_zero_point->data_type_ != a->data_type_) ||
      (b_zero_point != NULL && b_zero_point->data_type_ != b->data_type_)) {
    return NNACL_INPUT_OUTPUT_DATA_TYPE_UNMATCH;
  }
  return NNACL_OK;
}

static int ValidateMatMulIntegerRanks(const TensorC *a, const TensorC *b, const TensorC *a_zero_point,
                                      const TensorC *b_zero_point) {
  if (a->shape_size_ < C1NUM || a->shape_size_ > DIMENSION_4D || b->shape_size_ < C1NUM ||
      b->shape_size_ > DIMENSION_4D) {
    return NNACL_PARAM_INVALID;
  }
  if ((a_zero_point != NULL && a_zero_point->shape_size_ > DIMENSION_4D) ||
      (b_zero_point != NULL && b_zero_point->shape_size_ > DIMENSION_4D)) {
    return NNACL_PARAM_INVALID;
  }
  return NNACL_OK;
}

int MatMulIntegerInferShapeEntry(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs,
                                 size_t outputs_size, OpParameter *parameter) {
  if (parameter == NULL) {
    return NNACL_NULL_PTR;
  }
  MatMulIntegerParameter *param = (MatMulIntegerParameter *)parameter;
  size_t expected_inputs = TWO_TENSOR + (size_t)param->has_a_zero_point_ + (size_t)param->has_b_zero_point_;
  int ret = CheckAugmentNullSize(inputs, inputs_size, outputs, outputs_size, parameter, expected_inputs, ONE_TENSOR);
  if (ret != NNACL_OK) {
    return ret;
  }

  const TensorC *a = inputs[FIRST_INPUT];
  const TensorC *b = inputs[SECOND_INPUT];
  const TensorC *a_zero_point = param->has_a_zero_point_ ? inputs[THIRD_INPUT] : NULL;
  size_t b_zero_point_index = THIRD_INPUT + (size_t)param->has_a_zero_point_;
  const TensorC *b_zero_point = param->has_b_zero_point_ ? inputs[b_zero_point_index] : NULL;
  ret = ValidateMatMulIntegerTensorTypes(a, b, a_zero_point, b_zero_point);
  ret = ret == NNACL_OK ? ValidateMatMulIntegerRanks(a, b, a_zero_point, b_zero_point) : ret;
  if (ret != NNACL_OK) {
    return ret;
  }

  SetDataTypeFormat(outputs[OUTPUT_INDEX], a);
  outputs[OUTPUT_INDEX]->data_type_ = kNumberTypeInt32;
  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }

  int output_shape[DIMENSION_4D] = {0};
  int output_rank = 0;
  ret =
    MatMulIntegerInferShape(a->shape_, (int)a->shape_size_, b->shape_, (int)b->shape_size_, output_shape, &output_rank);
  if (ret != NNACL_OK) {
    return ret;
  }
  if (a_zero_point != NULL) {
    ret = MatMulIntegerValidateZeroPointShape(a->shape_, (int)a->shape_size_, a_zero_point->shape_,
                                              (int)a_zero_point->shape_size_, true);
  }
  if (ret == NNACL_OK && b_zero_point != NULL) {
    ret = MatMulIntegerValidateZeroPointShape(b->shape_, (int)b->shape_size_, b_zero_point->shape_,
                                              (int)b_zero_point->shape_size_, false);
  }
  if (ret != NNACL_OK) {
    return ret;
  }
  SetShapeArray(outputs[OUTPUT_INDEX], output_shape, (size_t)output_rank);
  return NNACL_OK;
}

#ifdef MSLITE_ENABLE_MICRO
REG_INFER(MatMulInteger, PrimType_MatMulInteger, MatMulIntegerInferShapeEntry)
#endif
