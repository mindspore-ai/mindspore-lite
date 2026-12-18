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

#include "nnacl_c/kernel/mat_mul_integer_kernel.h"
#include <stdlib.h>
#include <string.h>
#include "litert/allocator_dispatch.h"
#include "nnacl_c/base/mat_mul_integer.h"
#include "nnacl_c/kernel/default_kernel_base.h"
#include "nnacl_c/mat_mul_integer_parameter.h"

static int ResolveMatMulIntegerTensors(KernelBase *self, TensorC **a, TensorC **b, TensorC **a_zero_point,
                                       TensorC **b_zero_point, TensorC **output) {
  if (self == NULL || self->param_ == NULL || self->in_ == NULL || self->out_ == NULL || a == NULL || b == NULL ||
      a_zero_point == NULL || b_zero_point == NULL || output == NULL) {
    return NNACL_NULL_PTR;
  }
  MatMulIntegerParameter *param = (MatMulIntegerParameter *)self->param_;
  size_t expected_inputs = TWO_TENSOR + (size_t)param->has_a_zero_point_ + (size_t)param->has_b_zero_point_;
  if (self->in_size_ != expected_inputs || self->out_size_ != ONE_TENSOR) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  *a = self->in_[FIRST_INPUT];
  *b = self->in_[SECOND_INPUT];
  *a_zero_point = param->has_a_zero_point_ ? self->in_[THIRD_INPUT] : NULL;
  size_t b_zero_point_index = THIRD_INPUT + (size_t)param->has_a_zero_point_;
  *b_zero_point = param->has_b_zero_point_ ? self->in_[b_zero_point_index] : NULL;
  *output = self->out_[OUTPUT_INDEX];
  if (*a == NULL || *b == NULL || *output == NULL || (param->has_a_zero_point_ && *a_zero_point == NULL) ||
      (param->has_b_zero_point_ && *b_zero_point == NULL)) {
    return NNACL_NULL_PTR;
  }
  return NNACL_OK;
}

static int MatMulIntegerPrepare(KernelBase *self) {
  TensorC *a = NULL;
  TensorC *b = NULL;
  TensorC *a_zero_point = NULL;
  TensorC *b_zero_point = NULL;
  TensorC *output = NULL;
  int ret = ResolveMatMulIntegerTensors(self, &a, &b, &a_zero_point, &b_zero_point, &output);
  if (ret != NNACL_OK) {
    return ret;
  }
  bool valid_input_types = (a->data_type_ == kNumberTypeInt8 || a->data_type_ == kNumberTypeUInt8) &&
                           (b->data_type_ == kNumberTypeInt8 || b->data_type_ == kNumberTypeUInt8);
  if (!valid_input_types || output->data_type_ != kNumberTypeInt32) {
    return NNACL_UNSUPPORTED_DATA_TYPE;
  }
  if ((a_zero_point != NULL && a_zero_point->data_type_ != a->data_type_) ||
      (b_zero_point != NULL && b_zero_point->data_type_ != b->data_type_)) {
    return NNACL_INPUT_OUTPUT_DATA_TYPE_UNMATCH;
  }
  return NNACL_OK;
}

static int MatMulIntegerResize(KernelBase *self) {
  int ret = MatMulIntegerPrepare(self);
  if (ret != NNACL_OK) {
    return ret;
  }
  TensorC *a = NULL;
  TensorC *b = NULL;
  TensorC *a_zero_point = NULL;
  TensorC *b_zero_point = NULL;
  TensorC *output = NULL;
  (void)ResolveMatMulIntegerTensors(self, &a, &b, &a_zero_point, &b_zero_point, &output);
  if (a->shape_size_ < C1NUM || a->shape_size_ > DIMENSION_4D || b->shape_size_ < C1NUM ||
      b->shape_size_ > DIMENSION_4D || (a_zero_point != NULL && a_zero_point->shape_size_ > DIMENSION_4D) ||
      (b_zero_point != NULL && b_zero_point->shape_size_ > DIMENSION_4D)) {
    return NNACL_PARAM_INVALID;
  }
  int output_shape[DIMENSION_4D] = {0};
  int output_rank = 0;
  ret =
    MatMulIntegerInferShape(a->shape_, (int)a->shape_size_, b->shape_, (int)b->shape_size_, output_shape, &output_rank);
  if (ret != NNACL_OK || output->shape_size_ != (size_t)output_rank) {
    return ret != NNACL_OK ? ret : NNACL_OUTPUT_TENSOR_ERROR;
  }
  for (int i = 0; i < output_rank; ++i) {
    if (output->shape_[i] != output_shape[i]) {
      return NNACL_OUTPUT_TENSOR_ERROR;
    }
  }
  if (a_zero_point != NULL) {
    ret = MatMulIntegerValidateZeroPointShape(a->shape_, (int)a->shape_size_, a_zero_point->shape_,
                                              (int)a_zero_point->shape_size_, true);
  }
  return ret == NNACL_OK && b_zero_point != NULL
           ? MatMulIntegerValidateZeroPointShape(b->shape_, (int)b->shape_size_, b_zero_point->shape_,
                                                 (int)b_zero_point->shape_size_, false)
           : ret;
}

static int MatMulIntegerComputeKernel(KernelBase *self) {
  TensorC *a = NULL;
  TensorC *b = NULL;
  TensorC *a_zero_point = NULL;
  TensorC *b_zero_point = NULL;
  TensorC *output = NULL;
  int ret = ResolveMatMulIntegerTensors(self, &a, &b, &a_zero_point, &b_zero_point, &output);
  if (ret != NNACL_OK) {
    return ret;
  }
  return MatMulIntegerCompute(
    a->data_, a->shape_, (int)a->shape_size_, a->data_type_, b->data_, b->shape_, (int)b->shape_size_, b->data_type_,
    a_zero_point == NULL ? NULL : a_zero_point->data_, a_zero_point == NULL ? NULL : a_zero_point->shape_,
    a_zero_point == NULL ? 0 : (int)a_zero_point->shape_size_,
    a_zero_point == NULL ? kTypeUnknown : a_zero_point->data_type_, b_zero_point == NULL ? NULL : b_zero_point->data_,
    b_zero_point == NULL ? NULL : b_zero_point->shape_, b_zero_point == NULL ? 0 : (int)b_zero_point->shape_size_,
    b_zero_point == NULL ? kTypeUnknown : b_zero_point->data_type_, (int32_t *)output->data_);
}

KernelBase *CreateMatMulInteger(OpParameter *param, int data_type) {
  if (param == NULL || (data_type != kNumberTypeInt8 && data_type != kNumberTypeUInt8)) {
    return NULL;
  }
  KernelBase *kernel = (KernelBase *)MSLiteMalloc(sizeof(KernelBase));
  NNACL_MALLOC_CHECK_NULL_RETURN_NULL(kernel);
  (void)memset(kernel, 0, sizeof(KernelBase));
  kernel->Prepare = MatMulIntegerPrepare;
  kernel->Resize = MatMulIntegerResize;
  kernel->Compute = MatMulIntegerComputeKernel;
  kernel->Release = DefaultRelease;
  return kernel;
}

#ifdef MSLITE_ENABLE_MICRO
REG_KERNEL_CREATOR(PrimType_MatMulInteger, kNumberTypeInt8, CreateMatMulInteger)
REG_KERNEL_CREATOR(PrimType_MatMulInteger, kNumberTypeUInt8, CreateMatMulInteger)
#endif
