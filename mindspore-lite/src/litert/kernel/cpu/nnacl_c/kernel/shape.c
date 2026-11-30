/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
 * limitations under the License
 */

#include "litert/allocator_dispatch.h"
#include "nnacl_c/kernel/shape.h"
#include "nnacl_c/kernel/default_kernel_base.h"

int ShapeCompute(struct KernelBase *self) {
  ShapeStruct *shape = (ShapeStruct *)self;
  const TensorC *in_tensor = self->in_[FIRST_INPUT];
  int start = 0;
  int len = 0;
  ShapeComputeSlice((int)(in_tensor->shape_size_), shape->start_, shape->end_, shape->has_end_, &start, &len);
  if (len > 0) {
    memcpy(self->out_[OUTPUT_INDEX]->data_, in_tensor->shape_ + start, (size_t)len * sizeof(int));
  }
  return NNACL_OK;
}

int ShapeResize(KernelBase *self) {
  NNACL_CHECK_NULL_RETURN_ERR(self->in_[FIRST_INPUT]);
  NNACL_CHECK_NULL_RETURN_ERR(self->out_[OUTPUT_INDEX]);
  ShapeStruct *shape = (ShapeStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(shape);
  const TensorC *in_tensor = self->in_[FIRST_INPUT];
  int start = 0;
  int len = 0;
  ShapeComputeSlice((int)(in_tensor->shape_size_), shape->start_, shape->end_, shape->has_end_, &start, &len);
  shape->shape_size_ = len * sizeof(int);
  return NNACL_OK;
}

KernelBase *CreateShape(OpParameter *param, int data_type) {
  ShapeStruct *shape = (ShapeStruct *)MSLiteMalloc(sizeof(ShapeStruct));
  NNACL_MALLOC_CHECK_NULL_RETURN_NULL(shape);
  shape->base_.Release = DefaultRelease;
  shape->base_.Prepare = DefaultPrepare1In1Out;
  shape->base_.Resize = ShapeResize;
  shape->base_.Compute = ShapeCompute;
  // Default values: full shape output (matches prior behavior when no attrs are set).
  shape->start_ = 0;
  shape->end_ = 0;
  shape->has_end_ = false;
  if (param != NULL) {
    ShapeParameter *shape_param = (ShapeParameter *)param;
    shape->start_ = (int)(shape_param->start_);
    shape->end_ = (int)(shape_param->end_);
    shape->has_end_ = shape_param->has_end_;
  }
  return (KernelBase *)shape;
}

REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeInt32, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeBool, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeFloat16, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeFloat32, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeInt8, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeUInt8, CreateShape)
REG_KERNEL_CREATOR(PrimType_Shape, kNumberTypeInt64, CreateShape)
