/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "nnacl_c/infer/shape_infer.h"
#include "nnacl_c/shape_parameter.h"
#include "nnacl_c/kernel/shape.h"
#include "nnacl_c/infer/infer_register.h"

int ShapeInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                    OpParameter *parameter) {
  int check_ret = CheckAugmentNullSize(inputs, inputs_size, outputs, outputs_size, parameter, 1, 1);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }

  const TensorC *in_tensor = inputs[0];
  TensorC *out_tensor = outputs[0];

  out_tensor->data_type_ = kNumberTypeInt32;
  out_tensor->format_ = in_tensor->format_;
  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }
  // Default: full shape. Apply ONNX start/end slice when ShapeParameter is provided.
  int start = 0;
  int end = 0;
  bool has_end = false;
  if (parameter != NULL && parameter->type_ == PrimType_Shape) {
    ShapeParameter *param = (ShapeParameter *)parameter;
    start = (int)(param->start_);
    end = (int)(param->end_);
    has_end = param->has_end_;
  }
  int slice_start = 0;
  int slice_len = 0;
  ShapeComputeSlice((int)(in_tensor->shape_size_), start, end, has_end, &slice_start, &slice_len);
  out_tensor->shape_size_ = (slice_len == 0) ? 0 : 1;
  if (slice_len > 0) {
    out_tensor->shape_[0] = slice_len;
  } else {
    out_tensor->shape_[0] = 0;
  }
  return NNACL_OK;
}

REG_INFER(Shape, PrimType_Shape, ShapeInferShape)
