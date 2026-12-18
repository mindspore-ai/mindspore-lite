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
 * limitations under the License.
 */

#include "nnacl_c/infer/power_infer.h"
#include "nnacl_c/infer/infer_register.h"
#include "nnacl_c/infer/broadcast_to_infer.h"
#include "nnacl_c/tensor_c_utils.h"

int PowerInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                    OpParameter *parameter) {
  int check_ret = CheckAugmentWithMinSize(inputs, inputs_size, outputs, outputs_size, parameter, 1, 1);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }

  const TensorC *x_tensor = inputs[0];
  TensorC *exp_tensor = NULL;
  if (inputs_size == 2) {
    exp_tensor = (TensorC *)inputs[1];
    PowParameter *param = (PowParameter *)parameter;
    float *exp_data = (float *)(exp_tensor->data_);
    if (exp_data != NULL) {
      param->power_ = *exp_data;
    }
  }
  TensorC *output_tensor = outputs[0];

  SetDataTypeFormat(output_tensor, x_tensor);

  if (exp_tensor != NULL) {
    const int *input_shape0 = x_tensor->shape_;
    size_t input_shape0_size = x_tensor->shape_size_;
    const int *input_shape1 = exp_tensor->shape_;
    size_t input_shape1_size = exp_tensor->shape_size_;
    PowParameter *param = (PowParameter *)parameter;
    int in_shape0[MAX_SHAPE_SIZE] = {0};
    int in_shape1[MAX_SHAPE_SIZE] = {0};
    int output_shape[MAX_SHAPE_SIZE] = {0};
    int ndim = (int)input_shape0_size;
    bool has_broad_cast = false;
    if (input_shape0_size > MAX_SHAPE_SIZE || input_shape1_size > MAX_SHAPE_SIZE) {
      return NNACL_ERR;
    }
    MakeUpInputShapes(input_shape0_size, input_shape1_size, input_shape0, input_shape1, &ndim, in_shape0, in_shape1);
    if (ndim >= MAX_SHAPE_SIZE) {
      return NNACL_INFER_INVALID;
    }
    if (BroadCastOutputShape(in_shape0, in_shape1, ndim, output_shape, &has_broad_cast) != NNACL_OK) {
      return NNACL_ERR;
    }
    SetShapeArray(output_tensor, output_shape, ndim);

    param->broadcasting_ = has_broad_cast;
    if (ndim > DIMENSION_4D) {
      if (has_broad_cast && NNACLGetElementNum(exp_tensor) != 1) {
        return NNACL_ERR;
      }
      param->ndim_ = 0;
    } else {
      param->ndim_ = ndim;
      if (ndim > 0) {
        memcpy(param->in_shape0_, in_shape0, (size_t)ndim * sizeof(int));
        memcpy(param->in_shape1_, in_shape1, (size_t)ndim * sizeof(int));
        memcpy(param->out_shape_, output_shape, (size_t)ndim * sizeof(int));
      }
      for (int i = ndim - 1; i >= 0; i--) {
        param->in_strides0_[i] = (i == ndim - 1) ? 1 : param->in_strides0_[i + 1] * param->in_shape0_[i + 1];
        param->in_strides1_[i] = (i == ndim - 1) ? 1 : param->in_strides1_[i + 1] * param->in_shape1_[i + 1];
        param->out_strides_[i] = (i == ndim - 1) ? 1 : param->out_strides_[i + 1] * param->out_shape_[i + 1];
      }
    }
  } else {
    SetShapeTensor(output_tensor, x_tensor);
  }

  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }
  return NNACL_OK;
}

REG_INFER(Pow, PrimType_PowFusion, PowerInferShape)
