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

#include "nnacl_c/infer/prelu_infer.h"
#include "nnacl_c/infer/broadcast_to_infer.h"
#include "nnacl_c/infer/infer_register.h"
#include "nnacl_c/nnacl_common.h"
#include "nnacl_c/prelu_parameter.h"
#include "nnacl_c/tensor_c_utils.h"

static int SetPReluBroadcastInfo(const TensorC *input, const TensorC *slope, PReluParameter *param) {
  if (input == NULL || slope == NULL || param == NULL || input->shape_size_ > MAX_SHAPE_SIZE ||
      slope->shape_size_ > MAX_SHAPE_SIZE || slope->shape_size_ > input->shape_size_) {
    return NNACL_ERR;
  }
  int broadcast_rank = (int)input->shape_size_;

  // Right-align ranks before checking ONNX unidirectional broadcast.
  MakeUpInputShapes((int)slope->shape_size_, (int)input->shape_size_, slope->shape_, input->shape_, &broadcast_rank,
                    param->slope_shape_, param->input_shape_);
  // Check if slope can be broadcast to input shape
  for (int i = 0; i < broadcast_rank; ++i) {
    if (param->slope_shape_[i] != 1 && param->slope_shape_[i] != param->input_shape_[i]) {
      return NNACL_ERR;
    }
  }

  int slope_element_num = NNACLGetElementNum(slope);
  if (slope_element_num <= 0) {
    return NNACL_ERR;
  }
  param->broadcast_mode_ = slope_element_num == 1 ? PRELU_BROADCAST_SCALAR : PRELU_BROADCAST_GENERIC;
  param->rank_ = broadcast_rank;

  param->element_num_ = NNACLGetElementNum(input);
  if (param->element_num_ <= 0) {
    return NNACL_ERR;
  }

  ComputeStrides(param->slope_shape_, param->slope_strides_, param->rank_);
  return NNACL_OK;
}

// Infers PReLU output metadata and validates that slope can be applied to input.
int PReluInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                    OpParameter *parameter) {
  int check_ret = CheckAugmentWithMinSize(inputs, inputs_size, outputs, outputs_size, parameter, C2NUM, C1NUM);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }

  const TensorC *input = inputs[FIRST_INPUT];
  const TensorC *slope = inputs[SECOND_INPUT];
  TensorC *output = outputs[OUTPUT_INDEX];
  PReluParameter *param = (PReluParameter *)parameter;
  SetDataTypeFormat(output, input);

  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }
  // ONNX PRelu requires unidirectional broadcasting: slope must be broadcastable to input.
  int ret = SetPReluBroadcastInfo(input, slope, param);
  if (ret != NNACL_OK) {
    // Some converted graphs keep the original NCHW layout here, where a 1-D per-channel slope [C] is not
    // right-alignable. Fall back to the legacy slope handling in the kernel instead of failing the whole graph.
    param->broadcast_mode_ = PRELU_BROADCAST_SCALAR;
    param->rank_ = 0;
    param->element_num_ = 0;
  }

  SetShapeTensor(output, input);
  return NNACL_OK;
}

REG_INFER(PReLU, PrimType_PReLUFusion, PReluInferShape)
