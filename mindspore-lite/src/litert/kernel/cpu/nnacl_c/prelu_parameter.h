/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef NNACL_PRELU_PARAMETER_H_
#define NNACL_PRELU_PARAMETER_H_

#include "nnacl_c/op_base.h"

typedef enum PReluBroadcastMode {
  PRELU_BROADCAST_SCALAR = 0,
  PRELU_BROADCAST_GENERIC = 1,
} PReluBroadcastMode;

typedef struct PReluParameter {
  OpParameter op_parameter_;
  bool channel_shared_;
  int broadcast_mode_;
  int rank_;
  int input_shape_[MAX_SHAPE_SIZE];
  int slope_shape_[MAX_SHAPE_SIZE];
  int slope_strides_[MAX_SHAPE_SIZE];
  int element_num_;
} PReluParameter;

#endif  // NNACL_PRELU_PARAMETER_H_
