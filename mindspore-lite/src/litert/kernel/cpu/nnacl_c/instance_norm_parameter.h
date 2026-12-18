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

#ifndef NNACL_INSTANCE_NORM_PARAMETER_H_
#define NNACL_INSTANCE_NORM_PARAMETER_H_
#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

#include "nnacl_c/op_base.h"

typedef struct InstanceNormParameter {
  // Primitive parameter
  OpParameter op_parameter_;
  float epsilon_;
  // shape correlative
  int batch_;
  int channel_;
  int inner_size_;
} InstanceNormParameter;

typedef struct InstanceNormInferParameter {
  float epsilon_;
  uint8_t batch_;
  uint8_t channel_;
  uint8_t inner_size_;
} InstanceNormInferParameter;

// 32-bit variant for dims beyond the uint8 range.
typedef struct InstanceNormInferParameter32 {
  float epsilon_;
  int32_t batch_;
  int32_t channel_;
  int32_t inner_size_;
} InstanceNormInferParameter32;

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif
#endif  // NNACL_INSTANCE_NORM_PARAMETER_H_
