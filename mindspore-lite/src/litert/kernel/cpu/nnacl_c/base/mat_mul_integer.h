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

#ifndef MINDSPORE_NNACL_C_BASE_MAT_MUL_INTEGER_H_
#define MINDSPORE_NNACL_C_BASE_MAT_MUL_INTEGER_H_

#include <stdbool.h>
#include <stdint.h>
#include "nnacl_c/op_base.h"

#ifdef __cplusplus
extern "C" {
#endif

int MatMulIntegerInferShape(const int *a_shape, int a_rank, const int *b_shape, int b_rank, int *output_shape,
                            int *output_rank);

int MatMulIntegerValidateZeroPointShape(const int *operand_shape, int operand_rank, const int *zero_point_shape,
                                        int zero_point_rank, bool is_a);

int MatMulIntegerCompute(const void *a, const int *a_shape, int a_rank, int a_type, const void *b, const int *b_shape,
                         int b_rank, int b_type, const void *a_zero_point, const int *a_zero_point_shape,
                         int a_zero_point_rank, int a_zero_point_type, const void *b_zero_point,
                         const int *b_zero_point_shape, int b_zero_point_rank, int b_zero_point_type, int32_t *output);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_C_BASE_MAT_MUL_INTEGER_H_
