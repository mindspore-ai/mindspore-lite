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
#ifndef MINDSPORE_NNACL_INT8_WHERE_INT8_H_
#define MINDSPORE_NNACL_INT8_WHERE_INT8_H_

#include "nnacl_c/op_base.h"
#include "nnacl_c/where_parameter.h"
#include "nnacl_c/kernel/where.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WhereQuantArg {
  QuantArg in_args_;  // x
  QuantArg y_args_;   // y (may differ from x in real quantized models)
  QuantArg out_args_;
} WhereQuantArg;

void WhereWithTripleInputsInt8(const int8_t *x, const int8_t *y, int8_t *output, const WhereArgs *param, int task_id,
                               int thread_num, const WhereQuantArg *quant_arg);
#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_INT8_WHERE_INT8_H_
